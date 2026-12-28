// The middles of STQ experts in one launch: a pair's activated gate and up values, rounded to BF16,
// rotated and quantized to INT8. The bits are those of the activation's own kernel followed by
// OrbitQuant's register_quantize_kernel.
#pragma once

#include "core/pdl_arch.cuh"
#include "core/weight.h"
#include "ops/common/clamped_relu2.h"
#include "ops/common/gelu.cuh"
#include "ops/common/math.cuh"
#include "ops/common/silu.h"
#include "ops/common/situ.h"
#include "ops/linear/stq/orbit_codes.cuh"
#include "ops/moe_experts/stq_activation.h"

#include <orbitquant/rpbh_cells.cuh>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// A basis (RpbhInput) without an activation codebook over the middles.
struct MiddleBasis {
    const std::int32_t* permutation = nullptr; // [rounds][width]
    const std::int8_t* signs        = nullptr;
    int rounds                      = 0;
    int stages                      = 0;
    float normalization             = 0;
};

struct MiddleCall {
    const float* plane              = nullptr; // [pairs + tokens][rows of the first product]
    const std::int32_t* ids         = nullptr;
    const std::int32_t* missing_ids = nullptr;
    std::uint32_t* codes            = nullptr; // [pairs + tokens][width / 4]
    float* scales                   = nullptr;
    MiddleBasis basis, shared_basis;
    StqActivation activation;
    int width = 0, pairs = 0;
};

// The middle of a routed pair's gate and up values (StqActivation), rounded to BF16.
template <StqActivation::Kind kKind>
__device__ __forceinline__ float activated(float gate, float up, const StqActivation& a, float s) {
    const auto rounded = [](float value) { return __bfloat162float(__float2bfloat16(value)); };
    if constexpr (kKind == StqActivation::Kind::Swiglu) {
        return rounded(portable_silu(gate) * up);
    } else if constexpr (kKind == StqActivation::Kind::Geglu) {
        return rounded(device_gelu_tanh(gate) * up);
    } else if constexpr (kKind == StqActivation::Kind::ClampedRelu2) {
        return rounded(clamped_relu2(up));
    } else {
        float g = __fmul_rn(gate, s), u = __fmul_rn(up, s);
        if constexpr (kKind == StqActivation::Kind::Situ) {
            return rounded(situ(g, u, a.limit, a.up_limit));
        }
        if constexpr (kKind == StqActivation::Kind::ClampedSwigluBf16) {
            g = rounded(g);
            u = rounded(u);
        }
        return rounded(portable_silu(fminf(g, a.limit)) * fminf(fmaxf(u, -a.limit), a.limit));
    }
}

// Block p: pair p's middle, rotated and quantized to INT8 with one scale, as the family's
// activation and OrbitQuant's register_quantize_kernel do it one after the other. A thread holds
// eight values.
template <StqActivation::Kind kKind>
__global__ void stq_middle_kernel(MiddleCall c) {
    pdl::arch_enter();
    constexpr bool kUpAlone = kKind == StqActivation::Kind::ClampedRelu2;
    constexpr int kCell = 1, kValues = kCell << orbitquant::stq::cuda::kCellBits;
    extern __shared__ __align__(16) float shared[];
    const int p = int(blockIdx.x), thread = int(threadIdx.x), lane = thread % 32;
    if (p < c.pairs && c.ids[p] < 0 && (c.missing_ids == nullptr || c.missing_ids[p] < 0)) {
        return;
    }
    const MiddleBasis& basis = p < c.pairs ? c.basis : c.shared_basis;
    float* scratch           = shared + blockDim.x * kValues;
    const int first          = thread * kValues;
    const bool own           = first < c.width;
    const int shift          = orbitquant::stq::cuda::last_cell_shift(
        basis.stages - orbitquant::stq::cuda::cell_stages(kCell));
    float4 gate[2] = {}, up[2] = {};
    if (own) {
        const float* at = c.plane + std::int64_t(p) * (kUpAlone ? 1 : 2) * c.width + first;
        if constexpr (!kUpAlone) {
            gate[0] = *reinterpret_cast<const float4*>(at);
            gate[1] = *reinterpret_cast<const float4*>(at + 4);
            at += c.width;
        }
        up[0] = *reinterpret_cast<const float4*>(at);
        up[1] = *reinterpret_cast<const float4*>(at + 4);
    }
    int4 from[2]      = {};
    uint2 signs       = {};
    const auto tables = [&](int round) {
        const std::int64_t at = std::int64_t(round) * c.width + first;
        if (own) {
            from[0] = *reinterpret_cast<const int4*>(basis.permutation + at);
            from[1] = *reinterpret_cast<const int4*>(basis.permutation + at + 4);
            signs   = *reinterpret_cast<const uint2*>(basis.signs + at);
        }
    };
    tables(0);
    if (thread == 0) { scratch[0] = 0.0F; }
    if (own) {
        const float* scales = c.activation.scales;
        const float s       = scales != nullptr ? scales[p / c.activation.pairs_per_scale] : 1.0F;
        const auto value    = [&](float g, float u) {
            // The SiLU of silu_mul, which the shared expert's projections take.
            if (kKind == StqActivation::Kind::Swiglu && p >= c.pairs) {
                return __bfloat162float(__float2bfloat16(silu(g) * u));
            }
            return activated<kKind>(g, u, c.activation, s);
        };
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            reinterpret_cast<float4*>(shared + first)[i] =
                make_float4(value(gate[i].x, up[i].x), value(gate[i].y, up[i].y),
                            value(gate[i].z, up[i].z), value(gate[i].w, up[i].w));
        }
    }
    float v[kValues];
    for (int round = 0;;) {
        __syncthreads();
        const int places[kValues] = {from[0].x, from[0].y, from[0].z, from[0].w,
                                     from[1].x, from[1].y, from[1].z, from[1].w};
#pragma unroll
        for (int i = 0; i < kValues; ++i) {
            const std::uint32_t four = i < 4 ? signs.x : signs.y;
            const std::uint32_t sign = (four << (24 - i % 4 * 8)) & 0x80000000U;
            v[i] = own ? __uint_as_float(__float_as_uint(shared[places[i]]) ^ sign) : 0.0F;
        }
        __syncthreads();
        orbitquant::stq::cuda::register_transform<kCell>(v, shared, basis.stages);
        if (++round == basis.rounds) { break; }
        // The next round reads this one's values as BF16.
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kValues; ++i) {
            const int at = orbitquant::stq::cuda::cell_index(i, shift);
            if (at < c.width) {
                shared[at] = __bfloat162float(__float2bfloat16(v[i] * basis.normalization));
            }
        }
        tables(round);
    }
    float peak = 0.0F;
#pragma unroll
    for (int i = 0; i < kValues; ++i) { peak = fmaxf(peak, fabsf(v[i])); }
#pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFU, peak, step));
    }
    // Positive floats have the order of their bits.
    if (lane == 0) { atomicMax(reinterpret_cast<unsigned*>(scratch), __float_as_uint(peak)); }
    __syncthreads();
    const PeakCodes codes(scratch[0] * basis.normalization);
    if (thread == 0) { c.scales[p] = codes.scale; }
    int code[kValues];
#pragma unroll
    for (int i = 0; i < kValues; ++i) { code[i] = codes(v[i] * basis.normalization); }
    std::uint32_t* const row = c.codes + std::int64_t(p) * (c.width / 4);
    orbitquant::stq::cuda::store_codes<kCell>(code, shift, [&](int at, std::uint32_t word) {
        if (at < c.width) { row[at / 4] = word; }
    });
}

inline int middle_stages(std::int32_t block) {
    int stages = 0;
    while ((1 << stages) < block) { ++stages; }
    return stages;
}

inline bool middle_aligned(const void* data, std::uintptr_t bytes) {
    return data != nullptr && reinterpret_cast<std::uintptr_t>(data) % bytes == 0;
}

// Whether the middle kernel takes the basis over `width` values.
inline bool middle_supported(const RpbhInput& basis, std::int32_t width) {
    return basis.rounds > 0 && basis.levels == 0 && basis.block > 0 && width % 8 == 0 &&
           width % basis.block == 0 && (basis.block & (basis.block - 1)) == 0 &&
           middle_stages(basis.block) <= orbitquant::stq::cuda::kRegisterStages &&
           middle_aligned(basis.permutation, 16) && middle_aligned(basis.signs, 8) &&
           orbitquant::stq::cuda::register_threads(width, 1) <=
               orbitquant::stq::cuda::max_register_threads(1);
}

inline MiddleBasis middle_basis(const RpbhInput& input) {
    return {input.permutation, input.signs, input.rounds, middle_stages(input.block),
            float(1.0 / std::sqrt(double(input.block)))};
}

// `blocks`: the pairs, and with a shared expert the tokens after them.
template <StqActivation::Kind kKind>
void launch_middles(const MiddleCall& call, unsigned blocks, cudaStream_t stream) {
    const auto threads = unsigned(orbitquant::stq::cuda::register_threads(call.width, 1));
    pdl::launch_arch(dim3(blocks), threads, (std::size_t(threads) * 8 + 1) * sizeof(float), stream,
                     stq_middle_kernel<kKind>, call);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
