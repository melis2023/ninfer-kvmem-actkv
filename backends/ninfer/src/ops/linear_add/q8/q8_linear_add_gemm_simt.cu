#include "core/weight.h"
#include "ops/linear_add/q8/q8_linear_add_kernels.h"

#include "ops/linear_add/q8/q8_linear_add_kernels_unified.h"
#include "ops/linear/common/route_table.h"
#include "core/device_launch.h"
#include "ops/common/math.h"
#include "ops/linear/q8/q8_rowsplit_gemm_simt.cuh"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// One warp a row, all of the row's K / 256 phases issued at once: lane L takes the 8 values
// [256 p + 8 L, 256 p + 8 L + 8) of phase p and its 32-value group's scale, accumulates the
// phases in order and the warp sums the lanes. That is q8_rowsplit_gemm_simt_kernel's arithmetic
// over its 1024-value slabs, operation for operation, without their staging.
template <int RowsPerCta, int kDecodeK>
__global__ __launch_bounds__(RowsPerCta * 32, 2) void q8_linear_add_decode_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ residual) {
    constexpr int kDecodeGroups   = kDecodeK / 32;
    constexpr int kValuesPerLane  = 8;
    constexpr int kValuesPerPhase = 32 * kValuesPerLane;
    constexpr int kGroupsPerPhase = kValuesPerPhase / 32;
    constexpr int kPhases         = kDecodeK / kValuesPerPhase;
    constexpr unsigned kMask      = 0xffffffffu;

    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int row        = static_cast<int>(blockIdx.x) * RowsPerCta + warp;
    const auto* code_row = codes + static_cast<std::int64_t>(row) * kDecodeK;
    const auto* scale_row =
        scales + static_cast<std::int64_t>(row) * kDecodeGroups * sizeof(std::uint16_t);

    float acc = 0.0f;
#pragma unroll
    for (int phase = 0; phase < kPhases; ++phase) {
        unsigned scale_bits = 0;
        if (lane < kGroupsPerPhase) {
            scale_bits = *reinterpret_cast<const std::uint16_t*>(
                scale_row + static_cast<std::int64_t>(phase * kGroupsPerPhase + lane) * 2);
        }
        scale_bits        = __shfl_sync(kMask, scale_bits, lane >> 2);
        const float scale = __half2float(__ushort_as_half(scale_bits));

        const int phase_k  = phase * kValuesPerPhase + lane * kValuesPerLane;
        const uint2 packed = load_vec<uint2>(code_row + phase_k);
        const uint4 values = load_vec<uint4>(x + phase_k);
        const float2 xv[4] = {
            bf16x2_bits_to_float2(values.x),
            bf16x2_bits_to_float2(values.y),
            bf16x2_bits_to_float2(values.z),
            bf16x2_bits_to_float2(values.w),
        };
#pragma unroll
        for (int word_index = 0; word_index < 2; ++word_index) {
            const std::uint32_t word = (&packed.x)[word_index];
#pragma unroll
            for (int byte = 0; byte < 4; ++byte) {
                const float2 activation_pair = xv[word_index * 2 + (byte >> 1)];
                const float activation = (byte & 1) == 0 ? activation_pair.x : activation_pair.y;
                const float weight_value =
                    static_cast<float>(static_cast<std::int8_t>(word >> (byte * 8))) * scale;
                acc = fmaf(weight_value, activation, acc);
            }
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) { residual[row] = __float2bfloat16_rn(__bfloat162float(residual[row]) + acc); }
}

template <int RowsPerCta, int kDecodeK>
void launch_decode_k(const Tensor& x, const Weight& w, Tensor& residual_out, cudaStream_t stream) {
    static_assert((2048 % RowsPerCta) == 0);
    // The kernel takes no runtime K: it walks exactly kDecodeK activations and strides both the
    // code and scale rows by that constant, so another geometry would read past the end of x.
    if (w.k != kDecodeK || w.padded_shape[1] != kDecodeK) {
        throw std::invalid_argument("q8 linear_add decode: the weight's K is not the kernel's");
    }
    if (x.ne[1] != 1 || residual_out.ne[1] != 1) {
        throw std::invalid_argument("q8 linear_add decode: kernel requires a single column");
    }
    q8_linear_add_decode_kernel<RowsPerCta, kDecodeK>
        <<<2048 / RowsPerCta, RowsPerCta * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales),
            static_cast<__nv_bfloat16*>(residual_out.data));
    CUDA_CHECK(cudaGetLastError());
}

// K = 4096 (Qwen3.6-35B-A3B's mixer outputs) or 6144.
template <int RowsPerCta>
void launch_decode(const Tensor& x, const Weight& w, Tensor& residual_out, cudaStream_t stream) {
    if (x.ne[0] == 4096) {
        launch_decode_k<RowsPerCta, 4096>(x, w, residual_out, stream);
    } else if (x.ne[0] == 6144) {
        launch_decode_k<RowsPerCta, 6144>(x, w, residual_out, stream);
    } else {
        throw std::invalid_argument("q8 linear_add decode: K must be 4096 or 6144");
    }
}

// Upstream's decode schedules over the unified templates are compiled for K = 6144 only.
bool unified_decode(const Tensor& x) {
    return x.ne[0] == 6144 &&
           fused_route_table("unified/q8_linear_add", x.ne[1]) == LinearRouteTable::Unified;
}

} // namespace

void q8_linear_add_decode_r4_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                    cudaStream_t stream) {
    if (unified_decode(x)) {
        unified::q8_linear_add_decode_r4_launch(x, w, residual_out, stream);
        return;
    }
    launch_decode<4>(x, w, residual_out, stream);
}

void q8_linear_add_decode_r8_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                    cudaStream_t stream) {
    if (unified_decode(x)) {
        unified::q8_linear_add_decode_r8_launch(x, w, residual_out, stream);
        return;
    }
    launch_decode<8>(x, w, residual_out, stream);
}

void q8_linear_add_decode_r16_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                     cudaStream_t stream) {
    if (unified_decode(x)) {
        unified::q8_linear_add_decode_r16_launch(x, w, residual_out, stream);
        return;
    }
    launch_decode<16>(x, w, residual_out, stream);
}

} // namespace ninfer::ops::detail
