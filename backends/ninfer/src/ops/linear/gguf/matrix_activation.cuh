#pragma once

// The matrix kernel's activation of a MoE call (quantize_moe_matrix_activation): ggml's q8_1
// numbers of each column in blocks of 128 values, with the scales and sums of the weight type's
// schedule (matrix_activation_layout), on a device that runs sm_70 code the FP16 plane with a
// power-of-two factor per column, or for NVFP4 weights on a device that runs the 120a code
// (moe_matrix_fp4) NVFP4 numbers with a factor per column. ggml_bridge.cu's quantizers and the
// model kernels that compute a MoE call's middle values and quantize them in the same pass
// (quantize_moe_glu_activation) share it, so their bytes are the same. Free of the ggml headers,
// which no NInfer translation unit may see.

#include "../../common/fp8_device.cuh"
#include "ggml_bridge.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::gguf {

namespace matrix_detail {

// ggml's block_q8_1_mmq: four 4-byte words of scales and sums (d4, ds4 or d2s6 by the schedule),
// then 128 int8 values.
struct Block {
    std::uint32_t meta[4];
    std::int8_t qs[128];
};
static_assert(sizeof(Block) == 144);

// ggml's mmq_q8_1_ds_layout, the values matrix_activation_layout() returns.
inline constexpr int kD4 = 0, kDS4 = 1, kD2S6 = 2;
inline constexpr int kQuantizeThreads = 128;
inline constexpr int kSm70Threads     = 256;

// Values i0 .. i0 + 3 of column `column` into the activation; every lane of the warp takes part.
// With `shared` a block's 128 values, which one warp holds, take one scale (matrix_shares_scales).
template <int Layout>
__device__ __forceinline__ void quantize_values(float4 xi, std::int64_t i0, int column,
                                                Block* __restrict__ y, int columns,
                                                bool shared = false) {
    constexpr int vals_per_scale = Layout == kD2S6 ? 64 : 32;
    constexpr int vals_per_sum   = Layout == kD2S6 ? 16 : 32;

    const std::int64_t k_block = i0 / 128;
    const std::int64_t iqs     = i0 % 128;

    float amax = fabsf(xi.x);
    amax       = fmaxf(amax, fabsf(xi.y));
    amax       = fmaxf(amax, fabsf(xi.z));
    amax       = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, 32));
    }
    if (shared) {
#pragma unroll
        for (int offset = 16; offset > vals_per_scale / 8; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, 32));
        }
    }
    float sum = 0.0f;
    if (Layout != kD4) {
        sum = xi.x + xi.y + xi.z + xi.w;
#pragma unroll
        for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset, 32);
        }
    }
    const float d_inv = 127.0f / amax;
    char4 q;
    q.x           = roundf(xi.x * d_inv);
    q.y           = roundf(xi.y * d_inv);
    q.z           = roundf(xi.z * d_inv);
    q.w           = roundf(xi.w * d_inv);
    const float d = 1.0f / d_inv;

    Block& b = y[k_block * columns + column];
    reinterpret_cast<char4*>(b.qs)[iqs / 4] = q;
    if (Layout == kD2S6) {
        if (iqs % 16 == 0 && iqs < 96) {
            auto* d2s6         = reinterpret_cast<__half*>(b.meta);
            d2s6[2 + iqs / 16] = __float2half(sum);
            if (iqs % 64 == 0) { d2s6[iqs / 64] = __float2half(d); }
        }
    } else if (iqs % 32 == 0) {
        if (Layout == kDS4) {
            reinterpret_cast<half2*>(b.meta)[iqs / 32] = make_half2(d, sum);
        } else {
            reinterpret_cast<float*>(b.meta)[iqs / 32] = d;
        }
    }
}

// Column c from act(sorted[c], i0): values i0 .. i0 + 3 of that pair's middle (i0 % 4 == 0,
// i0 + 3 < k) as the middle plane would hold them; zero from k up to k_padded, a whole number of
// 128-value blocks, so every warp of the grid is wholly in or out.
template <int Layout, class Act>
__global__ void __launch_bounds__(kQuantizeThreads)
    glu_matrix_kernel(Act act, const std::int32_t* __restrict__ sorted, Block* __restrict__ y,
                      int k, int k_padded, int columns) {
    const std::int64_t i0 = (std::int64_t(blockDim.x) * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= k_padded) { return; }
    const int column = int(blockIdx.x);
    float4 xi        = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 < k) { xi = act(sorted[column], int(i0)); }
    quantize_values<Layout>(xi, i0, column, y, columns);
}

// Volta's plane (ggml_bridge.cu, moe_sm70_activation_column): column c's k values computed once
// into shared memory, then 2^-e times them in FP16 and the factor 2^e, e the least non-negative
// exponent that keeps the column's largest finite magnitude below 2^15 (zero for a column with an
// infinity or NaN).
template <class Act>
__global__ void __launch_bounds__(kSm70Threads)
    glu_sm70_kernel(Act act, const std::int32_t* __restrict__ sorted, int k, int k_padded,
                    __half* __restrict__ plane, float* __restrict__ factors) {
    extern __shared__ float values[];
    __shared__ float warp_max[kSm70Threads / 32];
    const int c    = int(blockIdx.x);
    const int pair = sorted[c];
    float largest  = 0.0f;
    for (int i = 4 * int(threadIdx.x); i < k; i += 4 * kSm70Threads) {
        const float4 v = act(pair, i);
        *reinterpret_cast<float4*>(values + i) = v;
        largest = fmaxf(largest, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) {
            largest = INFINITY;
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        largest = fmaxf(largest, __shfl_xor_sync(0xFFFFFFFFu, largest, offset));
    }
    if ((threadIdx.x & 31) == 0) { warp_max[threadIdx.x / 32] = largest; }
    __syncthreads();
    largest = warp_max[0];
#pragma unroll
    for (int w = 1; w < kSm70Threads / 32; ++w) { largest = fmaxf(largest, warp_max[w]); }
    const int e      = isfinite(largest) && largest >= 32768.0f ? ilogbf(largest) - 14 : 0;
    const float down = ldexpf(1.0f, -e);
    __half2* out     = reinterpret_cast<__half2*>(plane + std::int64_t(c) * k_padded);
    for (int i = int(threadIdx.x); i < k_padded / 2; i += kSm70Threads) {
        float2 v = make_float2(0.0f, 0.0f);
        if (2 * i < k) { v = make_float2(values[2 * i], values[2 * i + 1]); }
        out[i] = __floats2half2_rn(v.x * down, v.y * down);
    }
    if (threadIdx.x == 0) { factors[c] = ldexpf(1.0f, e); }
}

// --- NVFP4 activations (moe_matrix_fp4) ----------------------------------------------------------

// ggml's block_fp4_mmq: 256 values of one column. Byte g of the four words is the UE4M3 code that
// scales values 16 g .. 16 g + 15; their eight bytes in qs hold value j in the low nibble of byte j
// and value j + 8 in its high nibble, as block_nvfp4 holds a weight row's. E2M1 codes, the sign in
// bit 3. After the columns' blocks ([k_padded / 256][columns]) come the columns' FP32 factors.
struct Fp4Block {
    std::uint32_t scales[4];
    std::uint8_t qs[128];
};

static_assert(sizeof(Fp4Block) == sizeof(Block));

inline constexpr int kFp4Values = 256;
inline constexpr int kFp4Step = 512; // the FP4 tile loop's K step: an activation covers whole steps
inline constexpr int kFp4Threads = 128;
// Values a column may hold in shared memory while its largest magnitude is found.
inline constexpr int kFp4MaxK = 10240;

// The code of x rounded to E2M1, to the nearest value with ties to the even code and saturating
// at 6 (cvt.rn.satfinite.e2m1x2.f32), and the value of that code.
__device__ __forceinline__ std::uint32_t fp4_code(float x, float& value) {
    const float a           = fabsf(x);
    const std::uint32_t mag = std::uint32_t(a > 0.25f) + std::uint32_t(a >= 0.75f) +
                              std::uint32_t(a > 1.25f) + std::uint32_t(a >= 1.75f) +
                              std::uint32_t(a > 2.5f) + std::uint32_t(a >= 3.5f) +
                              std::uint32_t(a > 5.0f);
    const float v = mag < 4    ? 0.5f * float(mag)
                    : mag < 6  ? float(mag) - 2.0f
                    : mag == 6 ? 4.0f
                               : 6.0f;
    value         = copysignf(v, x);
    return mag | (signbit(x) ? 8u : 0u);
}

// x rounded to E4M3 (nearest, ties to even, saturating at 448) and back.
__device__ __forceinline__ float e4m3_round(float x, std::uint8_t& code) {
    code = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3)));
}

// One column's NVFP4 quantization (Inkling 2's checkpoint rule, vLLM's "fouroversix_mae"): the
// column's largest magnitude amax sets its factor amax / 1536; each 16 values take the E4M3 scale
// that maps their largest magnitude to 6 or the one that maps it to 4, whichever reconstructs them
// with the smaller sum of absolute errors (6 on a tie). Every step rounds once, as written.
struct Fp4Column {
    float encoder = 0.0f, decoder = 0.0f, factor = 0.0f;
};

__device__ __forceinline__ Fp4Column fp4_column(float amax) {
    Fp4Column column;
    column.encoder = fminf(__fdiv_rn(1536.0f, amax), FLT_MAX);
    column.decoder = __fdiv_rn(1.0f, column.encoder);
    column.factor  = __fmul_rn(amax, 1.0f / 1536.0f);
    return column;
}

// The codes of x under the E4M3 scale `scale` (inverse `inverse`) and the sum of their absolute
// reconstruction errors, added in pairs (0 + 1, 2 + 3, ..., then those sums in pairs).
__device__ __forceinline__ float fp4_candidate(const float (&x)[16], float scale, float inverse,
                                               float factor, std::uint32_t (&codes)[16]) {
    float error[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        float value = 0.0f;
        codes[j]    = fp4_code(__fmul_rn(x[j], inverse), value);
        error[j]    = fabsf(__fsub_rn(__fmul_rn(__fmul_rn(value, scale), factor), x[j]));
    }
#pragma unroll
    for (int width = 8; width > 0; width >>= 1) {
#pragma unroll
        for (int j = 0; j < width; ++j) { error[j] = __fadd_rn(error[2 * j], error[2 * j + 1]); }
    }
    return error[0];
}

// One 16-value group: its UE4M3 code and the two words of its E2M1 pairs.
__device__ __forceinline__ void fp4_group(const float (&x)[16], const Fp4Column& column,
                                          std::uint8_t& scale_code, uint2& packed) {
    float largest = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) { largest = fmaxf(largest, fabsf(x[j])); }
    std::uint8_t code6 = 0, code4 = 0;
    const float scale6 = e4m3_round(
        fminf(__fmul_rn(largest, __fmul_rn(column.encoder, 1.0f / 6.0f)), 448.0f), code6);
    const float scale4 =
        e4m3_round(fminf(__fmul_rn(largest, __fmul_rn(column.encoder, 0.25f)), 448.0f), code4);
    const float inverse6 = fminf(__fdiv_rn(1.0f, __fmul_rn(scale6, column.decoder)), FLT_MAX);
    const float inverse4 = fminf(__fdiv_rn(1.0f, __fmul_rn(scale4, column.decoder)), FLT_MAX);
    std::uint32_t codes6[16], codes4[16];
    const float error6    = fp4_candidate(x, scale6, inverse6, column.factor, codes6);
    const float error4    = fp4_candidate(x, scale4, inverse4, column.factor, codes4);
    const bool four       = error4 < error6;
    scale_code            = four ? code4 : code6;
    std::uint32_t word[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const std::uint32_t lo = four ? codes4[j] : codes6[j];
        const std::uint32_t hi = four ? codes4[j + 8] : codes6[j + 8];
        word[j / 4] |= (lo | (hi << 4)) << (8 * (j % 4));
    }
    packed = make_uint2(word[0], word[1]);
}

// Column c of the FP4 form from load(c, i0), values i0 .. i0 + 3 of the column (i0 % 4 == 0,
// i0 + 3 < k): the column's values in shared memory (zero from k up to k_padded, a whole number
// of kFp4Step), its largest magnitude, then each 16 values' code and pairs; thread 0 stores the
// column's factor.
template <class Load>
__global__ void __launch_bounds__(kFp4Threads)
    fp4_kernel(Load load, Fp4Block* __restrict__ y, float* __restrict__ factors, int k,
               int k_padded, int columns) {
    extern __shared__ float values[];
    __shared__ float warp_max[kFp4Threads / 32];
    const int c   = int(blockIdx.x);
    float largest = 0.0f;
    for (int i0 = 4 * int(threadIdx.x); i0 < k_padded; i0 += 4 * kFp4Threads) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i0 < k) { v = load(c, i0); }
        *reinterpret_cast<float4*>(values + i0) = v;
        largest =
            fmaxf(largest, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        largest = fmaxf(largest, __shfl_xor_sync(0xFFFFFFFFu, largest, offset));
    }
    if ((threadIdx.x & 31) == 0) { warp_max[threadIdx.x / 32] = largest; }
    __syncthreads();
    largest = warp_max[0];
#pragma unroll
    for (int w = 1; w < kFp4Threads / 32; ++w) { largest = fmaxf(largest, warp_max[w]); }
    const Fp4Column column = fp4_column(largest);
    for (int g = int(threadIdx.x); g < k_padded / 16; g += kFp4Threads) {
        float x[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float4 v = *reinterpret_cast<const float4*>(values + 16 * g + 4 * q);
            x[4 * q + 0]   = v.x;
            x[4 * q + 1]   = v.y;
            x[4 * q + 2]   = v.z;
            x[4 * q + 3]   = v.w;
        }
        std::uint8_t code = 0;
        uint2 packed;
        fp4_group(x, column, code, packed);
        Fp4Block& b                                       = y[std::int64_t(g / 16) * columns + c];
        reinterpret_cast<uint2*>(b.qs)[g % 16]            = packed;
        reinterpret_cast<std::uint8_t*>(b.scales)[g % 16] = code;
    }
    if (threadIdx.x == 0) { factors[c] = column.factor; }
}

// Column c of a MoE call's middles: act(sorted[c], i0).
template <class Act>
struct SortedLoad {
    Act act;
    const std::int32_t* sorted;

    __device__ __forceinline__ float4 operator()(int c, int i0) const { return act(sorted[c], i0); }
};

// The FP4 form's bytes: the blocks, then a factor per column.
[[nodiscard]] inline std::size_t fp4_blocks_bytes(int k_padded, int columns) {
    return std::size_t(columns) * std::size_t(k_padded / kFp4Values) * sizeof(Fp4Block);
}

template <class Load>
void launch_fp4(const Load& load, int k, int k_padded, int columns, void* out,
                cudaStream_t stream) {
    if (k_padded % kFp4Step != 0 || k_padded > kFp4MaxK || k > k_padded || k % 4 != 0) {
        throw std::invalid_argument(
            "gguf fp4 activation: K must be whole 512-value steps, at most " +
            std::to_string(kFp4MaxK));
    }
    auto* y       = static_cast<Fp4Block*>(out);
    auto* factors = reinterpret_cast<float*>(static_cast<std::byte*>(out) +
                                             fp4_blocks_bytes(k_padded, columns));
    fp4_kernel<<<columns, kFp4Threads, std::size_t(k_padded) * sizeof(float), stream>>>(
        load, y, factors, k, k_padded, columns);
}

} // namespace matrix_detail

// The down product's activation of a MoE call straight from the middle values, equal byte for byte
// to quantize_moe_matrix_activation(plan, middle, routing, pairs, 1, out) over a BF16 middle plane
// whose row p holds act(p, i0) at i0 .. i0 + 3: `act` is a device functor
// float4 act(int pair, int i0) that computes the pair's middle values (each a BF16 number), so the
// plane is never written. `plan` is moe_matrix_activation(type, k, a4) on the current device;
// `out` holds moe_matrix_activation_bytes(k, pairs).
template <class Act>
void quantize_moe_glu_activation(const MoeMatrixActivation& plan, const MoeRouting& routing,
                                 int pairs, const Act& act, void* out, cudaStream_t stream) {
    using namespace matrix_detail;
    if (routing.sorted == nullptr || pairs <= 0) {
        throw std::invalid_argument("gguf moe glu activation: invalid routing");
    }
    if (plan.sm70) {
        auto* plane = static_cast<__half*>(out);
        glu_sm70_kernel<<<pairs, kSm70Threads, std::size_t(plan.k) * sizeof(float), stream>>>(
            act, routing.sorted, plan.k, plan.k_padded, plane,
            reinterpret_cast<float*>(plane + std::size_t(pairs) * plan.k_padded));
    } else if (plan.fp4) {
        launch_fp4(SortedLoad<Act>{act, routing.sorted}, plan.k, plan.k_padded, pairs, out, stream);
    } else {
        const dim3 blocks(unsigned(pairs),
                          unsigned((plan.k_padded + 4 * kQuantizeThreads - 1) / (4 * kQuantizeThreads)));
        auto* y = static_cast<Block*>(out);
        switch (plan.layout) {
        case kD4:
            glu_matrix_kernel<kD4><<<blocks, kQuantizeThreads, 0, stream>>>(
                act, routing.sorted, y, plan.k, plan.k_padded, pairs);
            break;
        case kDS4:
            glu_matrix_kernel<kDS4><<<blocks, kQuantizeThreads, 0, stream>>>(
                act, routing.sorted, y, plan.k, plan.k_padded, pairs);
            break;
        default:
            glu_matrix_kernel<kD2S6><<<blocks, kQuantizeThreads, 0, stream>>>(
                act, routing.sorted, y, plan.k, plan.k_padded, pairs);
            break;
        }
    }
    if (const cudaError_t error = cudaGetLastError(); error != cudaSuccess) {
        throw std::runtime_error(std::string("gguf moe glu activation launch: ") +
                                 cudaGetErrorString(error));
    }
}

} // namespace ninfer::ops::gguf
