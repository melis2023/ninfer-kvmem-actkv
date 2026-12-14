// SealKV seal3/seal4 encoder and decoder (seal_layout.h, seal_codec.cuh).
//
// The encoder runs one CTA of one warp a 16-token block: it rotates the block with the shared D256
// Hadamard, quantizes the 16-row mean to INT4 under one BF16 scale, then codes each row's residual
// with the CPTC L=10 Viterbi. The decoder runs a thread a row; the attention integration will fold
// it into its tile loader instead (sparse_attention.cu).

#include "ops/kv_cache/seal_codec.h"

#include "ops/kv_cache/seal_codec.cuh"

#include <cuda_runtime.h>

namespace ninfer::ops {
namespace {

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffU, value, offset));
    }
    return value;
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffU, value, offset);
    }
    return value;
}

template <int Bits>
__launch_bounds__(32) __global__
    void seal_encode_block_kernel(const __nv_bfloat16* __restrict__ src,
                                  std::uint8_t* __restrict__ dst) {
    using L = SealBlockLayout<Bits>;
    // One CTA owns one 16-token block. The wrapper launches one CTA per block, so offset both
    // pointers by blockIdx; without this every CTA reads/writes block 0. Single-block calls
    // (blocks == 1) keep the identical behaviour because the offset is zero.
    src += blockIdx.x * kSealBlockTokens * kSealDim;
    dst += blockIdx.x * L::kBlockBytes;
    __shared__ float rot[kSealBlockTokens][kSealDim];
    __shared__ float mean_hat[kSealDim];
    __shared__ std::uint8_t mean_u[kSealDim];
    __shared__ float cb[1024];
    __shared__ float zrow[kSealDim];
    __shared__ float cost_a[L::kStates];
    __shared__ float cost_b[L::kStates];
    __shared__ std::uint16_t bp[kSealDim * 32];

    const int lane = static_cast<int>(threadIdx.x);
    seal_detail::fill_codebook(cb, lane, 32);
    __syncwarp();

    // One row a token, rotated by the D256 Hadamard the cache and the query share.
#pragma unroll 1
    for (int row = 0; row < kSealBlockTokens; ++row) {
        float values[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            values[j] = __bfloat162float(src[row * kSealDim + lane + 32 * j]);
        }
        normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) { rot[row][lane + 32 * j] = values[j]; }
    }
    __syncwarp();

    // The block mean: 256 dimensions under one BF16 scale, amax / 7, offset-binary INT4.
    float mu[8];
    float local_abs = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float sum = 0.0f;
#pragma unroll
        for (int row = 0; row < kSealBlockTokens; ++row) { sum += rot[row][lane + 32 * j]; }
        mu[j]     = sum * (1.0f / static_cast<float>(kSealBlockTokens));
        local_abs = fmaxf(local_abs, fabsf(mu[j]));
    }
    const float amax = warp_max(local_abs);
    const float scale = amax > 0.0f
                            ? seal_detail::bf16_value(seal_detail::bf16_bits(amax * (1.0f / 7.0f)))
                            : 0.0f;
    const float inv   = scale > 0.0f ? 1.0f / scale : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int u = 8;
        if (scale > 0.0f) {
            u = __float2int_rn(mu[j] * inv) + 8;
            u = min(max(u, 0), 15);
        }
        mean_u[lane + 32 * j]     = static_cast<std::uint8_t>(u);
        mean_hat[lane + 32 * j]   = static_cast<float>(u - 8) * scale;
    }
    __syncwarp();
    if (lane == 0) {
        auto* nibbles = reinterpret_cast<std::uint8_t*>(dst + L::kMeanOffset);
        for (int d = 0; d < kSealDim; d += 2) {
            nibbles[d >> 1] = static_cast<std::uint8_t>(mean_u[d] | (mean_u[d + 1] << 4));
        }
        *reinterpret_cast<std::uint16_t*>(dst + L::kMeanScaleOffset) =
            seal_detail::bf16_bits(scale);
    }
    __syncwarp();

    // Residuals: one row scale (rho / sigma_c) and one Viterbi path a row.
#pragma unroll 1
    for (int row = 0; row < kSealBlockTokens; ++row) {
        float residual[8];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            residual[j] = rot[row][lane + 32 * j] - mean_hat[lane + 32 * j];
            sum += residual[j];
        }
        const float center = warp_sum(sum) * (1.0f / static_cast<float>(kSealDim));
        float squares = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float d = residual[j] - center;
            squares += d * d;
        }
        const float variance = warp_sum(squares) * (1.0f / static_cast<float>(kSealDim));
        const float rho      = sqrtf(fmaxf(variance, 1e-12f));
        const float a        = seal_detail::bf16_value(seal_detail::bf16_bits(rho / kSealSigmaC));
        const float zin      = rho > 0.0f ? kSealSigmaC / rho : 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            zrow[lane + 32 * j] = __half2float(__float2half_rn(residual[j] * zin));
        }
        __syncwarp();
        seal_detail::viterbi_row<Bits>(zrow, cb, lane, cost_a, cost_b, bp,
                                       dst + L::code_offset(row), dst + L::init_offset(row));
        __syncwarp();
        if (lane == 0) {
            *reinterpret_cast<std::uint16_t*>(dst + L::scale_offset(row)) =
                seal_detail::bf16_bits(a);
        }
        __syncwarp();
    }
}

template <int Bits>
__launch_bounds__(128) __global__
    void seal_decode_block_kernel(const std::uint8_t* __restrict__ src,
                                  float* __restrict__ dst) {
    using L = SealBlockLayout<Bits>;
    src += blockIdx.x * L::kBlockBytes;
    dst += blockIdx.x * kSealBlockTokens * kSealDim;
    __shared__ std::uint16_t cb[1024];
    __shared__ float mean[kSealDim];

    seal_detail::fill_codebook_half(cb, static_cast<int>(threadIdx.x),
                                    static_cast<int>(blockDim.x));
    __syncthreads();
    if (threadIdx.x == 0) {
        const auto* nibbles = reinterpret_cast<const std::uint8_t*>(src + L::kMeanOffset);
        const float scale =
            seal_detail::bf16_value(*reinterpret_cast<const std::uint16_t*>(src +
                                                                            L::kMeanScaleOffset));
        for (int d = 0; d < kSealDim; ++d) {
            const int byte = nibbles[d >> 1];
            const int u    = (d & 1) != 0 ? (byte >> 4) : (byte & 0xF);
            mean[d]        = static_cast<float>(u - 8) * scale;
        }
    }
    __syncthreads();
    if (threadIdx.x < kSealBlockTokens) {
        const int row = static_cast<int>(threadIdx.x);
        seal_detail::decode_row_half<Bits>(
            src + L::code_offset(row),
            *reinterpret_cast<const std::uint16_t*>(src + L::scale_offset(row)),
            src[L::init_offset(row)], mean, cb, dst + row * kSealDim);
    }
}

} // namespace

void seal_encode_blocks3(const __nv_bfloat16* rows, std::uint8_t* out, int blocks,
                         cudaStream_t stream) {
    seal_encode_block_kernel<3><<<blocks, 32, 0, stream>>>(rows, out);
}

void seal_encode_blocks2(const __nv_bfloat16* rows, std::uint8_t* out, int blocks,
                         cudaStream_t stream) {
    seal_encode_block_kernel<2><<<blocks, 32, 0, stream>>>(rows, out);
}

void seal_encode_blocks4(const __nv_bfloat16* rows, std::uint8_t* out, int blocks,
                         cudaStream_t stream) {
    seal_encode_block_kernel<4><<<blocks, 32, 0, stream>>>(rows, out);
}

void seal_decode_blocks2(const std::uint8_t* in, float* rows, int blocks, cudaStream_t stream) {
    seal_decode_block_kernel<2><<<blocks, 128, 0, stream>>>(in, rows);
}

void seal_decode_blocks3(const std::uint8_t* in, float* rows, int blocks, cudaStream_t stream) {
    seal_decode_block_kernel<3><<<blocks, 128, 0, stream>>>(in, rows);
}

void seal_decode_blocks4(const std::uint8_t* in, float* rows, int blocks, cudaStream_t stream) {
    seal_decode_block_kernel<4><<<blocks, 128, 0, stream>>>(in, rows);
}

} // namespace ninfer::ops
