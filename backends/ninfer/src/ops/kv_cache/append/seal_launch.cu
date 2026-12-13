// SealKV append and stage decode. A Qwen4 256-value row is two independent 128-value sealed
// subblocks (seppia's gqa_seal_*): each has its own block mean, row scales and CPTC Viterbi.
// A 64-token page holds four 16-token blocks; a block's K or V plane is two subblocks per head.

#include "ops/kv_cache/append/launch.h"

#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/seal_codec.cuh"
#include "core/device_launch.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

__device__ __forceinline__ float seal_warp_max(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffU, value, offset));
    }
    return value;
}

template <int Bits>
__launch_bounds__(32) __global__
    void seal_append_block_kernel(const __nv_bfloat16* __restrict__ k,
                                  const __nv_bfloat16* __restrict__ v,
                                  const std::int32_t* __restrict__ positions,
                                  std::uint8_t* __restrict__ k_pages,
                                  std::uint8_t* __restrict__ v_pages,
                                  const std::int32_t* __restrict__ table, int heads, int tokens) {
    using L = SealBlockLayout<Bits>;
    constexpr int kSub = L::kBlockBytes; // one 128-value subblock
    __shared__ float rot[kSealBlockTokens][kSealDim];
    __shared__ float mean_hat[kSealCodecDim];
    __shared__ std::uint8_t mean_u[kSealCodecDim];
    __shared__ float cb[1024];
    __shared__ float zrow[kSealCodecDim];
    __shared__ float cost_a[L::kStates];
    __shared__ float cost_b[L::kStates];
    __shared__ std::uint16_t bp[kSealCodecDim * 32];

    const int lane   = static_cast<int>(threadIdx.x);
    const int block  = static_cast<int>(blockIdx.x);
    const int head   = static_cast<int>(blockIdx.y);
    const int plane  = static_cast<int>(blockIdx.z);
    const int token0 = block * kSealBlockTokens;
    const int valid  = min(kSealBlockTokens, tokens - token0);
    const int p      = positions[token0];
    const int page   = table[p >> kPagedKVPageShift];
    seal_detail::fill_codebook(cb, lane, 32);
    __syncwarp();

    const auto* src = plane == 0 ? k : v;
#pragma unroll 1
    for (int row = 0; row < kSealBlockTokens; ++row) {
        if (row >= valid) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { rot[row][lane + 32 * j] = 0.0f; }
            continue;
        }
        float values[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            values[j] = __bfloat162float(
                src[kSealDim * (head + heads * (token0 + row)) + lane + 32 * j]);
        }
        normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) { rot[row][lane + 32 * j] = values[j]; }
    }
    __syncwarp();

    const int block_in_page = (p >> 4) & 3;
    auto* dst_plane         = plane == 0 ? k_pages : v_pages;
    auto* const block_base =
        dst_plane + std::size_t((((page * 4 + block_in_page)) * heads) + head) * kSub;

    for (int sub = 0; sub < 1; ++sub) {
        auto* const dst = block_base + std::size_t(sub) * heads * kSub;
        float mu[8];
        float local_abs = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float sum = 0.0f;
#pragma unroll
            for (int row = 0; row < kSealBlockTokens; ++row) {
                sum += rot[row][sub * kSealCodecDim + lane + 32 * j];
            }
            mu[j]     = sum * (1.0f / static_cast<float>(kSealBlockTokens));
            local_abs = fmaxf(local_abs, fabsf(mu[j]));
        }
        const float amax  = seal_warp_max(local_abs);
        const float scale = amax > 0.0f
                                ? seal_detail::bf16_value(
                                      seal_detail::bf16_bits(amax * (1.0f / 7.0f)))
                                : 0.0f;
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int u = 8;
            if (scale > 0.0f) {
                u = __float2int_rn(mu[j] * inv) + 8;
                u = min(max(u, 0), 15);
            }
            mean_u[lane + 32 * j]   = static_cast<std::uint8_t>(u);
            mean_hat[lane + 32 * j] = static_cast<float>(u - 8) * scale;
        }
        __syncwarp();
        if (lane == 0) {
            auto* nibbles = reinterpret_cast<std::uint8_t*>(dst + L::kMeanOffset);
            for (int d = 0; d < kSealCodecDim; d += 2) {
                nibbles[d >> 1] =
                    static_cast<std::uint8_t>(mean_u[d] | (mean_u[d + 1] << 4));
            }
            *reinterpret_cast<std::uint16_t*>(dst + L::kMeanScaleOffset) =
                seal_detail::bf16_bits(scale);
        }
        __syncwarp();

#pragma unroll 1
        for (int row = 0; row < kSealBlockTokens; ++row) {
            float residual[8];
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                residual[j] =
                    rot[row][sub * kSealCodecDim + lane + 32 * j] - mean_hat[lane + 32 * j];
                sum += residual[j];
            }
            const float center =
                seal_detail::warp_sum(sum) * (1.0f / static_cast<float>(kSealCodecDim));
            float squares = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float d = residual[j] - center;
                squares += d * d;
            }
            const float variance =
                seal_detail::warp_sum(squares) * (1.0f / static_cast<float>(kSealCodecDim));
            const float rho = sqrtf(fmaxf(variance, 1e-12f));
            const float a   = seal_detail::bf16_value(seal_detail::bf16_bits(rho / kSealSigmaC));
            const float zin = rho > 0.0f ? kSealSigmaC / rho : 0.0f;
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
}

} // namespace

void kv_cache_append_seal_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                 PagedKVLayerView cache, cudaStream_t stream) {
    const int tokens = k.ne[2];
    const int heads  = k.ne[1];
    const auto* k_src = static_cast<const __nv_bfloat16*>(k.data);
    const auto* v_src = static_cast<const __nv_bfloat16*>(v.data);
    const auto* pos   = static_cast<const std::int32_t*>(positions.data);
    auto* k_pages     = static_cast<std::uint8_t*>(cache.k_pages.data);
    auto* v_pages     = static_cast<std::uint8_t*>(cache.v_pages.data);
    const auto* table = static_cast<const std::int32_t*>(cache.block_table.data);
    std::int32_t first = 0;
    CUDA_CHECK(cudaMemcpyAsync(&first, pos, sizeof(first), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if ((first & (kSealBlockTokens - 1)) != 0) {
        throw std::invalid_argument("seal KV append must start on a 16-token block");
    }
    const dim3 grid((tokens + kSealBlockTokens - 1) / kSealBlockTokens, heads, 2);
    if (cache.storage == KvCacheStorage::Seal2) {
        seal_append_block_kernel<2><<<grid, 32, 0, stream>>>(k_src, v_src, pos, k_pages, v_pages,
                                                             table, heads, tokens);
    } else if (cache.storage == KvCacheStorage::Seal3) {
        seal_append_block_kernel<3><<<grid, 32, 0, stream>>>(k_src, v_src, pos, k_pages, v_pages,
                                                             table, heads, tokens);
    } else {
        seal_append_block_kernel<4><<<grid, 32, 0, stream>>>(k_src, v_src, pos, k_pages, v_pages,
                                                             table, heads, tokens);
    }
}

namespace {

// Stage decode: one warp a token, both 128-dim subblocks, then the shared D256 rotation.
template <int Bits>
__launch_bounds__(256) __global__
    void seal_stage_kernel(const std::uint8_t* __restrict__ k_pages,
                           const std::uint8_t* __restrict__ v_pages,
                           const std::int32_t* __restrict__ table, int heads, int tokens,
                           __nv_bfloat16* __restrict__ staging_k,
                           __nv_bfloat16* __restrict__ staging_v) {
    using L = SealBlockLayout<Bits>;
    __shared__ float cb[1024];
    __shared__ __half rows[8][kSealDim];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    seal_detail::fill_codebook(cb, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
    __syncthreads();

    const int item = static_cast<int>(blockIdx.x) * 8 + warp;
    if (item >= tokens * heads * 2) { return; }
    const int token = item % tokens;
    const int head  = (item / tokens) % heads;
    const int plane = item / (tokens * heads);
    const int page  = table[token >> kPagedKVPageShift];
    const int block = (token >> 4) & 3;
    const int row   = token & 15;
    const auto* plane_ptr = plane == 0 ? k_pages : v_pages;
    for (int sub = 0; sub < 1; ++sub) {
        const auto* blk =
            plane_ptr + std::size_t((((page * 4 + block)) * heads) + head) *
                            L::kBlockBytes;
        seal_detail::decode_block_row_into<Bits>(blk, row, cb,
                                                 &rows[warp][sub * kSealCodecDim], lane);
    }
    __syncwarp();

    float values[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { values[j] = __half2float(rows[warp][lane + 32 * j]); }
    normalized_hadamard_d256_inplace(values, lane);
    auto* dst = (plane == 0 ? staging_k : staging_v) +
                static_cast<std::int64_t>(kSealDim) * ((page * heads + head) << kPagedKVPageShift) +
                static_cast<std::int64_t>(kSealDim) * (token & kPagedKVPageMask);
#pragma unroll
    for (int j = 0; j < 8; ++j) { dst[lane + 32 * j] = __float2bfloat16_rn(values[j]); }
}

} // namespace

void seal_stage_decode(const void* k_pages, const void* v_pages, const std::int32_t* table,
                       std::int32_t heads, std::int32_t tokens, KvCacheStorage storage,
                       void* staging_k, void* staging_v, cudaStream_t stream) {
    constexpr int kWarps = 8;
    const int items      = tokens * heads * 2;
    const int blocks     = (items + kWarps - 1) / kWarps;
    const auto* kp       = static_cast<const std::uint8_t*>(k_pages);
    const auto* vp       = static_cast<const std::uint8_t*>(v_pages);
    auto* sk             = static_cast<__nv_bfloat16*>(staging_k);
    auto* sv             = static_cast<__nv_bfloat16*>(staging_v);
    if (storage == KvCacheStorage::Seal2) {
        seal_stage_kernel<2><<<blocks, kWarps * 32, 0, stream>>>(kp, vp, table, heads, tokens, sk,
                                                                 sv);
    } else if (storage == KvCacheStorage::Seal3) {
        seal_stage_kernel<3><<<blocks, kWarps * 32, 0, stream>>>(kp, vp, table, heads, tokens, sk,
                                                                 sv);
    } else {
        seal_stage_kernel<4><<<blocks, kWarps * 32, 0, stream>>>(kp, vp, table, heads, tokens, sk,
                                                                 sv);
    }
}

} // namespace ninfer::ops::detail
