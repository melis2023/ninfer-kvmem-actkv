// SealKV append and stage decode. A 256-value Qwen4 row is one 16-token block: block mean,
// row scales, initial trellis states and CPTC Viterbi. Appending a decode token re-encodes the
// one block it touches (the block's other rows are decoded from their sealed form), so a
// 1-token append is correct without a separate ring; prefill blocks encode their whole row set.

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
                                  const std::int32_t* __restrict__ table, int heads, int tokens,
                                  int page_count) {
    using L = SealBlockLayout<Bits>;
    __shared__ float rot[kSealBlockTokens][kSealDim];
    __shared__ float mean_hat[kSealCodecDim];
    __shared__ std::uint8_t mean_u[kSealCodecDim];
    __shared__ float cb[1024];
    __shared__ float zrow[kSealCodecDim];
    __shared__ float cost_a[L::kStates];
    __shared__ float cost_b[L::kStates];
    __shared__ std::uint16_t bp[kSealCodecDim * 32];
    __shared__ __half decoded[kSealDim];

    const int lane  = static_cast<int>(threadIdx.x);
    const int block = static_cast<int>(blockIdx.x);
    const int head  = static_cast<int>(blockIdx.y);
    const int plane = static_cast<int>(blockIdx.z);
    // The first position is read on the device: a D2H copy plus a full stream wait here would
    // serialise every layer of every decode call, which costs far more than the encode itself.
    const int first   = positions[0];
    const int p_block = ((first >> 4) + block) * kSealBlockTokens;
    if ((p_block >> kPagedKVPageShift) >= page_count) { return; }
    const int old_rows = min(max(first - p_block, 0), kSealBlockTokens);
    const int new_rows = min(first + tokens - p_block, kSealBlockTokens) - old_rows;
    if (new_rows <= 0) { return; }
    // Rows this call has actually written: rows past `present` are never read by attention and
    // must not enter the block mean. The previous kernel averaged all 16 slots, so a decode step
    // starting a block gave its mean a 1/16 weight and encoded 15 empty rows.
    const int present = old_rows + new_rows;
    const int page   = table[p_block >> kPagedKVPageShift];
    const int block_in_page = (p_block >> 4) & 3;
    const auto* src = plane == 0 ? k : v;
    auto* dst_plane = plane == 0 ? k_pages : v_pages;
    constexpr int RowBytes = L::kBlockBytes; // one 256-value block
    auto* const dst =
        dst_plane + std::size_t((((page * 4 + block_in_page)) * heads) + head) * RowBytes;
    seal_detail::fill_codebook(cb, lane, 32);
    __syncwarp();

    for (int row = 0; row < kSealBlockTokens; ++row) {
        const int abs = p_block + row;
        if (abs >= first && abs < first + tokens) {
            const int token = abs - first;
            float values[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                values[j] = __bfloat162float(
                    src[kSealDim * (head + heads * token) + lane + 32 * j]);
            }
            normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
            for (int j = 0; j < 8; ++j) { rot[row][lane + 32 * j] = values[j]; }
        } else if (row < old_rows) {
            seal_detail::decode_block_row_into<Bits>(dst, row, cb, decoded, lane);
            __syncwarp();
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                rot[row][lane + 32 * j] = __half2float(decoded[lane + 32 * j]);
            }
            __syncwarp();
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) { rot[row][lane + 32 * j] = 0.0f; }
        }
    }
    __syncwarp();

    float mu[8];
    float local_abs = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float sum = 0.0f;
#pragma unroll
        for (int row = 0; row < kSealBlockTokens; ++row) { sum += rot[row][lane + 32 * j]; }
        mu[j]     = sum * (1.0f / static_cast<float>(present));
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
        for (int d = 0; d < kSealDim; d += 2) {
            nibbles[d >> 1] = static_cast<std::uint8_t>(mean_u[d] | (mean_u[d + 1] << 4));
        }
        *reinterpret_cast<std::uint16_t*>(dst + L::kMeanScaleOffset) =
            seal_detail::bf16_bits(scale);
    }
    __syncwarp();

    for (int row = 0; row < present; ++row) {
        float residual[8];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            residual[j] = rot[row][lane + 32 * j] - mean_hat[lane + 32 * j];
            sum += residual[j];
        }
        const float center = seal_detail::warp_sum(sum) * (1.0f / static_cast<float>(kSealDim));
        float squares = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float d = residual[j] - center;
            squares += d * d;
        }
        const float variance =
            seal_detail::warp_sum(squares) * (1.0f / static_cast<float>(kSealDim));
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

// Decode-sized appends touch at most two 16-token blocks. The block mean is fixed when the block
// is first written (from the rows available then); rows already sealed keep their codes, so only
// the genuinely new rows run the Viterbi encoder. The full-block kernel above still handles prompt
// chunks, where all sixteen rows are available at once.
template <int Bits>
__launch_bounds__(32) __global__
    void seal_append_incremental_kernel(const __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ v,
                                        const std::int32_t* __restrict__ positions,
                                        std::uint8_t* __restrict__ k_pages,
                                        std::uint8_t* __restrict__ v_pages,
                                        const std::int32_t* __restrict__ table, int heads,
                                        int tokens, int page_count) {
    using L = SealBlockLayout<Bits>;
    __shared__ float rot[kSealBlockTokens][kSealCodecDim];
    __shared__ float mean_hat[kSealCodecDim];
    __shared__ std::uint8_t mean_u[kSealCodecDim];
    __shared__ float cb[1024];
    __shared__ float zrow[kSealCodecDim];
    __shared__ float cost_a[L::kStates];
    __shared__ float cost_b[L::kStates];
    __shared__ std::uint16_t bp[kSealCodecDim * 32];

    const int lane     = static_cast<int>(threadIdx.x);
    const int first    = positions[0];
    const int block    = static_cast<int>(blockIdx.x) / kSealBlockTokens;
    const int row_slot = static_cast<int>(blockIdx.x) % kSealBlockTokens;
    const int p_block  = ((first >> 4) + block) * kSealBlockTokens;
    if ((p_block >> kPagedKVPageShift) >= page_count) { return; }
    const int old_rows = min(max(first - p_block, 0), kSealBlockTokens);
    const int new_rows = min(first + tokens - p_block, kSealBlockTokens) - old_rows;
    if (new_rows <= 0) { return; }
    // A block's first rows share one mean computed over all of them, so one CTA writes them in
    // order. Once the mean is fixed every new row is independent and takes its own CTA: a
    // verification's five rows encode in parallel instead of one after another in one warp.
    if (old_rows == 0 ? row_slot != 0 : row_slot >= new_rows) { return; }
    const int first_new = old_rows == 0 ? 0 : row_slot;
    const int rows_here = old_rows == 0 ? new_rows : 1;
    const int page      = table[p_block >> kPagedKVPageShift];
    const int block_in_page = (p_block >> 4) & 3;
    const int head      = static_cast<int>(blockIdx.y);
    const int plane     = static_cast<int>(blockIdx.z);
    const auto* src     = plane == 0 ? k : v;
    auto* dst_plane     = plane == 0 ? k_pages : v_pages;
    auto* const dst =
        dst_plane +
        std::size_t((((page * 4 + block_in_page) * heads) + head)) * L::kBlockBytes;
    seal_detail::fill_codebook(cb, lane, 32);
    __syncwarp();

    // Rotate each new row into the rotated domain the codec and the attention share.
    for (int r = 0; r < rows_here; ++r) {
        const int token = p_block + old_rows + first_new + r - first;
        float values[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            values[j] = __bfloat162float(
                src[kSealDim * (head + heads * token) + lane + 32 * j]);
        }
        normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) { rot[r][lane + 32 * j] = values[j]; }
    }
    __syncwarp();

    if (old_rows > 0) {
        // Keep the block's existing mean: previously sealed rows stay valid verbatim.
        const auto* nibbles = dst + L::kMeanOffset;
        const float mean_scale =
            seal_detail::bf16_value(*reinterpret_cast<const std::uint16_t*>(dst + L::kMeanScaleOffset));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d    = lane + 32 * j;
            const int byte = nibbles[d >> 1];
            const int u    = (d & 1) != 0 ? (byte >> 4) : (byte & 0xF);
            mean_hat[d]    = static_cast<float>(u - 8) * mean_scale;
        }
    } else {
        float local_abs = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float sum = 0.0f;
            for (int r = 0; r < new_rows; ++r) { sum += rot[r][lane + 32 * j]; }
            const float mu = sum * (1.0f / static_cast<float>(new_rows));
            mean_hat[lane + 32 * j] = mu;
            local_abs               = fmaxf(local_abs, fabsf(mu));
        }
        const float amax  = seal_warp_max(local_abs);
        const float scale = amax > 0.0f
                                ? seal_detail::bf16_value(
                                      seal_detail::bf16_bits(amax * (1.0f / 7.0f)))
                                : 0.0f;
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + 32 * j;
            int u = 8;
            if (scale > 0.0f) {
                u = __float2int_rn(mean_hat[d] * inv) + 8;
                u = min(max(u, 0), 15);
            }
            mean_u[d]   = static_cast<std::uint8_t>(u);
            mean_hat[d] = static_cast<float>(u - 8) * scale;
        }
        __syncwarp();
        if (lane == 0) {
            auto* nibbles = dst + L::kMeanOffset;
            for (int d = 0; d < kSealDim; d += 2) {
                nibbles[d >> 1] =
                    static_cast<std::uint8_t>(mean_u[d] | (mean_u[d + 1] << 4));
            }
            *reinterpret_cast<std::uint16_t*>(dst + L::kMeanScaleOffset) =
                seal_detail::bf16_bits(scale);
        }
        __syncwarp();
    }

    for (int r = 0; r < rows_here; ++r) {
        const int row = old_rows + first_new + r;
        float residual[8];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            residual[j] = rot[r][lane + 32 * j] - mean_hat[lane + 32 * j];
            sum += residual[j];
        }
        const float center = seal_detail::warp_sum(sum) * (1.0f / kSealCodecDim);
        float squares = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float d = residual[j] - center;
            squares += d * d;
        }
        const float variance = seal_detail::warp_sum(squares) * (1.0f / kSealCodecDim);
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
    // One extra block covers a first position that is not 16-aligned; the kernel bounds itself
    // against the cache's page count, so no host round trip is needed to size the grid.
    const int blocks = (tokens + kSealBlockTokens - 1) / kSealBlockTokens + 1;
    const dim3 grid(blocks, heads, 2);
    // The incremental kernel gives every new row of a block its own CTA.
    const dim3 row_grid(blocks * kSealBlockTokens, heads, 2);
    const int page_count = static_cast<int>(cache.k_pages.ne[3]);
    // seppia's seal_step seals a block once and reuses its stored mean; it never re-encodes a
    // row. The incremental kernel is the same contract on this layout: existing rows keep their
    // codes and mean, only the new rows run the Viterbi. Keeping seal4 on the full-block kernel
    // re-encoded (and re-decoded) every present row of the frontier block on every decode token,
    // which is the largest decode regression this port had against upstream.
    const bool incremental = tokens <= kSealBlockTokens;
    if (cache.storage == KvCacheStorage::Seal2) {
        if (incremental) {
            seal_append_incremental_kernel<2><<<row_grid, 32, 0, stream>>>(
                k_src, v_src, pos, k_pages, v_pages, table, heads, tokens, page_count);
        } else {
            seal_append_block_kernel<2><<<grid, 32, 0, stream>>>(
                k_src, v_src, pos, k_pages, v_pages, table, heads, tokens, page_count);
        }
    } else if (cache.storage == KvCacheStorage::Seal3) {
        if (incremental) {
            seal_append_incremental_kernel<3><<<row_grid, 32, 0, stream>>>(
                k_src, v_src, pos, k_pages, v_pages, table, heads, tokens, page_count);
        } else {
            seal_append_block_kernel<3><<<grid, 32, 0, stream>>>(
                k_src, v_src, pos, k_pages, v_pages, table, heads, tokens, page_count);
        }
    } else {
        if (incremental) {
            seal_append_incremental_kernel<4><<<row_grid, 32, 0, stream>>>(
                k_src, v_src, pos, k_pages, v_pages, table, heads, tokens, page_count);
        } else {
            seal_append_block_kernel<4><<<grid, 32, 0, stream>>>(
                k_src, v_src, pos, k_pages, v_pages, table, heads, tokens, page_count);
        }
    }
}

namespace {

// Stage decode: one warp a token, then the shared D256 rotation.
template <int Bits>
__launch_bounds__(256) __global__
    void seal_stage_kernel(const std::uint8_t* __restrict__ k_pages,
                           const std::uint8_t* __restrict__ v_pages,
                           const std::int32_t* __restrict__ table, int heads, int tokens,
                           __nv_bfloat16* __restrict__ staging_k,
                           __nv_bfloat16* __restrict__ staging_v) {
    using L = SealBlockLayout<Bits>;
    __shared__ std::uint16_t cb[1024];
    __shared__ __half rows[8][kSealDim];
    __shared__ std::uint8_t code_scratch[8][seal_detail::kSealDecodeScratchBytes];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    seal_detail::fill_codebook_half(cb, static_cast<int>(threadIdx.x),
                                    static_cast<int>(blockDim.x));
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
    const auto* blk =
        plane_ptr + std::size_t((((page * 4 + block)) * heads) + head) * L::kBlockBytes;
    seal_detail::decode_block_row_into_half_smem<Bits>(blk, row, cb, code_scratch[warp],
                                                       &rows[warp][0], lane);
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
