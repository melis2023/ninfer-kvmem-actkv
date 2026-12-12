// SealKV seal3/seal4 append (ops/kv_cache/seal_codec.cuh): one position is one self-contained
// 132-byte (seal4) or 100-byte (seal3) row, so the paged layout, its 4-position stream pool,
// speculative rollback and the snapshots need no block bookkeeping. One warp a row: rotate,
// normalize, Viterbi, store.

#include "ops/kv_cache/append/launch.h"

#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/seal_codec.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

template <int Bits>
__launch_bounds__(32) __global__
    void seal_append_kernel(const __nv_bfloat16* __restrict__ k,
                            const __nv_bfloat16* __restrict__ v,
                            const std::int32_t* __restrict__ positions,
                            std::uint8_t* __restrict__ k_pages, std::uint8_t* __restrict__ v_pages,
                            const std::int32_t* __restrict__ table, int heads, int tokens) {
    using L = SealRowLayout<Bits>;
    __shared__ float cb[1024];
    __shared__ float zrow[kSealDim];
    __shared__ float cost_a[L::kStates];
    __shared__ float cost_b[L::kStates];
    __shared__ std::uint16_t bp[kSealDim * 32];

    const int lane = static_cast<int>(threadIdx.x);
    seal_detail::fill_codebook(cb, lane, 32);
    __syncwarp();

    const int item  = static_cast<int>(blockIdx.x);
    const int token = item % tokens;
    const int head  = (item / tokens) % heads;
    const int plane = item / (tokens * heads);
    const int p     = positions[token];
    const int page  = table[p >> kPagedKVPageShift];
    const auto* src = plane == 0 ? k : v;
    auto* dst_plane = plane == 0 ? k_pages : v_pages;
    auto* dst       = dst_plane + paged_kv_element_offset<L::kRowBytes>(
                                      page, head, p & kPagedKVPageMask, 0, heads);
    seal_detail::encode_and_store_row<Bits>(src + kSealDim * (head + heads * token), dst, lane, cb,
                                            cost_a, cost_b, bp, zrow);
}

} // namespace

void kv_cache_append_seal_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                                 PagedKVLayerView cache, cudaStream_t stream) {
    const int tokens = k.ne[2];
    const int heads  = k.ne[1];
    const int items  = tokens * heads * 2;
    const auto* k_src = static_cast<const __nv_bfloat16*>(k.data);
    const auto* v_src = static_cast<const __nv_bfloat16*>(v.data);
    const auto* pos   = static_cast<const std::int32_t*>(positions.data);
    auto* k_pages     = static_cast<std::uint8_t*>(cache.k_pages.data);
    auto* v_pages     = static_cast<std::uint8_t*>(cache.v_pages.data);
    const auto* table = static_cast<const std::int32_t*>(cache.block_table.data);
    if (cache.storage == KvCacheStorage::Seal2) {
        seal_append_kernel<2><<<items, 32, 0, stream>>>(k_src, v_src, pos, k_pages, v_pages, table,
                                                        heads, tokens);
    } else if (cache.storage == KvCacheStorage::Seal3) {
        seal_append_kernel<3><<<items, 32, 0, stream>>>(k_src, v_src, pos, k_pages, v_pages, table,
                                                        heads, tokens);
    } else {
        seal_append_kernel<4><<<items, 32, 0, stream>>>(k_src, v_src, pos, k_pages, v_pages, table,
                                                        heads, tokens);
    }
}

namespace {

// Stage decode: the host seal rows [0, tokens) become the BF16 rows a prompt chunk reads, so a
// chunk decodes each position once instead of once per query.
template <int Bits>
__launch_bounds__(256) __global__
    void seal_stage_kernel(const std::uint8_t* __restrict__ k_pages,
                           const std::uint8_t* __restrict__ v_pages,
                           const std::int32_t* __restrict__ table, int heads, int tokens,
                           __nv_bfloat16* __restrict__ staging_k,
                           __nv_bfloat16* __restrict__ staging_v) {
    using L = SealRowLayout<Bits>;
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
    const auto* src =
        (plane == 0 ? k_pages : v_pages) +
        paged_kv_element_offset<L::kRowBytes>(page, head, token & kPagedKVPageMask, 0, heads);
    seal_detail::decode_row_into<Bits>(src, cb, rows[warp], lane);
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
