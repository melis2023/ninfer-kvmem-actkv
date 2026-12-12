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
    if (cache.storage == KvCacheStorage::Seal3) {
        seal_append_kernel<3><<<items, 32, 0, stream>>>(k_src, v_src, pos, k_pages, v_pages, table,
                                                        heads, tokens);
    } else {
        seal_append_kernel<4><<<items, 32, 0, stream>>>(k_src, v_src, pos, k_pages, v_pages, table,
                                                        heads, tokens);
    }
}

} // namespace ninfer::ops::detail
