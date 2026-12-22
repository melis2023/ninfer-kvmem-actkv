#pragma once

#include "core/arena.h"
#include "core/paged_kv_view.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops {

// The output gate of a call of up to eight queries: BF16 in `out`'s layout, whose values the merge
// multiplies `out` by as ops::sigmoid_mul does after it; `ready`, when given, is the event the
// merge waits for before it reads them.
struct AttentionGate {
    const void* data  = nullptr;
    cudaEvent_t ready = nullptr;
};

/**
 * The sparse attention of Qwen3.8-Flash-Next and Qwen4 for one sequence: query p attends
 * only to the 4-token blocks its indexer selected (qsa_indexer_select) and to its own incomplete
 * block, positions 4 floor((p + 1) / 4) .. p:
 *
 *   out[h] = sum_{j in S_p} softmax_j(scale * q[h] . k[kv(h), j]) v[kv(h), j],   kv(h) = h / G
 *
 * with G query heads per KV head: 12 (Flash-Next, two KV heads), 8 (Qwen4-35B-A3B, two) or 6
 * (dense Qwen4, four), the ratio of q's heads to the cache's, at most 24 query heads in all.
 * `q` is BF16 [256, G K, tokens] (normalised and rotated) for the consecutive positions
 * `first_position` .., read from a device I32 word so that a call captured in a graph replays at
 * whatever position the word holds; `selected` I32 [512, tokens] and `counts` I32 [tokens] are the
 * indexer's blocks; `cache` is the sequence's paged KV layer of K heads of 256 (every KV head of
 * the layer, or a tensor-parallel share of whole KV heads and their query heads) holding every
 * selected and tail position, its block table covering every position the caller reaches, in any
 * storage kv_cache_append writes (BF16, native FP16, the INT8 family, FP8 rows, NVFP4, K8V4), in
 * pages of 64 positions or, for a streamed layer, its device pool of 4-position pages after
 * kv_stream_resolve made every block the call reads resident (kv_stream.h); `out` is BF16 [256, G
 * K, tokens]. The oracle evaluates the softmax and the weighted sum in FP64 from the represented
 * cache and queries: a quantized cache's decoded keys lie in the rotated basis kv_cache_append
 * stores them in, against the query under the same normalized Hadamard transform, and its decoded
 * values as stored, NVFP4 and K8V4 values rotated as well with the transform applied back to the
 * result. The kernel stages a quantized cache's decoded rows in FP16; the output is compared after
 * its BF16 store. Native FP16 rows are read directly without a BF16 staging cast or Hadamard
 * transform, with FP32 accumulation. Up to eight queries keep partial softmaxes in FP32 workspace;
 * no state.
 *
 * A sealed cache (sk4v4, sk4v2, sk2v2; docs/maintainer/sealed-kv.md) is the layer kv_cache_append
 * wrote with `cache.edges`: the query at position n reads its blocks in page 0 and in the pages
 * from sealed_kv_window_page(n) on from the edge rows (the edge store in a call of at most
 * kSealedKVStoreColumns tokens, the append's window in a wider one) and every other block from the
 * sealed pages of the pool, 64 positions each. The oracle takes the decoded keys and values of
 * either in place of the stored rows.
 */
[[nodiscard]] std::size_t
sparse_softmax_attention_workspace_bytes(std::int32_t tokens,
                                         KvCacheStorage storage = KvCacheStorage::BFloat16);

void sparse_softmax_attention(const Tensor& q, const Tensor& first_position, const Tensor& selected,
                              const Tensor& counts, const PagedKVLayerView& cache, float scale,
                              WorkspaceArena& workspace, Tensor& out, cudaStream_t stream,
                              const AttentionGate& gate = {});

// A group of two to eight single-token sequences. Positions and page planes are per
// sequence. The resident INT8 layers have two KV heads.
struct SparseDecodeRows {
    struct Pages {
        const void* k;
        const void* v;
        const void* k_scale;
        const void* v_scale;
        const std::int32_t* table = nullptr;
    };
    Pages rows[8];
};

// Computes sparse_softmax_attention on n independent queries in the same BF16 [256,16,n]
// layout. Position i is positions[i], with its own selected column, count and INT8 group-64
// pages. Each row has two KV heads, 64 positions per page and an I32 mapping (table when the row omits it).
// The workspace and FP64 reference are those of sparse_softmax_attention for n queries.
void sparse_decode_rows(const Tensor& q, const Tensor& positions, const Tensor& selected,
                        const Tensor& counts, const SparseDecodeRows& pages,
                        const Tensor& table, float scale, WorkspaceArena& workspace,
                        Tensor& out, cudaStream_t stream);

// The same for sealed caches, with q and out [256, G K, n]: caches[i] is the layer of query i's
// sequence, with its edge store, all of one storage and K KV heads.
void sparse_decode_rows(const Tensor& q, const Tensor& positions, const Tensor& selected,
                        const Tensor& counts, std::span<const PagedKVLayerView> caches, float scale,
                        WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

/**
 * What a call of up to eight consecutive positions of one sequence does before its attention:
 * rmsnorm_rope(rope_positions, q_norm, k_norm, q, k) -> `q_out` and the key, then
 * kv_cache_append(key, v, positions, cache), in one launch and with the bytes those calls write to
 * `q_out` and to the cache. It takes a BF16 cache in pages of 64 positions with 16 query heads over
 * 2 KV heads or 24 over 2 or 4 (sparse_attention_enters).
 */
struct SparseAttentionEntry {
    const Tensor* rope_positions = nullptr; // I32 [tokens]
    const Tensor* positions      = nullptr; // I32, the call's first position in its first word
    const Tensor* q_norm         = nullptr; // BF16 [256]
    const Tensor* k_norm         = nullptr;
    const Tensor* q              = nullptr; // BF16 [256, q heads, tokens]
    const Tensor* k              = nullptr; // BF16 [256, KV heads, tokens]
    const Tensor* v              = nullptr;
};

[[nodiscard]] bool sparse_attention_enters(const PagedKVLayerView& cache, std::int32_t q_heads,
                                           std::int32_t tokens);

void sparse_attention_enter(const SparseAttentionEntry& entry, const PagedKVLayerView& cache,
                            Tensor& q_out, cudaStream_t stream);

} // namespace ninfer::ops
