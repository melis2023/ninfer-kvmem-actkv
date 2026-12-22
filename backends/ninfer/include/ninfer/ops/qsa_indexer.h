#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/rope.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops {

/**
 * The block indexer of Qwen3.8-Flash-Next's sparse attention (transformers
 * Qwen4ExpTextQSAIndexer), for one sequence. A query at position p sees the complete 4-token
 * blocks b with 4b + 3 <= p; each block has a pooled key
 *
 *   K_b = rope(groupnorm(mean_{i<4} k[4b + i], key_norm), 4b)            FP32 [128]
 *
 * from the raw indexer keys k (projection rows 512..639), and the query selects
 *
 *   score_b = sum_{h<4} relu(q_h . K_b),   q_h = rope(groupnorm(q[h], query_norm), p)
 *
 * the min(512, blocks) best blocks, ties to the lower block index. groupnorm is
 * RMSNorm x / sqrt(mean x^2 + eps) * (offset + w) over 128 values, where offset is one for
 * unit_offset and zero for stored multiplicative gamma; rope rotates the first 64 dims
 * rotate-half at angle fl32(fl32(position) * f_i), f_i = fl32(1e7^(-2i/64)), i < 32, and passes
 * dims 64..127 through. Under `yarn` (a factor above one; the model's attention takes the same
 * rotation) f_i is instead the pair's YaRN inverse frequency, rope_yarn_frequencies(64, 32, 1e7,
 * yarn), and cos and sin both carry its attention factor; linear position interpolation is not
 * supported.
 * The indexer's rotation carries YaRN's attention factor as the main attention's does: the
 * reference indexer (Hugging Face's `Qwen4ExpTextQSAIndexer`) rotates with the layer's shared
 * `position_embeddings`, whose cos and sin carry `attention_scaling`.
 * The query's own incomplete block (positions 4 floor((p+1)/4) .. p) is attended by every query
 * and is not part of the selection.
 *
 * `projection` is BF16 [640, tokens] (4 query heads of 128, then the key) for the consecutive
 * positions `first_position` .. `first_position + tokens - 1`; `first_position` is a device I32
 * word, so a call captured in a graph replays at whatever position the word holds. `pooled` is
 * FP32 [128, capacity], the sequence's pooled keys by block, sized by the caller for every
 * position it will reach (blocks at or past `capacity` are neither pooled nor selected), or the
 * same keys in BF16 [128, capacity] (rounded to nearest even), FP8_E4M3FN [128, capacity]
 * (rounded to nearest even without a scale, saturated at +-448) or I8 [132, capacity], where a row
 * holds the key quantized symmetrically (q_d = round(127 K_d / max_d |K_d|), the scale
 * max_d |K_d| / 127 in its last four bytes as FP32) and is read as q_d * scale. The ops widen a
 * stored key to FP32 as they load it, so a selection follows the stored keys; `tail`
 * FP32 [128, 3] the raw keys of the incomplete block before `first_position` (slot = position
 * mod 4). The oracle evaluates in FP64 from the
 * represented inputs (angles as above); pooled keys are compared as FP32, and a selection must
 * equal the oracle's up to blocks whose FP64 scores tie the 512th within 1e-5 relative.
 */
// Bytes of a row of INT8 pooled keys: the 128 values, then their FP32 scale.
inline constexpr std::int32_t kQsaPooledInt8Row = 132;

struct QsaIndexerWeights {
    const Tensor* query_norm = nullptr; // BF16 or FP32 [128]
    const Tensor* key_norm   = nullptr; // BF16 or FP32 [128]
    bool unit_offset         = true;
};

// An optional device page table maps each group of 16 pooled rows (64 positions)
// to a physical group in the same backing allocation. The tensor shape gives the
// logical capacity. The table address stays fixed while its entries can change.
// Pools every block that completes in [first_position, first_position + tokens) into `pooled`
// and leaves the incomplete block's raw keys in `tail`.
void qsa_indexer_append(const Tensor& projection, const Tensor& first_position,
                        const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                        Tensor& pooled, Tensor& tail, cudaStream_t stream,
                        const std::int32_t* pages = nullptr);

// qsa_indexer_append without its tail: pools the blocks that complete in the call and leaves `tail`
// as it was. A verification pools with it, and qsa_indexer_advance moves the tails over the
// positions it keeps; the blocks that complete among those hold the values this call wrote.
void qsa_indexer_pool(const Tensor& projection, const Tensor& first_position,
                      const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                      const Tensor& tail, Tensor& pooled, cudaStream_t stream,
                      const std::int32_t* pages = nullptr);

// One indexer of a qsa_indexer_advance call: its projection BF16 [640, tokens], the tail before the
// call and the tail after it (FP32 [128, 3] each, the same buffer or disjoint ones). Its first
// position is the call's first_position + shift, which is not negative.
struct QsaTailAdvance {
    const void* projection = nullptr;
    const void* from       = nullptr;
    void* to               = nullptr;
    std::int32_t shift     = 0;
};

// qsa_indexer_append's tails of several indexers in one launch per 32 of them, each over the first
// `kept` of its call's `tokens` positions: a device I32 word of 1..tokens, or all of them without
// one.
void qsa_indexer_advance(std::span<const QsaTailAdvance> indexers, const Tensor& first_position,
                         std::int32_t tokens, const Tensor* kept, cudaStream_t stream);

// The workspace of a qsa_indexer_select call of at most `tokens` queries over at most `capacity`
// blocks: the whole call's, or, where that takes more than a nonzero `span_bytes`, that of spans of
// a multiple of 256 queries within it (at least 256).
[[nodiscard]] std::size_t qsa_indexer_select_workspace_bytes(std::int32_t tokens,
                                                             std::int32_t capacity,
                                                             std::size_t span_bytes = 0);

// Writes each query's selected blocks in increasing order into `selected` I32 [512, tokens] and
// their number into `counts` I32 [tokens]. Run after qsa_indexer_append for the same tokens. The
// launches cover the first `blocks` blocks of `pooled` (0: all of them, which a call that a graph
// replays at later positions needs), no fewer than the last query sees; they score as launches over
// all of `pooled` do, so `blocks` changes no selection. Each query's block scores take four bytes a
// block of the workspace; a call that would take more than a nonzero `span_bytes` of it runs its
// queries in the spans above, which keep the whole call's scoring route and exact selections: with
// the workspace of `pooled`'s capacity as `span_bytes`, a call over fewer blocks stays within it.
void qsa_indexer_select(const Tensor& projection, const Tensor& first_position,
                        const QsaIndexerWeights& weights, float eps, const RopeYarn& yarn,
                        const Tensor& pooled, WorkspaceArena& workspace, Tensor& selected,
                        Tensor& counts, cudaStream_t stream, std::size_t span_bytes = 0,
                        const std::int32_t* pages = nullptr, std::int32_t blocks = 0);

} // namespace ninfer::ops
