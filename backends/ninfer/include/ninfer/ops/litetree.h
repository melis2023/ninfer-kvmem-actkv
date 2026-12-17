#pragma once

// The SoloSpec LiteTree head (NVlabs/SoloSpec litetree_head.py / litetree_kernels.py):
// top-20 candidates of each of the 31 draft rows, their conditioned scores over the
// 21 predecessor slots, and the best chain through that lattice.

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// The device operands of the LiteTree head. Small tensors hold contiguous FP32 or BF16
// buffers in the layouts the scorer kernels read; `unary` is FP32 [vocab], `child`
// and `parent` are FP32 [vocab][512] (token major).
struct LiteTreeWeights {
    Tensor unary;         // FP32 [vocab]
    Tensor child;         // FP32 [vocab * 512]
    Tensor parent;        // FP32 [vocab * 512]
    Tensor row_weight;    // FP32 [104 * 512]
    Tensor slot_weight;   // FP32 [21 * 512]
    Tensor parent_log_p;  // FP32 [512]
    Tensor parent_rank;   // FP32 [21 * 512]
    Tensor b1;            // FP32 [512]
    Tensor second_weight; // FP32 [22 * 512]
    Tensor b2;            // FP32 [22]
    Tensor hidden_weight; // BF16 [512 * 5120], row major [out][in]
    Tensor mix;           // FP32 [512 * 544], element [k][column]
    Tensor g;             // FP32 [31 * 512]
    Tensor gh;            // FP32 [31 * 512]
    Tensor T;             // FP32 [31 * 21 * 20]
    Tensor eq;            // FP32 [31]
    Tensor bn;            // FP32 [31]
    Tensor log_a;         // FP32 [31]
    Tensor q_next;        // FP32 [21]
    Tensor q_prev;        // FP32 [21]
    std::int32_t vocab = 0;

    [[nodiscard]] bool valid() const noexcept { return unary.data != nullptr; }
};

// For each of `rows` draft rows, top-20 of the row's masked logits: the mask token's logit
// is -inf, log_probs are log_softmax over the remaining vocabulary, and ties take the lower
// id. logits is contiguous BF16 or FP32 [vocab, rows]; ids is I32 [20, rows] and log_probs
// FP32 [20, rows], both candidate-major per row (element (row, candidate) at candidate + 20
// * row, matching a torch [rows][20] row-major buffer).
void litetree_topk(const Tensor& logits, Tensor& ids, Tensor& log_probs, std::int32_t rows,
                   std::int32_t mask_id, cudaStream_t stream);

// Workspace bytes litetree_scores needs (its norm, raw, layer-norm and mix scratch).
[[nodiscard]] std::size_t litetree_scores_workspace_bytes() noexcept;

// Scores the 31 x 21 x 20 lattice for one draft block. hidden is contiguous BF16
// [5120, 31] in row-major [31][5120] order (element (row, d) at row * 5120 + d), ids and
// log_probs are [20, 31] as litetree_topk wrote them, and root is the device I32 scalar pending
// token. scores is FP32 [20, 21, 31] with element (j, s, c) at c + 20 * (s + 21 * j).
void litetree_scores(const LiteTreeWeights& weights, const Tensor& hidden, const Tensor& ids,
                     const Tensor& log_probs, const Tensor& root, WorkspaceArena& workspace,
                     Tensor& scores, cudaStream_t stream);

// The greedy root-to-leaf chain through the score lattice: start at slot 20 of row 0, pick
// the highest-scoring candidate (lowest candidate index on ties), then use that candidate's
// index as the predecessor slot of the next row. chain is I32 [31].
void litetree_chain(const Tensor& scores, const Tensor& ids, Tensor& chain, cudaStream_t stream);

} // namespace ninfer::ops
