#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops {

/**
 * Op: mtp_prepare_next_round
 *
 * Math / indexing:
 *   For T=K+1 and each row b with A=accepted[b], L=licensed_counts[b]:
 *     alignment_ids[j,b] = verify_ids[j+1,b]  for 0<=j<A
 *                          next_anchors[b]     otherwise;
 *     remaining_after = max(remaining_budgets[b]-L,0);
 *     context_after   = max(max_context-updated_frontiers[b]-1,0);
 *     next_extents[b] = min(P,max(remaining_after-1,0),context_after);
 *     For S=max(P-1,1) and 0<=s<S:
 *       ar_positions[b,s]      = updated_frontiers[b]+s;
 *       ar_rope_positions[b,s] = ar_positions[b,s]+rope_deltas[b];
 *       ar_valid_columns[b,s]  = (s+1 < next_extents[b]).
 *   K is the round's verification width and P = proposal_drafts the drafts the next round
 *   proposes. The two are independent: an adaptive round verifies fewer drafts than the window
 *   it proposes, and an ngram copy round verifies more.
 *
 * Logical shapes / effects:
 *   verify_ids/alignment_ids are distinct contiguous I32 [K+1,B]. ar_positions,
 *   ar_rope_positions, and ar_valid_columns are I32 [B,max(P-1,1)] with contiguous rows and one
 *   shared step stride at least B; this permits an exact-B prefix of a fixed-capacity frame. All
 *   other tensors are contiguous I32 [B]. B>=1, 1<=K<=31 (up to 63 at B=1), 1<=P<=15,
 *   0<=accepted[b]<=K,
 *   licensed_counts[b]=accepted[b]+1, updated_frontiers and remaining_budgets are non-negative,
 *   and max_context is positive. The Op writes every output slot, including safe invalid-tail
 *   values. Inputs remain unchanged. No workspace or other state is used.
 */
void mtp_prepare_next_round(const Tensor& verify_ids, const Tensor& next_anchors,
                            const Tensor& accepted, const Tensor& updated_frontiers,
                            const Tensor& remaining_budgets, const Tensor& licensed_counts,
                            const Tensor& rope_deltas, Tensor& alignment_ids, Tensor& next_extents,
                            Tensor& ar_positions, Tensor& ar_rope_positions,
                            Tensor& ar_valid_columns, std::int32_t proposal_drafts,
                            std::int32_t max_context, cudaStream_t stream);

/**
 * Op: mtp_prepare_follow
 *
 * Math / indexing:
 *   The MTP cells that follow one sequence's verification of T tokens at positions p .. p+T-1,
 *   before the host knows how many it keeps. With L = clamp(count, 1, T) and y(i) = licensed[i-1]
 *   for a token of [0, token_domain), else 0:
 *     cell_ids[0] = anchor, cell_ids[i] = y(i) for 1 <= i <= L, 0 for L < i <= T;
 *     cell_positions[i] = p-1+i;  cell_rope[0] = rope_before, cell_rope[i] = rope+i-1;
 *     column = L, cells = L+1;
 *     step_ids[0] = y(L);
 *     for 0 <= s < P: step_positions[s] = p+L-1+s, step_rope[s] = rope+L-1+s,
 *                     step_keys[s] = length+L+s+1.
 *
 * Logical shapes / effects:
 *   licensed is I32 [T] (1 <= T <= 63) and count I32 [1]. cell_ids, cell_positions and cell_rope
 *   are I32 [T+1]; column and cells are I32 [1]; step_ids is I32 of at least one element, of which
 *   the first is written; step_positions and step_rope are I32 [P] (1 <= P <= 15), as step_keys,
 *   which may be null. Every tensor is contiguous and every output distinct. p >= 1. No workspace
 *   or other state is used.
 */
struct MtpFollowOutputs {
    Tensor cell_ids, cell_positions, cell_rope;
    Tensor column, cells;
    Tensor step_ids, step_positions, step_rope, step_keys;
};

void mtp_prepare_follow(const Tensor& licensed, const Tensor& count, std::int32_t anchor,
                        std::int32_t position, std::int32_t rope_before, std::int32_t rope,
                        std::int32_t length, std::int32_t token_domain, MtpFollowOutputs& out,
                        cudaStream_t stream);

// A CUDA Graph IF for an MTP proposal. Its body runs when every element of the contiguous
// FP32 prefix (1..15 log probabilities) is finite and greater than log_floor.
void mtp_continue_if(const Tensor& prefix, float log_floor, cudaGraphConditionalHandle handle,
                     cudaStream_t stream);

/**
 * Op: take_columns
 *
 * Math / indexing:
 *   For each plane: to[0 .. bytes) = from[column * bytes .. (column+1) * bytes).
 *
 * Logical shapes / effects:
 *   1 to 8 planes of `bytes` a column, a positive multiple of 16 up to 128 KiB, at 16-byte aligned
 *   addresses; column is a device I32 [1]. `to` is a column of its own plane or a buffer apart from
 *   every plane's columns and destinations. Bytes are copied exactly. No workspace or other state
 *   is used.
 */
struct ColumnTake {
    const void* from  = nullptr;
    void* to          = nullptr;
    std::size_t bytes = 0;
};

void take_columns(std::span<const ColumnTake> planes, const Tensor& column, cudaStream_t stream);

} // namespace ninfer::ops
