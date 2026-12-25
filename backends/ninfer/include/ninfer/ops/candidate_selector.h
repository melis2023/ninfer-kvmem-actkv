#pragma once

#include "core/tensor.h"
#include "core/arena.h"
#include "core/weight.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

// Capacity for every K/B pair in the inclusive intervals, K=1..15 and B=1..8.
[[nodiscard]] std::size_t candidate_selector_path_workspace_capacity_bytes(std::int32_t min_steps,
                                                                           std::int32_t max_steps,
                                                                           std::int32_t min_batch,
                                                                           std::int32_t max_batch);

/**
 * Op: candidate_selector_path
 *
 * For K in [1,15] and B in [1,8], the inputs are contiguous candidate_ids I32 [16,K,B],
 * unary_scores FP32 [16,K,B], projected_hidden BF16 [256,K,B], anchors I32 [B],
 * predecessor_codebook and successor_codebook BF16 [256,V] (V rows, one a token: the drafter's
 * vocabulary), base_positions I32 [B], and a device-resident SamplingConfig[B]. Candidate rank is
 * the fastest axis. The 16 candidate ids in each row are distinct, and all candidate and anchor
 * token ids lie in [0,V); the registered vocabulary, artifact binding, and the candidates'
 * producer (linear_topk, candidate_topk over the public vocabulary) establish that trusted value
 * contract.
 *
 * Starting with predecessor=anchors[b], each position i in [0,K) computes:
 *
 *   edge[c] = unary_scores[c,i,b]
 *           + sum_r predecessor_codebook[r,predecessor]
 *                   * projected_hidden[r,i,b]
 *                   * successor_codebook[r,candidate_ids[c,i,b]],
 *
 * and with edge_softcap s > 0 (a drafter whose soft cap follows the correction) the edge is then
 * s * tanh(edge / s); every use below reads that value.
 *
 * A row with configs[b].temperature<=0 selects the lowest candidate rank attaining max(edge) and
 * writes its exact one-hot distribution. A positive-temperature row writes the FP32 softmax of
 * edge/temperature, then draws a candidate with counter key
 * (configs[b].seed,base_positions[b]+i,kSamplePurposeDFlash2Proposal). With `coupled`, a
 * positive-temperature row whose configs[b].draw is kSampleDrawGumbel instead first truncates its
 * candidates as sample() truncates the target's: the configs[b].top_k highest edges (all 16 when
 * top_k<=0 or top_k>=16; the lower rank first on a tie), of those the ones whose
 * exp((edge-max)/temperature) is at least configs[b].min_p, and of those the shortest run in edge
 * order whose weight reaches configs[b].top_p of the top-k candidates' weight; proposal_q is the
 * renormalized softmax over the kept candidates and zero elsewhere. It then takes the kept
 * candidate whose log probability plus the Gumbel noise of its token, -log(-log u) with u the
 * open keyed uniform (configs[b].seed,base_positions[b]+i+1,kSamplePurposeDecode,id+1), is
 * largest (the lower rank on a tie): the decode key of the position the draft fills, with
 * base_positions[b] the anchor's position, so the draft and the target's Gumbel draw there
 * (sample(), speculative_accept_coupled_drafts) agree wherever their distributions do. The
 * selected global id is written to drafts[i,b] and becomes the next predecessor. The Op ignores
 * all other SamplingConfig fields (the filters too, in every other row) and never updates
 * token_counts.
 *
 * drafts is contiguous I32 [K,B] and proposal_q is contiguous FP32 [16,K,B]. With `confidence`,
 * contiguous FP32 [K,B], the Op also stores at [i,b] the selected candidate's probability under
 * the FP32 softmax of edge at temperature 1, whatever the row's temperature. Every output is
 * completely overwritten. Inputs, outputs, codebooks, and the config array must be pairwise
 * non-overlapping. The Op has no persistent state or internal allocation. Caller workspace is
 * transient and must not overlap any input or output.
 */
// Optional FP32 edges [candidate, predecessor, step, batch] hold the conditional logits.
// At step zero only predecessor zero (the anchor) is defined.
void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& drafts, Tensor& proposal_q, WorkspaceArena& workspace,
                             cudaStream_t stream, Tensor* confidence = nullptr,
                             float edge_softcap = 0.0F, bool coupled = false,
                             const Tensor* edges = nullptr);

/**
 * The Tensor overload with a draft-vocabulary shortlist. The whole BF16 codebooks [256,V] stay
 * wherever they are (typically mapped host memory). predecessor_shortlist and successor_shortlist
 * are device BF16 [256,S] rows of the listed tokens, and token_to_row is a device I32 [V] map:
 * token_to_row[token] >= 0 names the token's row in the shortlist tables, while -1 makes the Op
 * read the token's row of the whole table. A shortlisted token's rows in the shortlist tables
 * must equal its rows in the whole tables; the DFlash2 drafter copies them once at startup. The
 * results are identical to the overload without shortlist for the same inputs, and the two
 * shortlist tables and map must not overlap any other operand, output, codebook. S is in [1,V].
 */
void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& drafts, Tensor& proposal_q,
                             const Tensor& predecessor_shortlist, const Tensor& successor_shortlist,
                             const Tensor& token_to_row, WorkspaceArena& workspace,
                             cudaStream_t stream, Tensor* confidence = nullptr,
                             float edge_softcap = 0.0F, bool coupled = false,
                             const Tensor* edges = nullptr);

/**
 * The same Op over codebooks stored as ggml Q4_0 rows (a GGUF drafter's, kept as stored): each
 * Weight is GGUF_Q4_0 with n=V rows of k=256 values, a row 8 blocks of 18 bytes (a binary16 scale
 * d and 16 bytes of codes; value j of a block is d * (q_j - 8), q_j the low nibble of byte j for
 * j<16 and the high nibble of byte j-16). Every codebook value enters the formula above as that
 * exact FP32 product; the rest of the contract is unchanged.
 */
void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Weight& predecessor_codebook, const Weight& successor_codebook,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& drafts, Tensor& proposal_q, WorkspaceArena& workspace,
                             cudaStream_t stream, Tensor* confidence = nullptr,
                             float edge_softcap = 0.0F, bool coupled = false);

// Transient bytes candidate_topk() needs for U columns.
[[nodiscard]] std::size_t candidate_topk_workspace_capacity_bytes(std::int32_t columns);

/**
 * Op: candidate_topk
 *
 * The selector's candidates from dense logits (a head that the fused linear_topk does not take):
 * for each column u of logits, contiguous BF16 or FP32 [rows,U], the 16 rows v < valid_rows with
 * the largest logits[v,u], in descending order with the lower id first on a tie, as candidate_ids
 * I32 and their logits as candidate_scores FP32, each any contiguous tensor of 16 x U elements
 * with 16 fastest ([16,K,B] for U = K B). A NaN logit takes no part; a slot that no logit fills
 * holds id 0 and score -inf. valid_rows is in [16,rows].
 *
 * Exact: the scores are the represented logits. Inputs are unchanged and both outputs completely
 * overwritten; inputs, outputs and workspace are pairwise non-overlapping. The workspace is
 * call-scoped, candidate_topk_workspace_capacity_bytes(U) bytes.
 */
void candidate_topk(const Tensor& logits, std::int32_t valid_rows, Tensor& candidate_ids,
                    Tensor& candidate_scores, WorkspaceArena& workspace, cudaStream_t stream);

// A BF16 vocabulary shard [rows,U] contributes a list of 16 score/id pairs per column.
// The first valid_rows rows carry global ids starting at first_id. A shard may contain only
// padding. The opaque I64 [16,U] entries preserve the represented score and distinguish a
// vacant slot from a real negative infinity. Workspace size is the same as for candidate_topk.
void candidate_topk_shard(const Tensor& logits, std::int32_t first_id, std::int32_t valid_rows,
                          Tensor& list, WorkspaceArena& workspace, cudaStream_t stream);

// Merge one to eight disjoint shard lists in I64 [16,U,ranks] with candidate_topk's ordering,
// NaN handling and output shapes.
void candidate_topk_merge(const Tensor& lists, Tensor& candidate_ids, Tensor& candidate_scores,
                          cudaStream_t stream);

} // namespace ninfer::ops
