#pragma once

// ninfer::ops::detail - private launch prototypes for the loop Ops. Included by the wrapper (host)
// and defined by the launcher (.cu). Not part of the public api. See docs/op-development.md §2.

#include "ninfer/ops/loop.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// Columns of a matched stack mixer's delta that one launch holds: a wider call takes them in turn
// (loop_stack_mix_apply_launch), so the scratch is W values of at most this many columns.
inline constexpr std::int32_t kLoopMatchColumns = 256;

void lowrank_project_launch(const Tensor& x, std::span<const Tensor> downs, Tensor& u,
                            cudaStream_t stream);
void lowrank_project_groups_launch(const Tensor& x, LowRankGroupLayout layout,
                                   std::span<const Tensor> downs, Tensor& u, cudaStream_t stream);
void lowrank_expand_add_launch(const Tensor& u, std::span<const LowRankExpansion> expansions,
                               cudaStream_t stream);
void lowrank_gdn_gating_launch(const Tensor& a, const Tensor& b, const Tensor& u,
                               const LowRankControl& a_update, const LowRankControl& b_update,
                               const Tensor& A_log, const Tensor& dt_bias, Tensor& g,
                               Tensor& beta, cudaStream_t stream);
void loop_entry_launch(const Tensor& anchor, const Tensor& previous, const Tensor& state_norm,
                       const Tensor& anchor_norm, const Tensor& down, const Tensor& up,
                       const LoopGateRow& state_gate, const LoopGateRow& mix_gate, Tensor& out,
                       float* stats, float* u, cudaStream_t stream);
void loop_mix_launch(Tensor& x, const Tensor& previous, const Tensor& norm, const Tensor& down,
                     const Tensor& up, const LoopGateRow& kappa, const LoopGateRow& gamma,
                     float* stats, float* u, cudaStream_t stream);
void loop_mix_project_launch(const Tensor& previous, std::span<const LoopMixDown> mixers,
                             Tensor& u, Tensor& stats, cudaStream_t stream);
void loop_mix_apply_launch(Tensor& x, const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                           const LoopGateRow& kappa, const LoopGateRow& gamma,
                           cudaStream_t stream);
void loop_cd_hidden_launch(Tensor& m, const Tensor& reference, const LoopLaneOmega& omega,
                           bool rms_match, cudaStream_t stream);
void loop_stack_entry_launch(const Tensor& anchor, const Tensor& previous, std::int32_t streams,
                             const Tensor& state_norm, const Tensor& anchor_norm,
                             const Tensor& down, const Tensor& up, const LoopGateRow& state_gate,
                             const LoopGateRow& mix_gate, LoopEntryScale scale,
                             LoopDeltaScale delta, Tensor& out, float* stats, float* u,
                             cudaStream_t stream);
void loop_stream_entry_launch(const Tensor& anchor, const Tensor& previous, std::int32_t streams,
                              const Tensor& down, const Tensor& up, const LoopGateRow& state_gate,
                              const LoopGateRow& mix_gate, LoopEntryScale scale, Tensor& out,
                              float* stats, float* u, cudaStream_t stream);
void loop_stack_mix_project_launch(const Tensor& previous, std::int32_t streams,
                                   std::span<const LoopMixDown> mixers, Tensor& u, Tensor& stats,
                                   cudaStream_t stream);
// `delta` is the matched form's scratch, FP32 [W, min(T, kLoopMatchColumns)]; null runs the raw form.
void loop_stack_mix_apply_launch(Tensor& x, std::int32_t streams, const Tensor& u,
                                 std::int32_t rank_offset, const Tensor& up,
                                 const LoopGateRow& kappa, const LoopGateRow& gamma, float* delta,
                                 cudaStream_t stream);
void loop_stack_cd_hidden_launch(Tensor& m, const Tensor& reference, std::int32_t groups,
                                 const LoopLaneOmega& omega, bool rms_match, cudaStream_t stream);
// Bytes of loop_cd_logits' per-split statistics of `columns` columns (the adaptive form's).
[[nodiscard]] std::size_t loop_cd_logits_partial_bytes(std::int32_t columns);
void loop_cd_logits_launch(Tensor& z, const Tensor& reference, const LoopLaneOmega& omega,
                           bool adaptive, std::int32_t domain, float* partial, cudaStream_t stream);

void norm_reweight_launch(const Tensor& x, const Tensor& from_weight, const Tensor& to_weight,
                          bool unit_offset, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
