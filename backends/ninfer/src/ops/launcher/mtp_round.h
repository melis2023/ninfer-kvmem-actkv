#pragma once

#include "core/tensor.h"
#include "ninfer/ops/mtp_round.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

void mtp_prepare_next_round_launch(const Tensor& verify_ids, const Tensor& next_anchors,
                                   const Tensor& accepted, const Tensor& updated_frontiers,
                                   const Tensor& remaining_budgets, const Tensor& licensed_counts,
                                   const Tensor& rope_deltas, Tensor& alignment_ids,
                                   Tensor& next_extents, Tensor& ar_positions,
                                   Tensor& ar_rope_positions, Tensor& ar_valid_columns,
                                   std::int32_t proposal_drafts, std::int32_t max_context,
                                   cudaStream_t stream);

void mtp_prepare_follow_launch(const Tensor& licensed, const Tensor& count, std::int32_t anchor,
                               std::int32_t position, std::int32_t rope_before, std::int32_t rope,
                               std::int32_t length, std::int32_t token_domain,
                               MtpFollowOutputs& out, cudaStream_t stream);

void mtp_continue_if_launch(const Tensor& prefix, float log_floor,
                            cudaGraphConditionalHandle handle, cudaStream_t stream);

void take_columns_launch(std::span<const ColumnTake> planes, const Tensor& column,
                         cudaStream_t stream);

} // namespace ninfer::ops::detail
