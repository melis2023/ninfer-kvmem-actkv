// Implements: include/ninfer/ops/mtp_round.h
// Match: K=1..31 verified drafts (up to 63 at B=1), followed by P=1..15 MTP proposals.
#include "ops/launcher/mtp_round.h"

#include "core/device_launch.h"
#include "ops/kernel/mtp_round.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {

void mtp_prepare_next_round_launch(const Tensor& verify_ids, const Tensor& next_anchors,
                                   const Tensor& accepted, const Tensor& updated_frontiers,
                                   const Tensor& remaining_budgets, const Tensor& licensed_counts,
                                   const Tensor& rope_deltas, Tensor& alignment_ids,
                                   Tensor& next_extents, Tensor& ar_positions,
                                   Tensor& ar_rope_positions, Tensor& ar_valid_columns,
                                   std::int32_t proposal_drafts, std::int32_t max_context,
                                   cudaStream_t stream) {
    constexpr int kBlock = 32;
    const int k          = verify_ids.ne[0] - 1;
    const int batch      = verify_ids.ne[1];
    const int ar_step_stride =
        static_cast<int>(ar_positions.nb[1] / static_cast<std::int64_t>(sizeof(std::int32_t)));
    const dim3 grid(static_cast<unsigned int>((k + kBlock) / kBlock),
                    static_cast<unsigned int>(batch));
    mtp_prepare_next_round_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(verify_ids.data),
        static_cast<const std::int32_t*>(next_anchors.data),
        static_cast<const std::int32_t*>(accepted.data),
        static_cast<const std::int32_t*>(updated_frontiers.data),
        static_cast<const std::int32_t*>(remaining_budgets.data),
        static_cast<const std::int32_t*>(licensed_counts.data),
        static_cast<const std::int32_t*>(rope_deltas.data),
        static_cast<std::int32_t*>(alignment_ids.data),
        static_cast<std::int32_t*>(next_extents.data),
        static_cast<std::int32_t*>(ar_positions.data),
        static_cast<std::int32_t*>(ar_rope_positions.data),
        static_cast<std::int32_t*>(ar_valid_columns.data), k, proposal_drafts, ar_step_stride,
        max_context);
    CUDA_CHECK(cudaGetLastError());
}

void mtp_prepare_follow_launch(const Tensor& licensed, const Tensor& count, std::int32_t anchor,
                               std::int32_t position, std::int32_t rope_before, std::int32_t rope,
                               std::int32_t length, std::int32_t token_domain,
                               MtpFollowOutputs& out, cudaStream_t stream) {
    const auto words = [](const Tensor& t) { return static_cast<std::int32_t*>(t.data); };
    const MtpFollowAccess access{
        .licensed       = words(licensed),
        .count          = words(count),
        .cell_ids       = words(out.cell_ids),
        .cell_positions = words(out.cell_positions),
        .cell_rope      = words(out.cell_rope),
        .column         = words(out.column),
        .cells          = words(out.cells),
        .step_ids       = words(out.step_ids),
        .step_positions = words(out.step_positions),
        .step_rope      = words(out.step_rope),
        .step_keys      = words(out.step_keys),
        .width          = licensed.ne[0],
        .steps          = out.step_positions.ne[0],
        .anchor         = anchor,
        .position       = position,
        .rope_before    = rope_before,
        .rope           = rope,
        .length         = length,
        .domain         = token_domain,
    };
    mtp_prepare_follow_kernel<<<1, 64, 0, stream>>>(access);
    CUDA_CHECK(cudaGetLastError());
}

void take_columns_launch(std::span<const ColumnTake> planes, const Tensor& column,
                         cudaStream_t stream) {
    TakeColumnsAccess access{};
    std::int32_t widest = 0;
    for (std::size_t i = 0; i < planes.size(); ++i) {
        access.from[i]  = static_cast<const uint4*>(planes[i].from);
        access.to[i]    = static_cast<uint4*>(planes[i].to);
        access.words[i] = static_cast<std::int32_t>(planes[i].bytes / sizeof(uint4));
        widest          = std::max(widest, access.words[i]);
    }
    const dim3 grid(static_cast<unsigned>((widest + kTakeThreads - 1) / kTakeThreads),
                    static_cast<unsigned>(planes.size()));
    pdl::launch_arch(grid, kTakeThreads, 0, stream, take_columns_kernel, access,
                     static_cast<const std::int32_t*>(column.data));
    CUDA_CHECK(cudaGetLastError());
}

void mtp_continue_if_launch(const Tensor& prefix, float log_floor,
                            cudaGraphConditionalHandle handle, cudaStream_t stream) {
    continue_draft_kernel<<<1, 1, 0, stream>>>(static_cast<const float*>(prefix.data), prefix.ne[0],
                                               log_floor, handle);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
