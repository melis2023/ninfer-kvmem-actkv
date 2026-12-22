#include "ninfer/ops/mtp_round.h"
#include "ops/launcher/mtp_round.h"

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

void require_contiguous_nonnull(const Tensor& t, const char* op, const char* name) {
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must be contiguous");
    }
    if (t.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name + " data must be non-null");
    }
}

void require_matrix(const Tensor& t, DType dtype, std::int32_t rows, std::int32_t cols,
                    const char* op, const char* name) {
    if (t.dtype != dtype || rows <= 0 || cols <= 0 || t.ne[0] != rows || t.ne[1] != cols ||
        t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid matrix shape for " + name);
    }
    require_contiguous_nonnull(t, op, name);
}

void require_vector(const Tensor& t, DType dtype, std::int32_t count, const char* op,
                    const char* name) {
    require_matrix(t, dtype, count, 1, op, name);
}

void require_row_pitched_matrix(const Tensor& t, std::int32_t rows, std::int32_t cols,
                                const char* op, const char* name) {
    constexpr std::int64_t element = sizeof(std::int32_t);
    if (rows <= 0 || cols <= 0 || t.dtype != DType::I32 || t.ne[0] != rows || t.ne[1] != cols ||
        t.ne[2] != 1 || t.ne[3] != 1 || t.nb[0] != element || t.nb[1] < rows * element ||
        t.nb[1] % element != 0 || t.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": invalid row-pitched matrix for " + name);
    }
}

} // namespace

void mtp_prepare_next_round(const Tensor& verify_ids, const Tensor& next_anchors,
                            const Tensor& accepted, const Tensor& updated_frontiers,
                            const Tensor& remaining_budgets, const Tensor& licensed_counts,
                            const Tensor& rope_deltas, Tensor& alignment_ids, Tensor& next_extents,
                            Tensor& ar_positions, Tensor& ar_rope_positions,
                            Tensor& ar_valid_columns, std::int32_t proposal_drafts,
                            std::int32_t max_context, cudaStream_t stream) {
    constexpr const char* op = "mtp_prepare_next_round";
    const std::int32_t T     = verify_ids.ne[0];
    const std::int32_t batch = verify_ids.ne[1];
    // The verified width and the next proposal are independent: an adaptive MTP round verifies
    // fewer drafts than it proposes, and an ngram copy round verifies more.
    if (T < 2 || T > 64 || (T > 32 && batch != 1)) {
        throw std::invalid_argument("mtp_prepare_next_round: T must be 2..32, or 33..64 at B=1");
    }
    if (proposal_drafts < 1 || proposal_drafts > 15) {
        throw std::invalid_argument("mtp_prepare_next_round: proposal drafts must be in [1,15]");
    }
    if (batch < 1) { throw std::invalid_argument("mtp_prepare_next_round: B must be positive"); }
    if (max_context <= 0) {
        throw std::invalid_argument("mtp_prepare_next_round: max_context must be positive");
    }
    require_matrix(verify_ids, DType::I32, T, batch, op, "verify_ids");
    require_vector(next_anchors, DType::I32, batch, op, "next_anchors");
    require_vector(accepted, DType::I32, batch, op, "accepted");
    require_vector(updated_frontiers, DType::I32, batch, op, "updated_frontiers");
    require_vector(remaining_budgets, DType::I32, batch, op, "remaining_budgets");
    require_vector(licensed_counts, DType::I32, batch, op, "licensed_counts");
    require_vector(rope_deltas, DType::I32, batch, op, "rope_deltas");
    require_matrix(alignment_ids, DType::I32, T, batch, op, "alignment_ids");
    require_vector(next_extents, DType::I32, batch, op, "next_extents");
    const std::int32_t steps = std::max(proposal_drafts - 1, 1);
    require_row_pitched_matrix(ar_positions, batch, steps, op, "ar_positions");
    require_row_pitched_matrix(ar_rope_positions, batch, steps, op, "ar_rope_positions");
    require_row_pitched_matrix(ar_valid_columns, batch, steps, op, "ar_valid_columns");
    if (ar_rope_positions.nb[1] != ar_positions.nb[1] ||
        ar_valid_columns.nb[1] != ar_positions.nb[1]) {
        throw std::invalid_argument(
            "mtp_prepare_next_round: AR outputs must share one step stride");
    }
    detail::mtp_prepare_next_round_launch(
        verify_ids, next_anchors, accepted, updated_frontiers, remaining_budgets, licensed_counts,
        rope_deltas, alignment_ids, next_extents, ar_positions, ar_rope_positions, ar_valid_columns,
        proposal_drafts, max_context, stream);
}

void mtp_prepare_follow(const Tensor& licensed, const Tensor& count, std::int32_t anchor,
                        std::int32_t position, std::int32_t rope_before, std::int32_t rope,
                        std::int32_t length, std::int32_t token_domain, MtpFollowOutputs& out,
                        cudaStream_t stream) {
    constexpr const char* op = "mtp_prepare_follow";
    const std::int32_t width = licensed.ne[0];
    const std::int32_t steps = out.step_positions.ne[0];
    if (width < 1 || width > 63 || steps < 1 || steps > 15) {
        throw std::invalid_argument("mtp_prepare_follow: T must be 1..63 and P 1..15");
    }
    if (position < 1 || token_domain < 1 || anchor < 0 || anchor >= token_domain) {
        throw std::invalid_argument("mtp_prepare_follow: invalid position, domain or anchor");
    }
    require_vector(licensed, DType::I32, width, op, "licensed");
    require_vector(count, DType::I32, 1, op, "count");
    require_vector(out.cell_ids, DType::I32, width + 1, op, "cell_ids");
    require_vector(out.cell_positions, DType::I32, width + 1, op, "cell_positions");
    require_vector(out.cell_rope, DType::I32, width + 1, op, "cell_rope");
    require_vector(out.column, DType::I32, 1, op, "column");
    require_vector(out.cells, DType::I32, 1, op, "cells");
    require_vector(out.step_ids, DType::I32, std::max(out.step_ids.ne[0], 1), op, "step_ids");
    require_vector(out.step_positions, DType::I32, steps, op, "step_positions");
    require_vector(out.step_rope, DType::I32, steps, op, "step_rope");
    if (out.step_keys.data != nullptr) {
        require_vector(out.step_keys, DType::I32, steps, op, "step_keys");
    }
    detail::mtp_prepare_follow_launch(licensed, count, anchor, position, rope_before, rope, length,
                                      token_domain, out, stream);
}

void mtp_continue_if(const Tensor& prefix, float log_floor, cudaGraphConditionalHandle handle,
                     cudaStream_t stream) {
    if (prefix.ne[0] < 1 || prefix.ne[0] > 15 || !std::isfinite(log_floor) || log_floor > 0) {
        throw std::invalid_argument(
            "mtp_continue_if requires 1..15 probabilities and a finite log floor <= 0");
    }
    require_vector(prefix, DType::FP32, prefix.ne[0], "mtp_continue_if", "prefix");
    detail::mtp_continue_if_launch(prefix, log_floor, handle, stream);
}

void take_columns(std::span<const ColumnTake> planes, const Tensor& column, cudaStream_t stream) {
    if (planes.empty() || planes.size() > 8) {
        throw std::invalid_argument("take_columns: 1 to 8 planes");
    }
    for (const ColumnTake& plane : planes) {
        const auto aligned = [](const void* p) {
            return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
        };
        if (!aligned(plane.from) || !aligned(plane.to) || plane.bytes == 0 ||
            plane.bytes % 16 != 0 || plane.bytes > 131072) {
            throw std::invalid_argument("take_columns: a plane's columns are 16-byte aligned and "
                                        "take a multiple of 16 bytes up to 128 KiB");
        }
    }
    require_vector(column, DType::I32, 1, "take_columns", "column");
    detail::take_columns_launch(planes, column, stream);
}

} // namespace ninfer::ops
