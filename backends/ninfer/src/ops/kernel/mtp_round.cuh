#pragma once

// Implements: include/ninfer/ops/mtp_round.h
// Match: request-major K=1..31 verification (up to 63 at B=1) and P=1..15 next proposals.

#include "core/pdl_arch.cuh"

#include <cstdint>

namespace ninfer::ops {

__global__ void mtp_prepare_next_round_kernel(
    const std::int32_t* verify_ids, const std::int32_t* next_anchors, const std::int32_t* accepted,
    const std::int32_t* updated_frontiers, const std::int32_t* remaining_budgets,
    const std::int32_t* licensed_counts, const std::int32_t* rope_deltas,
    std::int32_t* alignment_ids, std::int32_t* next_extents, std::int32_t* ar_positions,
    std::int32_t* ar_rope_positions, std::int32_t* ar_valid_columns, std::int32_t k,
    std::int32_t proposal_k, std::int32_t ar_step_stride, std::int32_t max_context) {
    const int row = static_cast<int>(blockIdx.y);
    const int T   = k + 1;
    int a         = accepted[row];
    a             = a < 0 ? 0 : (a > k ? k : a);
    for (int j = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; j < T;
         j += blockDim.x * gridDim.x) {
        alignment_ids[row * T + j] = j < a ? verify_ids[row * T + j + 1] : next_anchors[row];
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int licensed       = licensed_counts[row];
        const int remaining      = remaining_budgets[row] - licensed;
        const int budget_extent  = remaining > 1 ? remaining - 1 : 0;
        const int context_extent = max_context - updated_frontiers[row] - 1;
        int next                 = budget_extent < context_extent ? budget_extent : context_extent;
        next                     = next < 0 ? 0 : (next > proposal_k ? proposal_k : next);
        next_extents[row]        = next;
        const int steps          = proposal_k > 1 ? proposal_k - 1 : 1;
        for (int s = 0; s < steps; ++s) {
            const int offset          = s * ar_step_stride + row;
            const int position        = updated_frontiers[row] + s;
            ar_positions[offset]      = position;
            ar_rope_positions[offset] = position + rope_deltas[row];
            ar_valid_columns[offset]  = s + 1 < next ? 1 : 0;
        }
    }
}

// One thread an output element.
struct MtpFollowAccess {
    const std::int32_t* licensed;
    const std::int32_t* count;
    std::int32_t* cell_ids;
    std::int32_t* cell_positions;
    std::int32_t* cell_rope;
    std::int32_t* column;
    std::int32_t* cells;
    std::int32_t* step_ids;
    std::int32_t* step_positions;
    std::int32_t* step_rope;
    std::int32_t* step_keys;
    std::int32_t width, steps, anchor, position, rope_before, rope, length, domain;
};

__global__ void mtp_prepare_follow_kernel(const MtpFollowAccess a) {
    const int i      = threadIdx.x;
    int run          = a.count[0];
    run              = run < 1 ? 1 : (run > a.width ? a.width : run);
    const auto token = [&](int at) {
        const std::int32_t y = a.licensed[at - 1];
        return y >= 0 && y < a.domain ? y : 0;
    };
    if (i <= a.width) {
        a.cell_ids[i]       = i == 0 ? a.anchor : (i <= run ? token(i) : 0);
        a.cell_positions[i] = a.position - 1 + i;
        a.cell_rope[i]      = i == 0 ? a.rope_before : a.rope + i - 1;
    }
    if (i == 0) {
        a.column[0]   = run;
        a.cells[0]    = run + 1;
        a.step_ids[0] = token(run);
    }
    if (i < a.steps) {
        a.step_positions[i] = a.position + run - 1 + i;
        a.step_rope[i]      = a.rope + run - 1 + i;
        if (a.step_keys != nullptr) { a.step_keys[i] = a.length + run + i + 1; }
    }
}

// CTA x copies 4 KiB of a plane's column; y is the plane.
inline constexpr int kTakePlanes  = 8;
inline constexpr int kTakeThreads = 256;

struct TakeColumnsAccess {
    const uint4* from[kTakePlanes];
    uint4* to[kTakePlanes];
    std::int32_t words[kTakePlanes];
};

__global__ void take_columns_kernel(const TakeColumnsAccess a, const std::int32_t* column) {
    pdl::arch_enter_glue();
    const int plane = blockIdx.y;
    const int words = a.words[plane];
    const int at    = static_cast<int>(blockIdx.x) * kTakeThreads + threadIdx.x;
    if (at >= words) { return; }
    const uint4* from = pdl::arch_coherent(a.from[plane]);
    a.to[plane][at]   = from[static_cast<std::int64_t>(*pdl::arch_coherent(column)) * words + at];
}

__global__ void continue_draft_kernel(const float* logprobs, std::int32_t count, float floor,
                                      cudaGraphConditionalHandle handle) {
    // After the first low confidence, later cells can still hold a previous round's values.
    for (std::int32_t i = 0; i < count; ++i) {
        const float p = logprobs[i];
        if (!isfinite(p) || p <= floor) {
            cudaGraphSetConditional(handle, 0);
            return;
        }
    }
    cudaGraphSetConditional(handle, 1);
}

} // namespace ninfer::ops
