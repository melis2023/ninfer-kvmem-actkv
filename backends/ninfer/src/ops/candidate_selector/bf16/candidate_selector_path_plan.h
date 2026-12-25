#pragma once
#include "core/tensor.h"
#include "core/layout.h"
#include "core/arena.h"
#include "ninfer/ops/sampling.h"
#include <cuda_runtime.h>

namespace ninfer::ops::detail {
enum class SelectorRoute { Direct, Lattice };

struct SelectorWorkspace {
    Tensor edges;
};

// A codebook row's format: BF16 values, ggml Q4_0 blocks (18 bytes a block), or Q8_0 (34).
inline constexpr int kCodebookBf16 = 0, kCodebookQ4 = 1, kCodebookQ8 = 2;

// The two codebooks' rows: BF16, or ggml Q4_0 / Q8_0 rows of 256 values in 8 blocks.
struct SelectorCodebooks {
    const void* predecessor = nullptr;
    const void* successor   = nullptr;
    std::size_t bytes       = 0; // each codebook's
    int format              = kCodebookBf16;
    // Optional BF16 draft-vocabulary shortlist: device rows [256, S] of the listed tokens and the
    // device I32 [V] map from a token to its shortlist row (-1: the token's row of the whole table).
    const void* predecessor_short   = nullptr;
    const void* successor_short     = nullptr;
    const std::int32_t* token_to_row = nullptr;
    std::size_t shortlist_bytes      = 0; // each shortlist table's
    std::size_t token_to_row_bytes   = 0;
};

SelectorRoute candidate_selector_path_route(int steps, int batch);
const char* candidate_selector_path_route_name(int steps, int batch);
const char* selector_route_name(SelectorRoute route);

template <class Allocator>
SelectorWorkspace allocate_selector_workspace(Allocator& allocator, SelectorRoute route, int steps,
                                              int batch) {
    SelectorWorkspace out;
    if (route == SelectorRoute::Lattice)
        out.edges = allocator.alloc(DType::FP32, {16, 16, steps, batch}, 256);
    return out;
}

void candidate_selector_path_dispatch(const Tensor& candidate_ids, const Tensor& unary_scores,
                                      const Tensor& projected_hidden, const Tensor& anchors,
                                      const SelectorCodebooks& codebooks,
                                      const Tensor& base_positions, const SamplingConfig* configs,
                                      Tensor& drafts, Tensor& proposal_q, float* confidence,
                                      float edge_softcap, bool coupled, WorkspaceArena& workspace,
                                      cudaStream_t stream, const Tensor* edges);
} // namespace ninfer::ops::detail
