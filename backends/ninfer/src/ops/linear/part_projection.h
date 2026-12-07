#pragma once

// ninfer::ops::detail - the projection of a PartProjectionWeights (ninfer/ops/weight_input.h) into
// its outputs, shared by the GDN and attention input projections.

#include "core/arena.h"
#include "core/graph_branch.h"
#include "core/tensor.h"
#include "ninfer/ops/weight_input.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::detail {

// Whether every part is a GGUF matrix (projected over one q8_1 activation by gguf_project), or
// every part a format Linear projects at any shape: BF16 or row-split Q4/Q5/Q6/Q8. Throws for a
// mix or another format.
[[nodiscard]] bool gguf_parts(const PartProjectionWeights& weights);

// Rows [row, row + n) of outputs[part.output] (each a BF16 [rows, T] matrix) take part's product.
// GGUF parts read `vector_input` where gguf_project takes it (its quantized_x): x's q8_1 vector
// activation, written by the op that produced x. `branches`, when given, holds for each output
// the graph branch its GGUF parts may run on (GgufProduct::branch), or null.
void project_parts(const Tensor& x, const PartProjectionWeights& weights,
                   std::span<Tensor* const> outputs, WorkspaceArena& workspace,
                   cudaStream_t stream, const void* vector_input = nullptr,
                   std::span<GraphBranch* const> branches = {});

[[nodiscard]] std::size_t project_parts_workspace_bytes(const PartProjectionWeights& weights,
                                                        std::int32_t min_tokens,
                                                        std::int32_t max_tokens);

} // namespace ninfer::ops::detail
