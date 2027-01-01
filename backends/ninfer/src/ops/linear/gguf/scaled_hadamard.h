#pragma once

#include "core/arena.h"
#include "core/matrix_basis.h"

#include <cuda_bf16.h>

namespace ninfer::ops::detail {

[[nodiscard]] std::size_t scaled_project_bytes(const Weight& w, int columns);

// Write N values per column into a possibly wider FP32 plane. Keep the transformed
// activations and decoded gains FP32 through the product, including prompt GEMMs.
void scaled_project(const Weight& w, ScaledHadamard scales, const __nv_bfloat16* x, int columns,
                    float* out, int stride, WorkspaceArena& workspace, cudaStream_t stream);

// The inverse order for a token table: diag(input) H times each gathered row. The main
// model consumes FP32 rows, the shared drafter consumes BF16 rows before normalization.
void scaled_embed(const Weight& table, ScaledHadamard scales, const std::int32_t* ids, int columns,
                  float* rows, __nv_bfloat16* draft_rows, cudaStream_t stream);

} // namespace ninfer::ops::detail
