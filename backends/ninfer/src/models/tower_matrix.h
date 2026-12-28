#pragma once

// The matrices of a vision tower whose blocks pass from pinned host memory through a window of
// device slots: BF16 values, rows of ggml blocks or STQ rows, as Weight describes them.

#include "core/arena.h"
#include "core/weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace ninfer::models {

// Bytes that the rows of `w` take in a slot: of an STQ matrix its tiles and then its norms.
[[nodiscard]] std::size_t staged_bytes(const Weight& w);
// `w` with its rows at `slot`.
[[nodiscard]] Weight staged(const Weight& w, void* slot);
// Copies the rows of `w` to `slot` on `copy`.
void stage(const Weight& w, void* slot, cudaStream_t copy);

// out FP32 [tokens][stride] = the rows of an STQ matrix x for BF16 rows x [tokens][w.k], whose
// workspace is stq_product_bytes: the format's own product.
void stq_product(const __nv_bfloat16* x, int tokens, const Weight& w, float* out, int stride,
                 WorkspaceArena& workspace, cudaStream_t stream);
[[nodiscard]] std::size_t stq_product_bytes(const Weight& w, std::size_t tokens);

} // namespace ninfer::models
