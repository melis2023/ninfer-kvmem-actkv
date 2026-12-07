#pragma once

// ninfer::ops::detail - private launch prototype for rmsnorm.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// A non-null z gates the output with SiLU(z), or with sigmoid(z) when sigmoid_gate is set. A
// non-null vector_input also receives out as the GGUF vector products' q8 activation of
// [vector_k, out.numel() / vector_k] columns (ops::rmsnorm_quantize), in the transposed form when
// `transposed` is set, where rmsnorm_q8_route admits the rows.
void rmsnorm_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                    const Tensor* z, bool sigmoid_gate, Tensor& out, cudaStream_t stream,
                    void* vector_input = nullptr, std::int32_t vector_k = 0,
                    bool transposed = false);

// Whether aligned BF16 rows of D values (with that epilogue) take a route that writes the q8 form.
[[nodiscard]] bool rmsnorm_q8_route(std::int32_t d, bool unit_offset, bool gated);

} // namespace ninfer::ops::detail
