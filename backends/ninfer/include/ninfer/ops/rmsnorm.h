#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstdint>

namespace ninfer::ops {

/**
 * Applies RMSNorm over the fastest dimension D=ne[0]. For each logical row r:
 *
 *   inv_r    = 1 / sqrt((1/D) * sum_d x[d,r]^2 + eps)
 *   gain[d]  = unit_offset ? 1 + weight[d] : weight[d]
 *   ideal[d,r] = x[d,r] * inv_r * gain[d].
 *
 * `x` and `out` are same-shaped contiguous tensors of the same dtype, BF16 or FP32;
 * weight is contiguous BF16 or FP32 [D], and
 * eps is positive and finite. Input, weight, and output must not overlap. The oracle evaluates
 * `ideal` naively in FP64 from the represented inputs. The output is promoted and compared
 * directly with that result; output storage rounding belongs to the Op's numerical criterion, not
 * the oracle. Kernel reduction, staging, and accumulator precision are implementation choices.
 * There is no workspace or persistent state side effect.
 */
void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             cudaStream_t stream);

/**
 * rmsnorm, or gated_rmsnorm (SiLU gate) when `z` is given, whose BF16 output also lands in
 * `vector_input` as the GGUF vector products' q8_1 activation of `out` read as [k, out.numel() / k]
 * columns (gguf::vector_activation_bytes(k, columns) bytes, 16-byte aligned): byte for byte what
 * gguf::quantize_vector_activation writes from the stored `out`, so a product reading it computes
 * what it computes from `out`; `transposed` writes PTQ1_0's transposed form (k a multiple of 128),
 * as ops::gguf_vector_input names the form a product reads. `out` is the same as rmsnorm's. Only
 * BF16 rows that rmsnorm_quantize_supported admits (by the norm's `weight`, D = weight.ne[0]) take
 * it; k is a multiple of 32 and of D.
 */
[[nodiscard]] bool rmsnorm_quantize_supported(const Tensor& weight, bool unit_offset, bool gated);
void rmsnorm_quantize(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                      const Tensor* z, Tensor& out, void* vector_input, std::int32_t k,
                      cudaStream_t stream, bool transposed = false);

} // namespace ninfer::ops
