#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Elementwise residual update:
 *
 *   ideal[i] = x[i] + y[i].
 *
 * `y` and `x` are non-overlapping, same-shaped contiguous tensors, both BF16 or both FP32, or an
 * FP32 y and a BF16 x, which takes the FP32 sum rounded once. The Op updates all of x
 * in place and leaves y unchanged. The oracle evaluates `ideal` in FP64 from the represented
 * inputs. The updated x is promoted and compared directly with that result; output storage
 * rounding belongs to the Op's numerical criterion, not the oracle. Private kernel arithmetic is
 * implementation-defined. The Op uses no workspace or other persistent state.
 */
void residual_add(const Tensor& y, Tensor& x, cudaStream_t stream);

} // namespace ninfer::ops
