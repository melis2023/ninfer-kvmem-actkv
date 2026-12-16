#pragma once

// The draft pass's LoRA product (tools/convert/solospec.py): an adapted layer's
// output gets `scale * B (A x)` beside its own product. A is [rank, in] and
// B is [out, rank], both BF16; the rank is small (at most 128 in the released
// SoloSpec adapter), so the intermediate is one narrow plane per token.

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

// y += scale * B (A x). x is BF16 [in, tokens], a BF16 [rank, in],
// b BF16 [out, rank], y FP32 [out, tokens] (added to, not overwritten), and
// z a caller-provided FP32 [rank, tokens] scratch.
void lora_apply(const Tensor& x, const Tensor& a, const Tensor& b, Tensor& y, Tensor& z,
                float scale, cudaStream_t stream);

} // namespace ninfer::ops
