#pragma once

#include "core/qtype.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

// Bias-free NVFP4 linear with the FP32 accumulation order of the single-token GEMV.
// Contiguous BF16 [K,T] to FP32 [N,T], K in {4096,6656,19968}, N a multiple of
// 128. The weights have the standard NVFP4 code and scale planes. No workspace.
void nvfp4_decode_rows(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
