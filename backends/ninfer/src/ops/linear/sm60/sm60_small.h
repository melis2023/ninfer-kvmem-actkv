#pragma once

// Small-T products on sm_60 and sm_61 (Pascal): every dense weight format (sm70_dequantize.h)
// times up to the wide route's gate of columns, on pure FP32 SIMT without Volta tensor cores or
// FP16 activation saturation. Dispatched by sm70_small.cu when current_device_pascal().

#include "core/tensor.h"
#include "core/weight.h"
#include "ops/linear/sm70/sm70_project.h"

#include <cuda_runtime.h>

#include <span>

namespace ninfer::ops::detail::sm60 {

void small_project(const sm70::Activation& x, const Weight& w,
                   std::span<const sm70::Destination> destinations, cudaStream_t stream);

void small_swiglu(const sm70::Activation& x, const Weight& gate, const Weight* up, Tensor& out,
                  cudaStream_t stream);

} // namespace ninfer::ops::detail::sm60
