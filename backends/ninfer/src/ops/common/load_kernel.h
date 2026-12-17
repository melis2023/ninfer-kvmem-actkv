#pragma once

#include "core/device_launch.h"

namespace ninfer::ops {

// Loads a kernel, which would otherwise load at its first launch: a load waits for the device, and
// a graph on the device may itself wait for the host (an expert delivery).
template <class Kernel>
void load_kernel(Kernel* kernel) {
    cudaFuncAttributes attributes;
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
}

} // namespace ninfer::ops
