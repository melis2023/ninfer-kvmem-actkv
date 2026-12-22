#pragma once

// What a kernel launch needs from the device layer: the CUDA error check, the dynamic shared memory
// limit and the launch facts Ops receive. core/device.h, which owns the device contexts, includes
// this header; a translation unit that only launches kernels includes this one, so an edit of the
// context types does not recompile it.

#include "device_shared_memory.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer {

void cuda_check(cudaError_t err, const char* expr, const char* file, int line);

#define CUDA_CHECK(expr) ::ninfer::cuda_check((expr), #expr, __FILE__, __LINE__)

// Non-owning execution facts passed to Ops whose launch policy depends on physical device
// capacity. DeviceContext remains the owner and authoritative source of both values.
struct DeviceExecutionView {
    cudaStream_t stream               = nullptr;
    std::int32_t multiprocessor_count = 0;
};

} // namespace ninfer
