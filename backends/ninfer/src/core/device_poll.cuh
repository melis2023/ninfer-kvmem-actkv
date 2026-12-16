#pragma once

// Architecture-safe short device poll backoff. __nanosleep requires sm_70 or newer; Pascal (sm_60,
// sm_61) spaces out host/bus polls with the hardware %globaltimer counter instead.

#include <cstdint>

namespace ninfer::core {

__device__ __forceinline__ void device_poll_pause(unsigned nanoseconds) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(nanoseconds);
#elif defined(__CUDA_ARCH__)
    std::uint64_t start = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    std::uint64_t now = start;
    while (now - start < static_cast<std::uint64_t>(nanoseconds)) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    }
#else
    (void)nanoseconds;
#endif
}

} // namespace ninfer::core
