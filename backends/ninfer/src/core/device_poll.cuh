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

// A kernel's wait for a word the host writes. A process that is killed inside the wait never writes
// it, and under WDDM the driver then keeps the card busy, with the process's memory, until the
// machine restarts. pause() therefore traps the context once the wait has lasted `limit_ns`
// (host_answer_limit_ns(), core/device_wait.h; 0: never), so nothing after it on the stream runs.
class HostAnswerWait {
public:
    __device__ explicit HostAnswerWait(std::uint64_t limit_ns) : limit_ns_(limit_ns) {}

    __device__ __forceinline__ void pause(unsigned nanoseconds) {
        device_poll_pause(nanoseconds);
        // The clock is read only by a wait that has polled for a while.
        if (limit_ns_ == 0 || (++polls_ & 1023U) != 0) { return; }
        std::uint64_t now = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (begun_ == 0) {
            begun_ = now;
        } else if (now - begun_ > limit_ns_) {
            __trap();
        }
    }

private:
    std::uint64_t limit_ns_;
    std::uint64_t begun_ = 0;
    std::uint32_t polls_ = 0;
};

} // namespace ninfer::core
