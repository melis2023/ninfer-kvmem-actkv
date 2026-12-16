#pragma once

// An owning device allocation (cudaMalloc) with its raw pointer exposed: Tensor and Weight are
// non-owning views over such buffers. Arena workspace is core/arena.h.

#include <cstddef>
#include <stdexcept>

namespace ninfer {

// CUDA refused a device allocation for want of device memory: a DeviceBuffer or DeviceArena, a
// physical piece of a virtual-memory region or pool (core/vmm.h), the device slots of a
// tensor-parallel exchange or a stage link, or a CUDA Graph's executable. The message names the
// failed call. An executor that counts its needs before it allocates refuses with a type derived
// from this one. The refusal leaves no error behind for later checks of the thread's last CUDA
// error, so a caller that chose what to allocate may free its attempt and allocate less.
class DeviceMemoryExhausted : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};


class DeviceBuffer {
public:
    DeviceBuffer() noexcept = default;
    explicit DeviceBuffer(std::size_t size_bytes);
    ~DeviceBuffer();

    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    void fill(int byte_value = 0);
    // Completes the upload before returning. Callers must first order any prior device
    // accesses to the destination range.
    void copy_from_host(const void* source, std::size_t count, std::size_t byte_offset = 0);
    void copy_to_host(void* destination, std::size_t count, std::size_t byte_offset = 0) const;

    // Raw access is intentional: Tensor and Weight are non-owning views.
    void* p           = nullptr;
    std::size_t bytes = 0;

private:
    void require_range(std::size_t byte_offset, std::size_t count, const char* operation) const;
};

} // namespace ninfer
