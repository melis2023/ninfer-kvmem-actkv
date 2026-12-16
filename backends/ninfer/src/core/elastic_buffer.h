#pragma once

// A device buffer whose backing may follow what its owner has reached: owned whole (DeviceBuffer),
// or a growable region (core/growable_region.h) at one address for its lifetime, which startup
// backs whole, so that everything sized beside it sees the memory it can take, and which its owner
// later trims and extends.

#include "core/device_buffer.h"
#include "core/growable_region.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>

namespace ninfer {

class ElasticBuffer {
public:
    ElasticBuffer() noexcept = default;

    explicit ElasticBuffer(std::size_t size) : bytes(size), whole_(size) { p = whole_.p; }

    // Backed whole from a region on `device`, which is the bound device.
    ElasticBuffer(std::size_t size, int device) : bytes(size), region_(size, {.device = device}) {
        if (!region_.map(0, size)) {
            throw DeviceMemoryExhausted("a growable region of " + std::to_string(size >> 20U) +
                                        " MiB does not fit the device");
        }
        p = region_.data();
    }

    // Moved like the allocation it holds.
    ElasticBuffer(ElasticBuffer&& other) noexcept { *this = std::move(other); }

    ElasticBuffer& operator=(ElasticBuffer&& other) noexcept {
        whole_  = std::move(other.whole_);
        region_ = std::move(other.region_);
        p       = std::exchange(other.p, nullptr);
        bytes   = std::exchange(other.bytes, 0);
        return *this;
    }

    [[nodiscard]] bool elastic() const noexcept { return bool(region_); }

    [[nodiscard]] GrowableRegion& region() noexcept { return region_; }

    [[nodiscard]] const GrowableRegion& region() const noexcept { return region_; }

    // Bytes from the start that are backed, where the owner backs a prefix.
    [[nodiscard]] std::size_t prefix_bytes() const noexcept {
        return elastic() ? std::min(bytes, region_.mapped_bytes()) : bytes;
    }

    void* p           = nullptr;
    std::size_t bytes = 0;

private:
    DeviceBuffer whole_;
    GrowableRegion region_;
};

} // namespace ninfer
