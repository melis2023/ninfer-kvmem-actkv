#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>

namespace ninfer {
struct GpuReading;

// Zero means unavailable. Rates are effective tera-operations/s (two per multiply-add)
// and payload GB/s, not peak specifications. A D2D copy reads and writes its payload.
struct DeviceRates {
    double simt = 0, half = 0, mixed = 0, bf16 = 0, int8 = 0, fp8 = 0;
    double d2d = 0, h2d = 0, d2h = 0;
    double spread = 0;
    int image = 0;
    std::size_t free_bytes = 0;
};

// On the bound device, before model allocation or capture. No pinned memory for device-only work.
[[nodiscard]] DeviceRates probe_device_rates(
    bool host_transfers, std::chrono::milliseconds load = {}, GpuReading* during_load = nullptr);

} // namespace ninfer
