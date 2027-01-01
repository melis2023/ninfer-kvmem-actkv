#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <thread>
#include <vector>

namespace ninfer {

// One NVML reading of a CUDA device this process sees. A field NVML could not read stays empty
// rather than zero.
struct GpuReading {
    int device = 0; // CUDA ordinal
    std::optional<unsigned> utilization_percent;
    std::optional<unsigned> memory_utilization_percent;
    std::optional<unsigned> temperature_celsius;
    std::optional<unsigned> sm_clock_mhz;
    std::optional<unsigned> memory_clock_mhz;
    std::optional<unsigned> pcie_generation, pcie_width;
    std::optional<unsigned long long> clock_events;
    // NVML_CLOCKS_EVENT_REASON_SW_THERMAL_SLOWDOWN and HW_THERMAL_SLOWDOWN.
    [[nodiscard]] bool thermal_slowdown() const { return (clock_events.value_or(0) & 0x60) != 0; }
    std::optional<double> power_watts;
    std::optional<double> power_limit_watts; // Effective, including transient platform limits.
    std::optional<double> configured_limit_watts; // Management setting, if readable.
    std::optional<std::uint64_t> memory_used_bytes;
    std::optional<std::uint64_t> memory_total_bytes;
};

// Reads every CUDA device of this process through NVML, matched by PCI bus id, so
// CUDA_VISIBLE_DEVICES and CUDA's ordering hold. NVML starts on the first call and stays loaded.
// Empty when NVML or the CUDA runtime is unavailable. Safe to call from any thread; a reading takes
// a few NVML calls per device.
[[nodiscard]] std::vector<GpuReading> read_gpu_telemetry();

// Sampling is independent of request threads. The next Engine consumes a sustained change.
[[nodiscard]] bool consume_gpu_drift(int device);
[[nodiscard]] std::jthread watch_gpu_conditions(std::span<const int> devices);

} // namespace ninfer
