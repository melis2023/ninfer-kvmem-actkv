#include "core/gpu_telemetry.h"

#include "core/nvml_library.h"

#include <cuda_runtime_api.h>

#include <utility>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <mutex>

namespace ninfer {
namespace {

// NVML's stable C ABI (nvml.h): every entry point below exists since driver 450.
using NvmlReturn = int;
using NvmlDevice = void*;
struct NvmlUtilization {
    unsigned int gpu;
    unsigned int memory;
};
struct NvmlMemory {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};
// nvmlMemory_v2_t (driver 510 and newer): `used` leaves out the memory the driver reserves, as
// nvidia-smi reports it; the first form counts the reservation (about 450 MiB on an idle RTX 3090).
struct NvmlMemoryV2 {
    unsigned int version;
    unsigned long long total;
    unsigned long long reserved;
    unsigned long long free;
    unsigned long long used;
};
constexpr unsigned int kMemoryV2 = static_cast<unsigned int>(sizeof(NvmlMemoryV2)) | (2U << 24U);
using InitFn        = NvmlReturn (*)();
using ByPciFn       = NvmlReturn (*)(const char*, NvmlDevice*);
using UtilizationFn = NvmlReturn (*)(NvmlDevice, NvmlUtilization*);
using MemoryFn      = NvmlReturn (*)(NvmlDevice, NvmlMemory*);
using MemoryV2Fn    = NvmlReturn (*)(NvmlDevice, NvmlMemoryV2*);
using TemperatureFn = NvmlReturn (*)(NvmlDevice, int, unsigned int*);
using UnsignedFn    = NvmlReturn (*)(NvmlDevice, unsigned int*);
using EventsFn      = NvmlReturn (*)(NvmlDevice, unsigned long long*);
using ClockFn       = NvmlReturn (*)(NvmlDevice, int, unsigned int*);
constexpr NvmlReturn kSuccess       = 0;
constexpr int kTemperatureGpu       = 0; // NVML_TEMPERATURE_GPU
constexpr int kClockSm              = 1; // NVML_CLOCK_SM
constexpr int kClockMemory          = 2; // NVML_CLOCK_MEM

class Sampler {
public:
    static const Sampler& instance() {
        static const Sampler sampler;
        return sampler;
    }

    [[nodiscard]] std::vector<GpuReading> read() const {
        std::vector<GpuReading> out;
        out.reserve(devices_.size());
        for (const auto& [ordinal, handle] : devices_) {
            GpuReading r;
            r.device = ordinal;
            NvmlUtilization rates{};
            if (utilization_ != nullptr && utilization_(handle, &rates) == kSuccess) {
                r.utilization_percent        = rates.gpu;
                r.memory_utilization_percent = rates.memory;
            }
            NvmlMemoryV2 memory2{.version = kMemoryV2};
            NvmlMemory memory{};
            if (memory_v2_ != nullptr && memory_v2_(handle, &memory2) == kSuccess) {
                r.memory_used_bytes  = memory2.used;
                r.memory_total_bytes = memory2.total;
            } else if (memory_ != nullptr && memory_(handle, &memory) == kSuccess) {
                r.memory_used_bytes  = memory.used;
                r.memory_total_bytes = memory.total;
            }
            unsigned int value = 0;
            if (temperature_ != nullptr && temperature_(handle, kTemperatureGpu, &value) == kSuccess) {
                r.temperature_celsius = value;
            }
            if (power_ != nullptr && power_(handle, &value) == kSuccess) { r.power_watts = value * 1e-3; }
            if (power_limit_ != nullptr && power_limit_(handle, &value) == kSuccess) {
                r.power_limit_watts = value * 1e-3;
            }
            if (configured_ && configured_(handle, &value) == kSuccess && value) {
                r.configured_limit_watts = value * 1e-3;
            }
            if (clock_ != nullptr && clock_(handle, kClockSm, &value) == kSuccess) { r.sm_clock_mhz = value; }
            if (clock_ != nullptr && clock_(handle, kClockMemory, &value) == kSuccess) {
                r.memory_clock_mhz = value;
            }
            if (generation_ && generation_(handle, &value) == kSuccess) { r.pcie_generation = value; }
            if (width_ && width_(handle, &value) == kSuccess) { r.pcie_width = value; }
            unsigned long long events{};
            if (events_ && events_(handle, &events) == kSuccess) { r.clock_events = events; }
            out.push_back(r);
        }
        return out;
    }

private:
    // NVML stays loaded for the process: a reading is a few calls, and nvmlShutdown at exit would
    // race the HTTP threads that still read.
    Sampler() {
        void* library = open_nvml_library();
        const auto init = reinterpret_cast<InitFn>(nvml_symbol(library, "nvmlInit_v2"));
        const auto by_pci =
            reinterpret_cast<ByPciFn>(nvml_symbol(library, "nvmlDeviceGetHandleByPciBusId_v2"));
        if (init == nullptr || by_pci == nullptr || init() != kSuccess) {
            close_nvml_library(library);
            return;
        }
        utilization_ = reinterpret_cast<UtilizationFn>(
            nvml_symbol(library, "nvmlDeviceGetUtilizationRates"));
        memory_      = reinterpret_cast<MemoryFn>(nvml_symbol(library, "nvmlDeviceGetMemoryInfo"));
        memory_v2_ = reinterpret_cast<MemoryV2Fn>(nvml_symbol(library, "nvmlDeviceGetMemoryInfo_v2"));
        temperature_ = reinterpret_cast<TemperatureFn>(nvml_symbol(library, "nvmlDeviceGetTemperature"));
        power_       = reinterpret_cast<UnsignedFn>(nvml_symbol(library, "nvmlDeviceGetPowerUsage"));
        configured_ = reinterpret_cast<UnsignedFn>(
            nvml_symbol(library, "nvmlDeviceGetPowerManagementLimit"));
        power_limit_ = reinterpret_cast<UnsignedFn>(
            nvml_symbol(library, "nvmlDeviceGetEnforcedPowerLimit"));
        clock_       = reinterpret_cast<ClockFn>(nvml_symbol(library, "nvmlDeviceGetClockInfo"));
        generation_ = reinterpret_cast<UnsignedFn>(nvml_symbol(library, "nvmlDeviceGetCurrPcieLinkGeneration"));
        width_ = reinterpret_cast<UnsignedFn>(nvml_symbol(library, "nvmlDeviceGetCurrPcieLinkWidth"));
        events_ = reinterpret_cast<EventsFn>(nvml_symbol(library, "nvmlDeviceGetCurrentClocksEventReasons"));
        if (!events_) {
            events_ = reinterpret_cast<EventsFn>(nvml_symbol(library, "nvmlDeviceGetCurrentClocksThrottleReasons"));
        }
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        for (int ordinal = 0; ordinal < count; ++ordinal) {
            char bus[32] = {};
            NvmlDevice handle = nullptr;
            if (cudaDeviceGetPCIBusId(bus, static_cast<int>(sizeof(bus)), ordinal) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
            if (by_pci(bus, &handle) == kSuccess) { devices_.emplace_back(ordinal, handle); }
        }
    }

    std::vector<std::pair<int, NvmlDevice>> devices_;
    UtilizationFn utilization_ = nullptr;
    MemoryFn memory_           = nullptr;
    MemoryV2Fn memory_v2_      = nullptr;
    TemperatureFn temperature_ = nullptr;
    UnsignedFn power_          = nullptr;
    UnsignedFn power_limit_ = nullptr, configured_ = nullptr;
    UnsignedFn generation_{}, width_{};
    EventsFn events_{};
    ClockFn clock_             = nullptr;
};

std::array<std::atomic_bool, 64> drift{};

} // namespace

std::vector<GpuReading> read_gpu_telemetry() { return Sampler::instance().read(); }

bool consume_gpu_drift(int device) {
    return device >= 0 && std::size_t(device) < drift.size() && drift[device].exchange(false);
}

std::jthread watch_gpu_conditions(std::span<const int> devices) {
    auto baseline = read_gpu_telemetry();
    std::erase_if(baseline, [&](const auto& r) {
        return std::ranges::find(devices, r.device) == devices.end() ||
               r.device < 0 || std::size_t(r.device) >= drift.size();
    });
    if (baseline.empty()) { return {}; }
    return std::jthread([baseline = std::move(baseline)](std::stop_token stop) mutable {
        std::array<unsigned, 64> consecutive{};
        std::condition_variable_any changed;
        std::mutex mutex;
        std::unique_lock lock(mutex);
        while (!stop.stop_requested()) {
            changed.wait_for(lock, stop, std::chrono::seconds(5), [] { return false; });
            if (stop.stop_requested()) { break; }
            const auto samples = read_gpu_telemetry();
            for (auto& base : baseline) {
                const auto it = std::ranges::find(samples, base.device, &GpuReading::device);
                if (it == samples.end()) { continue; }
                const auto limit = base.configured_limit_watts.value_or(0);
                const auto watts = it->configured_limit_watts.value_or(0);
                const bool capped = watts && limit && std::abs(watts - limit) > 0.12 * std::max(watts, limit);
                auto& n = consecutive[base.device];
                n = capped || it->thermal_slowdown() ? n + 1 : 0;
                if (n == 3) {
                    drift[base.device].store(true);
                    base = *it;
                }
            }
        }
    });
}

} // namespace ninfer
