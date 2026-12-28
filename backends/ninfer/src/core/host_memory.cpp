#include "core/host_memory.h"

#include "core/device.h"

#include <algorithm>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>

#include <cstring>
#endif

#if defined(__linux__)
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cstring>
#endif

namespace ninfer {
namespace {

std::optional<std::uint64_t> read_u64_file(const std::filesystem::path& path) {
    std::ifstream file(path);
    std::string text;
    if (!file || !(file >> text) || text == "max") { return std::nullopt; }
    try {
        return std::stoull(text);
    } catch (...) { return std::nullopt; }
}

// File-backed page cache charged to a cgroup (active and inactive lists) is reclaimable, so it does
// not count against what remains: pages read more than once, such as an artifact just loaded, sit
// on the active list.
std::uint64_t reclaimable_file_bytes(const std::filesystem::path& path, const char* active_key,
                                     const char* inactive_key) {
    std::ifstream file(path);
    std::string name;
    std::uint64_t value = 0;
    std::uint64_t total = 0;
    while (file >> name >> value) {
        if (name == active_key || name == inactive_key) { total += value; }
    }
    return total;
}

enum class CgroupMeasure { Remaining, Limit };

// One cgroup directory's limit, or its limit less its non-reclaimable use. Empty when the directory
// sets no limit (or does not exist), which leaves the decision to its ancestors.
std::optional<std::uint64_t> measure_under(const std::filesystem::path& dir, bool v2,
                                           CgroupMeasure measure) {
    const auto limit = read_u64_file(dir / (v2 ? "memory.max" : "memory.limit_in_bytes"));
    // cgroup v1 reports "no limit" as a value near the top of the page-aligned 63-bit range.
    if (!limit || (!v2 && *limit >= (1ULL << 60))) { return std::nullopt; }
    if (measure == CgroupMeasure::Limit) { return limit; }
    const auto used = read_u64_file(dir / (v2 ? "memory.current" : "memory.usage_in_bytes"));
    if (!used) { return std::nullopt; }
    const std::uint64_t reclaimable = reclaimable_file_bytes(
        dir / "memory.stat", v2 ? "active_file" : "total_active_file",
        v2 ? "inactive_file" : "total_inactive_file");
    const std::uint64_t charged = *used > reclaimable ? *used - reclaimable : 0;
    return *limit > charged ? *limit - charged : 0;
}

std::vector<std::string> path_components(std::string path) {
    if (const auto deleted = path.find(" (deleted)"); deleted != std::string::npos) {
        path.erase(deleted);
    }
    std::vector<std::string> parts;
    std::string part;
    std::istringstream stream(path);
    while (std::getline(stream, part, '/')) {
        if (!part.empty()) { parts.push_back(part); }
    }
    return parts;
}

// The tightest value over `base/<path>` and every ancestor up to `base`.
std::optional<std::uint64_t> tightest(const std::filesystem::path& base,
                                      const std::vector<std::string>& parts, bool v2,
                                      CgroupMeasure measure) {
    std::optional<std::uint64_t> best;
    for (std::size_t depth = parts.size() + 1; depth-- > 0;) {
        std::filesystem::path dir = base;
        for (std::size_t index = 0; index < depth; ++index) { dir /= parts[index]; }
        if (const auto value = measure_under(dir, v2, measure)) {
            best = best ? std::min(*best, *value) : *value;
        }
    }
    return best;
}

std::optional<std::uint64_t> cgroup_tightest(const std::filesystem::path& cgroup_root,
                                             std::string_view proc_self_cgroup,
                                             CgroupMeasure measure) {
    std::optional<std::uint64_t> best;
    const auto take = [&](std::optional<std::uint64_t> value) {
        if (value) { best = best ? std::min(*best, *value) : *value; }
    };
    std::istringstream lines{std::string(proc_self_cgroup)};
    std::string line;
    while (std::getline(lines, line)) {
        // "<hierarchy>:<controllers>:<path>"; the path may itself contain colons.
        const std::size_t first  = line.find(':');
        const std::size_t second = first == std::string::npos ? first : line.find(':', first + 1);
        if (second == std::string::npos) { continue; }
        const std::string controllers        = line.substr(first + 1, second - first - 1);
        const std::vector<std::string> parts = path_components(line.substr(second + 1));
        if (line.compare(0, first, "0") == 0 && controllers.empty()) {
            take(tightest(cgroup_root, parts, true, measure));
        } else if ((',' + controllers + ',').find(",memory,") != std::string::npos) {
            take(tightest(cgroup_root / "memory", parts, false, measure));
        }
    }
    return best;
}

#if defined(__linux__)
std::optional<std::uint64_t> meminfo_bytes(std::string_view wanted) {
    std::ifstream file("/proc/meminfo");
    std::string key;
    std::uint64_t kib = 0;
    std::string unit;
    while (file >> key >> kib) {
        std::getline(file, unit);
        if (key == wanted) { return kib * 1024ULL; }
    }
    return std::nullopt;
}

std::string proc_self_cgroup() {
    std::ifstream self("/proc/self/cgroup");
    std::ostringstream text;
    text << self.rdbuf();
    return text.str();
}

// WSL2's /dev/dxg answers the D3DKMT calls DXGI makes on Windows. The layouts and request codes
// are those of include/uapi/misc/d3dkmthk.h in Microsoft's WSL2-Linux-Kernel, unchanged from 5.10
// to 6.18.
struct DxgAdapterInfo {           // d3dkmt_adapterinfo
    std::uint32_t adapter;        // d3dkmthandle
    std::uint32_t luid[2];        // winluid: LowPart, HighPart
    std::uint32_t sources;
    std::uint32_t move_regions_preferred;
};
struct DxgEnumAdapters3 {         // d3dkmt_enumadapters3
    std::uint64_t filter;
    std::uint32_t count;
    std::uint32_t reserved;
    std::uint64_t adapters;       // DxgAdapterInfo[count]
};
struct DxgQueryVideoMemoryInfo {  // d3dkmt_queryvideomemoryinfo
    std::uint64_t process;        // 0: this process
    std::uint32_t adapter;
    std::uint32_t segment_group;
    std::uint64_t budget;
    std::uint64_t current_usage;
    std::uint64_t current_reservation;
    std::uint64_t available_for_reservation;
    std::uint32_t physical_adapter_index;
};
static_assert(sizeof(DxgAdapterInfo) == 20 && sizeof(DxgEnumAdapters3) == 24 &&
                  sizeof(DxgQueryVideoMemoryInfo) == 56,
              "d3dkmthk.h layouts");
constexpr unsigned long kDxgEnumAdapters3        = _IOWR(0x47, 0x3e, DxgEnumAdapters3);
constexpr unsigned long kDxgQueryVideoMemoryInfo = _IOWR(0x47, 0x0a, DxgQueryVideoMemoryInfo);
constexpr std::uint64_t kDxgIncludeComputeOnly   = 1;
constexpr std::uint32_t kDxgSegmentGroupLocal    = 0;
constexpr std::uint32_t kDxgSegmentGroupNonLocal = 1;

struct DxgSegmentUsage {
    std::uint64_t usage  = 0;
    std::uint64_t budget = 0;
};

// The adapters of WSL2's /dev/dxg, opened by the first question that finds them and for the
// process's life: beside queued work on the device closing one can wait for seconds (up to 9.7 on
// an RTX 5080).
struct DxgAdapters {
    int dxg = -1;
    std::vector<DxgAdapterInfo> list;
};

DxgAdapters dxg_adapters() {
    static std::mutex mutex;
    static DxgAdapters adapters;
    std::lock_guard lock(mutex);
    if (!adapters.list.empty()) { return adapters; }
    if (adapters.dxg < 0) { adapters.dxg = ::open("/dev/dxg", O_RDWR | O_CLOEXEC); }
    if (adapters.dxg < 0) { return adapters; }
    std::vector<DxgAdapterInfo> found(64);
    DxgEnumAdapters3 list{.filter   = kDxgIncludeComputeOnly,
                          .count    = static_cast<std::uint32_t>(found.size()),
                          .reserved = 0,
                          .adapters = reinterpret_cast<std::uintptr_t>(found.data())};
    if (::ioctl(adapters.dxg, kDxgEnumAdapters3, &list) >= 0) {
        found.resize(std::min<std::size_t>(list.count, found.size()));
        adapters.list = std::move(found);
    }
    return adapters;
}

// Queries one WDDM memory segment group (local VRAM or non-local shared memory) through WSL2's
// /dev/dxg for the adapter matching `luid`. When `fallback_tightest` is true and no adapter matches
// `luid`, returns the tightest remaining budget among all adapters.
std::optional<DxgSegmentUsage> wsl_segment_usage(const void* luid, std::uint32_t segment_group,
                                                 bool fallback_tightest) {
    const DxgAdapters adapters = dxg_adapters();
    std::optional<DxgSegmentUsage> matched, tightest_adapter;
    for (const DxgAdapterInfo& adapter : adapters.list) {
        DxgQueryVideoMemoryInfo info{};
        info.adapter       = adapter.adapter;
        info.segment_group = segment_group;
        if (::ioctl(adapters.dxg, kDxgQueryVideoMemoryInfo, &info) < 0 || info.budget == 0) {
            continue;
        }
        const DxgSegmentUsage sample{.usage = info.current_usage, .budget = info.budget};
        if (luid != nullptr && std::memcmp(adapter.luid, luid, 8) == 0) { matched = sample; }
        const auto remaining = [](const DxgSegmentUsage& s) {
            return s.budget > s.usage ? s.budget - s.usage : 0ULL;
        };
        if (fallback_tightest &&
            (!tightest_adapter || remaining(sample) < remaining(*tightest_adapter))) {
            tightest_adapter = sample;
        }
    }
    return matched ? matched : tightest_adapter;
}

std::optional<std::uint64_t> wsl_pinnable_bytes(const void* luid) {
    if (const auto sample = wsl_segment_usage(luid, kDxgSegmentGroupNonLocal, true)) {
        return sample->budget > sample->usage ? sample->budget - sample->usage : 0ULL;
    }
    return std::nullopt;
}
#endif

#if defined(_WIN32)
struct DxgiSegmentUsage {
    std::uint64_t usage  = 0;
    std::uint64_t budget = 0;
};

struct DxgiAdapter {
    LUID luid{};
    IDXGIAdapter3* adapter = nullptr;
};

// The display adapters, opened by the first question that finds them and for the process's life:
// closing one can wait for queued work on the device (dxg_adapters() under WSL2). dxgi.dll is
// loaded when asked, not linked.
std::vector<DxgiAdapter> dxgi_adapters() {
    static std::mutex mutex;
    static std::vector<DxgiAdapter> adapters;
    std::lock_guard lock(mutex);
    if (!adapters.empty()) { return adapters; }
    const HMODULE dxgi = LoadLibraryA("dxgi.dll");
    if (dxgi == nullptr) { return adapters; }
    using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
    const auto create   = reinterpret_cast<CreateFactory>(
        reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1")));
    IDXGIFactory1* factory = nullptr;
    if (create == nullptr ||
        FAILED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) ||
        factory == nullptr) {
        return adapters;
    }
    IDXGIAdapter1* listed = nullptr;
    for (UINT i = 0; SUCCEEDED(factory->EnumAdapters1(i, &listed)) && listed != nullptr; ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        IDXGIAdapter3* adapter = nullptr;
        if (SUCCEEDED(listed->GetDesc1(&desc)) &&
            SUCCEEDED(listed->QueryInterface(__uuidof(IDXGIAdapter3),
                                             reinterpret_cast<void**>(&adapter))) &&
            adapter != nullptr) {
            adapters.push_back({desc.AdapterLuid, adapter});
        }
        listed->Release();
        listed = nullptr;
    }
    factory->Release();
    return adapters;
}

std::optional<DxgiSegmentUsage> dxgi_segment_usage(const void* luid,
                                                   DXGI_MEMORY_SEGMENT_GROUP group) noexcept {
    if (luid == nullptr) { return std::nullopt; }
    try {
        for (const DxgiAdapter& adapter : dxgi_adapters()) {
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (std::memcmp(&adapter.luid, luid, sizeof(adapter.luid)) == 0 &&
                SUCCEEDED(adapter.adapter->QueryVideoMemoryInfo(0, group, &info)) &&
                info.Budget > 0) {
                return DxgiSegmentUsage{.usage  = static_cast<std::uint64_t>(info.CurrentUsage),
                                        .budget = static_cast<std::uint64_t>(info.Budget)};
            }
        }
        return std::nullopt;
    } catch (...) { return std::nullopt; }
}
#endif

} // namespace

std::optional<std::uint64_t> cgroup_remaining_bytes(const std::filesystem::path& cgroup_root,
                                                    std::string_view proc_self_cgroup) {
    return cgroup_tightest(cgroup_root, proc_self_cgroup, CgroupMeasure::Remaining);
}

std::optional<std::uint64_t> cgroup_limit_bytes(const std::filesystem::path& cgroup_root,
                                                std::string_view proc_self_cgroup) {
    return cgroup_tightest(cgroup_root, proc_self_cgroup, CgroupMeasure::Limit);
}

std::optional<std::uint64_t> available_host_memory_bytes() noexcept {
    try {
#if defined(_WIN32)
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (!GlobalMemoryStatusEx(&status)) { return std::nullopt; }
        return static_cast<std::uint64_t>(status.ullAvailPhys);
#elif defined(__linux__)
        const std::optional<std::uint64_t> system = meminfo_bytes("MemAvailable:");
        const std::optional<std::uint64_t> cgroup =
            cgroup_remaining_bytes("/sys/fs/cgroup", proc_self_cgroup());
        if (system && cgroup) { return std::min(*system, *cgroup); }
        return system ? system : cgroup;
#else
        return std::nullopt;
#endif
    } catch (...) { return std::nullopt; }
}

std::optional<std::uint64_t> pinnable_host_memory_bytes(const void* luid) noexcept {
#if defined(_WIN32)
    try {
        if (const auto sample = dxgi_segment_usage(luid, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL)) {
            return sample->budget > sample->usage ? sample->budget - sample->usage : 0ULL;
        }
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (!GlobalMemoryStatusEx(&status)) { return std::nullopt; }
        const std::uint64_t half = status.ullTotalPhys / 2;
        return half > (8ULL << 30) ? half - (8ULL << 30) : 0;
    } catch (...) { return std::nullopt; }
#elif defined(__linux__)
    // WSL2 (/dev/dxg) charges a GPU's page-locked memory to the same WDDM segment, about half of
    // Windows' memory, whatever memory the guest has; without a budget from the driver the pins
    // stop at the first part the host refuses.
    return wsl_pinnable_bytes(luid);
#else
    (void)luid;
    return std::nullopt;
#endif
}

std::optional<std::uint64_t> pinnable_host_memory_bytes(const DeviceContext& device) noexcept {
    std::optional<std::uint64_t> out;
    for (std::size_t rank = 0; rank < device.size(); ++rank) {
        if (const auto room = pinnable_host_memory_bytes(device.rank(rank).props.luid)) {
            out = out ? std::min(*out, *room) : *room;
        }
    }
    return out;
}

std::optional<LocalVideoMemory> local_video_memory_bytes(const void* luid) noexcept {
#if defined(_WIN32)
    if (const auto sample = dxgi_segment_usage(luid, DXGI_MEMORY_SEGMENT_GROUP_LOCAL)) {
        return LocalVideoMemory{.usage_bytes = sample->usage, .budget_bytes = sample->budget};
    }
    return std::nullopt;
#elif defined(__linux__)
    if (luid == nullptr) { return std::nullopt; }
    if (const auto sample = wsl_segment_usage(luid, kDxgSegmentGroupLocal, false)) {
        return LocalVideoMemory{.usage_bytes = sample->usage, .budget_bytes = sample->budget};
    }
    return std::nullopt;
#else
    (void)luid;
    return std::nullopt;
#endif
}

std::optional<std::uint64_t> total_host_memory_bytes() noexcept {
    try {
#if defined(_WIN32)
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (!GlobalMemoryStatusEx(&status)) { return std::nullopt; }
        return static_cast<std::uint64_t>(status.ullTotalPhys);
#elif defined(__linux__)
        const std::optional<std::uint64_t> system = meminfo_bytes("MemTotal:");
        const std::optional<std::uint64_t> cgroup =
            cgroup_limit_bytes("/sys/fs/cgroup", proc_self_cgroup());
        if (system && cgroup) { return std::min(*system, *cgroup); }
        return system ? system : cgroup;
#else
        return std::nullopt;
#endif
    } catch (...) { return std::nullopt; }
}

} // namespace ninfer
