#include "core/host_memory.h"

#include "core/cgroup.h"
#include "core/device.h"
#include "core/pinned_memory.h"

#include <algorithm>
#include <cerrno>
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
#include <linux/magic.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <cstring>
#endif

namespace ninfer {
std::uint64_t pinned_host_bytes() noexcept { return 0; }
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

std::optional<std::uint64_t> memory_tightest(const std::filesystem::path& cgroup_root,
                                             std::string_view proc_self_cgroup,
                                             CgroupMeasure measure) {
    return cgroup_tightest(
        cgroup_root, proc_self_cgroup, "memory",
        [&](const std::filesystem::path& dir, bool v2) { return measure_under(dir, v2, measure); });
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

// Empty for a file that does not exist.
std::string file_text(const char* path) {
    std::ifstream file(path);
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

std::string proc_self_cgroup() { return file_text("/proc/self/cgroup"); }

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
    return memory_tightest(cgroup_root, proc_self_cgroup, CgroupMeasure::Remaining);
}

std::optional<std::uint64_t> cgroup_limit_bytes(const std::filesystem::path& cgroup_root,
                                                std::string_view proc_self_cgroup) {
    return memory_tightest(cgroup_root, proc_self_cgroup, CgroupMeasure::Limit);
}

std::uint64_t zfs_cache_reclaimable_bytes(std::string_view arcstats) {
    // Two header lines, then `name type value` a line.
    std::istringstream lines{std::string(arcstats)};
    std::string line;
    std::uint64_t size = 0, floor = 0;
    while (std::getline(lines, line)) {
        std::istringstream fields(line);
        std::string name;
        std::uint64_t type = 0, value = 0;
        if (!(fields >> name >> type >> value)) { continue; }
        if (name == "size") { size = value; }
        if (name == "c_min") { floor = value; }
    }
    return size > floor ? size - floor : 0;
}

bool on_procfs([[maybe_unused]] const char* path) noexcept {
#if defined(__linux__)
    struct statfs file{};
    return ::statfs(path, &file) == 0 && file.f_type == PROC_SUPER_MAGIC;
#else
    return false;
#endif
}

#if defined(_WIN32)
namespace {

// VirtualLock holds at most the working set's minimum, less a few pages.
constexpr SIZE_T kWorkingSetSlack = SIZE_T{64} << 20;

// Reading the limits and setting them are two calls.
std::mutex& working_set_mutex() {
    static std::mutex mutex;
    return mutex;
}

// 0, or the error of the refusal. `working_set_mutex()` is held.
DWORD move_working_set(SIZE_T bytes, bool up) noexcept {
    const HANDLE process = GetCurrentProcess();
    SIZE_T minimum = 0, maximum = 0;
    if (!GetProcessWorkingSetSize(process, &minimum, &maximum)) { return GetLastError(); }
    if (!up && (minimum <= bytes || maximum <= bytes)) { return ERROR_INVALID_PARAMETER; }
    minimum = up ? minimum + bytes : minimum - bytes;
    maximum = up ? maximum + bytes : maximum - bytes;
    return SetProcessWorkingSetSize(process, minimum, maximum) ? 0 : GetLastError();
}

} // namespace
#endif

HostMemoryLock::HostMemoryLock(void* data, std::size_t bytes) noexcept {
    if (data == nullptr || bytes == 0) { return; }
#if defined(_WIN32)
    const std::lock_guard lock(working_set_mutex());
    error_ = move_working_set(bytes + kWorkingSetSlack, true);
    if (error_ != 0) { return; }
    if (!VirtualLock(data, bytes)) {
        error_ = GetLastError();
        (void)move_working_set(bytes + kWorkingSetSlack, false);
        return;
    }
    bytes_ = bytes;
#elif defined(__linux__)
    rlimit limit{};
    if (getrlimit(RLIMIT_MEMLOCK, &limit) == 0 && limit.rlim_cur != RLIM_INFINITY &&
        limit.rlim_cur < limit.rlim_max) {
        limit.rlim_cur = limit.rlim_max;
        (void)setrlimit(RLIMIT_MEMLOCK, &limit);
    }
    if (::mlock(data, bytes) == 0) {
        bytes_ = bytes;
    } else {
        error_ = static_cast<unsigned long>(errno);
    }
#endif
}

HostMemoryLock::~HostMemoryLock() {
#if defined(_WIN32)
    if (bytes_ == 0) { return; }
    const std::lock_guard lock(working_set_mutex());
    (void)move_working_set(bytes_ + kWorkingSetSlack, false);
#endif
}

std::optional<std::uint64_t> available_host_memory_bytes() noexcept {
    try {
#if defined(_WIN32)
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (!GlobalMemoryStatusEx(&status)) { return std::nullopt; }
        return static_cast<std::uint64_t>(status.ullAvailPhys);
#elif defined(__linux__)
        std::optional<std::uint64_t> system = meminfo_bytes("MemAvailable:");
        if (system && on_procfs("/proc/meminfo")) {
            *system += zfs_cache_reclaimable_bytes(file_text("/proc/spl/kstat/zfs/arcstats"));
        }
        const std::optional<std::uint64_t> cgroup =
            cgroup_remaining_bytes("/sys/fs/cgroup", proc_self_cgroup());
        if (system && cgroup) { return std::min(*system, *cgroup); }
        return system ? system : cgroup;
#else
        return std::nullopt;
#endif
    } catch (...) { return std::nullopt; }
}

std::optional<SharedVideoMemory> shared_video_memory_bytes(const void* luid) noexcept {
#if defined(_WIN32)
    try {
        if (const auto sample = dxgi_segment_usage(luid, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL)) {
            return SharedVideoMemory{.usage_bytes = sample->usage, .budget_bytes = sample->budget};
        }
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        if (!GlobalMemoryStatusEx(&status)) { return std::nullopt; }
        const std::uint64_t half = status.ullTotalPhys / 2;
        return SharedVideoMemory{.usage_bytes  = 0,
                                 .budget_bytes = half > (8ULL << 30) ? half - (8ULL << 30) : 0};
    } catch (...) { return std::nullopt; }
#elif defined(__linux__)
    // WSL2 (/dev/dxg) charges a GPU's page-locked memory to the same WDDM segment, about half of
    // Windows' memory, whatever memory the guest has; without a budget from the driver the pins
    // stop at the first part the host refuses.
    if (const auto sample = wsl_segment_usage(luid, kDxgSegmentGroupNonLocal, true)) {
        return SharedVideoMemory{.usage_bytes = sample->usage, .budget_bytes = sample->budget};
    }
    return std::nullopt;
#else
    (void)luid;
    return std::nullopt;
#endif
}

namespace {

// The first rank of every GPU of `device`.
std::vector<const RankContext*> distinct_gpus(const DeviceContext& device) {
    std::vector<const RankContext*> out;
    for (std::size_t rank = 0; rank < device.size(); ++rank) {
        const RankContext& context = device.rank(rank);
        if (std::ranges::none_of(out, [&](const RankContext* seen) {
                return seen->device == context.device;
            })) {
            out.push_back(&context);
        }
    }
    return out;
}

} // namespace

std::optional<std::uint64_t> pinnable_host_memory_bytes(const DeviceContext& device) noexcept {
    try {
        std::vector<SharedVideoMemory> adapters;
        for (const RankContext* gpu : distinct_gpus(device)) {
            if (const auto shared = shared_video_memory_bytes(gpu->props.luid)) {
                adapters.push_back(*shared);
            }
        }
        if (adapters.empty()) { return std::nullopt; }
        return shared_pin_room(adapters, pinned_host_bytes());
    } catch (...) { return std::nullopt; }
}

std::string video_memory_report(const DeviceContext& device) {
    std::string out;
    const auto mib = [](std::uint64_t bytes) { return std::to_string(bytes >> 20U); };
    for (const RankContext* gpu : distinct_gpus(device)) {
        const auto local  = local_video_memory_bytes(gpu->props.luid);
        const auto shared = shared_video_memory_bytes(gpu->props.luid);
        if (!local && !shared) { continue; }
        out += (out.empty() ? "CUDA device " : "; CUDA device ") + std::to_string(gpu->device) + ":";
        if (local) {
            out += " dedicated " + mib(local->usage_bytes) + " of " + mib(local->budget_bytes) +
                   " MiB";
        }
        if (shared) {
            out += std::string(local ? "," : "") + " shared " + mib(shared->usage_bytes) + " of " +
                   mib(shared->budget_bytes) + " MiB";
        }
    }
    if (!out.empty()) { out += "; " + mib(pinned_host_bytes()) + " MiB pinned for all of them"; }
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
