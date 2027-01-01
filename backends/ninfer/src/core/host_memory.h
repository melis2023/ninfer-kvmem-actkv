#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer {

// Memory this process may still take from the host: the smaller of the system's available memory
// and what remains under its memory cgroup. Empty when the platform gives no answer.
[[nodiscard]] std::optional<std::uint64_t> available_host_memory_bytes() noexcept;

// The machine's memory as this process may use it: the smaller of physical memory and the tightest
// cgroup limit above the process. Empty when the platform gives no answer.
[[nodiscard]] std::optional<std::uint64_t> total_host_memory_bytes() noexcept;

// What the memory cgroup of this process still allows, from the contents of `/proc/self/cgroup`
// and the cgroup mount `cgroup_root` (normally /sys/fs/cgroup). Every level from the process's own
// cgroup up to the root is read and the tightest remainder wins, because a limit may sit on any
// ancestor (a container runtime's or a systemd scope's cgroup). Handles cgroup v2, v1 and hybrid;
// reclaimable file cache does not count as use. Empty when no level sets a limit.
[[nodiscard]] std::optional<std::uint64_t>
cgroup_remaining_bytes(const std::filesystem::path& cgroup_root, std::string_view proc_self_cgroup);

// One GPU's shared WDDM segment, which Windows and WSL2 charge a process's page-locked host memory
// to: this process's use of it and the budget the OS gives it.
struct SharedVideoMemory {
    std::uint64_t usage_bytes  = 0;
    std::uint64_t budget_bytes = 0;
};

// Of the GPU whose adapter LUID is the 8 bytes at `luid` (cudaDeviceProp::luid): DXGI's figures,
// or half the physical memory less 8 GiB, unused, when DXGI gives no answer. WSL2 charges the same
// segment, whatever memory the guest has, and answers through /dev/dxg; empty when its driver gives
// no budget, and on native Linux, where a process locks what the host has available.
[[nodiscard]] std::optional<SharedVideoMemory> shared_video_memory_bytes(const void* luid) noexcept;

// What one more page-locked block may take when each of `adapters` maps it (portable
// registrations) and holds the `pinned` bytes pinned so far. The mappings of all of them share one
// budget, the tightest: two 16 GB cards in a machine with 125 GiB of memory, each with a budget of
// 98 GiB, ran with 40 GiB pinned for both and out of memory with 50 GiB (#968). An adapter counts
// `pinned` where its own figure is lower.
[[nodiscard]] inline std::uint64_t shared_pin_room(std::span<const SharedVideoMemory> adapters,
                                                   std::uint64_t pinned) noexcept {
    std::uint64_t budget = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t used   = 0;
    for (const SharedVideoMemory& adapter : adapters) {
        budget = std::min(budget, adapter.budget_bytes);
        used += std::max(adapter.usage_bytes, pinned);
    }
    return adapters.empty() || budget <= used ? 0 : (budget - used) / adapters.size();
}

// Keeps a block of ordinary host pages in physical memory while it lives, so they are never paged
// out: on Linux under RLIMIT_MEMLOCK, raised to its hard limit; on Windows within a process working
// set whose minimum rises by the block's size. Windows holds physical memory back for that minimum
// whether pages use it or not, so the minimum falls again with the lock: a model that a router
// unloaded would otherwise keep its locked block's memory from every later pin (#1722).
// The owner frees the pages before the lock goes, which unlocks them.
class HostMemoryLock {
public:
    HostMemoryLock() = default;
    // locked() is false where the host refuses, and error() says why; the pages stay usable.
    HostMemoryLock(void* data, std::size_t bytes) noexcept;
    ~HostMemoryLock();
    HostMemoryLock(HostMemoryLock&& other) noexcept
        : bytes_(std::exchange(other.bytes_, 0)), error_(other.error_) {}
    HostMemoryLock& operator=(HostMemoryLock&& other) noexcept {
        std::swap(bytes_, other.bytes_);
        std::swap(error_, other.error_);
        return *this;
    }

    [[nodiscard]] bool locked() const noexcept { return bytes_ != 0; }
    // The system's code for a refusal: errno, or GetLastError() on Windows.
    [[nodiscard]] unsigned long error() const noexcept { return error_; }

private:
    std::size_t bytes_   = 0;
    unsigned long error_ = 0;
};

struct DeviceContext;

// Page-locked memory this process may still pin for every GPU of `device` (shared_pin_room; the
// ranks of one GPU share its mapping). Empty when no GPU gives a budget.
[[nodiscard]] std::optional<std::uint64_t>
pinnable_host_memory_bytes(const DeviceContext& device) noexcept;

// This process's dedicated and shared WDDM memory on every GPU of `device` beside the budgets,
// for a report of memory that ran out; empty where no GPU gives a budget.
[[nodiscard]] std::string video_memory_report(const DeviceContext& device);

// A block read before device upload can have less room at registration. Admit only complete
// parts. The first part, if required, includes padding up to the next registration boundary.
[[nodiscard]] inline std::size_t
pinnable_prefix_bytes(std::span<const std::size_t> ends, bool required_first,
                      std::uint64_t room, std::uint64_t reserve) noexcept {
    const auto limit = room > reserve ? room - reserve : 0;
    const auto past  = std::upper_bound(ends.begin(), ends.end(), limit);
    if (past != ends.begin()) { return *(past - 1); }
    return required_first && !ends.empty() ? ends.front() : 0;
}

// Dedicated VRAM usage and OS budget for this process on a WDDM adapter (Windows via DXGI,
// WSL2 via /dev/dxg). When `usage_bytes > budget_bytes`, the process is above its budget
// and WDDM may evict allocations. Empty on native Linux or when the driver gives no budget.
struct LocalVideoMemory {
    std::uint64_t usage_bytes  = 0;
    std::uint64_t budget_bytes = 0;
};
[[nodiscard]] std::optional<LocalVideoMemory> local_video_memory_bytes(const void* luid) noexcept;

// CUDA's free device memory, no more than a WDDM local budget less this process's use of it, which
// can be lower than CUDA's figure. CUDA's figure without a budget sample.
[[nodiscard]] inline std::uint64_t
budgeted_free_bytes(std::uint64_t cuda_free, const std::optional<LocalVideoMemory>& local) noexcept {
    if (!local) { return cuda_free; }
    const std::uint64_t left =
        local->budget_bytes - (local->usage_bytes < local->budget_bytes ? local->usage_bytes
                                                                        : local->budget_bytes);
    return cuda_free < left ? cuda_free : left;
}

// The same with `held` bytes that this process keeps for its next owner on the device
// (vmm::GranuleExchange), which both figures count as used.
[[nodiscard]] inline std::uint64_t budgeted_free_bytes(std::uint64_t cuda_free,
                                                       const std::optional<LocalVideoMemory>& local,
                                                       std::uint64_t held) noexcept {
    if (!local) { return cuda_free + held; }
    return budgeted_free_bytes(
        cuda_free + held, LocalVideoMemory{local->usage_bytes - std::min(local->usage_bytes, held),
                                           local->budget_bytes});
}

// The tightest memory limit (not the remainder) any cgroup level above the process sets.
[[nodiscard]] std::optional<std::uint64_t>
cgroup_limit_bytes(const std::filesystem::path& cgroup_root, std::string_view proc_self_cgroup);

// The bytes of ZFS's cache that the kernel gives back to a program that needs them: its size past
// its floor (c_min), from the text of /proc/spl/kstat/zfs/arcstats. MemAvailable counts them as used.
[[nodiscard]] std::uint64_t zfs_cache_reclaimable_bytes(std::string_view arcstats);

// Whether `path` is a file of the kernel's own procfs. A container manager can mount another file
// over one: lxcfs shows the container's memory in /proc/meminfo, while ZFS's statistics stay the
// host's.
[[nodiscard]] bool on_procfs(const char* path) noexcept;

} // namespace ninfer
