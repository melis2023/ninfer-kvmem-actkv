#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>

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

// Page-locked memory this process may still register for the GPU whose adapter LUID is the 8 bytes
// at `luid` (cudaDeviceProp::luid). On Windows a GPU's page-locked host memory is charged to its
// shared WDDM segment, about half the RAM: that segment's budget less this process's use of it
// (DXGI), else half the physical memory less 8 GiB when DXGI gives no answer. WSL2 charges the
// same segment, about half of Windows' memory whatever the guest's: the same budget less use, read
// through /dev/dxg, and empty when the driver gives none. Empty elsewhere, where a process locks
// what the host has available.
[[nodiscard]] std::optional<std::uint64_t> pinnable_host_memory_bytes(const void* luid) noexcept;

struct DeviceContext;

// The same for every GPU of `device`: page-locked memory is registered with every device context
// (cudaHostRegisterPortable), so each adapter charges it to its own segment, and the adapter with
// the least room left decides. Empty when no adapter gives a budget.
[[nodiscard]] std::optional<std::uint64_t>
pinnable_host_memory_bytes(const DeviceContext& device) noexcept;

// A portable weight registration creates a mapping on every participating adapter.
// For automatic placement, budget all mappings against one shared-memory allowance.
// This is a conservative admission policy, not a claim that the OS duplicates the pages.
// Repeated ranks on one card need only one mapping. No segment estimate on native Linux.
[[nodiscard]] inline std::optional<std::uint64_t>
weight_registration_room(std::optional<std::uint64_t> shared_room,
                         std::span<const int> devices) noexcept {
    if (!shared_room) { return std::nullopt; }
    std::size_t adapters = 0;
    for (auto it = devices.begin(); it != devices.end(); ++it) {
        if (std::find(devices.begin(), it, *it) == it) { ++adapters; }
    }
    return adapters ? *shared_room / adapters : *shared_room;
}

// Dedicated VRAM usage and OS budget for this process on a WDDM adapter (Windows via DXGI,
// WSL2 via /dev/dxg). When `usage_bytes > budget_bytes`, WDDM is paging dedicated GPU allocations
// into shared system memory over PCIe. Empty on native Linux or when the driver gives no budget.
struct LocalVideoMemory {
    std::uint64_t usage_bytes  = 0;
    std::uint64_t budget_bytes = 0;
};
[[nodiscard]] std::optional<LocalVideoMemory> local_video_memory_bytes(const void* luid) noexcept;

// The tightest memory limit (not the remainder) any cgroup level above the process sets.
[[nodiscard]] std::optional<std::uint64_t>
cgroup_limit_bytes(const std::filesystem::path& cgroup_root, std::string_view proc_self_cgroup);

} // namespace ninfer
