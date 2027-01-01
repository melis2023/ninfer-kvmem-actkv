#include "core/cpu_spin_pool.h"
#include "core/host_memory.h"
#include "runtime/engine/host_memory.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sys/mman.h>
#endif

namespace {

using ninfer::ContextCacheOptions;
using ninfer::cgroup_limit_bytes;
using ninfer::cgroup_remaining_bytes;
using ninfer::runtime::resolve_auto_host_cache;

constexpr std::uint64_t kMiB = 1ULL << 20;
constexpr std::uint64_t kGiB = 1ULL << 30;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

void write(const std::filesystem::path& path, const std::string& text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path) << text;
}

int check_registration_budget() {
    using ninfer::pinnable_prefix_bytes;
    using ninfer::shared_pin_room;
    using ninfer::SharedVideoMemory;
    constexpr std::size_t ends[] = {64 * 1024, kGiB, 2 * kGiB};
    int failures = 0;
    // Each GPU's mapping draws on one budget, the tightest.
    constexpr SharedVideoMemory one[]  = {{10 * kGiB, 60 * kGiB}};
    constexpr SharedVideoMemory pair[] = {{10 * kGiB, 60 * kGiB}, {10 * kGiB, 64 * kGiB}};
    failures += check(shared_pin_room({}, 0) == 0, "no adapter gave room");
    failures += check(shared_pin_room(one, 0) == 50 * kGiB, "one adapter lost room");
    failures += check(shared_pin_room(one, 20 * kGiB) == 40 * kGiB,
                      "pins the adapter does not report were not counted");
    failures += check(shared_pin_room(pair, 0) == 20 * kGiB,
                      "two mappings did not share one budget");
    failures += check(shared_pin_room(pair, 30 * kGiB) == 0,
                      "a spent budget left room for another mapping");
    // #968: two cards, 98 GiB for all their mappings. The start with 40 GiB for each ran; those
    // with 50 GiB ran out.
    constexpr SharedVideoMemory report[] = {{0, 100350 * kMiB}, {0, 100350 * kMiB}};
    failures += check(shared_pin_room(report, 41392 * kMiB) > 0, "the start that ran was refused");
    failures += check(shared_pin_room(report, 51184 * kMiB) == 0,
                      "the start that ran out of memory was admitted");
    failures += check(pinnable_prefix_bytes(ends, true, 6 * kGiB, 4 * kGiB) == 2 * kGiB,
                      "an exact registration fit lost a part");
    failures += check(pinnable_prefix_bytes(ends, true, 6 * kGiB - 1, 4 * kGiB) == kGiB,
                      "a reduced budget admitted a partial registration");
    failures += check(pinnable_prefix_bytes(ends, true, 0, 4 * kGiB) == ends[0],
                      "a tight budget dropped the mandatory prefix");
    failures += check(pinnable_prefix_bytes(ends, false, kGiB, 4 * kGiB) == 0,
                      "optional registrations consumed the reserve");
    return failures;
}

// A limit may sit on any ancestor of the process's cgroup, not the mount root, and the tightest
// level decides. Each case is a fabricated tree under a scratch directory.
int check_cgroup_probe() {
    int failures = 0;
    const std::filesystem::path scratch =
        std::filesystem::temp_directory_path() / "ninfer_host_memory_cgroup_test";
    std::filesystem::remove_all(scratch);

    // v2: an ancestor limited to 10 GiB with 2 GiB charged, of which 1 GiB inactive and 512 MiB
    // active file cache is reclaimable, so 9.5 GiB remain two levels below it.
    const std::filesystem::path v2 = scratch / "v2";
    write(v2 / "memory.max", "max\n");
    write(v2 / "app.slice" / "memory.max", "10737418240\n");
    write(v2 / "app.slice" / "memory.current", "2147483648\n");
    write(v2 / "app.slice" / "memory.stat",
          "anon 1\nactive_file 536870912\ninactive_file 1073741824\n");
    write(v2 / "app.slice" / "c1" / "memory.max", "max\n");
    write(v2 / "app.slice" / "c1" / "leaf" / "memory.max", "max\n");
    failures += check(cgroup_remaining_bytes(v2, "0::/app.slice/c1/leaf\n") ==
                          9 * kGiB + 512 * kMiB,
                      "an ancestor's limit, less its file cache, was not applied");
    // A tighter child wins over the ancestor: 4 GiB limit, 1 GiB charged -> 3 GiB.
    write(v2 / "app.slice" / "c2" / "memory.max", "4294967296\n");
    write(v2 / "app.slice" / "c2" / "memory.current", "1073741824\n");
    failures += check(cgroup_remaining_bytes(v2, "0::/app.slice/c2\n") == 3 * kGiB,
                      "the tightest limit along the cgroup path did not win");
    failures += check(cgroup_remaining_bytes(v2, "0::/app.slice/c2 (deleted)\n") == 3 * kGiB,
                      "a deleted cgroup suffix broke path resolution");
    failures += check(!cgroup_remaining_bytes(v2, "0::/other/place\n").has_value(),
                      "an unlimited cgroup path reported a limit");
    // v1, with the memory controller listed among others: 8 GiB limit, 3 GiB charged, 1.5 GiB of
    // it reclaimable -> 6.5 GiB; v1's "no limit" value is no limit.
    const std::filesystem::path v1 = scratch / "v1";
    write(v1 / "memory" / "grp" / "memory.limit_in_bytes", "8589934592\n");
    write(v1 / "memory" / "grp" / "memory.usage_in_bytes", "3221225472\n");
    write(v1 / "memory" / "grp" / "memory.stat",
          "total_active_file 536870912\ntotal_inactive_file 1073741824\n");
    failures += check(cgroup_remaining_bytes(v1, "12:cpu,cpuacct:/x\n4:memory:/grp\n0::/\n") ==
                          6 * kGiB + 512 * kMiB,
                      "a cgroup v1 memory limit was not applied");
    write(v1 / "memory" / "free" / "memory.limit_in_bytes", "9223372036854771712\n");
    write(v1 / "memory" / "free" / "memory.usage_in_bytes", "1\n");
    failures += check(!cgroup_remaining_bytes(v1, "4:memory:/free\n").has_value(),
                      "a cgroup v1 'no limit' value was treated as a limit");
    // The total is the tightest limit itself, not what remains of it.
    failures += check(cgroup_limit_bytes(v2, "0::/app.slice/c1/leaf\n") == 10 * kGiB &&
                          cgroup_limit_bytes(v2, "0::/app.slice/c2\n") == 4 * kGiB &&
                          cgroup_limit_bytes(v1, "4:memory:/grp\n") == 8 * kGiB,
                      "the cgroup limit was not the tightest limit on the path");
    std::filesystem::remove_all(scratch);
    return failures;
}

// The CPU quota is read as the memory limit is: the tightest level on the process's path decides.
int check_cpu_quota() {
    using ninfer::cgroup_cpu_quota;
    int failures = 0;
    const std::filesystem::path scratch =
        std::filesystem::temp_directory_path() / "ninfer_cpu_quota_test";
    std::filesystem::remove_all(scratch);
    const std::filesystem::path v2 = scratch / "v2";
    write(v2 / "system.slice" / "cpu.max", "800000 100000\n");
    write(v2 / "system.slice" / "box.scope" / "cpu.max", "250000 100000\n");
    write(v2 / "system.slice" / "box.scope" / "leaf" / "cpu.max", "max 100000\n");
    write(v2 / "system.slice" / "wide.scope" / "cpu.max", "1600000 100000\n");
    failures += check(cgroup_cpu_quota(v2, "0::/system.slice/box.scope/leaf\n") == 2.5,
                      "an ancestor's CPU quota was not applied");
    failures += check(cgroup_cpu_quota(v2, "0::/system.slice/wide.scope\n") == 8.0,
                      "the tightest CPU quota on the path did not win");
    failures += check(!cgroup_cpu_quota(v2, "0::/user.slice\n").has_value(),
                      "a path without a CPU quota reported one");
    write(v2 / "cpu.max", "200000 100000\n");
    failures += check(cgroup_cpu_quota(v2, "0::/\n") == 2.0,
                      "the quota at a container's own root was not applied");
    const std::filesystem::path v1 = scratch / "v1";
    write(v1 / "cpu" / "grp" / "cpu.cfs_quota_us", "300000\n");
    write(v1 / "cpu" / "grp" / "cpu.cfs_period_us", "100000\n");
    write(v1 / "cpu" / "free" / "cpu.cfs_quota_us", "-1\n");
    write(v1 / "cpu" / "free" / "cpu.cfs_period_us", "100000\n");
    failures += check(cgroup_cpu_quota(v1, "4:memory:/x\n3:cpu,cpuacct:/grp\n0::/\n") == 3.0,
                      "a cgroup v1 CPU quota was not applied");
    failures += check(!cgroup_cpu_quota(v1, "3:cpu,cpuacct:/free\n").has_value(),
                      "cgroup v1's -1 was treated as a CPU quota");
    std::filesystem::remove_all(scratch);
    return failures;
}

int check_budget() {
    int failures = 0;
    ContextCacheOptions requested;
    requested.host_cache_auto = true;
    // Everything available but the 3 GiB reserve and the media caches.
    const ContextCacheOptions spent = resolve_auto_host_cache(requested, 40 * kGiB, 64 * kGiB,
                                                              3 * kGiB);
    failures += check(!spent.host_cache_auto && spent.host_cache_budget_bytes == 34 * kGiB,
                      "the automatic budget is not the available memory less the reserves");
    // Less available than reserved: no Host tier rather than an error.
    failures += check(resolve_auto_host_cache(requested, 2 * kGiB, 64 * kGiB, 0)
                              .host_cache_budget_bytes == 0,
                      "a machine below the reserve did not get an empty Host tier");
    // The cap and the percentage only lower it; the smallest bound wins.
    requested.host_cache_max_bytes = 20 * kGiB;
    failures += check(resolve_auto_host_cache(requested, 40 * kGiB, 64 * kGiB, 0)
                              .host_cache_budget_bytes == 20 * kGiB,
                      "--host-cache-max-mib did not cap the automatic budget");
    requested.host_cache_percent = 25;
    failures += check(resolve_auto_host_cache(requested, 40 * kGiB, 64 * kGiB, 0)
                              .host_cache_budget_bytes == 16 * kGiB,
                      "--host-cache-percent did not cap the automatic budget");
    bool refused = false;
    try {
        (void)resolve_auto_host_cache(requested, 40 * kGiB, std::nullopt, 0);
    } catch (const std::invalid_argument&) { refused = true; }
    failures += check(refused, "a percentage without the machine's total was accepted");
    return failures;
}

} // namespace

int check_zfs_cache() {
    using ninfer::zfs_cache_reclaimable_bytes;
    const std::string stats = "13 1 0x01 147 39984 8412398131 1234567890123\n"
                              "name                            type data\n"
                              "hits                            4    9184412\n"
                              "c                               4    68719476736\n"
                              "c_min                           4    4294967296\n"
                              "c_max                           4    137438953472\n"
                              "size                            4    64424509440\n"
                              "compressed_size                 4    51539607552\n";
    int failures = check(zfs_cache_reclaimable_bytes(stats) == 56 * kGiB,
                         "the ZFS cache past its floor was not counted");
    failures += check(zfs_cache_reclaimable_bytes("size 4 1024\nc_min 4 4096\n") == 0,
                      "a ZFS cache below its floor gave memory");
    failures += check(zfs_cache_reclaimable_bytes("") == 0, "a host without ZFS gave memory");
#if defined(__linux__)
    // The cache counts only beside the kernel's own /proc/meminfo, not a container manager's.
    failures += check(ninfer::on_procfs("/proc/self/status"), "a procfs file was not recognised");
    failures += check(!ninfer::on_procfs("/") && !ninfer::on_procfs("/proc/self/no-such-file"),
                      "another file passed for a procfs file");
#endif
    return failures;
}

#if defined(_WIN32) || defined(__linux__)
// What the system holds back for this process's locked pages: on Windows the working set's
// minimum, whether or not pages use it.
std::uint64_t locked_room() {
#if defined(_WIN32)
    SIZE_T minimum = 0, maximum = 0;
    return GetProcessWorkingSetSize(GetCurrentProcess(), &minimum, &maximum) ? minimum : 0;
#else
    std::ifstream status("/proc/self/status");
    std::string field;
    while (status >> field) {
        std::uint64_t kib = 0;
        if (field == "VmLck:" && status >> kib) { return kib * 1024; }
    }
    return 0;
#endif
}

// #1722: a router's process loads and unloads models, so every freed block gives back what its lock
// took, or the later models find less memory to pin.
int check_memory_lock() {
    constexpr std::size_t bytes = 4 * kMiB;
    const std::uint64_t before  = locked_room();
    int failures                = 0;
    for (int round = 0; round < 3; ++round) {
        ninfer::HostMemoryLock lock;
#if defined(_WIN32)
        void* const data = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (data == nullptr) { return check(false, "no memory to lock"); }
#else
        void* const data =
            mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (data == MAP_FAILED) { return check(false, "no memory to lock"); }
#endif
        lock = ninfer::HostMemoryLock(data, bytes);
        if (lock.locked()) {
            failures += check(locked_room() >= before + bytes, "a locked block took no room");
        } else {
            failures += check(lock.error() != 0, "a refused lock gave no reason");
        }
#if defined(_WIN32)
        VirtualFree(data, 0, MEM_RELEASE);
#else
        munmap(data, bytes);
#endif
    }
    failures += check(locked_room() == before, "freed blocks kept their locks' room");
    return failures;
}
#else
int check_memory_lock() { return 0; }
#endif

int main() {
    const int failures = check_memory_lock() + check_cgroup_probe() + check_cpu_quota() + check_budget() +
                         check_registration_budget() + check_zfs_cache();
    if (failures == 0) { std::cout << "host memory tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
