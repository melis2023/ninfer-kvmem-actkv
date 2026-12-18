#include "core/cpu_spin_pool.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <set>
#include <string>
#include <utility>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif
#ifdef __linux__
#    include <fstream>
#    include <pthread.h>
#    include <sched.h>
#endif

namespace ninfer {
namespace {

#ifdef __linux__
std::vector<int> allowed_cpus() {
    std::vector<int> cpus;
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &set)) { cpus.push_back(cpu); }
        }
    }
    if (cpus.empty()) {
        for (unsigned cpu = 0; cpu < std::max(1U, std::thread::hardware_concurrency()); ++cpu) {
            cpus.push_back(int(cpu));
        }
    }
    return cpus;
}

// The efficiency cores' CPUs of a hybrid Intel processor, whose performance monitoring unit the
// kernel lists apart; empty on any other.
std::set<int> efficiency_cpus() {
    std::ifstream in("/sys/devices/cpu_atom/cpus");
    std::string list;
    if (!(in >> list)) { return {}; }
    const std::vector<int> cpus = parse_cpu_list(list);
    return {cpus.begin(), cpus.end()};
}

long topology(int cpu, const char* field) {
    std::ifstream in("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/" + field);
    long value = -1;
    if (!(in >> value)) { return -1; }
    return value;
}

// The container's CPU quota in CPUs, or 0 without one.
double cpu_quota() {
    double quota = -1, period = 0;
    if (std::ifstream v2("/sys/fs/cgroup/cpu.max"); v2) {
        std::string limit;
        if (v2 >> limit >> period && limit != "max") { quota = std::strtod(limit.c_str(), nullptr); }
    } else if (std::ifstream q("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
               p("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
               q && p) {
        if (!(q >> quota && p >> period)) { quota = -1; }
    }
    return quota > 0 && period > 0 ? quota / period : 0;
}

bool pin_current(int cpu) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) { return false; }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
}
#elif defined(_WIN32)
// A process mask names CPUs in one group only. When Windows returns zero masks
// for a multi-group process, stay within the calling thread's allowed group.
GROUP_AFFINITY allowed_group() {
    GROUP_AFFINITY group{};
    if (!GetThreadGroupAffinity(GetCurrentThread(), &group)) { return {}; }
    DWORD_PTR process = 0, system = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &process, &system) && process != 0) {
        group.Mask &= process;
    }
    return group;
}

bool pin_current(int cpu) {
    if (cpu < 0) { return false; }
    GROUP_AFFINITY group{};
    group.Group = WORD(cpu / 64);
    group.Mask  = KAFFINITY{1} << (cpu % 64);
    return SetThreadGroupAffinity(GetCurrentThread(), &group, nullptr) != 0;
}
#else
bool pin_current(int) { return false; }
#endif

} // namespace

unsigned usable_cpus() {
    unsigned count = std::max(1U, std::thread::hardware_concurrency());
#ifdef __linux__
    count = std::min(count, unsigned(allowed_cpus().size()));
    if (const double quota = cpu_quota(); quota > 0) {
        count = std::min(count, std::max(1U, unsigned(quota)));
    }
#elif defined(_WIN32)
    count = std::max(1U, unsigned(std::popcount(allowed_group().Mask)));
#endif
    return count;
}

std::vector<int> parse_cpu_list(const std::string& list) {
    std::vector<int> cpus;
    const char* at = list.c_str();
    while (*at >= '0' && *at <= '9') {
        char* end        = nullptr;
        const long first = std::strtol(at, &end, 10);
        long last        = first;
        if (*end == '-') { last = std::strtol(end + 1, &end, 10); }
        for (long cpu = first; cpu <= last; ++cpu) { cpus.push_back(int(cpu)); }
        at = *end == ',' ? end + 1 : end;
    }
    return cpus;
}

std::vector<int> select_core_cpus(std::span<const CpuCore> cores, unsigned group,
                                  std::uint64_t allowed) {
    std::vector<std::pair<unsigned, int>> ranked;
    for (const auto& core : cores) {
        const auto mask = core.mask & allowed;
        if (core.group == group && mask != 0) {
            ranked.emplace_back(core.efficiency, int(group) * 64 + std::countr_zero(mask));
        }
    }
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<int> cpus;
    for (const auto& core : ranked) { cpus.push_back(core.second); }
    if (cpus.empty()) {
        for (; allowed; allowed &= allowed - 1) {
            cpus.push_back(int(group) * 64 + std::countr_zero(allowed));
        }
    }
    return cpus;
}

std::vector<int> physical_core_cpus() {
    std::vector<int> out;
#ifdef __linux__
    std::set<std::pair<long, long>> seen;
    for (const int cpu : allowed_cpus()) {
        const long package = topology(cpu, "physical_package_id");
        const long core    = topology(cpu, "core_id");
        if (core < 0) {
            out.push_back(cpu); // no topology: every allowed CPU counts
            continue;
        }
        if (seen.emplace(package, core).second) { out.push_back(cpu); }
    }
    const std::set<int> efficiency = efficiency_cpus();
    std::stable_partition(out.begin(), out.end(),
                          [&](int cpu) { return !efficiency.contains(cpu); });
#elif defined(_WIN32)
    // The class of each core: the higher, the faster; all alike on a processor of one kind.
    std::vector<CpuCore> cores;
    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
    std::vector<char> buffer(length);
    if (length != 0 &&
        GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &length)) {
        for (DWORD at = 0; at < length;) {
            const auto* entry =
                reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + at);
            const GROUP_AFFINITY& group = entry->Processor.GroupMask[0];
            cores.push_back({group.Group, group.Mask, entry->Processor.EfficiencyClass});
            at += entry->Size;
        }
    }
    const auto allowed = allowed_group();
    return select_core_cpus(cores, allowed.Group, allowed.Mask);
#endif
    if (out.empty()) {
        for (unsigned cpu = 0; cpu < std::max(1U, std::thread::hardware_concurrency()); ++cpu) {
            out.push_back(int(cpu));
        }
    }
    return out;
}

std::uint32_t pool_cpu_count() {
#ifdef __linux__
    const auto logical = std::uint32_t(allowed_cpus().size());
#else
    const auto logical = std::uint32_t(usable_cpus());
#endif
    return pool_cpu_count(std::uint32_t(physical_core_cpus().size()), logical, usable_cpus());
}

std::uint32_t pool_cpu_count(std::uint32_t cores, std::uint32_t logical, std::uint32_t usable) {
    const auto share =
        std::uint32_t(std::uint64_t{usable} * cores / std::max({1U, cores, logical}));
    const auto spare = (usable + 7) / 8;
    return std::max(1U, std::min(share, usable - spare));
}

std::vector<RowTask> row_tasks(std::span<const RowPart> parts, std::uint32_t threads, int quantum) {
    constexpr double kPerThread = 3;
    quantum                     = std::max(1, quantum);
    double total                = 0;
    for (const auto& part : parts) { total += double(std::max(part.rows, 0)) * part.cost; }
    std::vector<RowTask> tasks;
    if (!(total > 0)) { return tasks; }
    const double target = total / (kPerThread * double(std::max(1U, threads)));
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const int rows = parts[i].rows;
        if (rows <= 0) { continue; }
        const long units = (rows + quantum - 1) / quantum;
        const long count =
            std::clamp(std::lround(double(rows) * parts[i].cost / target), 1L, units);
        for (long k = 0; k < count; ++k) {
            const int begin = int(units * k / count) * quantum;
            const int end   = std::min(rows, int(units * (k + 1) / count) * quantum);
            tasks.push_back({std::uint32_t(i), begin, end});
        }
    }
    return tasks;
}

void spin_hint() noexcept {
#if defined(_WIN32)
    YieldProcessor();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

CpuSpinPool::CpuSpinPool(std::uint32_t threads, bool pin) {
    std::vector<int> cpus;
    if (pin) {
        cpus = physical_core_cpus();
#ifdef _WIN32
        threads = std::min(threads, std::uint32_t(cpus.size()));
#endif
    }
    const auto cpu_of = [&](std::size_t i) { return i < cpus.size() ? cpus[i] : -1; };
    caller_cpu_ = cpu_of(0);
    for (std::uint32_t i = 1; i < std::max(1U, threads); ++i) {
        const int cpu = cpu_of(i);
        workers_.emplace_back([this, cpu] { work(cpu); });
    }
}

CpuSpinPool::~CpuSpinPool() {
    {
        std::lock_guard lock(mutex_);
        wake_line_.stop.store(true);
    }
    wake_.notify_all();
    for (auto& worker : workers_) { worker.join(); }
}

void CpuSpinPool::spin(bool on) {
    {
        std::lock_guard lock(mutex_);
        wake_line_.spinning.store(on);
    }
    wake_.notify_all();
}

void CpuSpinPool::pin_caller() {
    if (caller_cpu_ < 0 || caller_ == std::this_thread::get_id()) { return; }
    caller_ = std::this_thread::get_id();
    caller_pinned_ = pin_current(caller_cpu_);
}

void CpuSpinPool::drain() {
    std::uint64_t size = 0;
    std::size_t ran    = 0;
    for (;;) {
        const std::uint64_t ticket = ticket_.fetch_add(1, std::memory_order_acq_rel);
        const std::uint64_t now    = job_.size.load(std::memory_order_acquire);
        const std::size_t i        = std::size_t(ticket & 0xffffffffULL);
        if ((now >> 32) != (ticket >> 32) || i >= (now & 0xffffffffULL)) { break; }
        // A later run starts only once this part's jobs are counted, so every job of a part
        // belongs to one run.
        size = now;
        try {
            job_.call(job_.context, i);
        } catch (...) {
            std::lock_guard lock(failure_mutex_);
            if (!failure_) { failure_ = std::current_exception(); }
        }
        ++ran;
    }
    if (ran != 0) { finish(size, ran); }
}

void CpuSpinPool::finish(std::uint64_t size, std::size_t ran) {
    if (done_.fetch_add(ran, std::memory_order_acq_rel) + ran == (size & 0xffffffffULL)) {
        complete_.finished.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                 std::memory_order_relaxed);
        complete_.generation.store(size >> 32, std::memory_order_release);
    }
}

void CpuSpinPool::work(int cpu) {
    if (pin_current(cpu)) { ++pinned_workers_; }
    std::uint64_t seen = 0;
    for (;;) {
        if (wake_line_.stop.load()) { return; }
        const std::uint64_t generation = wake_line_.posted.load(std::memory_order_acquire);
        if (generation != seen) {
            seen = generation;
            drain();
            continue;
        }
        if (wake_line_.spinning.load(std::memory_order_relaxed)) {
            spin_hint();
            continue;
        }
        std::unique_lock lock(mutex_);
        wake_.wait(lock, [&] {
            return wake_line_.stop.load() || wake_line_.spinning.load() ||
                   wake_line_.posted.load() != seen;
        });
    }
}

} // namespace ninfer
