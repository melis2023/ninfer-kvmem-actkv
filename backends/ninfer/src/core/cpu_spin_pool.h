#pragma once

// CPU workers for routed experts computed on the host while the GPU runs (every MoE family's
// host and disk experts). Workers spin between spin(true) and spin(false), so a decode call's
// products start without a wake-up, and sleep otherwise. run(count, job) executes job(i) for every
// i < count on the workers and the calling thread and returns when all are done, rethrowing the
// first failure; run(count, job, side) first runs side() on the calling thread while the workers
// start the jobs (a call issues its copies there). A claim is one fetch_add on a ticket holding the
// run's generation and next index; an index past the generation's count, or a generation the run
// size no longer names, ends the claiming thread's part, so a worker still leaving an earlier run
// either runs a later run's job in full or none. Each thread adds the jobs it ran to the done count
// once, when its part ends.
//
// The waiting workers, the ticket, the done count, the completion and the run's job each have a
// cache line of their own, so neither a claim nor a count invalidates the line the waiting workers
// read. On two 32-core AMD EPYC sockets, spinning pools of 2, 8, 16, 32 and 61 threads took 0.86,
// 1.43, 2.42, 4.82 and 12.77 us for a run of 1 to 50 empty jobs; with every claim counting on one
// shared line, 1.09, 1.91, 3.38, 7.67 and 14.63 us.
//
// row_tasks() cuts a phase's rows into about three tasks per thread of about equal work, as
// Strata's pool does: with fixed 64-row tasks one Flash-Next expert's 640 gate rows were ten
// tasks, so a call of one or two CPU experts left most of a 15-thread pool idle.
//
// The expert products read stored weights at memory speed, which one thread per physical core
// saturates: an SMT sibling shares its core's loads. The workers are pinned one to a physical core
// of the process's CPUs (its affinity mask), the calling thread pins itself to the first of them
// when it first runs (unless run() is told not to: a thread that drives the GPU and computes a
// call's share itself stays where it runs), and pool_cpu_count() leaves the rest of the CPUs the
// process may use to the threads that drive the GPU and serve requests: the siblings where cores
// have them, else one CPU in eight. On two EPYC 7742 sockets with a 61-CPU quota, a pool spinning
// on every CPU of the quota throttled the process in 208 of 211 scheduling periods while it
// decoded, and 59 threads decoded Flash-Next 1.7-4.2% slower than 8, 16, 24 or 32. On a Core Ultra
// 7 270K Plus (24 cores without siblings, a 23-CPU quota) 11 threads decoded Qwen4-35B-A3B at 165
// tokens per second, 20 at 176 and 24 at 60. A quota counts time, not siblings, so a small one
// leaves room for more threads than its share of the cores: with 5.76 of a six-core i7-4930K's 12
// CPUs that model decoded at 65 tokens per second with 2 threads, 71 with 4 and 67 with 5, and with
// a quota of 30 CPUs Flash-Next decoded 3-8% faster with 22 threads than with 15. A six-core
// i5-9600K with a quota of 2.88 ran Tess 4.5 fastest with 2 threads and slowest with 3. A thread
// that drives the GPU pinned to the first core shares it with the spinning service thread:
// Flash-Next's wide calls pinned the executor's thread that way, and eight requests on host experts
// decoded 8 instead of 95 tokens per second on an RTX A6000.

#include "core/worker_group.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace ninfer {

// Logical CPUs this process may keep busy: std::thread's count, bounded by the process affinity
// mask and on Linux by the tightest CPU quota of its cgroup and the cgroups above it (a
// container's, a systemd unit's).
[[nodiscard]] unsigned usable_cpus();
// The same with the fraction of the quota.
[[nodiscard]] double usable_cpu_time();

// That quota in CPUs (cgroup v2 cpu.max, v1 cpu.cfs_quota_us), from the contents of
// `/proc/self/cgroup` and the cgroup mount `cgroup_root`; empty where no level sets one.
[[nodiscard]] std::optional<double> cgroup_cpu_quota(const std::filesystem::path& cgroup_root,
                                                     std::string_view proc_self_cgroup);

// Group-local SMT siblings and Windows efficiency class (highest first).
struct CpuCore {
    unsigned group;
    std::uint64_t mask;
    unsigned efficiency;
};

[[nodiscard]] std::vector<int> select_core_cpus(std::span<const CpuCore> cores, unsigned group,
                                                std::uint64_t allowed);

// One logical CPU of each physical core this process may run on (Linux sysfs topology, Windows
// processor information; every allowed CPU where neither is readable), in CPU order: on a hybrid
// processor the performance cores first, then the efficiency cores.
[[nodiscard]] std::vector<int> physical_core_cpus();

// Where a core stands: its processor, and the CPUs under its last-level cache, those the process
// may not use included. Such a cache serves a die or a core complex of an AMD processor and all of
// most Intel ones. No CPUs where the system does not tell.
struct CoreCache {
    long package = 0;
    std::vector<int> cpus;
    bool operator==(const CoreCache&) const = default;
};

[[nodiscard]] CoreCache core_cache(int cpu);

// The CPU numbers of a kernel list, as in "0-7,16".
[[nodiscard]] std::vector<int> parse_cpu_list(const std::string& list);

// The default thread count of a CPU expert pool, the calling thread included, at least one: one per
// physical core, with one usable CPU in eight left free. Under a quota one device's pool takes
// kQuotaPoolThreads cores, or the process's share of the CPUs it is allowed where that is more, and
// leaves an eighth of the quota and half a CPU free; pools that serve several devices, each of
// which has threads of its own to run, take the share.
inline constexpr std::uint32_t kQuotaPoolThreads = 24;
[[nodiscard]] std::uint32_t pool_cpu_count(std::uint32_t devices = 1);

// The same for `cores` physical cores of `logical` allowed CPUs, of which the process may keep
// `usable` busy: less than `logical` under a quota.
[[nodiscard]] std::uint32_t pool_cpu_count(std::uint32_t cores, std::uint32_t logical,
                                           double usable, std::uint32_t devices = 1);

// The threads of each of `pools` CPU pools pinned side by side (several devices' expert
// deliveries), the first pool's first: together `threads` when the caller sizes them (on Windows at
// most one per physical core, as a pinned pool takes there), else pool_cpu_count(pools). They
// divide as evenly as they go; a pool past them has none.
[[nodiscard]] std::vector<std::uint32_t> shared_pool_threads(std::uint32_t pools,
                                                             std::uint32_t threads);

// Where the pool of a device's disk experts runs. File reads write what its products then read, so
// both keep to one last-level cache where the processor has several: what one die wrote reaches
// another only through the link between them. With the experts in the page cache Qwen4-35B-A3B
// decoded 67-70 tokens per second with 16 threads on a Ryzen 9 9950X (two dies of 8 cores, an RTX
// 5080), 87-90 with 8 on one die and 65-68 with 4 on each; on an EPYC 7443P (groups of 6 cores, a
// quota of 11.5 CPUs, an RTX PRO 4000) 46-49 with 9 threads and 50-55 with 6 in one group. On an
// EPYC 7502 (groups of 4, a Tesla V100) 4 threads were too few: 32 against 38 with 12 to 24. The
// sockets of two Xeon E5-2673 v4 made no difference, but for the one farther from the GPU and the
// file's pages, which decoded 36 instead of 45.
struct FilePoolPlace {
    std::uint32_t threads = 1;
    std::vector<int> readers; // the CPUs for the threads that read the files; empty: any
};

// The place of `threads` workers on the physical cores from `first` on. 0: by default
// pool_cpu_count(devices), and where the processor has several caches alike, at most the cores
// under one, if those are kCacheCores or more. The readers keep to the cache whose cores hold every
// worker, if it has as many CPUs for them.
inline constexpr std::uint32_t kCacheCores = 6;
[[nodiscard]] FilePoolPlace file_pool_place(std::uint32_t threads, std::uint32_t first = 0,
                                            std::uint32_t devices = 1);
// The same for the `caches` of physical_core_cpus(), with the CPUs the process may use, and a
// default of `most` threads.
[[nodiscard]] FilePoolPlace file_pool_place(std::span<const CoreCache> caches, std::uint32_t most,
                                            std::uint32_t threads, std::uint32_t first);

// Keeps the calling thread on `cpus`; false where it cannot.
bool keep_on(std::span<const int> cpus);

// `total` threads divided among `pools` pools as evenly as they go, the first pools' first.
[[nodiscard]] std::vector<std::uint32_t> divide_pool_threads(std::uint32_t pools,
                                                             std::uint32_t total);

// One turn of a spin wait: the processor's pause hint where it has one, a yield elsewhere.
void spin_hint() noexcept;

// A phase's rows of one part (an expert's projection) and one row's relative work.
struct RowPart {
    int rows    = 0;
    double cost = 1.0;
};

// Rows [begin, end) of part `part`.
struct RowTask {
    std::uint32_t part = 0;
    int begin = 0, end = 0;
};

// The parts' rows as about three tasks per thread of about equal work; a task stays in its part
// and starts at a multiple of `quantum` rows.
[[nodiscard]] std::vector<RowTask> row_tasks(std::span<const RowPart> parts, std::uint32_t threads,
                                             int quantum);

class CpuSpinPool {
public:
    // `threads` counts the calling thread: threads - 1 workers. `pin`: one physical core each.
    // Pinned, its threads take the physical cores from the `first`-th on (another pool takes the
    // ones before).
    CpuSpinPool(std::uint32_t threads, bool pin, std::uint32_t first = 0);
    ~CpuSpinPool();
    CpuSpinPool(const CpuSpinPool&)            = delete;
    CpuSpinPool& operator=(const CpuSpinPool&) = delete;

    [[nodiscard]] std::uint32_t threads() const noexcept {
        return std::uint32_t(workers_.size()) + 1;
    }

    [[nodiscard]] bool pinned() const noexcept {
        return caller_pinned_ && pinned_workers_ == workers_.size();
    }

    // When the latest run()'s last job ended (steady clock), on whichever thread ran it; stamped
    // before run() returns.
    [[nodiscard]] std::chrono::steady_clock::time_point finished() const noexcept {
        return std::chrono::steady_clock::time_point(
            std::chrono::steady_clock::duration(complete_.finished.load(std::memory_order_acquire)));
    }

    void spin(bool on);

    template <class Job>
    void run(std::size_t count, Job&& job) {
        run(count, std::forward<Job>(job), [] {});
    }

    // `pin`: the calling thread takes the pool's first core (the thread that serves the pool's
    // requests); false leaves it where it runs, for a thread that also drives the GPU.

    template <class Job, class Side>
    void run(std::size_t count, Job&& job, Side&& side, bool pin = true) {
        if (count == 0) {
            side();
            complete_.finished = std::chrono::steady_clock::now().time_since_epoch().count();
            return;
        }
        if (pin) { pin_caller(); }
        job_.context = &job;
        job_.call    = [](void* context, std::size_t i) {
            (*static_cast<std::remove_reference_t<Job>*>(context))(i);
        };
        const std::uint64_t generation = wake_line_.posted.load(std::memory_order_relaxed) + 1;
        done_.store(0, std::memory_order_relaxed);
        // A claim runs a job only when the run size names the ticket's generation.
        job_.size.store(generation << 32 | count, std::memory_order_release);
        ticket_.store(generation << 32, std::memory_order_release);
        {
            std::lock_guard lock(mutex_);
            wake_line_.posted.store(generation, std::memory_order_release);
        }
        wake_.notify_all();
        // The jobs reference the caller's frame: a failing side still waits for them.
        std::exception_ptr side_failure;
        try {
            side();
        } catch (...) { side_failure = std::current_exception(); }
        drain();
        // The thread whose part ends the run stamps its end and then marks the generation
        // complete.
        while (complete_.generation.load(std::memory_order_acquire) != generation) { spin_hint(); }
        auto failure = std::exchange(failure_, nullptr);
        if (side_failure) { std::rethrow_exception(side_failure); }
        if (failure) { std::rethrow_exception(failure); }
    }

private:
    void drain();
    // Adds a part's `ran` jobs of the run `size` names; the part that ends the run stamps it.
    void finish(std::uint64_t size, std::size_t ran);
    void work(int cpu);
    void pin_caller();

    int caller_cpu_     = -1;
    std::atomic<bool> caller_pinned_{false};
    std::atomic<unsigned> pinned_workers_{0};
    std::thread::id caller_;
    // What the waiting workers read: written once per run and by spin() and the destructor.
    struct alignas(64) WakeLine {
        std::atomic<std::uint64_t> posted{0}; // the latest run's generation
        std::atomic<bool> spinning{false}, stop{false};
    } wake_line_;
    // The run's job, read by every claim.
    struct alignas(64) JobLine {
        void (*call)(void*, std::size_t) = nullptr;
        void* context                    = nullptr;
        std::atomic<std::uint64_t> size{0}; // generation << 32 | count
    } job_;
    alignas(64) std::atomic<std::uint64_t> ticket_{0}; // generation << 32 | next index
    alignas(64) std::atomic<std::size_t> done_{0};
    struct alignas(64) CompleteLine {
        std::atomic<std::uint64_t> generation{0}; // the generation whose last job has ended
        std::atomic<std::chrono::steady_clock::rep> finished{0};
    } complete_;
    alignas(64) std::mutex mutex_;
    std::mutex failure_mutex_;
    std::condition_variable wake_;
    std::exception_ptr failure_;
    WorkerGroup<std::atomic<bool>> workers_{mutex_, wake_line_.stop, wake_};
};

} // namespace ninfer
