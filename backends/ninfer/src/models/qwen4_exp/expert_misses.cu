#include "ninfer/expert_limits.h"
#include "models/qwen4_exp/expert_misses.h"

#include "models/qwen4_exp/expert_demand.h"
#include "models/qwen4_exp/expert_stream.h"

#include "core/cpu_spin_pool.h"
#include "core/device_buffer.h"
#include "core/device_poll.cuh"
#include "core/device_wait.h"
#include "core/expert_direct.h"
#include "core/expert_mirror.h"
#include "core/expert_split.h"
#include "core/file_read_pool.h"
#include "core/mapped_host_copy.h"
#include "core/pinned_memory.h"
#include "models/qwen4_exp/expert_files.h"
#include "ops/moe_experts/gguf_expert_cpu.h"

#include <cuda/atomic>
#include <cuda_bf16.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace ninfer::models::qwen4_exp {
namespace {

// Buffers hold the largest MissLayer::top across layers and the widest hidden state.
constexpr int kMaxHidden      = 2560;
constexpr int kSplitThreads   = kMaxExperts / 2; // two expert flags a thread
constexpr std::uint64_t kTail = 256;
constexpr std::uint64_t kAlign = 256;
// Disk experts with direct reads: each rank's window, at least its largest projection's covers.
constexpr std::uint64_t kMissWindowBytes = 64ULL << 20;
constexpr int kRanges          = int(std::tuple_size_v<ExpertCache::Ranges>);

constexpr std::int64_t kKeepAliveNs = std::chrono::nanoseconds(kMissKeepAlive).count();
constexpr std::int64_t kCpuSpinNs   = std::chrono::nanoseconds(std::chrono::milliseconds(500)).count();
// How often a sleeping service looks for a request: a replayed layer posts one from the device,
// and no host call wakes the service for it.
constexpr std::chrono::milliseconds kAsleepPoll{10};

std::uint64_t aligned(std::uint64_t value) { return (value + kAlign - 1) / kAlign * kAlign; }

using Atomic = cuda::atomic_ref<std::uint32_t, cuda::thread_scope_system>;

// One device's doorbell in pinned host memory, read and written by both sides.
struct Mailbox {
    alignas(64) std::uint32_t requested = 0; // device: the last posted request
    std::uint32_t layer = 0, tokens = 0, missing = 0;
    alignas(64) std::uint32_t prepared = 0; // host: the last request ready
};

// [ranges[2i], ranges[2i + 1]) for i < kRanges: a layer's cached blocks.
__device__ __forceinline__ bool in_ranges(std::uintptr_t at, const std::uintptr_t* ranges) {
    bool in = false;
#pragma unroll
    for (int i = 0; i < kRanges; ++i) { in = in || (at >= ranges[2 * i] && at < ranges[2 * i + 1]); }
    return in;
}

// Splits a call's pairs: a pair whose expert's gate entry lies in the layer's cached storage stays
// in `cached` (else -1); every other expert is listed once in `missing`. With `keep_ranks` above
// zero, an uncached expert that every token of the call ranks at or past that position
// is left out instead: its pairs add nothing and the others keep their router weights. The
// pairs (and, for the CPU, the input: `m_vectors` 16-byte words) reach the host and need[1] counts
// the missing experts; with `post` and missing experts the request is posted too (need[0], else 0).
// Beside a disk stream: every call's routes, in the order the device runs them, for the stream's
// shares (ExpertStream::observe), which the service counts before each request's admissions as
// prepare() counts a call's before it takes slots. Entry n sits at n % kRouteEntries: the layer, the
// pairs, the missing experts and the pairs' expert IDs; its stamp, n + 1 once written. A pass and the
// draft steps after it write a few hundred at most before the host counts them.
constexpr std::uint32_t kRouteEntries = 2048;
struct RouteRing {
    std::int32_t* entries  = nullptr; // host: kRouteEntries entries of `stride` words
    std::uint32_t* stamps  = nullptr; // host
    std::uint32_t* next    = nullptr; // device: the next entry's number
    std::uint32_t stride   = 0;
};

__global__ void __launch_bounds__(kSplitThreads)
    split_kernel(const std::int32_t* __restrict__ ids, int pairs, int experts,
                 const void* const* __restrict__ gate, const std::uintptr_t* __restrict__ ranges,
                 std::int32_t* __restrict__ cached, std::int32_t* __restrict__ host_ids,
                 std::int32_t* __restrict__ host_missing, std::int32_t* __restrict__ missing_ids,
                 std::int32_t* product_count, const uint4* __restrict__ m,
                 uint4* __restrict__ host_m, int m_vectors, Mailbox* box,
                 std::uint32_t layer, int tokens, int top, int keep_ranks, bool post,
                 std::uint32_t* need, RouteRing ring) {
    __shared__ unsigned char missing[kMaxExperts];
    __shared__ int warp_total[kSplitThreads / 32];
    __shared__ int count;
    __shared__ std::uint32_t entry_number;
    for (int e = threadIdx.x; e < kMaxExperts; e += blockDim.x) { missing[e] = 0; }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int e = ids[p];
        bool resident = false;
        if (e >= 0 && e < experts) {
            resident = in_ranges(reinterpret_cast<std::uintptr_t>(gate[e]), ranges);
            // Pairs come in rank order, `top` a token (the route's, largest weight first).
            if (!resident && (keep_ranks == 0 || p % top < keep_ranks)) { missing[e] = 1; }
        }
        cached[p]      = resident ? e : -1;
        missing_ids[p] = -1; // the service rewrites the missing pairs' entries of a request
    }
    __syncthreads();
    // The missing experts in ascending order: thread t holds experts 2t and 2t + 1, a block scan
    // places them.
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool first = missing[2 * threadIdx.x] != 0, second = missing[2 * threadIdx.x + 1] != 0;
    const int own    = int(first) + int(second);
    int scan         = own;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_up_sync(0xFFFFFFFFu, scan, offset);
        if (lane >= offset) { scan += other; }
    }
    if (lane == 31) { warp_total[warp] = scan; }
    __syncthreads();
    if (threadIdx.x == 0) {
        int total = 0;
        for (int w = 0; w < kSplitThreads / 32; ++w) {
            const int here = warp_total[w];
            warp_total[w]  = total;
            total += here;
        }
        count = total;
        if (ring.entries != nullptr) { entry_number = atomicAdd(ring.next, 1U); }
    }
    __syncthreads();
    if (ring.entries != nullptr) {
        // The call's routes reach the ring before its request is posted.
        const std::uint32_t at = entry_number % kRouteEntries;
        std::int32_t* entry    = ring.entries + std::size_t(at) * ring.stride;
        if (threadIdx.x == 0) {
            entry[0] = std::int32_t(layer);
            entry[1] = pairs;
            entry[2] = count;
        }
        for (int p = threadIdx.x; p < pairs; p += blockDim.x) { entry[3 + p] = ids[p]; }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            Atomic(ring.stamps[at]).store(entry_number + 1, cuda::memory_order_release);
        }
    }
    if (count == 0) {
        // No request: stage two adds nothing.
        if (threadIdx.x == 0) {
            *product_count = 0;
            need[0]        = 0;
            need[1]        = 0;
        }
        return;
    }
    const int at = warp_total[warp] + scan - own;
    if (first) { host_missing[at] = 2 * threadIdx.x; }
    if (second) { host_missing[at + int(first)] = 2 * threadIdx.x + 1; }
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) { host_ids[p] = ids[p]; }
    if (host_m != nullptr) {
        // Sixteen bytes a store: a wide call's input is up to 320 KiB (a latent layer's pair inputs
        // up to 1.3 MiB).
        for (int i = threadIdx.x; i < m_vectors; i += blockDim.x) { host_m[i] = m[i]; }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        need[1] = std::uint32_t(count);
        if (!post) {
            need[0] = 0;
            return;
        }
        const std::uint32_t sequence = Atomic(box->requested).load(cuda::memory_order_relaxed) + 1;
        box->layer   = layer;
        box->tokens  = std::uint32_t(tokens);
        box->missing = std::uint32_t(count);
        need[0]      = sequence;
        Atomic(box->requested).store(sequence, cuda::memory_order_release);
    }
}

__global__ void wait_kernel(Mailbox* box, const std::uint32_t* need, std::uint64_t limit_ns) {
    const std::uint32_t sequence = *need;
    if (sequence == 0) { return; }
    core::HostAnswerWait wait(limit_ns);
    while (Atomic(box->prepared).load(cuda::memory_order_acquire) != sequence) { wait.pause(128); }
}

// A device table entry change of an admission: `expert` now reads `at`.
// Entry `expert` of a layer's gate, up and down tables: the admitted expert's slot, or a victim's
// entries (a stream's victim may be another layer's).
struct TablePatch {
    const void** table[3] = {};
    std::int32_t expert   = -1;
    const void* at[3]     = {};
};

__global__ void patch_kernel(const TablePatch* patches, int count) {
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const TablePatch patch = patches[i];
        for (int k = 0; k < 3; ++k) { patch.table[k][patch.expert] = patch.at[k]; }
    }
}

// A request's copy kernel segments (core/mapped_host_copy.h) an expert: an admission's three
// projections, the zeros a larger down left after its down in a stream slot and the table entries
// of its two patches, or a staged expert's projections (each one, or a direct read's runs) and its
// down's zeros. One list holds a whole request.
constexpr std::size_t kAdmissionSegments = 3 + 1 + 2 * 3;

bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    return status != cudaStreamCaptureStatusNone;
}

} // namespace

struct ExpertMisses::Impl {
    struct Rank {
        bool used = false;
        std::unique_ptr<PinnedHostBuffer> box_memory;
        Mailbox* box = nullptr;
        // missing_device: a narrow call's missing pairs, or two halves of a wide call's rounds'.
        DeviceBuffer cached_ids, missing_device, staging;
        // [0]: the call's request, 0 without one; [1]: its missing experts.
        std::unique_ptr<PinnedHostBuffer> need;
        // Wide calls: each round's missing pairs, [round][pairs]; the split's completion; each
        // staging half's last round copied (copies stream) and its products done (compute stream).
        std::unique_ptr<PinnedHostBuffer> round_ids;
        cudaEvent_t split_done = nullptr;
        std::array<cudaEvent_t, 2> round_copied{}, round_free{};
        std::uint32_t wide_tokens = 0; // the last wide call's
        // Host-written stage-two inputs, read by the GPU across the bus.
        std::unique_ptr<PinnedHostBuffer> tables;   // [3][512] expert pointers
        std::unique_ptr<PinnedHostBuffer> missing_ids, products, product_pairs, product_count;
        std::unique_ptr<PinnedHostBuffer> host_ids, host_missing, host_m;
        std::unique_ptr<PinnedHostBuffer> file_staging; // disk experts, two halves
        // Disk experts with direct reads (core/expert_direct.h): the window the staged experts'
        // reads land in, the bytes used from its start, and the event the copies out of it
        // record before it is refilled.
        std::unique_ptr<DirectExpertWindow> window;
        std::uint64_t window_used = 0;
        cudaEvent_t window_free   = nullptr;
        std::vector<DirectRead> window_reads;
        std::unique_ptr<PinnedHostBuffer> patches;      // one request's table changes
        cudaStream_t copies    = nullptr;
        // With the copy kernel: the copies of the request being served, published to the launch a
        // narrow call enqueues on its stream before its second stage (await), and the request last
        // published.
        std::unique_ptr<SegmentCopies> segments;
        std::uint32_t published = 0;
        // Whether the last narrow call waits for CPU products (begin): its stream also waits for
        // `prepared` after the copies.
        bool cpu_input = false;
        // Whether the last narrow call copies with the copy kernel (begin; kernel_tokens).
        bool kernel_call = false;
        // The copy kernel's megabytes of the last request the balance times, read at the next.
        double timed_megabytes = 0;
        cudaEvent_t copying    = nullptr; // balance only: before a request's copies
        cudaEvent_t copied     = nullptr; // after them (timed for the balance)
        std::uint32_t served   = 0;
        // Beside a disk stream: the calls' routes (RouteRing) and the next entry to count.
        std::unique_ptr<PinnedHostBuffer> route_entries, route_stamps;
        DeviceBuffer route_next;
        std::uint32_t route_read = 0;
        ExpertSplit split; // the balance: this device's copy and CPU times
        // Wide calls' balance, fitted to their own copies and CPU products; the timing events of a
        // call's copies up to its second round, read at the next wide call.
        ExpertSplit wide_split;
        cudaEvent_t wide_copying = nullptr, wide_copied = nullptr;
        double wide_megabytes    = 0; // the last wide call's timed copies, 0 when none
    };

    DeviceContext& device;
    std::vector<MissLayer> layers;
    ExpertCache* cache   = nullptr;
    ExpertStream* stream = nullptr;
    // Per layer: its cached blocks as four device words, read by the kernels (captured graphs
    // see a change).
    std::vector<DeviceBuffer> ranges;
    std::size_t originals = 0; // the artifact's files; a drive mirror's copies follow
    MissOptions options;
    std::vector<Rank> ranks;
    std::uint32_t pair_capacity = 0;   // pairs of the widest call
    std::uint32_t narrow_tokens = 0;   // tokens of the widest narrow call
    std::uint32_t cpu_tokens    = 0;   // tokens of the widest call the CPU shares
    std::uint32_t max_rounds    = 0;   // rounds of the widest wide call
    std::uint64_t half_bytes = 0, file_half_bytes = 0;
    std::unique_ptr<CpuSpinPool> pool;
    ops::GgufCpuBackend backend = ops::GgufCpuBackend::Automatic;
    std::uint32_t cpu_threads   = 0; // the pool's workers and the service thread
    bool disk = false;
    // A narrow request's copies run as a kernel on its call's stream once the service published
    // them, instead of copy-engine copies on the rank's copy stream (MissOptions::copy_kernel).
    bool copy_kernel = false;
    // The widest narrow call the copy kernel serves: every narrow call, or where only the
    // executor's read-ahead asks for the kernel, those up to kReadAheadMissTokens. The service
    // copies a wider one with the copy engine.
    std::uint32_t kernel_tokens  = 0;
    std::size_t segment_capacity = 0; // a request's copy kernel segments

    // The files of experts that no pinned block holds, and the request's reads of them and the
    // copies that wait for those reads (read_files()).
    struct FileCopy {
        void* target       = nullptr;
        const void* source = nullptr;
        std::uint64_t bytes = 0;
    };

    std::unique_ptr<ExpertReader> own_reader;
    const ExpertReader* reader = nullptr;
    // Reads of wide calls, of a drive's experts, and all without CPU workers.
    std::unique_ptr<FileReadPool> read_pool;
    std::vector<FileRead> file_reads;
    std::vector<FileCopy> file_copies;
    // The layer's experts the request put into cache slots whose bytes are still to be read; with
    // the stream, every admission since the last reads (a copy from pinned memory may wait for
    // the request's copy kernel, which a failed read never publishes), whose entries the stream's
    // next table upload would otherwise name.
    std::vector<std::int32_t> file_admissions;
    // Whether some disk expert lies in host memory, in the pinned or the locked block.
    bool partly_pinned = false;

    // CPU work of one request.
    struct CpuExpert {
        std::int32_t expert = -1;
        std::vector<std::int32_t> pairs, tokens; // pair index and its token, per column
        std::array<const std::uint8_t*, 3> bytes{};
        ops::GgufCpuActivation input, input_up, middle; // input_up: an up of another format
        std::vector<float> gate, up;
        std::vector<std::uint16_t> middle_bf16;
        std::int32_t first = 0; // its first pair's product row
        bool every_token   = false; // routed by every token: reads the shared inputs
    };

    // A 512-value piece of a token's input (`up`: for the up format), or a pair's whole middle.
    struct Piece {
        std::uint32_t job = 0;
        int token = 0, part = 0;
        bool up = false;
    };

    // Rows per task are a multiple of 16: 64 bytes of a task's FP32 outputs.
    static constexpr int kRowQuantum = 16;
    std::vector<CpuExpert> cpu_experts;
    ops::GgufCpuActivation shared, shared_up; // the request's tokens, quantized once per format
    std::vector<Piece> pieces;
    std::vector<RowPart> parts;
    std::vector<RowTask> tasks;

    mutable std::mutex stats_mutex;
    MissStats counters;
    std::atomic<std::int64_t> deadline{0};
    // The CPU workers spin until cpu_until (steady ns), kCpuSpinNs after the last call whose
    // misses they computed; calls with none (every expert cached, no CPU share) leave them
    // asleep, and a call that has some wakes them.
    std::atomic<std::int64_t> cpu_until{0};
    std::atomic<bool> stopping{false};
    std::mutex wake_mutex;
    std::condition_variable wake;
    std::mutex failure_mutex;
    std::exception_ptr failure;
    // The ring's reads: the service's before a request, the executor's after a pass.
    std::mutex route_mutex;
    std::thread service;

    Impl(DeviceContext& d, std::vector<MissLayer> l, std::vector<std::filesystem::path> paths,
         MissOptions o, ExpertCache* c, ExpertStream* st)
        : device(d), layers(std::move(l)), cache(c), stream(st), options(o), ranks(d.size()) {
        if (options.token_capacity == 0 || options.token_capacity > (1U << 16) || layers.empty() ||
            !std::isfinite(options.cpu_share) || options.cpu_share < 0 ||
            options.cpu_share > 1 || (options.cpu_balance && options.cpu_share != 0) ||
            options.tail_skip_rank >= std::uint32_t(kMaxExpertsPerToken)) {
            throw std::invalid_argument("expert misses: invalid capacity, CPU share or tail skip");
        }
        std::uint32_t max_top = 0;
        const bool constrained = constrained_expert_copies(d);
        copy_kernel = options.copy_kernel.value_or(
            copy_kernel_default(true, constrained, options.read_ahead));
        narrow_tokens = std::min(options.token_capacity, kNarrowMissTokens);
        kernel_tokens = !copy_kernel ? 0
                        : options.copy_kernel.value_or(copy_kernel_default(true, constrained))
                              ? narrow_tokens
                              : std::min(narrow_tokens, kReadAheadMissTokens);
        cpu_tokens    = std::min(options.token_capacity, kCpuMissTokens);
        // The largest expert's staged bytes, its file bytes, its largest projection's direct
        // covers, and the most experts a layer has.
        std::uint64_t largest = 0, largest_file = 0, largest_cover = 0, widest = 0;
        std::size_t most_runs = 1;
        for (const auto& layer : layers) {
            for (const auto& p : layer.projections) {
                if (!p.device.empty() && p.device.size() != p.host.size()) {
                    throw std::invalid_argument("expert misses: host and device alias counts differ");
                }
                if (!p.p51.mask.empty() &&
                    (&p != &layer.projections[2] || p.p51.mask.size() != layer.experts)) {
                    throw std::invalid_argument("expert misses: only down matrices mix formats");
                }
                for (const auto& location : p.located) {
                    partly_pinned       = partly_pinned || location.pinned != nullptr ||
                                    location.locked != nullptr;
                    std::uint64_t cover = 0;
                    for (const auto& run : location.runs) {
                        cover += direct_cover(run.offset, run.bytes);
                    }
                    largest_cover = std::max(largest_cover, cover);
                    most_runs     = std::max(most_runs, location.runs.size());
                }
            }
            if (layer.rank >= ranks.size() || layer.top == 0 || layer.top > std::uint32_t(kMaxExpertsPerToken) ||
                options.tail_skip_rank >= layer.top || layer.experts < layer.top ||
                layer.experts > kMaxExperts || !layer.gate_table ||
                layer.projections[2].rows > kMaxHidden) {
                throw std::invalid_argument("expert misses: invalid layer");
            }
            std::uint64_t bytes = 0;
            for (const auto& p : layer.projections) {
                bytes += aligned(std::uint64_t(p.p51.widest(p.expert_bytes)));
            }
            largest                = std::max(largest, bytes + kTail);
            largest_file           = std::max(largest_file, bytes);
            widest                 = std::max<std::uint64_t>(widest, layer.experts);
            max_top = std::max(max_top, layer.top);
            disk    = disk || !layer.projections[0].located.empty();
            ranks[layer.rank].used = true;
            if (layer.admit && (cache == nullptr) == (stream == nullptr)) {
                throw std::invalid_argument("expert misses: admission needs a cache or a stream");
            }
        }
        // A request's experts each take an admission's segments or a staged expert's, and its
        // missing pairs one more.
        segment_capacity =
            std::size_t(kMaxExperts) * std::max(kAdmissionSegments, 3 * most_runs + 1) + 64;
        for (const auto& layer : layers) {
            RankBinding bind(device, layer.rank);
            ranges.emplace_back(2 * kRanges * sizeof(std::uintptr_t));
            write_ranges(ranges.back(), layer.resident);
        }
        if (disk) {
            reader = cache ? cache->reader() : nullptr;
            if (!reader) {
                own_reader = std::make_unique<ExpertReader>(paths, options.disk.mirror);
                reader     = own_reader.get();
            }
        }
        originals = paths.size();
        std::vector<std::filesystem::path> window_files = paths;
        for (const auto& path : expert_mirror_files(paths, options.disk.mirror)) {
            window_files.push_back(path);
        }
        // Every serving rank reads directly, or none does.
        bool direct = disk && options.disk.direct != ExpertDirect::Off;
        half_bytes = std::max<std::uint64_t>(options.staging_bytes / 2, largest * 2);
        half_bytes = half_bytes / kAlign * kAlign;
        // Every missing expert of a narrow call passes through a half of the file staging: a
        // staged one on its way to the device staging, and one the GPU reads across the bus or
        // the CPU computes for the whole call. A half holds a narrow call's every distinct expert,
        // and a wide round's, which fills at most a device staging half.
        if (disk) {
            const std::uint64_t narrow_experts =
                std::min<std::uint64_t>(std::uint64_t(narrow_tokens) * max_top, widest);
            file_half_bytes = std::max(half_bytes, narrow_experts * largest_file);
            file_half_bytes = (file_half_bytes + kAlign - 1) / kAlign * kAlign;
        }
        // A wide round holds at least half_bytes / largest experts, which a layer has at most
        // kMaxExperts of.
        const std::uint64_t per_round = half_bytes / largest;
        max_rounds = options.token_capacity > kNarrowMissTokens
                         ? std::uint32_t((kMaxExperts + per_round - 1) / per_round)
                         : 0;
        pair_capacity = options.token_capacity * max_top;
        const std::size_t narrow_pairs = std::size_t(narrow_tokens) * max_top;
        const std::size_t cpu_pairs    = std::size_t(cpu_tokens) * max_top;
        // The CPU's input and products of the widest call it shares: hidden columns, or a latent
        // layer's pair inputs and its products `latent_width` long.
        std::size_t input_bytes = std::size_t(cpu_tokens) * kMaxHidden * 2;
        std::size_t product_width = kMaxHidden;
        for (const auto& layer : layers) {
            if (layer.latent_width <= 0) { continue; }
            if (layer.latent_width % 256 != 0 ||
                (!layer.latent_scales.empty() && layer.latent_scales.size() != 3 * layer.experts)) {
                throw std::invalid_argument("expert misses: invalid latent layer");
            }
            input_bytes = std::max(input_bytes, ops::moe_latent_gguf_input_bytes(
                                                    std::int32_t(cpu_pairs), layer.latent_width));
            product_width = std::max(product_width, std::size_t(layer.latent_width));
        }
        // A CPU share needs a layer whose formats have CPU products.
        const bool cpu = (options.cpu_share > 0 || options.cpu_balance) &&
                         std::any_of(layers.begin(), layers.end(), [](const MissLayer& layer) {
                             return std::all_of(layer.projections.begin(), layer.projections.end(),
                                                [](const auto& p) { return ops::gguf_cpu_supported(p.format); });
                         });
        for (std::size_t r = 0; r < ranks.size(); ++r) {
            Rank& rank = ranks[r];
            if (!rank.used) { continue; }
            RankBinding bind(device, r);
            rank.box_memory = std::make_unique<PinnedHostBuffer>(sizeof(Mailbox));
            rank.box        = ::new (rank.box_memory->data()) Mailbox();
            rank.cached_ids     = DeviceBuffer(std::size_t(pair_capacity) * 4);
            rank.missing_device = DeviceBuffer(2 * std::size_t(pair_capacity) * 4);
            rank.staging    = DeviceBuffer(2 * half_bytes);
            rank.staging.fill(0);
            rank.need          = std::make_unique<PinnedHostBuffer>(64);
            std::memset(rank.need->data(), 0, rank.need->size());
            rank.tables        = std::make_unique<PinnedHostBuffer>(3 * kMaxExperts * sizeof(void*));
            std::memset(rank.tables->data(), 0, rank.tables->size());
            rank.missing_ids   = std::make_unique<PinnedHostBuffer>(narrow_pairs * 4);
            rank.product_pairs = std::make_unique<PinnedHostBuffer>(cpu_pairs * 4);
            rank.product_count = std::make_unique<PinnedHostBuffer>(64);
            rank.products      = std::make_unique<PinnedHostBuffer>(
                cpu ? cpu_pairs * product_width * 4 : 64);
            rank.host_ids      = std::make_unique<PinnedHostBuffer>(std::size_t(pair_capacity) * 4);
            rank.host_missing  = std::make_unique<PinnedHostBuffer>(kMaxExperts * 4);
            rank.host_m        = cpu ? std::make_unique<PinnedHostBuffer>(input_bytes) : nullptr;
            if (stream) {
                rank.route_entries = std::make_unique<PinnedHostBuffer>(
                    std::size_t(kRouteEntries) * (3 + std::size_t(pair_capacity)) * 4);
                rank.route_stamps = std::make_unique<PinnedHostBuffer>(kRouteEntries * 4);
                std::memset(rank.route_stamps->data(), 0, rank.route_stamps->size());
                rank.route_next = DeviceBuffer(4);
                rank.route_next.fill(0);
            }
            if (max_rounds > 0) {
                rank.round_ids = std::make_unique<PinnedHostBuffer>(std::size_t(max_rounds) *
                                                                    pair_capacity * 4);
                CUDA_CHECK(cudaEventCreateWithFlags(&rank.split_done, cudaEventDisableTiming));
                for (int h = 0; h < 2; ++h) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&rank.round_copied[std::size_t(h)],
                                                        cudaEventDisableTiming));
                    CUDA_CHECK(cudaEventCreateWithFlags(&rank.round_free[std::size_t(h)],
                                                        cudaEventDisableTiming));
                }
            }
            if (disk) { rank.file_staging = std::make_unique<PinnedHostBuffer>(2 * file_half_bytes); }
            if (direct) {
                rank.window =
                    open_direct_window(options.disk, device.rank(r).device, window_files,
                                       std::max(kMissWindowBytes, largest_cover), "expert misses");
                direct = rank.window != nullptr;
                if (direct) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&rank.window_free, cudaEventDisableTiming));
                }
            }
            rank.patches = std::make_unique<PinnedHostBuffer>(2 * kMaxExperts * sizeof(TablePatch));
            // With the copy kernel this stream carries only wide calls' copy-engine copies.
            rank.copies = create_copy_stream();
            if (copy_kernel) {
                rank.segments = std::make_unique<SegmentCopies>(rank.copies, segment_capacity);
            }
            if (kernel_tokens < narrow_tokens) {
                // Timed only for the balance, which reads the copies' durations.
                const unsigned timing =
                    options.cpu_balance ? cudaEventDefault : cudaEventDisableTiming;
                if (options.cpu_balance) { CUDA_CHECK(cudaEventCreate(&rank.copying)); }
                CUDA_CHECK(cudaEventCreateWithFlags(&rank.copied, timing));
            }
            if (options.cpu_balance && cpu && max_rounds > 0) {
                CUDA_CHECK(cudaEventCreate(&rank.wide_copying));
                CUDA_CHECK(cudaEventCreate(&rank.wide_copied));
            }
            // Load every kernel the misses launch now: a lazy load while a layer waits on the
            // device for this service could wait for that layer (see the executor's pass()). The
            // copy kernel loaded with its queue.
            patch_kernel<<<1, 32, 0, rank.copies>>>(nullptr, 0);
            wait_kernel<<<1, 1, 0, rank.copies>>>(
                rank.box, static_cast<const std::uint32_t*>(rank.need->data()),
                host_answer_limit_ns());
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(ninfer::wait_for_stream(rank.copies));
        }
        if (!direct) {
            for (auto& rank : ranks) { rank.window.reset(); }
        }
        FilePoolPlace place;
        if (cpu) {
            // By default one thread per physical core, this service's included; pinned, since the
            // products read the experts at memory speed and a core's two threads share its loads.
            // With every expert on disk they compute from bytes just read.
            const auto devices = std::uint32_t(ranks.size());
            if (disk && !partly_pinned) {
                place = file_pool_place(options.cpu_threads, 0, devices);
            } else {
                place.threads =
                    options.cpu_threads != 0 ? options.cpu_threads : pool_cpu_count(devices);
            }
            pool        = std::make_unique<CpuSpinPool>(place.threads, true);
            backend     = ops::gguf_cpu_backend_selected(ops::GgufCpuBackend::Automatic);
            cpu_threads = pool->threads();
        }
        if (disk) {
            read_pool = std::make_unique<FileReadPool>(
                expert_read_files(paths, options.disk.mirror), std::move(place.readers));
        }
        service = std::thread([this] { serve(); });
    }

    ~Impl() {
        try {
            device.synchronize();
        } catch (...) {}
        {
            std::lock_guard lock(wake_mutex);
            stopping.store(true);
        }
        wake.notify_all();
        if (service.joinable()) { service.join(); }
        for (auto& rank : ranks) {
            if (rank.copies) { cudaStreamDestroy(rank.copies); }
            if (rank.copying) { cudaEventDestroy(rank.copying); }
            if (rank.copied) { cudaEventDestroy(rank.copied); }
            if (rank.window_free) { cudaEventDestroy(rank.window_free); }
            if (rank.split_done) { cudaEventDestroy(rank.split_done); }
            if (rank.wide_copying) { cudaEventDestroy(rank.wide_copying); }
            if (rank.wide_copied) { cudaEventDestroy(rank.wide_copied); }
            for (cudaEvent_t event : rank.round_copied) {
                if (event) { cudaEventDestroy(event); }
            }
            for (cudaEvent_t event : rank.round_free) {
                if (event) { cudaEventDestroy(event); }
            }
        }
    }

    static void write_ranges(DeviceBuffer& buffer, const ExpertCache::Ranges& resident) {
        std::uintptr_t words[2 * kRanges];
        for (int i = 0; i < kRanges; ++i) {
            words[2 * i]     = resident[std::size_t(i)].first;
            words[2 * i + 1] = resident[std::size_t(i)].second;
        }
        CUDA_CHECK(ninfer::copy_and_wait(buffer.p, words, sizeof(words), cudaMemcpyHostToDevice));
    }

    void remember_failure() noexcept {
        std::lock_guard lock(failure_mutex);
        if (!failure) { failure = std::current_exception(); }
    }

    // A disk expert's projection in the pinned block (host experts it holds,
    // ExpertLocation::pinned), which needs no read; else null.
    static const std::byte* held(const MissLayer::Projection& projection, std::int32_t expert) {
        return projection.located.empty() ? nullptr
                                          : projection.located[std::size_t(expert)].pinned;
    }

    static const std::byte* held_device(const MissLayer::Projection& projection,
                                        std::int32_t expert) {
        if (projection.located.empty()) { return nullptr; }
        const auto& location = projection.located[std::size_t(expert)];
        return location.pinned_device ? location.pinned_device : location.pinned;
    }

    static const void* host_expert_source(const MissLayer::Projection& projection,
                                          std::int32_t expert, bool kernel) {
        const std::size_t e = std::size_t(expert);
        return kernel && !projection.device.empty() ? projection.device.at(e)
                                                     : projection.host.at(e);
    }

    // Plans the reads of one projection of a disk expert into the request's file staging, where
    // read_files() brings its bytes; their place.
    std::byte* fetch(const MissLayer::Projection& projection, std::int32_t expert,
                     std::byte* file_staging, std::uint64_t& file_used) {
        const auto bytes = std::uint64_t(projection.bytes_of(expert));
        if (file_used + bytes > file_half_bytes) {
            throw std::runtime_error("expert misses: file staging exhausted");
        }
        std::byte* const at = file_staging + file_used;
        reader->plan(projection.located[std::size_t(expert)], at, file_reads);
        file_used += aligned(bytes);
        return at;
    }

    // Cuts reads into pieces of about half a thread's part of them all, at pages of the file, so
    // that a few experts' misses keep every thread at work.
    static void cut_evenly(std::vector<FileRead>& reads, std::uint32_t threads) {
        constexpr std::size_t kPage = 4096, kLeast = 64ULL << 10;
        std::size_t total = 0;
        for (const auto& read : reads) { total += read.destination.size(); }
        const std::size_t piece =
            std::max(kLeast, (total / (2 * std::size_t(threads)) + kPage) / kPage * kPage);
        const std::size_t count = reads.size();
        for (std::size_t i = 0; i < count; ++i) {
            FileRead rest = reads[i];
            bool first    = true;
            while (rest.destination.size() > piece) {
                const std::size_t bytes = piece - std::size_t(rest.offset % kPage);
                FileRead part           = rest;
                part.destination        = rest.destination.first(bytes);
                if (first) {
                    reads[i] = part;
                } else {
                    reads.push_back(part);
                }
                first = false;
                rest.offset += bytes;
                rest.destination = rest.destination.subspan(bytes);
                if (rest.source != nullptr) { rest.source += bytes; }
            }
            if (!first) { reads.push_back(rest); }
        }
    }

    // Runs the planned reads, several at once. The CPU workers, which spin while requests come,
    // copy a narrow call's from the page cache. The read pool takes those of a drive, which wants
    // more requests than there may be workers, and a wide call's, which overlap the workers'
    // products. A failed read leaves the request's admissions out of the cache.
    void read_files(std::uint32_t layer, Rank& rank, bool wide = false) {
        if (file_reads.empty()) { return; }
        const auto started = now_ns();
        try {
            if (pool && !wide && !read_pool->from_drive()) {
                cut_evenly(file_reads, pool->threads());
                std::atomic<std::uint64_t> busy{0};
                std::atomic<std::size_t> bytes{0}, reads{0}; // of the files
                cpu_until.store(now_ns() + kCpuSpinNs, std::memory_order_relaxed);
                pool->run(file_reads.size(), [&](std::size_t i) {
                    const FileRead& read = file_reads[i];
                    const auto begun     = now_ns();
                    reader->run(read);
                    if (read.source != nullptr) { return; }
                    busy.fetch_add(std::uint64_t(now_ns() - begun), std::memory_order_relaxed);
                    bytes.fetch_add(read.destination.size(), std::memory_order_relaxed);
                    reads.fetch_add(1, std::memory_order_relaxed);
                });
                read_pool->note(bytes.load(), reads.load(), busy.load());
            } else {
                read_pool->read(file_reads);
            }
        } catch (...) {
            if (!file_admissions.empty()) {
                CUDA_CHECK(ninfer::wait_for_stream(rank.copies)); // a wide call's patches
                if (cache) {
                    cache->revoke(layer, file_admissions);
                } else {
                    stream->revoke(layer, file_admissions);
                }
            }
            forget_files();
            throw;
        }
        const auto elapsed  = now_ns() - started;
        std::uint64_t bytes = 0;
        for (const auto& piece : file_reads) { bytes += piece.destination.size(); }
        {
            std::lock_guard lock(stats_mutex);
            counters.buffered_bytes += bytes;
            counters.buffered_read_ns += std::uint64_t(elapsed);
        }
        file_reads.clear();
        file_admissions.clear();
    }

    void forget_files() {
        file_reads.clear();
        file_copies.clear();
        file_admissions.clear();
    }

    // Queues the copies that waited for read_files().
    void copy_files(Rank& rank, bool kernel) {
        for (const FileCopy& copy : file_copies) {
            queue_copy(rank, kernel, copy.target, copy.source, copy.bytes, cudaMemcpyHostToDevice);
        }
        file_copies.clear();
    }

    // The bytes of one projection of `expert` that the GPU (with `kernel`) or the copy engine and
    // the CPU read where they lie; null for an expert in the files.
    static const void* pinned_source(const MissLayer::Projection& projection, std::int32_t expert,
                                     bool kernel) {
        if (projection.located.empty()) { return host_expert_source(projection, expert, kernel); }
        return kernel ? held_device(projection, expert) : held(projection, expert);
    }

    // The bytes of one projection of `expert` that the CPU reads in place: pinned, or in the locked
    // block (ExpertLocation::locked); null for an expert only the files hold.
    static const void* cpu_source(const MissLayer::Projection& projection, std::int32_t expert) {
        if (const void* pinned = pinned_source(projection, expert, false)) { return pinned; }
        return projection.located.empty() ? nullptr
                                          : projection.located[std::size_t(expert)].locked;
    }

    // Queues `bytes` from `source` (or zeros without one) to `target` on the rank's copy stream: a
    // copy-engine copy, or with `kernel` a segment of the request's next copy kernel launch.
    void queue_copy(Rank& rank, bool kernel, void* target, const void* source, std::uint64_t bytes,
                    cudaMemcpyKind kind) {
        if (bytes == 0) { return; } // the up bank of STQ experts
        if (!kernel) {
            if (source != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(target, source, std::size_t(bytes), kind, rank.copies));
            } else {
                CUDA_CHECK(cudaMemsetAsync(target, 0, std::size_t(bytes), rank.copies));
            }
            return;
        }
        rank.segments->queue(target, source, bytes);
    }

    // Reads one projection of a disk expert into the rank's window and queues its copies to
    // `target`. With the copy engine the window fills from its start again once the copies out of
    // it have landed. With the copy kernel the window is a request's and its copies run after the
    // request is published: false when the request has filled it, and nothing is read.
    bool fetch_direct(Rank& rank, bool kernel, const MissLayer::Projection& projection,
                      std::int32_t expert, std::byte* target) {
        const ExpertLocation& location = projection.located[std::size_t(expert)];
        std::uint64_t cover            = 0;
        for (const auto& run : location.runs) { cover += direct_cover(run.offset, run.bytes); }
        if (rank.window_used + cover > rank.window->bytes()) {
            if (kernel) { return false; }
            CUDA_CHECK(cudaEventRecord(rank.window_free, rank.copies));
            CUDA_CHECK(ninfer::wait_for_event(rank.window_free));
            rank.window_used = 0;
        }
        rank.window_reads.clear();
        for (const auto& run : location.runs) {
            if (run.bytes == 0) { continue; }
            const bool mirrored =
                !options.disk.mirror.empty() && expert_mirror_copy(run.offset) == 1;
            rank.window_reads.push_back({run.file + (mirrored ? originals : 0), run.offset,
                                         run.bytes, rank.window_used});
            rank.window_used += direct_cover(run.offset, run.bytes);
        }
        rank.window->read(rank.window_reads);
        std::uint64_t at = 0;
        for (const DirectRead& read : rank.window_reads) {
            queue_copy(rank, kernel, target + at,
                       rank.window->data() + read.window_offset + direct_lead(read.offset),
                       read.bytes, cudaMemcpyDefault);
            at += read.bytes;
        }
        return true;
    }

    // Whether the CPU shares wide calls: their experts in the files all go to the device.
    [[nodiscard]] bool wide_cpu() const noexcept { return !disk || partly_pinned; }

    bool cpu_capable(const MissLayer& layer) const {
        for (const auto& p : layer.projections) {
            if (!ops::gguf_cpu_supported(p.format)) { return false; }
        }
        return pool != nullptr;
    }

    // Projection `k` of the CPU expert `job`, whose rows may be longer than its bank's.
    static ops::GgufCpuMatrix cpu_matrix(const MissLayer::Projection& p, const CpuExpert& job,
                                         std::size_t k) {
        if (p.p51.has(std::size_t(job.expert))) {
            return {QType::GGUF_P5_1, job.bytes[k], p.p51.bytes / p.rows, p.rows, p.k};
        }
        return {p.format, job.bytes[k], p.row_bytes, p.rows, p.k};
    }

    // The CPU's share of a request in four pool phases of about three tasks per thread: the
    // request's tokens quantized once for the gate (and up) format, every expert's gate and up rows
    // (while the calling thread runs `side`, the request's copies), the BF16 middle quantized for
    // down, and the down rows straight into the products, the experts' pairs in turn. An expert
    // routed by every token reads the shared inputs; any other copies its tokens' columns. Returns
    // the microseconds the phases took, `side` left out. `pin`: the service thread takes the pool's
    // first core; a wide call's thread, which drives the GPU, stays where it runs.
    template <class Side>
    double compute_cpu(const MissLayer& layer, Rank& rank, Side&& side, bool pin = true) {
        using Clock                   = std::chrono::steady_clock;
        const auto started            = Clock::now();
        const auto* m                 = static_cast<const std::uint16_t*>(rank.host_m->data());
        auto* products                = static_cast<float*>(rank.products->data());
        auto* product_pairs           = static_cast<std::int32_t*>(rank.product_pairs->data());
        const auto& gate_p            = layer.projections[0];
        const auto& up_p              = layer.projections[1];
        const auto& down_p            = layer.projections[2];
        const bool own_up             = up_p.format != gate_p.format;
        // The layer's hidden and middle widths: 2560 and 640, or 2048 and 512.
        const int hidden              = down_p.rows;
        const int width               = gate_p.rows;
        // The call's tokens, and one expert's: a narrow call's, or a wide call's at most
        // kGgufMoeVectorPairs (the CPU takes no expert with more).
        const int capacity            = int(cpu_tokens);
        const int expert_capacity     = std::max(int(narrow_tokens), int(ops::kGgufMoeVectorPairs));
        constexpr int kGroupsPerPiece = 16; // 512 values
        const int hidden_pieces       = hidden / 32 / kGroupsPerPiece;
        int token_count               = 0;
        for (const auto& job : cpu_experts) {
            for (const auto t : job.tokens) { token_count = std::max(token_count, int(t) + 1); }
        }
        if (shared.k() != hidden) { shared = ops::GgufCpuActivation(capacity, hidden); }
        shared.reset(gate_p.format, token_count);
        if (own_up) {
            if (shared_up.k() != hidden) { shared_up = ops::GgufCpuActivation(capacity, hidden); }
            shared_up.reset(up_p.format, token_count);
        }
        pieces.clear();
        for (int t = 0; t < token_count; ++t) {
            for (int piece = 0; piece < hidden_pieces; ++piece) {
                pieces.push_back({0, t, piece, false});
                if (own_up) { pieces.push_back({0, t, piece, true}); }
            }
        }
        pool->run(
            pieces.size(),
            [&](std::size_t index) {
                const Piece& piece = pieces[index];
                (piece.up ? shared_up : shared)
                    .quantize_bf16(piece.token, m + std::size_t(piece.token) * hidden,
                                   piece.part * kGroupsPerPiece, (piece.part + 1) * kGroupsPerPiece);
            },
            [] {}, pin);
        std::int32_t first = 0;
        for (auto& job : cpu_experts) {
            const int n     = static_cast<int>(job.tokens.size());
            job.every_token = n == token_count;
            for (int j = 0; j < n && job.every_token; ++j) {
                job.every_token = job.tokens[std::size_t(j)] == j;
            }
            if (!job.every_token) {
                if (job.input.k() != hidden) {
                    job.input = ops::GgufCpuActivation(expert_capacity, hidden);
                }
                job.input.reset(gate_p.format, n);
                if (own_up) {
                    if (job.input_up.k() != hidden) {
                        job.input_up = ops::GgufCpuActivation(expert_capacity, hidden);
                    }
                    job.input_up.reset(up_p.format, n);
                }
                for (int j = 0; j < n; ++j) {
                    job.input.copy_token(j, shared, job.tokens[std::size_t(j)]);
                    if (own_up) {
                        job.input_up.copy_token(j, shared_up, job.tokens[std::size_t(j)]);
                    }
                }
            }
            if (job.middle.k() != width) {
                job.middle = ops::GgufCpuActivation(expert_capacity, width);
            }
            job.middle.reset(cpu_matrix(down_p, job, 2).format, n);
            job.gate.resize(std::size_t(n) * width);
            job.up.resize(std::size_t(n) * width);
            job.middle_bf16.resize(std::size_t(n) * width);
            job.first = first;
            for (int j = 0; j < n; ++j) { product_pairs[first + j] = job.pairs[std::size_t(j)]; }
            first += n;
        }
        const auto quantized = Clock::now();
        parts.clear();
        for (const auto& job : cpu_experts) {
            const double cost = ExpertSplit::cpu_work(1.0, int(job.tokens.size()));
            parts.push_back({width, cost});
            parts.push_back({width, cost});
        }
        tasks = row_tasks(parts, pool->threads(), kRowQuantum);
        pool->run(
            tasks.size(),
            [&](std::size_t index) {
                const RowTask& task = tasks[index];
                auto& job           = cpu_experts[task.part / 2];
                const bool is_up    = (task.part & 1U) != 0;
                const auto& p       = is_up ? up_p : gate_p;
                const ops::GgufCpuMatrix w{p.format, job.bytes[is_up ? 1 : 0], p.row_bytes, p.rows,
                                           p.k};
                const auto& x = is_up && own_up ? (job.every_token ? shared_up : job.input_up)
                                                : (job.every_token ? shared : job.input);
                ops::gguf_cpu_rows(w, x, task.begin, task.end, (is_up ? job.up : job.gate).data(),
                                   width, backend);
            },
            side, pin);
        const double rows_us =
            std::chrono::duration<double, std::micro>(pool->finished() - quantized).count();
        const auto middle = Clock::now();
        // The middle in BF16, as the GPU's up kernel stores it before quantizing it.
        pieces.clear();
        for (std::uint32_t i = 0; i < cpu_experts.size(); ++i) {
            for (int j = 0; j < int(cpu_experts[i].tokens.size()); ++j) {
                pieces.push_back({i, j, 0, false});
            }
        }
        pool->run(
            pieces.size(),
            [&](std::size_t index) {
                const Piece& piece   = pieces[index];
                auto& job            = cpu_experts[piece.job];
                const std::size_t at = std::size_t(piece.token) * width;
                if (!layer.expert_scales.empty()) {
                    const float* scale = layer.expert_scales.data() + 3 * std::size_t(job.expert);
                    for (int i = 0; i < width; ++i) {
                        job.gate[at + i] *= scale[0];
                        job.up[at + i] *= scale[1];
                    }
                }
                ops::gguf_cpu_swiglu_bf16(job.gate.data() + at, job.up.data() + at, width,
                                          job.middle_bf16.data() + at, backend);
                if (!layer.middle_signs.empty()) {
                    ops::gguf_cpu_rotate_bf16(job.middle_bf16.data() + at,
                                              layer.middle_signs.data(), width,
                                              layer.rotation_block);
                }
                job.middle.quantize_bf16(piece.token, job.middle_bf16.data() + at, 0, width / 32);
            },
            [] {}, pin);
        parts.clear();
        for (const auto& job : cpu_experts) {
            parts.push_back({hidden, ExpertSplit::cpu_work(1.0, int(job.tokens.size()))});
        }
        tasks = row_tasks(parts, pool->threads(), kRowQuantum);
        pool->run(
            tasks.size(),
            [&](std::size_t index) {
                const RowTask& task = tasks[index];
                auto& job           = cpu_experts[task.part];
                ops::gguf_cpu_rows(cpu_matrix(down_p, job, 2), job.middle, task.begin, task.end,
                                   products + std::size_t(job.first) * hidden, hidden, backend);
                if (!layer.expert_scales.empty()) {
                    const float scale = layer.expert_scales[3 * std::size_t(job.expert) + 2];
                    for (std::size_t t = 0; t < job.tokens.size(); ++t) {
                        for (int r = task.begin; r < task.end; ++r) {
                            products[(std::size_t(job.first) + t) * hidden + r] *= scale;
                        }
                    }
                }
            },
            [] {}, pin);
        *static_cast<std::int32_t*>(rank.product_count->data()) = first;

        const auto done = Clock::now();
        return std::chrono::duration<double, std::micro>(quantized - started).count() + rows_us +
               std::chrono::duration<double, std::micro>(done - middle).count();
    }

    // A latent layer's CPU share (MissLayer::latent_width) of a call of `tokens` tokens: each
    // expert's pairs' latent inputs as the GPU quantized them, the gate and up rows with the
    // expert's multipliers, the BF16 middle quantized for down, and the down rows into products
    // `latent_width` long. Returns the microseconds the phases took, `side` left out.
    template <class Side>
    double compute_latent_cpu(const MissLayer& layer, Rank& rank, std::uint32_t tokens, Side&& side,
                              bool pin) {
        using Clock               = std::chrono::steady_clock;
        const auto started        = Clock::now();
        const int width           = layer.latent_width;
        const auto pairs          = std::int32_t(tokens) * int(layer.top);
        const auto* input         = static_cast<const std::uint8_t*>(rank.host_m->data());
        const auto* codes         = reinterpret_cast<const std::int8_t*>(input);
        const auto* ds            = reinterpret_cast<const std::uint16_t*>(
            input + ops::moe_latent_gguf_input_scales(pairs, width));
        auto* products            = static_cast<float*>(rank.products->data());
        auto* product_pairs       = static_cast<std::int32_t*>(rank.product_pairs->data());
        const auto& gate_p        = layer.projections[0];
        const auto& up_p          = layer.projections[1];
        const auto& down_p        = layer.projections[2];
        const bool own_up         = up_p.format != gate_p.format;
        const int middle_width    = gate_p.rows; // each expert's middle, 640
        const int expert_capacity = std::max(int(narrow_tokens), int(ops::kGgufMoeVectorPairs));
        std::int32_t first        = 0;
        for (auto& job : cpu_experts) {
            const int n     = static_cast<int>(job.pairs.size());
            job.every_token = false;
            if (job.input.k() != width) { job.input = ops::GgufCpuActivation(expert_capacity, width); }
            if (own_up && job.input_up.k() != width) {
                job.input_up = ops::GgufCpuActivation(expert_capacity, width);
            }
            if (job.middle.k() != middle_width) {
                job.middle = ops::GgufCpuActivation(expert_capacity, middle_width);
            }
            job.middle.reset(down_p.format, n);
            job.gate.resize(std::size_t(n) * middle_width);
            job.up.resize(std::size_t(n) * middle_width);
            job.middle_bf16.resize(std::size_t(n) * middle_width);
            job.first = first;
            for (int j = 0; j < n; ++j) { product_pairs[first + j] = job.pairs[std::size_t(j)]; }
            first += n;
        }
        pool->run(
            cpu_experts.size(),
            [&](std::size_t index) {
                auto& job = cpu_experts[index];
                job.input.load_q8_1(gate_p.format, codes, ds, job.pairs);
                if (own_up) { job.input_up.load_q8_1(up_p.format, codes, ds, job.pairs); }
            },
            [] {}, pin);
        const auto loaded = Clock::now();
        parts.clear();
        for (const auto& job : cpu_experts) {
            const double cost = ExpertSplit::cpu_work(1.0, int(job.tokens.size()));
            parts.push_back({middle_width, cost});
            parts.push_back({middle_width, cost});
        }
        tasks = row_tasks(parts, pool->threads(), kRowQuantum);
        pool->run(
            tasks.size(),
            [&](std::size_t index) {
                const RowTask& task = tasks[index];
                auto& job           = cpu_experts[task.part / 2];
                const bool is_up    = (task.part & 1U) != 0;
                const auto& p       = is_up ? up_p : gate_p;
                const ops::GgufCpuMatrix w{p.format, job.bytes[is_up ? 1 : 0], p.row_bytes, p.rows,
                                           p.k};
                ops::gguf_cpu_rows(w, is_up && own_up ? job.input_up : job.input, task.begin,
                                   task.end, (is_up ? job.up : job.gate).data(), middle_width, backend);
            },
            side, pin);
        const double rows_us =
            std::chrono::duration<double, std::micro>(pool->finished() - loaded).count();
        const auto middle = Clock::now();
        // The multipliers apply to each FP32 product, then the middle in BF16, as the GPU's
        // latent kernels store it.
        pieces.clear();
        for (std::uint32_t i = 0; i < cpu_experts.size(); ++i) {
            for (int j = 0; j < int(cpu_experts[i].tokens.size()); ++j) {
                pieces.push_back({i, j, 0, false});
            }
        }
        pool->run(
            pieces.size(),
            [&](std::size_t index) {
                const Piece& piece   = pieces[index];
                auto& job            = cpu_experts[piece.job];
                const std::size_t at = std::size_t(piece.token) * middle_width;
                float* gate          = job.gate.data() + at;
                float* up            = job.up.data() + at;
                if (!layer.latent_scales.empty()) {
                    const float* scale = layer.latent_scales.data() + 3 * std::size_t(job.expert);
                    for (int i = 0; i < middle_width; ++i) {
                        gate[i] = scale[0] * gate[i];
                        up[i]   = scale[1] * up[i];
                    }
                }
                ops::gguf_cpu_swiglu_bf16(gate, up, middle_width, job.middle_bf16.data() + at, backend);
                job.middle.quantize_bf16(piece.token, job.middle_bf16.data() + at, 0, middle_width / 32);
            },
            [] {}, pin);
        parts.clear();
        for (const auto& job : cpu_experts) {
            parts.push_back({width, ExpertSplit::cpu_work(1.0, int(job.tokens.size()))});
        }
        tasks = row_tasks(parts, pool->threads(), kRowQuantum);
        pool->run(
            tasks.size(),
            [&](std::size_t index) {
                const RowTask& task = tasks[index];
                auto& job           = cpu_experts[task.part];
                const ops::GgufCpuMatrix w{down_p.format, job.bytes[2], down_p.row_bytes,
                                           down_p.rows, down_p.k};
                ops::gguf_cpu_rows(w, job.middle, task.begin, task.end,
                                   products + std::size_t(job.first) * width, width, backend);
            },
            [] {}, pin);
        *static_cast<std::int32_t*>(rank.product_count->data()) = first;
        const auto done = Clock::now();
        return std::chrono::duration<double, std::micro>(loaded - started).count() + rows_us +
               std::chrono::duration<double, std::micro>(done - middle).count();
    }

    // The CPU's share of a request of `tokens` tokens, by the layer's kind.
    template <class Side>
    double compute(const MissLayer& layer, Rank& rank, std::uint32_t tokens, Side&& side,
                   bool pin = true) {
        return layer.latent_width > 0
                   ? compute_latent_cpu(layer, rank, tokens, std::forward<Side>(side), pin)
                   : compute_cpu(layer, rank, std::forward<Side>(side), pin);
    }

    static double expert_megabytes(const MissLayer& layer, std::int32_t expert) {
        double bytes = 0;
        for (const auto& p : layer.projections) { bytes += double(p.bytes_of(expert)); }
        return bytes / 1e6;
    }

    // The mean over the experts of `order`.
    static double mean_megabytes(const MissLayer& layer,
                                 const std::vector<std::pair<int, std::int32_t>>& order) {
        double megabytes = 0;
        for (const auto& entry : order) { megabytes += expert_megabytes(layer, entry.second); }
        return order.empty() ? 0.0 : megabytes / double(order.size());
    }

    // The CPU's count of a request's missing experts, the last of `order` (most pairs first).
    static std::size_t balance(ExpertSplit& split, const MissLayer& layer,
                               const std::vector<std::pair<int, std::int32_t>>& order) {
        std::vector<int> pairs;
        pairs.reserve(order.size());
        for (const auto& [uses, expert] : order) { pairs.push_back(uses); }
        return split.cpu_count(pairs, mean_megabytes(layer, order));
    }

    // The staging one expert of `layer` takes: its projections at 256-byte boundaries and the
    // zeros after its down that the matrix kernel reads past a down row's end.
    static std::uint64_t staged_size(const MissLayer& layer) {
        std::uint64_t need = kTail;
        for (const auto& p : layer.projections) {
            need += aligned(std::uint64_t(p.p51.widest(p.expert_bytes)));
        }
        return need;
    }

    // Each missing expert's routes in earlier calls as the slots' owner counts them, by expert;
    // zeros for a layer whose misses take no slots.
    [[nodiscard]] std::array<float, kMaxExperts>
    past_routes(std::size_t index, std::span<const std::int32_t> missing) const {
        std::array<float, kMaxExperts> past{};
        if (!layers[index].admit) { return past; }
        if (cache != nullptr) {
            cache->counts(index, missing, past);
        } else if (stream != nullptr) {
            stream->counts(index, missing, past);
        }
        return past;
    }

    // Host expert `e` straight into a cache slot when the cache's tier admits it: copied on the
    // rank's copy stream (by the copy kernel with `kernel`), read by the second stage there, and
    // patched into the cache's tables (with the victim's entries back to host memory) by
    // patch_kernel. One in the files passes through `file_staging`, which keeps `reserve` bytes for
    // the request's staged experts. False when not admitted.
    bool admit_expert(const MissLayer& layer, std::uint32_t layer_index, Rank& rank, bool kernel,
                      std::int32_t e, const std::array<unsigned char, kMaxExperts>& in_use,
                      const void** tables, TablePatch* patches, int& patch_count,
                      std::byte* file_staging, std::uint64_t& file_used, std::uint64_t reserve,
                      std::uint64_t& bytes) {
        const bool pinned = std::all_of(
            layer.projections.begin(), layer.projections.end(),
            [&](const auto& p) { return pinned_source(p, e, kernel) != nullptr; });
        if (!pinned && file_used + staged_size(layer) + reserve > file_half_bytes) { return false; }
        if (!layer.admit) { return false; }
        // The slots' owner: the cache's victim is the layer's own expert, the stream's any layer's
        // of its pool.
        std::array<void*, 3> slot{};
        std::int32_t victim = -1;
        std::size_t victim_layer = layer_index;
        std::array<const void*, 3> victim_entry{};
        if (cache) {
            ExpertCache::Admitted admitted;
            if (!cache->admit(layer_index, e, {in_use.data(), in_use.size()}, admitted)) {
                return false;
            }
            slot         = admitted.slot;
            victim       = admitted.victim;
            victim_entry = admitted.victim_entry;
        } else {
            ExpertStream::Admitted admitted;
            if (!stream->admit(layer_index, e, {in_use.data(), in_use.size()}, admitted)) {
                return false;
            }
            slot         = admitted.slot;
            victim       = admitted.victim;
            victim_layer = admitted.victim_layer;
            if (admitted.zero_bytes != 0) {
                queue_copy(rank, kernel, admitted.zero, nullptr, admitted.zero_bytes,
                           cudaMemcpyHostToDevice);
            }
        }
        const auto tables_of = [&](std::size_t index) {
            const auto t = cache ? cache->tables(index) : stream->tables(index);
            return std::array<const void**, 3>{static_cast<const void**>(t[0]),
                                               static_cast<const void**>(t[1]),
                                               static_cast<const void**>(t[2])};
        };
        std::array<const void*, 3> entry{};
        for (int k = 0; k < 3; ++k) {
            const auto& p     = layer.projections[std::size_t(k)];
            const auto matrix = std::uint64_t(p.bytes_of(e));
            if (pinned) {
                queue_copy(rank, kernel, slot[std::size_t(k)], pinned_source(p, e, kernel), matrix,
                           cudaMemcpyHostToDevice);
            } else {
                file_copies.push_back(
                    {slot[std::size_t(k)], fetch(p, e, file_staging, file_used), matrix});
            }
            entry[std::size_t(k)] = p.p51.entry(slot[std::size_t(k)], std::size_t(e));
            tables[std::size_t(k) * kMaxExperts + std::size_t(e)] = entry[std::size_t(k)];
            bytes += matrix;
        }
        if (!pinned || stream) { file_admissions.push_back(e); }
        const auto own = tables_of(layer_index);
        patches[patch_count++] =
            TablePatch{{own[0], own[1], own[2]}, e, {entry[0], entry[1], entry[2]}};
        if (victim >= 0) {
            const auto of = tables_of(victim_layer);
            patches[patch_count++] = TablePatch{
                {of[0], of[1], of[2]}, victim, {victim_entry[0], victim_entry[1], victim_entry[2]}};
        }
        return true;
    }

    // Expert `e` copied into the staging at `target` (staged_size bytes) on the rank's copy stream
    // (by the copy kernel with `kernel`), zeros after its down; a disk expert's copy follows its
    // read into the file staging (read_files, copy_files).
    void stage_expert(const MissLayer& layer, Rank& rank, bool kernel, std::int32_t e,
                      std::byte* target, std::byte* file_staging, std::uint64_t& file_used,
                      const void** tables, std::uint64_t& bytes) {
        std::uint64_t offset = 0;
        for (int k = 0; k < 3; ++k) {
            const auto& p     = layer.projections[std::size_t(k)];
            const auto matrix = std::uint64_t(p.bytes_of(e));
            std::byte* at     = target + offset;
            if (const void* pinned = pinned_source(p, e, kernel)) {
                queue_copy(rank, kernel, at, pinned, matrix, cudaMemcpyHostToDevice);
            } else if (!rank.window || cpu_source(p, e) != nullptr ||
                       !fetch_direct(rank, kernel, p, e, at)) {
                // A request that filled the window reads the rest of its experts into the file
                // staging, and one the locked block holds is copied there.
                file_copies.push_back({at, fetch(p, e, file_staging, file_used), matrix});
            }
            if (k == 2) {
                queue_copy(rank, kernel, at + matrix, nullptr, kTail, cudaMemcpyHostToDevice);
            }
            tables[std::size_t(k) * kMaxExperts + std::size_t(e)] = p.p51.entry(at, std::size_t(e));
            offset += aligned(matrix);
            bytes += matrix;
        }
    }

    void serve_request(Rank& rank, std::uint32_t sequence) {
        const auto started = std::chrono::steady_clock::now();
        Mailbox& box       = *rank.box;
        const std::uint32_t layer_index = box.layer;
        const std::uint32_t tokens      = box.tokens;
        const std::uint32_t missing     = box.missing;
        const MissLayer& layer          = layers.at(layer_index);
        RankBinding bind(device, layer.rank);
        count_routes(rank);
        const auto* ids        = static_cast<const std::int32_t*>(rank.host_ids->data());
        const auto* list       = static_cast<const std::int32_t*>(rank.host_missing->data());
        auto* tables           = static_cast<const void**>(rank.tables->data());
        auto* missing_ids      = static_cast<std::int32_t*>(rank.missing_ids->data());
        const std::uint32_t pairs = tokens * layer.top;
        ExpertSplit& split        = rank.split;
        // Requests of a rank come one at a time: a layer's request is posted only after the stage
        // two of the one before has run on the same stream, so both staging halves are free.
        const std::uint32_t half = sequence & 1U;
        auto* staging = static_cast<std::byte*>(rank.staging.p) + half * half_bytes;
        // This request's copies: the copy kernel of its call, or the copy engine.
        const bool kernel = copy_kernel && tokens <= kernel_tokens;
        if (rank.timed_megabytes > 0) {
            // The device copied the last copy-kernel request (its call's stream ran past the copy
            // kernel): its times are in.
            const double microseconds = rank.segments->published_microseconds();
            if (microseconds > 0) { rank.split.copied(rank.timed_megabytes, microseconds); }
            rank.timed_megabytes = 0;
        }
        if (kernel) {
            // The list and the direct window fill from their starts.
            rank.segments->restart();
            rank.window_used = 0;
        }
        auto* file_staging =
            disk ? static_cast<std::byte*>(rank.file_staging->data()) + half * file_half_bytes
                 : nullptr;
        // Experts with the most pairs go to the GPU, then those routed most so far; the CPU takes
        // its share from the rest.
        RoutedExperts in_use{};
        auto order            = expert_demand({ids, pairs}, {list, missing},
                                              past_routes(layer_index, {list, missing}), in_use);
        std::size_t cpu_count = 0;
        if (cpu_capable(layer)) {
            cpu_count = options.cpu_balance
                            ? balance(split, layer, order)
                            : std::min(order.size(), std::size_t(std::lround(
                                                         double(order.size()) * options.cpu_share)));
        }
        const std::size_t gpu_count = order.size() - cpu_count;
        std::array<bool, kMaxExperts> on_gpu{};
        std::uint64_t used = 0, file_used = 0, staged_bytes = 0;
        forget_files();
        std::uint64_t staged = 0, mapped = 0, admitted_count = 0;
        bool copies = false;
        auto* patches       = static_cast<TablePatch*>(rank.patches->data());
        int patch_count     = 0;
        // The GPU's share: admissions, staged copies and the second stage's missing pairs. With
        // the copy kernel the list holds them all: each expert at most once, and its segments
        // within segment_capacity's share. `choose` lists the reads of the experts in the files,
        // which run before `publish`.
        const auto choose = [&] {
            if (!kernel && rank.copying && gpu_count > 0) {
                CUDA_CHECK(cudaEventRecord(rank.copying, rank.copies));
            }
            for (std::size_t i = 0; i < gpu_count; ++i) {
                const std::int32_t e   = order[i].second;
                on_gpu[std::size_t(e)] = true;
                if (admit_expert(layer, layer_index, rank, kernel, e, in_use, tables, patches,
                                 patch_count, file_staging, file_used, 0, staged_bytes)) {
                    copies = true;
                    ++staged;
                    ++admitted_count;
                    continue;
                }
                const std::uint64_t need = staged_size(layer);
                if (used + need <= half_bytes) {
                    stage_expert(layer, rank, kernel, e, staging + used, file_staging,
                                 file_used, tables, staged_bytes);
                    used += need;
                    copies = true;
                    ++staged;
                } else {
                    // The staging half is full: the GPU reads this expert where it is.
                    for (int k = 0; k < 3; ++k) {
                        const auto& p = layer.projections[std::size_t(k)];
                        const void* where = pinned_source(p, e, true);
                        if (where == nullptr) { where = fetch(p, e, file_staging, file_used); }
                        tables[std::size_t(k) * kMaxExperts + std::size_t(e)] =
                            p.p51.entry(where, std::size_t(e));
                    }
                    ++mapped;
                }
            }
        };
        const auto publish = [&] {
            copy_files(rank, kernel);
            if (patch_count > 0) {
                if (kernel) {
                    // Each changed table entry is a segment from the patch's pinned copy: no
                    // request changes an entry twice.
                    for (int i = 0; i < patch_count; ++i) {
                        for (std::size_t k = 0; k < 3; ++k) {
                            queue_copy(rank, true, patches[i].table[k] + patches[i].expert,
                                       &patches[i].at[k], sizeof(void*), cudaMemcpyHostToDevice);
                        }
                    }
                } else {
                    patch_kernel<<<1, 128, 0, rank.copies>>>(patches, patch_count);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
            for (std::uint32_t p = 0; p < pairs; ++p) {
                const std::int32_t e = ids[p];
                missing_ids[p] = (e >= 0 && e < kMaxExperts && on_gpu[std::size_t(e)]) ? e : -1;
            }
            // The second stage reads the missing pairs from device memory, which the split kernel
            // filled with -1.
            if (gpu_count > 0) {
                queue_copy(rank, kernel, rank.missing_device.p, missing_ids,
                           std::uint64_t(pairs) * 4, cudaMemcpyHostToDevice);
                copies = true;
            }
            if (kernel) {
                // The call's copy kernel copies them now (await); the tables and missing pairs
                // written above, and the product count without a CPU share, are the device's from
                // here.
                rank.segments->publish(sequence);
                rank.published = sequence;
            } else if (copies) {
                CUDA_CHECK(cudaEventRecord(rank.copied, rank.copies));
            }
        };
        // The CPU's share, while this thread issues the copies. Experts in the files are read first,
        // the GPU's and the CPU's at once.
        std::uint64_t cpu_pairs = 0;
        double cpu_work_done    = 0;
        if (cpu_count > 0) {
            cpu_until.store(now_ns() + kCpuSpinNs, std::memory_order_relaxed);
            if (disk) { choose(); }
            cpu_experts.resize(cpu_count);
            for (std::size_t i = 0; i < cpu_count; ++i) {
                CpuExpert& job = cpu_experts[i];
                job.expert     = order[gpu_count + i].second;
                job.pairs.clear();
                job.tokens.clear();
                for (std::uint32_t p = 0; p < pairs; ++p) {
                    if (ids[p] == job.expert) {
                        job.pairs.push_back(std::int32_t(p));
                        job.tokens.push_back(std::int32_t(p / layer.top));
                    }
                }
                cpu_pairs += job.pairs.size();
                cpu_work_done += ExpertSplit::cpu_work(expert_megabytes(layer, job.expert),
                                                       int(job.pairs.size()));
                for (int k = 0; k < 3; ++k) {
                    const auto& proj = layer.projections[std::size_t(k)];
                    const void* bytes = cpu_source(proj, job.expert);
                    if (bytes == nullptr) {
                        bytes = fetch(proj, job.expert, file_staging, file_used);
                    }
                    job.bytes[std::size_t(k)] = static_cast<const std::uint8_t*>(bytes);
                }
            }
            read_files(layer_index, rank);
            const double microseconds = compute(layer, rank, tokens, [&] {
                if (!disk) { choose(); }
                publish();
            });
            if (options.cpu_balance) { split.computed(cpu_work_done, microseconds); }
        } else {
            if (rank.product_count) { *static_cast<std::int32_t*>(rank.product_count->data()) = 0; }
            choose();
            read_files(layer_index, rank);
            // The copy kernel's call goes on once its copies are published.
            publish();
        }
        if (!kernel && copies) { CUDA_CHECK(ninfer::wait_for_event(rank.copied)); }
        if (options.cpu_balance && gpu_count > 0 && staged_bytes > 0 && mapped == 0) {
            if (kernel) {
                rank.timed_megabytes = double(staged_bytes) / 1e6; // read at the next request
            } else {
                float milliseconds = 0;
                CUDA_CHECK(cudaEventElapsedTime(&milliseconds, rank.copying, rank.copied));
                split.copied(double(staged_bytes) / 1e6, 1e3 * double(milliseconds));
            }
        }
        if (cpu_count > 0) { note_served(layer_index, cpu_count, cpu_pairs); }
        Atomic(box.prepared).store(sequence, cuda::memory_order_release);
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::lock_guard lock(stats_mutex);
        ++counters.requests;
        counters.staged += staged;
        counters.mapped += mapped;
        counters.admitted += admitted_count;
        counters.computed += cpu_count;
        counters.staged_bytes += staged_bytes;
        counters.service_seconds += seconds;
    }

    // The CPU computed `pairs` pairs, of the first `count` of cpu_experts, in the call of `layer`.
    // Before the device goes on, so that counters and the map reflect the call before await() ends,
    // and so that the service and a wide call's thread never use cpu_experts at once.
    void note_served(std::size_t layer, std::size_t count, std::uint64_t pairs) {
        if (count == 0) { return; }
        std::lock_guard lock(stats_mutex);
        counters.cpu_pairs += pairs;
        if (options.map != nullptr) {
            for (std::size_t i = 0; i < count; ++i) {
                options.map->add(layer, std::size_t(cpu_experts[i].expert), ExpertMap::Served::Cpu,
                                 std::uint32_t(cpu_experts[i].pairs.size()));
            }
        }
    }

    static std::int64_t now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    [[nodiscard]] bool any_requested() const {
        for (const auto& rank : ranks) {
            if (!rank.used) { continue; }
            const std::uint32_t sequence =
                Atomic(rank.box->requested).load(cuda::memory_order_acquire);
            if (sequence != rank.served) { return true; }
        }
        return false;
    }

    void serve() {
        bool spinning = false;
        while (!stopping.load(std::memory_order_acquire)) {
            const std::int64_t now = now_ns();
            const bool asleep = !any_requested() && now > deadline.load(std::memory_order_acquire);
            const bool spin   = !asleep && now < cpu_until.load(std::memory_order_relaxed);
            if (pool && spinning != spin) {
                spinning = spin;
                pool->spin(spin);
            }
            if (asleep) {
                count_routes();
                // Asleep, the service still looks at the doorbells every kAsleepPoll: the device
                // may reach a replayed layer long after its pass's keep_alive().
                std::unique_lock lock(wake_mutex);
                wake.wait_for(lock, kAsleepPoll, [this] {
                    return now_ns() <= deadline.load(std::memory_order_acquire) ||
                           any_requested() || stopping.load(std::memory_order_acquire);
                });
                continue;
            }
            bool worked = false;
            for (auto& rank : ranks) {
                if (!rank.used) { continue; }
                const std::uint32_t sequence =
                    Atomic(rank.box->requested).load(cuda::memory_order_acquire);
                if (sequence == rank.served) { continue; }
                try {
                    serve_request(rank, sequence);
                } catch (...) {
                    remember_failure();
                    // Release the GPU with an empty stage two; the failure surfaces at the
                    // executor's next check.
                    std::memset(rank.missing_ids->data(), 0xff, rank.missing_ids->size());
                    if (rank.product_count) {
                        *static_cast<std::int32_t*>(rank.product_count->data()) = 0;
                    }
                    if (copy_kernel && rank.box->tokens <= kernel_tokens &&
                        rank.published != sequence) {
                        // The call's copy kernel waits for the list: an empty one, which leaves
                        // the missing pairs the split cleared.
                        rank.segments->restart();
                        rank.segments->publish(sequence);
                        rank.published = sequence;
                    }
                    Atomic(rank.box->prepared).store(sequence, cuda::memory_order_release);
                }
                rank.served = sequence;
                worked      = true;
                // The device may wait for this answer inside a watched wait (core/device_wait.h).
                note_host_service_progress(
                    device.rank(static_cast<std::size_t>(&rank - ranks.data())).device);
                // Activity keeps the service awake: a pass is mid-flight.
                deadline.store(std::max(deadline.load(std::memory_order_relaxed),
                                        now_ns() + kKeepAliveNs),
                               std::memory_order_release);
            }
            if (!worked) {
                // Between requests the calls without one count, off the device's path.
                count_routes();
                spin_hint();
            }
        }
    }

    Call begin(std::size_t index, const Tensor& ids, const Tensor& m, std::int32_t tokens,
               const ops::GgufMoeWeights& banks, cudaStream_t stream) {
        const MissLayer& layer = layers.at(index);
        Rank& rank             = ranks.at(layer.rank);
        if (tokens <= 0 || std::uint32_t(tokens) > options.token_capacity) {
            throw std::invalid_argument("expert misses: tokens exceed the call capacity");
        }
        const bool wide = std::uint32_t(tokens) > kNarrowMissTokens;
        // Only a narrow call needs the service.
        if (wide) {
            raise_failure();
        } else {
            keep_alive();
        }
        const int top   = int(layer.top);
        const int pairs = tokens * top;
        // The CPU may take a share: its input reaches the host with the split.
        const bool cpu_input = rank.host_m && std::uint32_t(tokens) <= cpu_tokens &&
                               cpu_capable(layer) && (!wide || wide_cpu());
        // The CPU's input: the BF16 columns, or a latent layer's quantized pair inputs.
        if (ids.ne[0] != top) {
            throw std::invalid_argument("expert misses: the routes differ from the layer's top-k");
        }
        std::size_t input_bytes = std::size_t(tokens) * std::size_t(layer.projections[2].rows) * 2;
        if (cpu_input && layer.latent_width > 0) {
            input_bytes = ops::moe_latent_gguf_input_bytes(pairs, layer.latent_width);
            if (m.dtype != DType::U8 || std::size_t(m.numel()) != input_bytes) {
                throw std::invalid_argument("expert misses: a latent call's input is its pair inputs");
            }
        }
        if (cpu_input && (input_bytes % 16 != 0 || input_bytes > rank.host_m->size() ||
                          reinterpret_cast<std::uintptr_t>(m.data) % 16 != 0)) {
            throw std::invalid_argument("expert misses: the CPU's input is not whole 16-byte words");
        }
        split_kernel<<<1, kSplitThreads, 0, stream>>>(
            static_cast<const std::int32_t*>(ids.data), pairs, int(layer.experts), layer.gate_table,
            static_cast<const std::uintptr_t*>(ranges.at(index).p),
            static_cast<std::int32_t*>(rank.cached_ids.p),
            static_cast<std::int32_t*>(rank.host_ids->data()),
            static_cast<std::int32_t*>(rank.host_missing->data()),
            static_cast<std::int32_t*>(rank.missing_device.p),
            static_cast<std::int32_t*>(rank.product_count->data()),
            static_cast<const uint4*>(m.data),
            cpu_input ? static_cast<uint4*>(rank.host_m->data()) : nullptr,
            int(input_bytes / 16), rank.box, std::uint32_t(index), tokens, top,
            int(options.tail_skip_rank),
            !wide, static_cast<std::uint32_t*>(rank.need->data()),
            rank.route_entries ? RouteRing{static_cast<std::int32_t*>(rank.route_entries->data()),
                               static_cast<std::uint32_t*>(rank.route_stamps->data()),
                               static_cast<std::uint32_t*>(rank.route_next.p),
                               3 + std::uint32_t(pair_capacity)}
                   : RouteRing{});
        CUDA_CHECK(cudaGetLastError());
        if (wide) {
            CUDA_CHECK(cudaEventRecord(rank.split_done, stream));
            rank.wide_tokens = std::uint32_t(tokens);
        } else {
            rank.cpu_input   = cpu_input;
            rank.kernel_call = copy_kernel && std::uint32_t(tokens) <= kernel_tokens;
        }
        Call call;
        call.cached_ids  = Tensor(rank.cached_ids.p, DType::I32, {top, tokens});
        call.missing_ids = Tensor(rank.missing_device.p, DType::I32, {top, tokens});
        call.missing_banks = banks;
        auto* tables       = static_cast<const void* const*>(rank.tables->data());
        call.missing_banks.gate.experts = tables;
        call.missing_banks.up.experts   = tables + kMaxExperts;
        call.missing_banks.down.experts = tables + 2 * kMaxExperts;
        // A narrow call takes the vector products whatever its banks. A wide call's staged
        // experts sit in cache slots or the staging, in device memory at 256-byte boundaries with
        // zeros after each down, as the matrix kernel wants.
        call.missing_banks.device_resident = wide;
        if (wide) {
            for (auto* table : {&call.missing_banks.gate, &call.missing_banks.up,
                                &call.missing_banks.down}) {
                table->aligned16 = true;
            }
        }
        call.products     = cpu_input ? static_cast<const float*>(rank.products->data()) : nullptr;
        call.pairs        = static_cast<const std::int32_t*>(rank.product_pairs->data());
        call.count        = static_cast<const std::int32_t*>(rank.product_count->data());
        // A wide call's products are counted once stage_wide has them.
        call.max_products = cpu_input && !wide ? pairs : 0;
        return call;
    }

    std::int32_t stage_wide(std::size_t index, cudaStream_t stream,
                            const std::function<void(const Tensor&)>& stage) {
        if (capturing(stream)) { throw std::logic_error("expert misses: a wide call runs eagerly"); }
        const auto started     = std::chrono::steady_clock::now();
        const MissLayer& layer = layers.at(index);
        Rank& rank             = ranks.at(layer.rank);
        RankBinding bind(device, layer.rank);
        // The split's lists reach the host while the cached stage runs.
        CUDA_CHECK(ninfer::wait_for_event(rank.split_done));
        count_routes(rank);
        // The last wide call's copies are done: the split ran behind their products.
        if (rank.wide_megabytes > 0) {
            if (cudaEventQuery(rank.wide_copied) == cudaSuccess) {
                float milliseconds = 0;
                CUDA_CHECK(cudaEventElapsedTime(&milliseconds, rank.wide_copying, rank.wide_copied));
                rank.wide_split.copied(rank.wide_megabytes, 1e3 * double(milliseconds));
            } else {
                (void)cudaGetLastError();
            }
            rank.wide_megabytes = 0;
        }
        const std::uint32_t missing = static_cast<volatile std::uint32_t*>(rank.need->data())[1];
        if (missing == 0) { return 0; }
        const std::uint32_t tokens = rank.wide_tokens;
        const std::uint32_t pairs  = tokens * layer.top;
        const auto* ids            = static_cast<const std::int32_t*>(rank.host_ids->data());
        const auto* list           = static_cast<const std::int32_t*>(rank.host_missing->data());
        auto* tables               = static_cast<const void**>(rank.tables->data());
        auto* patches              = static_cast<TablePatch*>(rank.patches->data());
        int patch_count            = 0;
        // The cache is offered the most used first, as a narrow call offers them.
        RoutedExperts in_use{};
        auto order = expert_demand({ids, pairs}, {list, missing},
                                   past_routes(index, {list, missing}), in_use);
        // The CPU's share: of the experts with at most kGgufMoeVectorPairs pairs, which the GPU
        // would run on the vector products, the last of the order. The others reach the device.
        std::size_t cpu_count = 0;
        // Experts in the files reach it too: they go before the pinned ones of few pairs.
        const bool cpu = rank.host_m && tokens <= cpu_tokens && wide_cpu() && cpu_capable(layer);
        if (cpu) {
            const auto device_only = [&](const auto& entry) {
                return entry.first > ops::kGgufMoeVectorPairs ||
                       std::any_of(layer.projections.begin(), layer.projections.end(),
                                   [&](const auto& p) {
                                       return cpu_source(p, entry.second) == nullptr;
                                   });
            };
            const std::size_t large = std::size_t(
                std::stable_partition(order.begin(), order.end(), device_only) - order.begin());
            if (options.cpu_balance) {
                std::vector<int> uses;
                uses.reserve(order.size());
                for (const auto& [n, expert] : order) { uses.push_back(n); }
                cpu_count = rank.wide_split.cpu_count(uses, mean_megabytes(layer, order), large);
            } else {
                const std::size_t small = order.size() - large;
                cpu_count = std::min(small, std::size_t(std::lround(double(small) *
                                                                    options.cpu_share)));
            }
        }
        const std::size_t gpu_count = order.size() - cpu_count;
        // Admitted experts join the first round; the others fill rounds of half the staging. The
        // balance times the copies up to the second round's, the last that waits for no products.
        const bool timed = rank.wide_copying != nullptr && gpu_count > 0;
        if (timed) { CUDA_CHECK(cudaEventRecord(rank.wide_copying, rank.copies)); }
        double timed_megabytes = 0;
        std::array<int, kMaxExperts> round_of;
        round_of.fill(-1);
        std::vector<std::vector<std::int32_t>> rounds(1);
        std::uint64_t used = 0, bytes = 0, staged = 0, admitted = 0;
        const std::uint64_t need = staged_size(layer);
        // The admitted experts' reads take what the first round leaves of its file staging.
        std::uint64_t admitted_files = 0;
        forget_files();
        for (std::size_t i = 0; i < gpu_count; ++i) {
            const std::int32_t e = order[i].second;
            if (admit_expert(layer, std::uint32_t(index), rank, false, e, in_use, tables, patches,
                             patch_count,
                             disk ? static_cast<std::byte*>(rank.file_staging->data()) : nullptr,
                             admitted_files, half_bytes, bytes)) {
                round_of[std::size_t(e)] = 0;
                ++staged;
                ++admitted;
                continue;
            }
            if (used + need > half_bytes) {
                rounds.emplace_back();
                used = 0;
            }
            rounds.back().push_back(e);
            round_of[std::size_t(e)] = int(rounds.size()) - 1;
            used += need;
        }
        if (rounds.size() > max_rounds) {
            throw std::logic_error("expert misses: a wide call needs more rounds than planned");
        }
        if (patch_count > 0) {
            patch_kernel<<<1, 128, 0, rank.copies>>>(patches, patch_count);
            CUDA_CHECK(cudaGetLastError());
        }
        // The GPU's share, issued while the CPU computes its own: each round's copies, then its
        // products on `stream`.
        const bool gpu_rounds = gpu_count > 0;
        const auto issue = [&] {
            if (!gpu_rounds) { return; }
            auto* round_ids = static_cast<std::int32_t*>(rank.round_ids->data());
            for (std::size_t r = 0; r < rounds.size(); ++r) {
                const std::size_t h = r & 1U;
                auto* staging       = static_cast<std::byte*>(rank.staging.p) + h * half_bytes;
                auto* file_staging  = disk ? static_cast<std::byte*>(rank.file_staging->data()) +
                                                h * file_half_bytes
                                           : nullptr;
                if (r >= 2) {
                    // The half's round before: its products done reading it, and disk experts'
                    // copies out of its file staging.
                    CUDA_CHECK(cudaStreamWaitEvent(rank.copies, rank.round_free[h], 0));
                    if (disk) { CUDA_CHECK(ninfer::wait_for_event(rank.round_copied[h])); }
                }
                std::uint64_t at = 0, file_used = r == 0 ? admitted_files : 0;
                for (const std::int32_t e : rounds[r]) {
                    stage_expert(layer, rank, false, e, staging + at, file_staging, file_used,
                                 tables, bytes);
                    at += need;
                    ++staged;
                }
                read_files(std::uint32_t(index), rank, true);
                copy_files(rank, false);
                std::int32_t* host_round = round_ids + r * pair_capacity;
                for (std::uint32_t p = 0; p < pairs; ++p) {
                    const std::int32_t e = ids[p];
                    host_round[p] =
                        e >= 0 && e < kMaxExperts && round_of[std::size_t(e)] == int(r) ? e : -1;
                }
                auto* round_device =
                    static_cast<std::int32_t*>(rank.missing_device.p) + h * pair_capacity;
                CUDA_CHECK(cudaMemcpyAsync(round_device, host_round, std::size_t(pairs) * 4,
                                           cudaMemcpyHostToDevice, rank.copies));
                CUDA_CHECK(cudaEventRecord(rank.round_copied[h], rank.copies));
                if (timed && r == std::min<std::size_t>(1, rounds.size() - 1)) {
                    CUDA_CHECK(cudaEventRecord(rank.wide_copied, rank.copies));
                    timed_megabytes = double(bytes) / 1e6;
                }
                CUDA_CHECK(cudaStreamWaitEvent(stream, rank.round_copied[h], 0));
                stage(Tensor(round_device, DType::I32, {std::int32_t(layer.top), std::int32_t(tokens)}));
                CUDA_CHECK(cudaEventRecord(rank.round_free[h], stream));
            }
        };
        std::int32_t cpu_pairs = 0;
        if (cpu_count > 0) {
            cpu_until.store(now_ns() + kCpuSpinNs, std::memory_order_relaxed);
            cpu_experts.resize(cpu_count);
            double work = 0;
            for (std::size_t i = 0; i < cpu_count; ++i) {
                CpuExpert& job = cpu_experts[i];
                job.expert     = order[gpu_count + i].second;
                job.pairs.clear();
                job.tokens.clear();
                for (std::uint32_t p = 0; p < pairs; ++p) {
                    if (ids[p] == job.expert) {
                        job.pairs.push_back(std::int32_t(p));
                        job.tokens.push_back(std::int32_t(p / layer.top));
                    }
                }
                cpu_pairs += std::int32_t(job.pairs.size());
                work += ExpertSplit::cpu_work(expert_megabytes(layer, job.expert),
                                              int(job.pairs.size()));
                for (int k = 0; k < 3; ++k) {
                    job.bytes[std::size_t(k)] = static_cast<const std::uint8_t*>(
                        cpu_source(layer.projections[std::size_t(k)], job.expert));
                }
            }
            const double microseconds = compute(layer, rank, tokens, issue, false);
            if (options.cpu_balance) { rank.wide_split.computed(work, microseconds); }
        } else {
            issue();
        }
        if (timed) { rank.wide_megabytes = timed_megabytes; }
        note_served(index, cpu_count, std::uint64_t(cpu_pairs));
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::lock_guard lock(stats_mutex);
        ++counters.requests;
        counters.staged += staged;
        counters.admitted += admitted;
        counters.computed += cpu_count;
        counters.staged_bytes += bytes;
        counters.service_seconds += seconds;
        return cpu_pairs;
    }

    void await(std::size_t index, cudaStream_t stream) {
        Rank& rank = ranks.at(layers.at(index).rank);
        const auto* need = static_cast<const std::uint32_t*>(rank.need->data());
        if (rank.kernel_call) {
            // The copy kernel runs on the call's stream after the cached stage, and copies the
            // request's experts once the service publishes them: the service submits no device
            // work and waits for none. Under WDDM a copy the service launched while a replayed
            // layer waited on the device never ran (#357).
            rank.segments->launch_published(stream, need);
        }
        if (!capturing(stream)) {
            // Eager: wait on the host, so a lazily loaded kernel never waits behind a GPU spin. The
            // copy kernel waits for the service, which may have slept since begin().
            if (rank.kernel_call) { keep_alive(); }
            CUDA_CHECK(ninfer::wait_for_stream(stream));
            const std::uint32_t sequence = *static_cast<volatile std::uint32_t*>(rank.need->data());
            if (sequence != 0 &&
                Atomic(rank.box->prepared).load(cuda::memory_order_acquire) != sequence) {
                // The device may have reached this call only now, after a prompt span's attention
                // and wide calls: the service may have slept since begin()'s keep-alive.
                keep_alive();
                while (Atomic(rank.box->prepared).load(cuda::memory_order_acquire) != sequence) {
                    std::this_thread::yield();
                    std::lock_guard lock(failure_mutex);
                    if (failure) { std::rethrow_exception(failure); }
                }
            }
            return;
        }
        // Without CPU products the service publishes the copies once everything else is written:
        // the copy kernel's wait is the call's.
        if (rank.kernel_call && !rank.cpu_input) { return; }
        wait_kernel<<<1, 1, 0, stream>>>(rank.box, need, host_answer_limit_ns());
        CUDA_CHECK(cudaGetLastError());
    }

    void raise_failure() {
        std::lock_guard lock(failure_mutex);
        if (failure) { std::rethrow_exception(std::exchange(failure, nullptr)); }
    }

    // Beside a disk stream: counts in its shares the calls the ring holds past the last count, in
    // the order the device ran them.
    void count_routes(Rank& rank) {
        if (!rank.route_entries) { return; }
        std::lock_guard lock(route_mutex);
        auto* stamps             = static_cast<std::uint32_t*>(rank.route_stamps->data());
        const auto* entries      = static_cast<const std::int32_t*>(rank.route_entries->data());
        const std::size_t stride = 3 + std::size_t(pair_capacity);
        for (;;) {
            const std::uint32_t at    = rank.route_read % kRouteEntries;
            const std::uint32_t stamp = Atomic(stamps[at]).load(cuda::memory_order_acquire);
            if (stamp != rank.route_read + 1) {
                // A whole ring ahead (entries written over): on from the one there.
                if (stamp != 0 && std::int32_t(stamp - 1 - rank.route_read) > 0) {
                    rank.route_read = stamp - 1;
                    continue;
                }
                return;
            }
            const std::int32_t* entry = entries + std::size_t(at) * stride;
            stream->observe(std::size_t(entry[0]),
                            std::span(entry + 3, std::size_t(std::max(entry[1], 0))),
                            std::uint32_t(std::max(entry[2], 0)));
            ++rank.route_read;
        }
    }

    void count_routes() {
        for (auto& rank : ranks) { count_routes(rank); }
    }

    void keep_alive() {
        raise_failure();
        deadline.store(now_ns() + kKeepAliveNs, std::memory_order_release);
        // Under the mutex, so that a service between its last look at the deadline and its wait
        // still gets the notification.
        std::lock_guard lock(wake_mutex);
        wake.notify_all();
    }
};

ExpertMisses::ExpertMisses(DeviceContext& device, std::vector<MissLayer> layers,
                           std::vector<std::filesystem::path> files, MissOptions options,
                           ExpertCache* cache, ExpertStream* stream)
    : impl_(std::make_unique<Impl>(device, std::move(layers), std::move(files), options, cache,
                                   stream)) {}
ExpertMisses::~ExpertMisses() = default;

ExpertMisses::Call ExpertMisses::begin(std::size_t layer, const Tensor& ids, const Tensor& m,
                                       std::int32_t tokens, const ops::GgufMoeWeights& banks,
                                       cudaStream_t stream) {
    return impl_->begin(layer, ids, m, tokens, banks, stream);
}
void ExpertMisses::await(std::size_t layer, cudaStream_t stream) { impl_->await(layer, stream); }
std::int32_t ExpertMisses::stage_wide(std::size_t layer, cudaStream_t stream,
                                      const std::function<void(const Tensor& missing_ids)>& stage) {
    return impl_->stage_wide(layer, stream, stage);
}
void ExpertMisses::keep_alive() { impl_->keep_alive(); }

void ExpertMisses::raise_failure() { impl_->raise_failure(); }
void ExpertMisses::count_routes() { impl_->count_routes(); }
void ExpertMisses::set_resident(std::size_t layer, const ExpertCache::Ranges& resident) {
    auto& target = impl_->layers.at(layer);
    target.resident = resident;
    RankBinding bind(impl_->device, target.rank);
    Impl::write_ranges(impl_->ranges.at(layer), resident);
}
ExpertRouteBias ExpertMisses::route_bias(std::size_t layer, float bias) const {
    return {.tables = impl_->layers.at(layer).gate_table,
            .ranges = static_cast<const std::uintptr_t*>(impl_->ranges.at(layer).p),
            .count  = kRanges,
            .bias   = bias};
}
MissStats ExpertMisses::stats() const {
    std::lock_guard lock(impl_->stats_mutex);
    return impl_->counters;
}
bool ExpertMisses::cpu_enabled() const noexcept { return impl_->pool != nullptr; }
bool ExpertMisses::service_submits(std::int32_t tokens) const noexcept {
    return !(impl_->copy_kernel && tokens > 0 && std::uint32_t(tokens) <= impl_->kernel_tokens);
}
std::string ExpertMisses::cpu_description() const {
    if (!impl_->pool) { return {}; }
    return std::to_string(impl_->cpu_threads) +
           (impl_->pool->pinned() ? " pinned threads, " : " threads, ") +
           ops::gguf_cpu_backend_name(impl_->backend);
}

} // namespace ninfer::models::qwen4_exp
