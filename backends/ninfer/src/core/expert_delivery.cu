#include "core/expert_delivery.h"

#include "core/cpu_spin_pool.h"
#include "core/cuda_host_handshake.h"
#include "core/cuda_host_handshake.cuh"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_direct.h"
#include "core/expert_map.h"
#include "core/expert_mirror.h"
#include "core/expert_order.h"
#include "core/expert_split.h"
#include "core/file_read_error.h"
#include "core/file_read_pool.h"
#include "core/graph_branch.h"
#include "core/growable_region.h"
#include "core/host_memory.h"
#include "core/mapped_host_copy.h"
#include "core/pinned_memory.h"
#include "core/thread_batch.h"
#include "core/vmm.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>

namespace ninfer {

namespace {

// A size for an error message: bytes under a MiB, else whole MiB.
std::string size_text(std::uint64_t bytes) {
    if (bytes < (1U << 20)) { return std::to_string(bytes) + " bytes"; }
    return std::to_string((bytes >> 20) + ((bytes >> 19) & 1U)) + " MiB";
}

} // namespace

std::string expert_residents(std::uint64_t weight_bytes, std::uint64_t cache_bytes,
                             std::uint64_t workspace_bytes) {
    std::string out;
    const auto add = [&out](std::uint64_t bytes, const char* what) {
        if (bytes == 0) { return; }
        if (!out.empty()) { out += ", "; }
        out += size_text(bytes) + " of " + what;
    };
    add(weight_bytes, "weights");
    add(cache_bytes, "attention caches and states");
    add(workspace_bytes, "workspace");
    return out;
}
namespace {

// A round's copies a call's post work issues at most: 4 MiB of experts (the first one whatever its
// size), of which kRoundFileBytes read from files. They share the copy engine with the next
// layer's misses, which wait behind them: with eight experts a call (27 MB of Mistral 5 Nano's)
// host experts decoded up to 4% slower on an RTX 3090, 5% on an RTX 4090 (7% with MTP) and 3% on
// an RTX 5090, Gemma 4 26B-A4B and Qwen3.6-35B-A3B up to 2% and 5% on the RTX 5090; one expert a
// call was as fast as 4 MiB, and disk experts kept their rate (docs/flash-experts.md).
constexpr std::uint64_t kRoundBytes = 4ULL << 20;
// The experts of a round a replayed call takes along at most, within kRoundBytes.
constexpr std::size_t kListedRounds = 64;
// A replayed call's lists of copies take turns in as many parts of the replay staging, or in the
// two of the direct window.
constexpr std::size_t kListParts = 4;
// List i of request r is published as r * kListStride + i: more than any call's lists, so the lists
// that meet in one part of the staging differ.
constexpr std::uint32_t kListStride     = 1U << 14;
constexpr std::uint64_t kRoundFileBytes = 8ULL << 20;
// The parts of the pinned memory that file reads pass through (ExpertDeliveryOptions::staging_bytes).
constexpr std::size_t kStagingParts = 4;
// A batch of the copies that bring in the next layer's bank, of which two are in flight at most.
constexpr std::uint64_t kAheadBytes = 32ULL << 20;

// needed[e] of a call: its pairs routed to expert e, and whether the table entry the split read
// lies in the persistent cache.
constexpr std::uint32_t kCountMask = (1u << 30) - 1;
// Request flag: begin() received the family's CPU inputs, so the call may leave misses to the CPU.
constexpr std::uint32_t kCpuCall = 1;
// Request flag: a captured call whose copies run in the graph (ExpertDeliveryOptions::copy_kernel).
constexpr std::uint32_t kReplayed = 2;
constexpr std::uint32_t kHit     = 1u << 30;
constexpr std::uint32_t kMiss    = 1u << 31;
// The split's shared count of an expert whose table entry hits.
constexpr std::uint32_t kInCache = 1u << 31;

std::uint64_t aligned(std::uint64_t n) {
    if (n > std::numeric_limits<std::uint64_t>::max() - 255) {
        throw std::invalid_argument("expert delivery: byte extent overflow");
    }
    return (n + 255) / 256 * 256;
}

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        throw std::invalid_argument("expert delivery: byte count overflow");
    }
    return a + b;
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b) {
    if (a && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::invalid_argument("expert delivery: byte count overflow");
    }
    return a * b;
}

// Use the core's existing fixed-address allocation when the Program supports model suspend. An
// elastic cache is a growable region: addresses for every expert, `bytes` of them in slots.
struct Storage {
    DeviceBuffer owned;
    VmmRegion region;
    GrowableRegion growable;
    void* p = nullptr;
    std::size_t bytes = 0;
    Storage() = default;
    Storage(std::size_t n, int device, bool suspendable) : bytes(n) {
        if (suspendable) {
            region = VmmRegion(n, {.device = device});
            p = region.span().data;
        } else {
            owned = DeviceBuffer(n);
            p = owned.p;
        }
    }
    void fill() {
        if (growable) {
            // An elastic cache maps a run of granules for each of its pools: zero every run.
            const std::size_t g = growable.granule();
            for (std::size_t at = 0; at < growable.bytes();) {
                if (!growable.mapped(at, g)) {
                    at += g;
                    continue;
                }
                std::size_t end = at + g;
                while (end < growable.bytes() && growable.mapped(end, g)) { end += g; }
                CUDA_CHECK(ninfer::fill_and_wait(static_cast<std::byte*>(p) + at, 0, end - at));
                at = end;
            }
        } else {
            CUDA_CHECK(ninfer::fill_and_wait(p, 0, bytes));
        }
    }
    [[nodiscard]] std::uint64_t backing_bytes() const noexcept {
        return growable ? growable.mapped_bytes() : region ? region.reserved_bytes() : bytes;
    }
    void release_backing() {
        if (growable) { growable.release_backing(); }
        else { region.release_backing(); }
    }
    void restore_backing() {
        if (growable) { growable.restore_backing(); }
        else { region.restore_backing(); }
    }
};

// Device ranges a call hands the host service (the CPU's operands), into mapped host memory: the
// pairs' expert ids, then up to kCpuInputs inputs of the family's.
constexpr int kCpuInputs = 3;
struct HostCopies {
    const std::byte* source[1 + kCpuInputs]{};
    std::byte* target[1 + kCpuInputs]{};
    std::uint32_t bytes[1 + kCpuInputs]{};
};

// One block: a shared histogram of the call's experts, then each pair's cached/missing id and each
// set's experts (their count, then the experts ascending) by the table entry the expert has now.
// It writes the mask and `copies` into mapped host memory and publishes the request itself.
// Tables change only at missing entries or at experts absent from this call, so cached consumers
// can read them while the host prepares the rest. An entry in a lent bank (`lent`: [bank][low,
// high), empty when not lent) hits in a narrow call only: a wide call, which routes half the
// layer's experts or more, may take that bank back while its cached pairs run.
__global__ void split_routes(const std::int32_t* ids, std::uint32_t pairs, int experts,
                             const void* const* tables, std::uintptr_t low, std::uintptr_t high,
                             const std::uintptr_t* lent, std::int32_t* cached,
                             std::int32_t* missing, std::int32_t* cached_experts,
                             std::int32_t* missing_experts, std::uint32_t* needed,
                             HostCopies copies, handshake::DeviceMailbox mailbox, std::uint32_t tag,
                             std::uint32_t flags) {
    extern __shared__ std::uint32_t counts[];
    __shared__ std::uint32_t routes, sets[2][32], listed[2];
    if (threadIdx.x == 0) {
        routes    = 0;
        listed[0] = listed[1] = 0;
    }
    for (int e = threadIdx.x; e < experts; e += blockDim.x) { counts[e] = 0; }
    __syncthreads();
    for (std::uint32_t p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int e = ids[p];
        if (e >= 0 && e < experts) { atomicAdd(counts + e, 1u); }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        if (counts[e]) { atomicAdd(&routes, 1u); }
    }
    __syncthreads();
    const bool wide = 2 * routes >= std::uint32_t(experts);
    const std::uintptr_t lent_low[2]{lent[0], lent[2]}, lent_high[2]{lent[1], lent[3]};
    const auto hit = [&](const void* entry) {
        const auto address = reinterpret_cast<std::uintptr_t>(entry);
        if (address >= low && address < high) { return true; }
        return !wide && ((address >= lent_low[0] && address < lent_high[0]) ||
                         (address >= lent_low[1] && address < lent_high[1]));
    };
    // Each warp ballots its experts of a block-wide pass; earlier warps and passes place them.
    // A routed expert's count keeps its hit in the top bit for the pairs below.
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int first = 0; first < experts; first += blockDim.x) {
        const int e               = first + threadIdx.x;
        const std::uint32_t count = e < experts ? counts[e] : 0;
        const bool in_cache       = count != 0 && hit(tables[e]);
        const unsigned hits       = __ballot_sync(~0u, in_cache);
        const unsigned misses     = __ballot_sync(~0u, count != 0 && !in_cache);
        if (e < experts) {
            needed[e] = count == 0 ? 0u : (count & kCountMask) | (in_cache ? kHit : kMiss);
            if (in_cache) { counts[e] = count | kInCache; }
        }
        if (lane == 0) {
            sets[0][warp] = __popc(hits);
            sets[1][warp] = __popc(misses);
        }
        __syncthreads();
        std::uint32_t at[2]{listed[0], listed[1]};
        for (int w = 0; w < warp; ++w) {
            at[0] += sets[0][w];
            at[1] += sets[1][w];
        }
        const unsigned below = (1u << lane) - 1;
        if (count != 0) {
            if (in_cache) {
                cached_experts[1 + at[0] + __popc(hits & below)] = e;
            } else {
                missing_experts[1 + at[1] + __popc(misses & below)] = e;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 0; w < int(blockDim.x >> 5); ++w) {
                listed[0] += sets[0][w];
                listed[1] += sets[1][w];
            }
        }
        __syncthreads();
    }
    for (std::uint32_t p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int e            = ids[p];
        const bool valid       = e >= 0 && e < experts;
        const bool cached_pair = valid && (counts[e] & kInCache) != 0;
        cached[p]  = cached_pair ? e : -1;
        missing[p] = valid && !cached_pair ? e : -1;
    }
    // 16-byte words where both ends and the length allow, else 4-byte words or bytes: a warp's
    // writes into mapped memory cross the bus as fewer, wider writes.
    for (int c = 0; c < 1 + kCpuInputs; ++c) {
        const std::byte* source = copies.source[c];
        std::byte* target       = copies.target[c];
        const std::uint32_t n   = copies.bytes[c];
        const auto ends = reinterpret_cast<std::uintptr_t>(source) |
                          reinterpret_cast<std::uintptr_t>(target) | n;
        if ((ends & 15) == 0) {
            for (std::uint32_t i = threadIdx.x; i < n / 16; i += blockDim.x) {
                reinterpret_cast<uint4*>(target)[i] = reinterpret_cast<const uint4*>(source)[i];
            }
        } else if ((ends & 3) == 0) {
            for (std::uint32_t i = threadIdx.x; i < n / 4; i += blockDim.x) {
                reinterpret_cast<std::uint32_t*>(target)[i] =
                    reinterpret_cast<const std::uint32_t*>(source)[i];
            }
        } else {
            for (std::uint32_t i = threadIdx.x; i < n; i += blockDim.x) { target[i] = source[i]; }
        }
    }
    // The host reads the mask and the copies once it sees the request.
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        cached_experts[0]  = std::int32_t(listed[0]);
        missing_experts[0] = std::int32_t(listed[1]);
        handshake::publish(mailbox, tag, pairs, flags);
    }
}

} // namespace

struct ExpertDelivery::Impl {
    struct Layer {
        ExpertDeliveryLayer source;
        Storage tables;
        std::unique_ptr<PinnedHostBuffer> mirror;
        // Whole-table uploads alternate between two pinned copies, so the mirror can change while
        // an earlier upload still reads its copy.
        std::unique_ptr<PinnedHostBuffer> upload[2];
        cudaEvent_t uploaded[2]{};
        int next_upload = 0;
        bool dirty      = false;
        std::vector<std::int32_t> slot_of;
        std::uint32_t cached = 0; // slots holding this layer's experts
        std::vector<std::uint32_t> pool; // of each expert: the pool of slots it fits
        // Where each expert's blob b lies in a bank's region of that blob, [blob][expert]: one after
        // another, unpadded when every expert's are equal (the resident layout, one copy per run of
        // experts), else 256-byte aligned.
        std::vector<std::vector<std::uint64_t>> place;
        // The most bytes an expert takes of the parts that a replayed call's reads fill.
        std::uint64_t staged = 0;
        // The other layer whose wide call followed this layer's last wide call; before the first
        // pass the next layer, or none (-1) after the last.
        std::int64_t successor = -1;
        std::vector<std::uint64_t> total; // the narrow calls' routes of each expert
        bool cpu = false;                 // the family computes its experts on the CPU
        double megabytes = 0;             // of an expert, on average (ExpertSplit)
        // Where each expert's entries point besides a cache slot: the lent slot holding it, and
        // the bank whose layout they address (-1: none).
        std::vector<std::int32_t> lent_of;
        std::vector<std::int8_t> bank_of;
    };
    struct Bank {
        std::int64_t layer = -1;
        std::vector<unsigned char> valid;
    };
    struct Slot {
        std::int32_t layer = -1, expert = -1;
        std::uint32_t pool = 0;
        // Its table entries still point elsewhere: a promotion's are patched at the next call, a
        // round's once its copy has landed.
        bool pending = false;
        std::vector<std::uint64_t> written;
    };
    // A slot of a lent bank: bank k holds slots [k * per_bank, (k + 1) * per_bank). `used`: the
    // last call that routed its expert.
    struct LentSlot {
        std::int32_t layer = -1, expert = -1;
        std::uint64_t used = 0;
        std::vector<std::uint64_t> written;
    };

    // The cache slots of the experts whose blobs need the same room (each blob's bytes and tail,
    // 256-byte aligned), of whatever layers: the tier's pools (core/expert_tier.h). A
    // pool's slots are ids [first, first + capacity), the first `count` of them backed, at `base`
    // in the cache one after another; an elastic cache reserves `span` bytes for each, a whole
    // number of granules.
    struct Pool {
        std::vector<std::uint64_t> offset, size; // per blob, within a slot
        std::uint64_t slot_bytes = 0, base = 0, span = 0;
        std::int32_t first     = 0;
        std::uint32_t capacity = 0, count = 0; // capacity: the experts that fit
        std::vector<std::int32_t> free; // popped lowest first
    };
    // The next layer's bank, which post work fills in batches on a stream of its own while the call's
    // consumers and the layer's other calls run: the bank (-1: none), its layer, the experts it
    // brings in, the most routed first, of which `next` on are left, and the last two batches' ends.
    struct Ahead {
        int bank          = -1;
        std::size_t layer = 0, next = 0;
        std::vector<std::int32_t> experts;
        cudaEvent_t landed[2]{};
        int batch = 0;
    };
    struct Deferred {
        std::size_t layer;
        std::int32_t expert, slot;
        cudaEvent_t landed = nullptr; // a round's copy; null: a promotion, ordered on `copies`
    };
    // A host-to-device copy of contiguous bytes from one pinned range or a run of file extents.
    struct Piece {
        std::byte* target = nullptr;
        const std::byte* pinned = nullptr;
        const std::byte* pinned_device = nullptr; // where the copy kernel reads `pinned`
        std::uintptr_t region = 0;
        std::vector<ExpertExtent> extents;
        std::uint64_t bytes = 0;
    };

    RankContext rank;
    ExpertDeliveryOptions options;
    std::vector<Layer> layers;
    std::uint32_t max_experts = 0;
    // Per blob: a lent slot's offset/size (aligned for the largest blob and tail of any layer), the
    // bank region offset/size and the zero tail kept after a bank run.
    std::vector<std::uint64_t> slot_offset, slot_size, bank_offset, bank_size, tail;
    std::uint64_t slot_bytes = 0, bank_bytes = 0;
    std::vector<Pool> pools;
    // What backs a pool's slots: an elastic cache maps whole granules for each pool; one region
    // holds every pool's slots and rounds once.
    std::uint64_t unit         = 1;
    std::uint64_t expert_count = 0;
    Storage cache, cached_ids, missing_ids;
    // The call's expert lists, cached then missing (each its count, then the experts), and last
    // the handshake's sequence word.
    Storage lists;
    std::int32_t* cached_experts  = nullptr;
    std::int32_t* missing_experts = nullptr;
    // The addresses a table entry lies in when it points into the cache: an elastic cache's whole
    // reservation, so graphs captured before it grew still find its later slots.
    std::uint64_t cache_span = 0;
    std::vector<Storage> banks;
    std::vector<Bank> bank_state;
    int last_bank = 0;
    std::uint32_t bank_count = 0; // the banks the start took (drop_bank gives the second back)
    std::uint64_t beside_banks = 0; // the most slot memory the cache had beside all of them
    std::uint64_t bank_refused = 0; // the free and slot memory when the device last refused one
    // Lent banks (ExpertDeliveryOptions::lend_banks): their slots, the slots one bank holds (0:
    // banks are never lent), which banks are lent, the device copy of their address ranges the
    // split reads and its pinned source, the narrow passes since the last wide call, and the
    // served calls' count.
    std::vector<LentSlot> lent_slots;
    std::uint32_t per_bank = 0;
    std::vector<unsigned char> bank_lent;
    Storage lent_ranges;
    std::unique_ptr<PinnedHostBuffer> host_ranges;
    bool ranges_dirty         = false;
    std::uint32_t quiet_passes = 0;
    std::uint64_t stamp        = 0;
    std::unique_ptr<PinnedHostBuffer> needed_host, staging;
    void* needed_mapped = nullptr;
    std::vector<Slot> slots; // every pool's, backed or not
    std::vector<Deferred> deferred;
    // The tier over the pools, the last narrow call's layer (a lower one starts a pass), and a
    // round's candidates whose copies post work has not issued yet.
    std::unique_ptr<ExpertTier> tier;
    std::int64_t last_narrow = -1;
    std::vector<Deferred> queued;
    cudaStream_t rounds = nullptr;
    std::vector<cudaEvent_t> spare_events;
    std::unique_ptr<PinnedHostBuffer> round_staging; // disk experts: a call's round reads
    cudaEvent_t round_staged = nullptr;               // the staging's last copies
    // A CPU share: the pool, the split, the call's inputs and ids on the host, the CPU's
    // products and flag, the corrected missing ids, and disk experts' bytes read for the CPU.
    std::unique_ptr<CpuSpinPool> pool;
    ExpertSplit split;
    std::unique_ptr<PinnedHostBuffer> host_inputs, host_ids, host_products, host_flag, host_missing;
    void* host_inputs_mapped = nullptr;
    void* host_ids_mapped    = nullptr;
    Storage products, cpu_flag;
    std::vector<std::byte> cpu_bytes;
    cudaEvent_t copies_begun = nullptr, copies_done = nullptr; // an eager call's copies, timed
    // The CPU workers spin (spinning) until cpu_until, 500 ms after the last call whose misses
    // they computed; a call with none (every expert cached, a wide call, no CPU share) keeps
    // them asleep, and a call that has some wakes them.
    bool spinning = false;
    std::chrono::steady_clock::time_point cpu_until{};
    std::optional<CudaHostHandshake> handshake;
    cudaStream_t copies = nullptr, ahead_copies = nullptr;
    Ahead ahead;
    // With the copy kernel (ExpertDeliveryOptions::copy_kernel): the lists of a replayed call's
    // copies take turns in `copy_lists`, each with its part (list_bytes) of `list_staging` or of
    // the direct window; a call with the CPU's operands ends with `product_list`. `unrouted`: -1
    // ids for a failed call's missing pairs.
    bool copy_kernel = false;
    std::vector<std::unique_ptr<SegmentCopies>> copy_lists;
    std::unique_ptr<SegmentCopies> product_list;
    std::unique_ptr<PinnedHostBuffer> list_staging, unrouted;
    std::uint64_t list_bytes = 0;

    // The replayed call being served: its request, its lists, the one being filled, the bytes of
    // that one's staging part, and those published; of each part's list, the reads and how many of
    // them its copies wait for. Then the bytes and the time of its copies, for the split.
    struct Replay {
        std::uint32_t sequence = 0, count = 0, filling = 0, published = 0;
        bool products_published = false;
        std::uint64_t used      = 0;
        std::array<std::size_t, kListParts> reads{}, staged{};
        double megabytes = 0, copied_us = 0;
    } replay;

    // What begin() enqueued last, for its await().
    std::uint32_t awaited_lists = 0;
    bool awaited_products       = false;
    // What the capture depended on after the last begin()'s routes were split: the lists follow it.
    CaptureDependencies routes_split;
    // An eager call's copies (promotions, the next bank, a round) may be under way: settle() ends
    // them before a replay.
    std::atomic<bool> side_copies{false};
    // settle() waits: the next bank's filling stops as for a request.
    std::atomic<bool> settling{false};
    // The staging memory's parts take turns: one is filled, up to two are read, the copies of the
    // others run (submit_reads). The direct path's window has two, read where they are submitted.
    struct StagedCopy { std::byte* target; const std::uint8_t* source; std::size_t bytes; };
    struct StagingPart {
        cudaEvent_t copied = nullptr;   // its last copies left
        std::vector<StagedCopy> copies; // copy i takes the bytes of read i
    };
    std::vector<StagingPart> parts;
    std::uint64_t part_bytes = 0;
    std::size_t filling = 0; // the part being filled
    std::size_t reading = 0; // the parts before it that the file threads read
    std::uint64_t staging_cursor = 0;
    std::vector<FileRead> batch_reads;
    std::vector<StagedCopy> batch_copies;
    // The reads since none was under way: their start, their bytes and the CPU share's among them.
    std::chrono::steady_clock::time_point reads_since;
    double read_amount = 0, share_amount = 0;
    // A decode call's CPU share: its experts' file reads, which the call's last staged reads take
    // along (compute_cpu), and their part of the call's read time, by bytes.
    std::vector<FileRead>* share_reads = nullptr;
    double share_read_us = -1;
    std::unique_ptr<FileReadPool> files; // the artifact's, then a drive mirror's
    std::size_t artifact_files = 0; // with a drive mirror, the artifact's file count
    std::vector<FileRead> striped_reads;
    // Direct reads (core/expert_direct.h): the window holds the two staging parts, then the round
    // area of round_window bytes; a batch's reads go to direct_reads instead of batch_reads.
    std::unique_ptr<DirectExpertWindow> direct;
    std::vector<DirectRead> direct_reads;
    std::uint64_t round_window = 0;
    std::atomic<bool> stopping{false};
    std::atomic<std::uint32_t> finished{0}; // the last request whose service, post work included, ended
    std::thread service;
    mutable std::mutex mutex;
    std::exception_ptr failure;
    ExpertDeliveryStats counters;
    std::unique_ptr<ExpertMap> map; // ExpertDeliveryOptions::map; null: off
    ExpertDeliveryMemory allocation;
    bool released = false;
    bool all_resident = false;

    [[nodiscard]] bool can_preload_all() const noexcept {
        if (options.elastic || released || pools.empty()) { return false; }
        for (const auto& pool : pools) {
            if (pool.count < pool.capacity) { return false; }
        }
        return true;
    }
    // The call being served and its post work: layer, bank, whether wide, whether it came with
    // the CPU's operands, and its routed experts.
    // Between a call's ready signal and the next request the GPU may read any layer's table (the
    // next split, then that call's cached pairs), so post work writes only free slots. Cached
    // experts are replaced only while a request is served, never one it routes.
    std::int64_t previous_layer = -1;
    bool previous_wide          = false;
    std::size_t call_layer      = 0;
    int call_bank               = 0;
    bool call_wide              = false;
    bool call_cpu_operands      = false;
    bool call_replayed          = false;
    // call_hit: those its split found in the cache. A copy, as the device may write the next call's
    // counts over needed_host once a replayed call's last list is published.
    std::vector<unsigned char> call_routed, call_hit, call_cpu;
    std::vector<std::uint32_t> call_count;
    std::vector<Piece> pieces;
    std::vector<std::pair<std::byte*, std::uint64_t>> zeroes;

    Impl(const RankContext& r, std::vector<std::filesystem::path> paths,
         std::vector<ExpertDeliveryLayer> specs, ExpertDeliveryOptions o)
        : rank(r), options(o) {
        DeviceBinding bind(rank.device);
        if (specs.empty() || options.pair_capacity == 0) {
            throw std::invalid_argument("expert delivery: layers and pair capacity are required");
        }
        if (options.banks < 1 || options.banks > 2) {
            throw std::invalid_argument("expert delivery: one or two layer banks");
        }
        // `held`: some extent lies in host memory; `in_memory`: some expert or extent does.
        bool disk = false, held = false, in_memory = false;
        std::vector<std::uint64_t> largest, largest_tail;
        for (const auto& layer : specs) {
            expert_count += layer.experts.size();
            if (layer.experts.empty() || layer.aliases.empty()) {
                throw std::invalid_argument("expert delivery: empty expert or alias table");
            }
            if (layer.experts.size() > 8192) {
                throw std::invalid_argument("expert delivery: at most 8192 experts per layer");
            }
            max_experts = std::max(max_experts, std::uint32_t(layer.experts.size()));
            const std::size_t blobs = layer.experts.front().size();
            for (const auto& expert : layer.experts) {
                if (expert.empty() || expert.size() != blobs) {
                    throw std::invalid_argument("expert delivery: every expert of a layer needs its blobs");
                }
                largest.resize(std::max(largest.size(), expert.size()), 0);
                largest_tail.resize(largest.size(), 0);
                for (std::size_t b = 0; b < expert.size(); ++b) {
                    const auto& blob = expert[b];
                    if (!blob.bytes || (blob.pinned != nullptr) == !blob.extents.empty()) {
                        throw std::invalid_argument("expert delivery: choose pinned bytes or extents");
                    }
                    std::uint64_t extent_bytes = 0;
                    for (const auto& extent : blob.extents) {
                        if (extent.file >= paths.size() || !extent.bytes ||
                            extent.bytes > blob.bytes - std::min(blob.bytes, extent_bytes)) {
                            throw std::invalid_argument("expert delivery: invalid file extent");
                        }
                        extent_bytes += extent.bytes;
                    }
                    if (!blob.pinned && extent_bytes != blob.bytes) {
                        throw std::invalid_argument("expert delivery: extents do not cover blob");
                    }
                    if (blob.zero_tail > std::numeric_limits<std::uint64_t>::max() - blob.bytes) {
                        throw std::invalid_argument("expert delivery: blob tail overflow");
                    }
                    largest[b]      = std::max(largest[b], blob.bytes);
                    largest_tail[b] = std::max(largest_tail[b], blob.zero_tail);
                    disk |= !blob.extents.empty();
                    for (const auto& extent : blob.extents) { held |= extent.memory != nullptr; }
                    in_memory |= held || blob.pinned != nullptr;
                }
                for (const auto& alias : layer.aliases) {
                    if (alias.blob >= expert.size() || alias.offset >= expert[alias.blob].bytes) {
                        throw std::invalid_argument("expert delivery: alias outside blob");
                    }
                }
            }
        }
        for (std::size_t b = 0; b < largest.size(); ++b) {
            slot_offset.push_back(slot_bytes);
            slot_size.push_back(aligned(checked_add(largest[b], largest_tail[b])));
            slot_bytes = checked_add(slot_bytes, slot_size.back());
        }
        tail = largest_tail;
        bank_size.assign(largest.size(), 0);
        if (options.cpu.products != nullptr &&
            (options.cpu.product_bytes == 0 || !(options.cpu.share >= 0 && options.cpu.share <= 1))) {
            throw std::invalid_argument("expert delivery: a CPU share needs its products and a share in [0, 1]");
        }
        // The largest expert's bytes, and its file reads' direct covers; the most segments that an
        // expert's copies and the zeros after its blobs take in a list.
        std::uint64_t largest_expert = 0, largest_cover = 0;
        std::size_t segments = 0;
        for (std::size_t index = 0; index < specs.size(); ++index) {
            auto& spec = specs[index];
            Layer layer;
            for (const auto& expert : spec.experts) {
                std::uint64_t bytes = 0, cover = 0;
                std::size_t pieces = 0;
                for (const auto& blob : expert) {
                    bytes += blob.bytes;
                    pieces += 1 + std::max<std::size_t>(blob.extents.size(), 1);
                    for (const auto& extent : blob.extents) {
                        cover += direct_cover(extent.offset, extent.bytes);
                    }
                }
                layer.megabytes += double(bytes) / 1e6 / double(spec.experts.size());
                largest_expert = std::max(largest_expert, bytes);
                largest_cover  = std::max(largest_cover, cover);
                segments       = std::max(segments, pieces);
            }
            layer.total.assign(spec.experts.size(), 0);
            layer.cpu = options.cpu.products != nullptr && options.cpu.products->supports(index);
            for (const auto& expert : spec.experts) {
                std::vector<std::uint64_t> room;
                for (const auto& blob : expert) {
                    room.push_back(aligned(checked_add(blob.bytes, blob.zero_tail)));
                }
                auto found = std::ranges::find(pools, room, &Pool::size);
                if (found == pools.end()) {
                    auto& pool = pools.emplace_back();
                    for (const auto size : room) {
                        pool.offset.push_back(pool.slot_bytes);
                        pool.slot_bytes = checked_add(pool.slot_bytes, size);
                    }
                    pool.size = std::move(room);
                    found     = pools.end() - 1;
                }
                ++found->capacity;
                layer.pool.push_back(std::uint32_t(found - pools.begin()));
            }
            const auto count = spec.experts.size();
            const auto blobs = spec.experts.front().size();
            for (std::size_t b = 0; b < blobs; ++b) {
                const auto first = spec.experts.front()[b].bytes;
                const bool equal = std::all_of(spec.experts.begin(), spec.experts.end(),
                    [&](const auto& expert) { return expert[b].bytes == first; });
                // Kernels read these planes as the resident bank: every expert at its index.
                const bool resident = equal && first % 4 == 0;
                auto& place         = layer.place.emplace_back();
                std::uint64_t end   = 0;
                for (const auto& expert : spec.experts) {
                    place.push_back(end);
                    end = checked_add(end, resident ? first : aligned(expert[b].bytes));
                }
                bank_size[b] = std::max(bank_size[b], checked_add(end, tail[b]));
            }
            layer.slot_of.assign(count, -1);
            layer.lent_of.assign(count, -1);
            layer.bank_of.assign(count, -1);
            const auto bytes = count * spec.aliases.size() * sizeof(void*);
            layer.mirror = std::make_unique<PinnedHostBuffer>(bytes);
            std::memset(layer.mirror->data(), 0, bytes);
            for (int u = 0; u < 2; ++u) {
                layer.upload[u] = std::make_unique<PinnedHostBuffer>(bytes);
                CUDA_CHECK(cudaEventCreateWithFlags(&layer.uploaded[u], cudaEventDisableTiming));
                allocation.pinned_bytes += bytes;
            }
            layer.source = std::move(spec);
            allocation.pinned_bytes += bytes;
            layers.push_back(std::move(layer));
        }
        for (std::size_t li = 0; li + 1 < layers.size(); ++li) {
            layers[li].successor = std::int64_t(li) + 1;
        }
        for (const auto size : bank_size) {
            bank_offset.push_back(bank_bytes);
            bank_bytes = checked_add(bank_bytes, aligned(size));
        }
        cached_ids = Storage(std::size_t(options.pair_capacity) * 4, rank.device, options.suspendable);
        missing_ids = Storage(std::size_t(options.pair_capacity) * 4, rank.device, options.suspendable);
        lists =
            Storage((2 * std::size_t(1 + max_experts) + 1) * 4, rank.device, options.suspendable);
        lists.fill();
        cached_experts  = static_cast<std::int32_t*>(lists.p);
        missing_experts = cached_experts + 1 + max_experts;
        handshake.emplace(rank,
                          reinterpret_cast<std::uint32_t*>(missing_experts + 1 + max_experts),
                          "expert delivery");
        // Mapped: the split writes it.
        needed_host = std::make_unique<PinnedHostBuffer>(std::size_t(max_experts) * 4);
        std::memset(needed_host->data(), 0, needed_host->size());
        CUDA_CHECK(cudaHostGetDevicePointer(&needed_mapped, needed_host->data(), 0));
        allocation.metadata_bytes =
            cached_ids.backing_bytes() + missing_ids.backing_bytes() + lists.backing_bytes();
        allocation.pinned_bytes += needed_host->size() + handshake->pinned_bytes();
        for (auto& layer : layers) {
            const auto bytes = layer.mirror->size();
            layer.tables = Storage(bytes, rank.device, options.suspendable);
            layer.tables.fill();
            allocation.metadata_bytes += layer.tables.backing_bytes();
        }
        FilePoolPlace place{options.cpu.threads != 0 ? options.cpu.threads : pool_cpu_count(), {}};
        if (disk) {
            part_bytes = aligned(std::max<std::uint64_t>(options.staging_bytes / kStagingParts, 256));
            const auto mirror = expert_mirror_files(paths, options.disk.mirror);
            artifact_files    = mirror.empty() ? 0 : paths.size();
            std::vector<std::filesystem::path> all = paths;
            all.insert(all.end(), mirror.begin(), mirror.end());
            // The CPU share computes from the bytes these threads read. Experts in host memory want
            // every core.
            if (options.cpu.products && !in_memory) {
                place = file_pool_place(options.cpu.threads, options.cpu.first_core);
            }
            files = std::make_unique<FileReadPool>(all, place.readers);
            // Direct reads fill two parts of whole blocks and a round area that holds the largest
            // expert's covers; host staging is then unused.
            const std::uint64_t direct_part =
                checked_add(aligned(std::max<std::uint64_t>(options.direct_bytes / 2, 256)),
                            kDirectBlock - 1) /
                kDirectBlock * kDirectBlock;
            round_window = checked_add(std::max(kRoundFileBytes, largest_cover), kDirectBlock - 1) /
                           kDirectBlock * kDirectBlock;
            // Extents in host memory pass through host staging, so they open no direct window.
            direct = held ? nullptr
                          : open_direct_window(options.disk, rank.device, all,
                                               checked_add(2 * direct_part, round_window),
                                               "expert delivery");
            if (direct) {
                part_bytes = direct_part;
                allocation.metadata_bytes += direct->bytes();
            } else {
                staging = std::make_unique<PinnedHostBuffer>(kStagingParts * part_bytes);
                allocation.pinned_bytes += staging->size();
            }
            parts.resize(direct ? 2 : kStagingParts);
        }
        const std::uint64_t granule = options.suspendable ? vmm::granularity(rank.device) : 1;
        if (!granule) {
            throw std::invalid_argument("expert delivery: suspend needs VMM allocation granularity");
        }
        const std::uint64_t cache_granule = options.elastic ? vmm::granularity(rank.device) : granule;
        if (!cache_granule) {
            throw std::invalid_argument("expert delivery: an elastic cache needs VMM allocation");
        }
        unit                = options.elastic ? cache_granule : 1;
        const auto physical = [&](std::uint64_t bytes) {
            return checked_add(bytes, granule - 1) / granule * granule;
        };
        // Banks before the cache: every miss lands in one. A second bank is dropped before the
        // last one, and an explicit cache keeps its size by dropping the second bank first.
        bank_count                   = options.banks;
        std::uint64_t explicit_cache = 0;
        if (options.cache_bytes) {
            const auto counts =
                fill_pools(*options.cache_bytes, std::vector<std::uint32_t>(pools.size(), 0));
            for (std::size_t p = 0; p < pools.size(); ++p) {
                explicit_cache = checked_add(explicit_cache, backing(pools[p], counts[p]));
            }
            explicit_cache = physical(explicit_cache);
        }
        const auto bank_room = device_room();
        const auto available = bank_room.available(options.keep_free_bytes);
        while (bank_count > 1 && bank_count * physical(bank_bytes) + explicit_cache > available) {
            --bank_count;
        }
        // A lent bank needs slots of the widest expert for half a layer (below), more than the
        // packed experts of a layer whose sizes differ may take.
        const auto lendable =
            checked_mul((std::uint64_t(max_experts) + 1) / 2, slot_bytes);
        if (options.lend_banks && lendable > bank_bytes &&
            bank_count * physical(lendable) + explicit_cache <= available) {
            bank_bytes = lendable;
        }
        if (physical(bank_bytes) > available) {
            throw DeviceMemoryExhausted(short_of("a layer bank of the experts the cache lacks",
                                                 physical(bank_bytes), bank_room, options));
        }
        banks.reserve(bank_count);
        for (std::uint32_t b = 0; b < bank_count; ++b) {
            banks.emplace_back(bank_bytes, rank.device, options.suspendable);
            banks.back().fill();
            bank_state.push_back({-1, std::vector<unsigned char>(max_experts, 0)});
            allocation.bank_bytes += banks.back().backing_bytes();
        }
        allocation.banks = bank_count;
        // A narrow call routes fewer than half a layer's experts, so one lent bank whose slots
        // number at least that many always has a slot for a miss that its call does not route.
        bank_lent.assign(bank_count, 0);
        if (options.lend_banks && 2 * (bank_bytes / slot_bytes) >= max_experts) {
            per_bank = std::uint32_t(bank_bytes / slot_bytes);
            lent_slots.resize(std::size_t(per_bank) * bank_count);
            for (auto& slot : lent_slots) { slot.written.assign(slot_offset.size(), 0); }
        }
        lent_ranges = Storage(4 * sizeof(std::uintptr_t), rank.device, options.suspendable);
        lent_ranges.fill();
        host_ranges = std::make_unique<PinnedHostBuffer>(4 * sizeof(std::uintptr_t));
        std::memset(host_ranges->data(), 0, host_ranges->size());
        allocation.metadata_bytes += lent_ranges.backing_bytes();
        allocation.pinned_bytes += host_ranges->size();
        const auto cache_room = device_room();
        const auto remaining  = cache_room.available(options.keep_free_bytes);
        // Automatic slots may use only whole physical granules inside the remaining budget.
        // An explicit request must preserve the same reserve, including VMM rounding.
        const auto budget = options.cache_bytes.value_or(remaining / cache_granule * cache_granule);
        const auto counts = fill_pools(budget, std::vector<std::uint32_t>(pools.size(), 0));
        std::uint64_t cache_bytes = 0, reserve = 0;
        std::int32_t first = 0;
        for (std::size_t p = 0; p < pools.size(); ++p) {
            auto& pool = pools[p];
            pool.first = first;
            first += std::int32_t(pool.capacity);
            pool.count = counts[p];
            if (options.elastic) {
                // Each pool's reservation starts at a granule, so its slots map and unmap alone.
                pool.span =
                    checked_add(checked_mul(pool.capacity, pool.slot_bytes), cache_granule - 1) /
                    cache_granule * cache_granule;
                pool.base = reserve;
                reserve   = checked_add(reserve, pool.span);
            } else {
                pool.span = checked_mul(pool.count, pool.slot_bytes);
                pool.base = cache_bytes;
            }
            cache_bytes = checked_add(cache_bytes, backing(pool, pool.count));
        }
        const auto backing_bytes = checked_add(cache_bytes, cache_granule - 1) / cache_granule * cache_granule;
        if (backing_bytes > remaining) {
            throw std::invalid_argument(
                short_of("the expert cache", backing_bytes, cache_room, options));
        }
        if (options.elastic) {
            cache.growable = GrowableRegion(reserve, {.device = rank.device});
            cache.p = cache.growable.data();
            for (const auto& pool : pools) {
                if (!cache.growable.map(pool.base, pool.count * pool.slot_bytes)) {
                    throw std::invalid_argument(
                        "expert delivery: the device cannot back the cache");
                }
            }
            cache.bytes  = cache_bytes;
            beside_banks = cache.growable.mapped_bytes();
        }
        if (cache_bytes) {
            if (!options.elastic) { cache = Storage(cache_bytes, rank.device, options.suspendable); }
            cache.fill();
        }
        slots.resize(std::size_t(first));
        for (std::uint32_t p = 0; p < pools.size(); ++p) {
            auto& pool = pools[p];
            for (std::uint32_t i = 0; i < pool.capacity; ++i) {
                auto& slot = slots[std::size_t(pool.first) + i];
                slot.pool  = p;
                slot.written.assign(pool.offset.size(), 0);
            }
            reset_free(pool);
        }
        cache_span = options.elastic ? cache.growable.bytes() : cache.bytes;
        allocation.cache_bytes = cache.backing_bytes();
        allocation.cache_slots = cache_slots();
        call_routed.assign(max_experts, 0);
        call_hit.assign(max_experts, 0);
        call_cpu.assign(max_experts, 0);
        call_count.assign(max_experts, 0);
        std::vector<std::uint32_t> widths;
        std::vector<std::vector<std::uint32_t>> layer_pools;
        for (const auto& layer : layers) {
            widths.push_back(std::uint32_t(layer.source.experts.size()));
            allocation.experts += widths.back();
            layer_pools.push_back(layer.pool);
        }
        // A round's victims leave at once and their slots serve nobody until post work has copied
        // the candidates in, so a round swaps no more than the calls until the next one copy.
        ExpertTierOptions rule = options.tier;
        rule.swaps             = std::uint32_t(std::min<std::uint64_t>(
            rule.swaps, std::uint64_t(rule.every) * layers.size() *
                            std::max<std::uint64_t>(
                                kRoundBytes / std::max<std::uint64_t>(largest_expert, 1), 1)));
        tier                   = std::make_unique<ExpertTier>(layer_pools, rule);
        for (std::size_t li = 0; li < layers.size(); ++li) {
            for (std::size_t e = 0; e < widths[li]; ++e) {
                float cost = 1.0F;
                for (const auto& blob : layers[li].source.experts[e]) {
                    for (const auto& extent : blob.extents) {
                        cost = std::max(cost, extent.memory ? kStagedMissCost : kFileMissCost);
                    }
                }
                tier->weigh(li, std::int32_t(e), cost);
            }
        }
        set_free();
        if (disk && !direct) {
            round_staging = std::make_unique<PinnedHostBuffer>(
                std::size_t(std::max(kRoundFileBytes, largest_expert)));
            allocation.pinned_bytes += round_staging->size();
        }
        if (options.cpu.products != nullptr) {
            const auto pinned = [&](std::size_t bytes) {
                auto buffer = std::make_unique<PinnedHostBuffer>(std::max<std::size_t>(bytes, 64));
                std::memset(buffer->data(), 0, buffer->size());
                allocation.pinned_bytes += buffer->size();
                return buffer;
            };
            host_inputs   = pinned(options.cpu.input_bytes);
            host_ids      = pinned(std::size_t(options.pair_capacity) * 4);
            // Mapped: the split writes them.
            CUDA_CHECK(cudaHostGetDevicePointer(&host_inputs_mapped, host_inputs->data(), 0));
            CUDA_CHECK(cudaHostGetDevicePointer(&host_ids_mapped, host_ids->data(), 0));
            host_missing  = pinned(std::size_t(options.pair_capacity + 1 + max_experts) * 4);
            host_products = pinned(options.cpu.product_bytes);
            host_flag     = pinned(4);
            products = Storage(options.cpu.product_bytes, rank.device, options.suspendable);
            cpu_flag = Storage(4, rank.device, options.suspendable);
            products.fill();
            cpu_flag.fill();
            allocation.metadata_bytes += products.backing_bytes() + cpu_flag.backing_bytes();
            pool = std::make_unique<CpuSpinPool>(place.threads, true, options.cpu.first_core);
        }
        CUDA_CHECK(cudaFuncSetAttribute(split_routes, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        int(max_experts * 4)));
        copy_kernel = options.device_waits &&
                      options.copy_kernel.value_or(copy_kernel_default(
                          options.device_waits, constrained_expert_copies(rank.compute_capability())));
        copies      = create_copy_stream();
        try {
            rounds       = create_copy_stream();
            ahead_copies = create_copy_stream();
            if (copy_kernel) {
                // A list holds every expert of a layer and a round's, every layer's table, and the
                // call's ids, lists and ranges.
                const std::size_t capacity =
                    (max_experts + kListedRounds) * segments + layers.size() + kListParts + 8;
                for (std::size_t i = 0; i < kListParts; ++i) {
                    copy_lists.push_back(std::make_unique<SegmentCopies>(copies, capacity));
                    allocation.pinned_bytes += copy_lists.back()->pinned_bytes();
                }
                if (options.cpu.products != nullptr) {
                    product_list = std::make_unique<SegmentCopies>(copies, 8);
                    allocation.pinned_bytes += product_list->pinned_bytes();
                }
                if (disk) {
                    // The direct window's parts serve here too: settle() ends the eager calls'
                    // reads.
                    list_bytes = direct ? part_bytes
                                        : aligned(std::max<std::uint64_t>(
                                              options.replay_staging_bytes / kListParts, 256));
                    for (auto& layer : layers) {
                        for (const auto& expert : layer.source.experts) {
                            layer.staged = std::max(layer.staged, staged_bytes(expert));
                        }
                    }
                    if (!direct) {
                        list_staging = std::make_unique<PinnedHostBuffer>(kListParts * list_bytes);
                        allocation.pinned_bytes += list_staging->size();
                    }
                }
                unrouted = std::make_unique<PinnedHostBuffer>(std::size_t(options.pair_capacity) * 4);
                std::memset(unrouted->data(), 0xff, unrouted->size());
                allocation.pinned_bytes += unrouted->size();
            }
            for (auto& part : parts) {
                CUDA_CHECK(cudaEventCreateWithFlags(&part.copied, cudaEventDisableTiming));
            }
            for (auto& event : ahead.landed) {
                CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaEventCreateWithFlags(&round_staged, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreate(&copies_begun));
            CUDA_CHECK(cudaEventCreate(&copies_done));
            if (!options.map.empty()) {
                map = ExpertMap::create(options.map, rank.index, layers.size(), max_experts);
            }
            service = std::thread([this] { run(); });
        } catch (...) {
            for (auto& part : parts) { if (part.copied) { cudaEventDestroy(part.copied); } }
            for (auto event :
                 {round_staged, copies_begun, copies_done, ahead.landed[0], ahead.landed[1]}) {
                if (event) { cudaEventDestroy(event); }
            }
            cudaStreamDestroy(copies);
            if (rounds) { cudaStreamDestroy(rounds); }
            if (ahead_copies) { cudaStreamDestroy(ahead_copies); }
            throw;
        }
    }

    ~Impl() {
        DeviceBinding bind(rank.device);
        // Keep the worker alive until the last graph's waits and consumers finish.
        ninfer::wait_for_stream(rank.stream);
        stopping.store(true, std::memory_order_release);
        if (service.joinable()) { service.join(); }
        for (auto stream : {copies, rounds, ahead_copies}) { ninfer::wait_for_stream(stream); }
        for (auto& part : parts) { cudaEventDestroy(part.copied); }
        for (auto& layer : layers) {
            for (auto event : layer.uploaded) { if (event) { cudaEventDestroy(event); } }
        }
        for (const auto& d : deferred) {
            if (d.landed && std::find(spare_events.begin(), spare_events.end(), d.landed) ==
                                spare_events.end()) {
                spare_events.push_back(d.landed);
            }
        }
        for (auto event : spare_events) { cudaEventDestroy(event); }
        for (auto event :
             {round_staged, copies_begun, copies_done, ahead.landed[0], ahead.landed[1]}) {
            cudaEventDestroy(event);
        }
        for (auto stream : {copies, rounds, ahead_copies}) { cudaStreamDestroy(stream); }
    }

    void check() const {
        std::lock_guard lock(mutex);
        if (failure) { std::rethrow_exception(failure); }
    }

    void transfer(cudaStream_t stream, void* target, const void* source, std::size_t bytes,
                  cudaMemcpyKind kind) {
        CUDA_CHECK(cudaMemcpyAsync(target, source, bytes, kind, stream));
    }
    void zero(cudaStream_t stream, void* target, std::size_t bytes) {
        CUDA_CHECK(cudaMemsetAsync(target, 0, bytes, stream));
    }
    void record(cudaEvent_t event, cudaStream_t stream) {
        CUDA_CHECK(cudaEventRecord(event, stream));
    }
    // Waits for every copy queued on `stream`.
    void finish(cudaStream_t stream) { CUDA_CHECK(ninfer::wait_for_stream(stream)); }

    // Where a kernel reads `blob` in place.
    [[nodiscard]] static const void* device_source(const ExpertBlob& blob) noexcept {
        return blob.pinned_device ? blob.pinned_device : blob.pinned;
    }

    template <typename Function> void each_storage(Function&& function) {
        for (Storage* storage : {&cache, &cached_ids, &missing_ids, &lists, &products, &cpu_flag,
                                 &lent_ranges}) {
            if (storage->bytes) { function(*storage); }
        }
        for (auto& bank : banks) { function(bank); }
        for (auto& layer : layers) { function(layer.tables); }
    }

    [[nodiscard]] std::byte* slot_base(std::int32_t slot) const {
        const auto& pool = pools[slots[std::size_t(slot)].pool];
        return static_cast<std::byte*>(cache.p) + pool.base +
               std::uint64_t(slot - pool.first) * pool.slot_bytes;
    }

    [[nodiscard]] std::byte* slot_blob(std::int32_t slot, std::size_t b) const {
        return slot_base(slot) + pools[slots[std::size_t(slot)].pool].offset[b];
    }

    [[nodiscard]] Pool& pool_of(std::size_t li, std::int32_t e) {
        return pools[layers[li].pool[std::size_t(e)]];
    }

    // The bytes that back n slots of `pool` (`unit`).
    [[nodiscard]] std::uint64_t backing(const Pool& pool, std::uint64_t n) const {
        return checked_add(checked_mul(n, pool.slot_bytes), unit - 1) / unit * unit;
    }

    [[nodiscard]] std::uint32_t cache_slots() const {
        std::uint32_t n = 0;
        for (const auto& pool : pools) { n += pool.count; }
        return n;
    }

    // Every backed slot of `pool` free, popped lowest first.
    static void reset_free(Pool& pool) {
        pool.free.clear();
        for (std::int64_t i = std::int64_t(pool.count) - 1; i >= 0; --i) {
            pool.free.push_back(pool.first + std::int32_t(i));
        }
    }

    void set_free() {
        for (std::uint32_t p = 0; p < pools.size(); ++p) {
            tier->set_free(p, std::uint32_t(pools[p].free.size()));
        }
    }

    // Use the same sample for admission and its diagnostic. CUDA free memory and the local
    // WDDM budget describe different limits, either of which can be the tighter one.
    struct DeviceRoom {
        std::size_t free = 0, total = 0;
        std::optional<LocalVideoMemory> local;
        std::uint64_t held = 0; // by this thread's vmm::GranuleExchange

        [[nodiscard]] std::uint64_t available(std::uint64_t reserve) const {
            const auto room = budgeted_free_bytes(free, local, held);
            return room > reserve ? room - reserve : 0;
        }
    };

    [[nodiscard]] DeviceRoom device_room() const {
        DeviceRoom room;
        CUDA_CHECK(cudaMemGetInfo(&room.free, &room.total));
        if (serialized_copy_queue()) { room.local = local_video_memory_bytes(rank.props.luid); }
        room.held = vmm::GranuleExchange::held_bytes(rank.device);
        return room;
    }

    [[nodiscard]] std::string short_of(std::string_view what, std::uint64_t bytes,
                                       const DeviceRoom& room,
                                       const ExpertDeliveryOptions& options) const {
        const auto remain = room.available(options.keep_free_bytes);
        std::string message = "expert delivery: " + std::string(what) + " needs " +
                              size_text(bytes) + ", but CUDA device " +
                              std::to_string(rank.device) + " (" + rank.props.name + ", " +
                              size_text(room.total) + ") has only " + size_text(remain) +
                              " left after the " + size_text(options.keep_free_bytes) +
                              " reserve. CUDA reports " + size_text(room.total - room.free) +
                              " in use";
        if (!options.residents.empty()) { message += ", " + options.residents + " among them"; }
        message += ". Expert delivery already uses " + size_text(allocation.bank_bytes) +
                   " for layer banks and " + size_text(allocation.metadata_bytes) + " for metadata";
        if (room.local) {
            message += ". WDDM reports " + size_text(room.local->usage_bytes) + " in use by this "
                       "process against a local budget of " + size_text(room.local->budget_bytes);
        }
        return message;
    }

    // Whether na slots hold a smaller share of pool a's experts than nb slots of pool b's (the
    // lower pool first among equals).
    [[nodiscard]] bool fewer(std::size_t a, std::uint32_t na, std::size_t b,
                             std::uint32_t nb) const {
        const auto x = std::uint64_t(na) * pools[b].capacity,
                   y = std::uint64_t(nb) * pools[a].capacity;
        return x != y ? x < y : a < b;
    }

    // From `counts` (each pool's slots), one slot at a time to the pool whose slots hold the
    // smallest share of its experts, among those with experts left whose next slot keeps the
    // backing within `bytes`: about the same share of every layer, whatever its experts' size.
    [[nodiscard]] std::vector<std::uint32_t> fill_pools(std::uint64_t bytes,
                                                        std::vector<std::uint32_t> counts) const {
        std::uint64_t used = 0;
        for (std::size_t p = 0; p < pools.size(); ++p) { used += backing(pools[p], counts[p]); }
        for (;;) {
            std::size_t best = pools.size();
            for (std::size_t p = 0; p < pools.size(); ++p) {
                if (counts[p] >= pools[p].capacity) { continue; }
                const auto more = backing(pools[p], counts[p] + 1) - backing(pools[p], counts[p]);
                if (more > bytes - std::min(bytes, used)) { continue; }
                if (best == pools.size() || fewer(p, counts[p], best, counts[best])) { best = p; }
            }
            if (best == pools.size()) { return counts; }
            used += backing(pools[best], counts[best] + 1) - backing(pools[best], counts[best]);
            ++counts[best];
        }
    }

    // From `counts`, one slot at a time from the pool whose slots hold the largest share of its
    // experts, until the backing is within `bytes`.
    [[nodiscard]] std::vector<std::uint32_t> trim_pools(std::uint64_t bytes,
                                                        std::vector<std::uint32_t> counts) const {
        std::uint64_t used = 0;
        for (std::size_t p = 0; p < pools.size(); ++p) { used += backing(pools[p], counts[p]); }
        while (used > bytes) {
            std::size_t worst = pools.size();
            for (std::size_t p = 0; p < pools.size(); ++p) {
                if (counts[p] == 0) { continue; }
                if (worst == pools.size() || fewer(worst, counts[worst], p, counts[p])) {
                    worst = p;
                }
            }
            if (worst == pools.size()) { break; }
            used -= backing(pools[worst], counts[worst]) - backing(pools[worst], counts[worst] - 1);
            --counts[worst];
        }
        return counts;
    }
    [[nodiscard]] std::byte* bank_blob(int bank, std::size_t li, std::int32_t e, std::size_t b) const {
        return static_cast<std::byte*>(banks[std::size_t(bank)].p) + bank_offset[b] +
               layers[li].place[b][std::size_t(e)];
    }

    // The table entries of (li, e) point at base(b) for each alias's blob, or at nothing.
    template <typename Base> void point(std::size_t li, std::int32_t e, Base&& base) {
        auto& layer = layers[li];
        const auto n = layer.source.experts.size();
        auto** mirror = static_cast<const void**>(layer.mirror->data());
        for (std::size_t a = 0; a < layer.source.aliases.size(); ++a) {
            const auto alias = layer.source.aliases[a];
            std::byte* blob = base(alias.blob);
            mirror[a * n + std::size_t(e)] = blob ? blob + alias.offset : nullptr;
        }
        layer.dirty = true;
    }
    // Before (li, e)'s entries point elsewhere: the lent slot holding it is free again.
    void leave(std::size_t li, std::int32_t e) {
        auto& layer = layers[li];
        layer.bank_of[std::size_t(e)] = -1;
        const auto l = layer.lent_of[std::size_t(e)];
        if (l < 0) { return; }
        layer.lent_of[std::size_t(e)] = -1;
        lent_slots[std::size_t(l)].layer = lent_slots[std::size_t(l)].expert = -1;
    }
    void point_slot(std::size_t li, std::int32_t e, std::int32_t slot) {
        leave(li, e);
        point(li, e, [&](std::size_t b) { return slot_blob(slot, b); });
    }
    void point_bank(std::size_t li, std::int32_t e, int bank) {
        leave(li, e);
        point(li, e, [&](std::size_t b) { return bank_blob(bank, li, e, b); });
        layers[li].bank_of[std::size_t(e)] = std::int8_t(bank);
    }
    void point_nowhere(std::size_t li, std::int32_t e) {
        leave(li, e);
        point(li, e, [](std::size_t) { return static_cast<std::byte*>(nullptr); });
    }
    [[nodiscard]] std::byte* lent_base(std::int32_t l) const {
        const auto bank = std::uint32_t(l) / per_bank;
        return static_cast<std::byte*>(banks[bank].p) + std::uint64_t(std::uint32_t(l) % per_bank) * slot_bytes;
    }
    void point_lent(std::size_t li, std::int32_t e, std::int32_t l) {
        leave(li, e);
        std::byte* base = lent_base(l);
        point(li, e, [&](std::size_t b) { return base + slot_offset[b]; });
        layers[li].lent_of[std::size_t(e)] = l;
        auto& slot = lent_slots[std::size_t(l)];
        slot.layer = std::int32_t(li);
        slot.expert = e;
        slot.used = stamp;
    }

    // Lends bank k: nothing points into its layout any more, and its bytes hold free slots, each
    // zeroed past the first expert that enters it (admit_lent). The served call's split read every
    // such entry as a miss, and earlier calls' consumers are done.
    void lend_bank(int k) {
        for (std::size_t li = 0; li < layers.size(); ++li) {
            for (std::size_t e = 0; e < layers[li].bank_of.size(); ++e) {
                if (layers[li].bank_of[e] == k) { point_nowhere(li, std::int32_t(e)); }
            }
        }
        bank_state[std::size_t(k)].layer = -1;
        std::fill(bank_state[std::size_t(k)].valid.begin(), bank_state[std::size_t(k)].valid.end(), 0);
        for (std::uint32_t i = 0; i < per_bank; ++i) {
            auto& slot = lent_slots[std::size_t(k) * per_bank + i];
            slot.layer = slot.expert = -1;
            slot.written             = slot_size;
        }
        bank_lent[std::size_t(k)] = 1;
        auto* ranges = static_cast<std::uintptr_t*>(host_ranges->data());
        ranges[2 * k]     = reinterpret_cast<std::uintptr_t>(banks[std::size_t(k)].p);
        ranges[2 * k + 1] = ranges[2 * k] + std::uint64_t(per_bank) * slot_bytes;
        ranges_dirty = true;
        set_lent_count();
    }

    // A wide call takes bank k back: the experts of its slots leave (the call read their entries
    // as misses).
    void reclaim_bank(int k, ExpertDeliveryStats& delta) {
        for (std::uint32_t i = 0; i < per_bank; ++i) {
            const auto& slot = lent_slots[std::size_t(k) * per_bank + i];
            if (slot.layer < 0) { continue; }
            point_nowhere(std::size_t(slot.layer), slot.expert);
            ++delta.lent_evictions;
        }
        bank_lent[std::size_t(k)] = 0;
        auto* ranges = static_cast<std::uintptr_t*>(host_ranges->data());
        ranges[2 * k] = ranges[2 * k + 1] = 0;
        ranges_dirty = true;
        set_lent_count();
    }

    void set_lent_count() {
        std::uint32_t lent = 0;
        for (const auto flag : bank_lent) { lent += flag ? per_bank : 0; }
        std::lock_guard lock(mutex);
        allocation.lent_slots = lent;
    }

    [[nodiscard]] bool any_lent() const {
        return std::any_of(bank_lent.begin(), bank_lent.end(), [](unsigned char flag) { return flag != 0; });
    }

    // The lent slot a narrow call of layer li fills next, other than those it took (`taken`): a
    // free one, else the coldest expert (the tier's scores, then the oldest use) that the call
    // does not route, the lower slot first among equals. -1: none. A call's misses take them one
    // by one; nothing they change moves another slot's place in this order.
    [[nodiscard]] std::int32_t next_lent(std::size_t li,
                                         std::span<const std::int32_t> taken) const {
        std::int32_t best = -1;
        std::tuple<int, float, std::uint64_t> best_key{};
        for (std::size_t k = 0; k < bank_lent.size(); ++k) {
            if (!bank_lent[k]) { continue; }
            for (std::uint32_t i = 0; i < per_bank; ++i) {
                const auto l = std::int32_t(k * per_bank + i);
                const auto& slot = lent_slots[std::size_t(l)];
                if (slot.layer == std::int32_t(li) && call_routed[std::size_t(slot.expert)]) { continue; }
                if (std::find(taken.begin(), taken.end(), l) != taken.end()) { continue; }
                const auto key =
                    slot.layer < 0
                        ? std::tuple{0, 0.0F, std::uint64_t(0)}
                        : std::tuple{1, tier->score(std::size_t(slot.layer), slot.expert),
                                     slot.used};
                if (best < 0 || key < best_key) {
                    best     = l;
                    best_key = key;
                }
            }
        }
        return best;
    }

    // Copies a narrow call's missing expert e of layer li into lent slot l.
    void admit_lent(std::int32_t l, std::size_t li, std::int32_t e, ExpertDeliveryStats& delta) {
        const auto& slot = lent_slots[std::size_t(l)];
        if (slot.layer >= 0) {
            point_nowhere(std::size_t(slot.layer), slot.expert);
            ++delta.lent_evictions;
        }
        auto& written = lent_slots[std::size_t(l)].written;
        std::byte* base = lent_base(l);
        for (std::size_t b = 0; b < layers[li].source.experts[std::size_t(e)].size(); ++b) {
            const auto& blob = layers[li].source.experts[std::size_t(e)][b];
            add_piece(base + slot_offset[b], blob);
            if (written[b] > blob.bytes) {
                zeroes.push_back({base + slot_offset[b] + blob.bytes, written[b] - blob.bytes});
            }
            written[b] = blob.bytes;
        }
        point_lent(li, e, l);
        ++delta.lent_admissions;
        tier->admitted(layers[li].pool[std::size_t(e)], 1);
    }

    void upload_ranges() {
        if (ranges_dirty) {
            transfer(copies, lent_ranges.p, host_ranges->data(), host_ranges->size(),
                     cudaMemcpyHostToDevice);
            ranges_dirty = false;
        }
    }

    // One copy per changed table, from a pinned copy no earlier upload still reads.
    void upload_tables() {
        for (auto& layer : layers) {
            if (!layer.dirty) { continue; }
            const int u = layer.next_upload;
            layer.next_upload = 1 - u;
            CUDA_CHECK(ninfer::wait_for_event(layer.uploaded[u]));
            std::memcpy(layer.upload[u]->data(), layer.mirror->data(), layer.mirror->size());
            transfer(copies, layer.tables.p, layer.upload[u]->data(), layer.mirror->size(),
                     cudaMemcpyHostToDevice);
            record(layer.uploaded[u], copies);
            layer.dirty = false;
        }
    }

    // Queue a host-to-device copy, extending the previous piece when both its source and its
    // target continue it.
    void add_piece(std::byte* target, const ExpertBlob& blob) {
        if (!pieces.empty()) {
            auto& last = pieces.back();
            const bool target_follows = last.target + last.bytes == target;
            if (target_follows && blob.pinned && last.pinned && blob.pinned_region != 0 &&
                blob.pinned_region == last.region &&
                last.pinned + last.bytes == static_cast<const std::byte*>(blob.pinned) &&
                last.pinned_device + last.bytes ==
                    static_cast<const std::byte*>(device_source(blob))) {
                last.bytes += blob.bytes;
                return;
            }
            if (target_follows && !blob.pinned && !last.pinned) {
                for (const auto& extent : blob.extents) {
                    auto& end = last.extents.back();
                    const bool memory_follows =
                        end.memory == nullptr ? extent.memory == nullptr
                                              : end.memory + end.bytes == extent.memory;
                    if (end.file == extent.file && end.offset + end.bytes == extent.offset &&
                        memory_follows) {
                        end.bytes += extent.bytes;
                    } else {
                        last.extents.push_back(extent);
                    }
                }
                last.bytes += blob.bytes;
                return;
            }
        }
        Piece piece;
        piece.target = target;
        piece.pinned = static_cast<const std::byte*>(blob.pinned);
        piece.pinned_device = static_cast<const std::byte*>(device_source(blob));
        piece.region = blob.pinned_region;
        piece.extents = blob.extents;
        piece.bytes = blob.bytes;
        pieces.push_back(std::move(piece));
    }

    // With a drive mirror, a read whose offset lies in an odd stripe goes to the mirror's copy.
    [[nodiscard]] std::span<const FileRead> on_drives(std::span<const FileRead> reads) {
        if (artifact_files == 0) { return reads; }
        striped_reads.assign(reads.begin(), reads.end());
        for (auto& read : striped_reads) {
            if (expert_mirror_copy(read.offset) == 1) { read.file += artifact_files; }
        }
        return striped_reads;
    }

    // The window file a direct read of `file` at `offset` goes to: with a drive mirror, the
    // mirror's copy for an odd stripe, as on_drives() picks.
    [[nodiscard]] std::size_t window_file(std::size_t file, std::uint64_t offset) const noexcept {
        return artifact_files != 0 && expert_mirror_copy(offset) == 1 ? file + artifact_files
                                                                      : file;
    }

    [[nodiscard]] const std::uint8_t* in_window(std::uint64_t at) const noexcept {
        return reinterpret_cast<const std::uint8_t*>(direct->data() + at);
    }

    // `stream` takes the copies of the functions that flush pieces and reads: `copies`, or
    // `ahead_copies` for the next layer's bank.
    // Submits the part being filled. The file threads read it while the next one fills, so they do
    // not wait for the last reads of each part, and its copies leave when it lands (land_reads).
    // With `share`, the CPU share's reads join this submission after the staged ones: they overlap
    // the copies' reads instead of starting when the last copy is queued, and share_read_us takes
    // their part of the call's read time, by bytes.
    void submit_reads(cudaStream_t stream, std::vector<FileRead>* share = nullptr) {
        if (batch_reads.empty() && direct_reads.empty()) { return; }
        auto& part         = parts[filling];
        const auto waiting = std::chrono::steady_clock::now();
        CUDA_CHECK(ninfer::wait_for_event(part.copied));
        reads_since += std::chrono::steady_clock::now() - waiting; // the bus's time, not the reads'
        if (direct) {
            direct->read(direct_reads);
            for (const auto& copy : batch_copies) {
                transfer(stream, copy.target, copy.source, copy.bytes, cudaMemcpyDefault);
            }
            record(part.copied, stream);
        } else {
            if (reading == 0) {
                reads_since = std::chrono::steady_clock::now();
                read_amount = share_amount = 0;
            }
            if (share != nullptr) {
                for (const auto& read : *share) { share_amount += double(read.destination.size()); }
                batch_reads.insert(batch_reads.end(), share->begin(), share->end());
            }
            for (const auto& read : batch_reads) { read_amount += double(read.destination.size()); }
            part.copies.swap(batch_copies);
            files->begin(on_drives(batch_reads));
            ++reading;
        }
        batch_reads.clear();
        direct_reads.clear();
        batch_copies.clear();
        staging_cursor = 0;
        filling        = (filling + 1) % parts.size();
        while (reading > parts.size() - 2) { land_reads(stream); }
    }

    // The oldest part under way: a copy leaves once its bytes are there, while later reads run.
    void land_reads(cudaStream_t stream) {
        auto& part = parts[(filling + parts.size() - reading) % parts.size()];
        --reading;
        try {
            files->land([&](std::size_t i) {
                if (i >= part.copies.size()) { return; } // the CPU share's bytes
                const auto& copy = part.copies[i];
                transfer(stream, copy.target, copy.source, copy.bytes, cudaMemcpyHostToDevice);
            });
        } catch (...) {
            record(part.copied, stream); // the copies that left still read this part
            throw;
        }
        if (reading == 0 && share_amount > 0) {
            share_read_us = std::chrono::duration<double, std::micro>(
                                std::chrono::steady_clock::now() - reads_since)
                                .count() *
                            share_amount / read_amount;
        }
        record(part.copied, stream);
    }

    // The last part, filled or not, and every read under way.
    void flush_reads(cudaStream_t stream, std::vector<FileRead>* share = nullptr) {
        submit_reads(stream, share);
        while (reading != 0) { land_reads(stream); }
    }

    // Direct reads: each extent's cover in the part being filled (whole blocks, so the cursor
    // stays on a block and a part's room always exceeds a lead), its copy out of the window.
    void stage_direct(const Piece& piece, ExpertDeliveryStats& delta, cudaStream_t stream) {
        std::uint64_t destination = 0;
        for (const auto& extent : piece.extents) {
            std::uint64_t within = 0;
            while (within < extent.bytes) {
                if (staging_cursor == part_bytes) { submit_reads(stream); }
                const std::uint64_t offset = extent.offset + within;
                const std::uint64_t at     = filling * part_bytes + staging_cursor;
                const auto bytes = std::min(extent.bytes - within,
                                            part_bytes - staging_cursor - direct_lead(offset));
                direct_reads.push_back({window_file(extent.file, offset), offset, bytes, at});
                batch_copies.push_back({piece.target + destination,
                                        in_window(at + direct_lead(offset)), std::size_t(bytes)});
                staging_cursor += direct_cover(offset, bytes);
                destination += bytes;
                within += bytes;
                delta.read_bytes += bytes;
            }
        }
    }

    void stage(const Piece& piece, ExpertDeliveryStats& delta, cudaStream_t stream) {
        if (direct) {
            stage_direct(piece, delta, stream);
            return;
        }
        std::uint64_t destination = 0;
        for (const auto& extent : piece.extents) {
            std::uint64_t within = 0;
            while (within < extent.bytes) {
                if (staging_cursor == part_bytes) { submit_reads(stream); }
                auto* buffer = static_cast<std::uint8_t*>(staging->data()) +
                               filling * part_bytes + staging_cursor;
                const auto bytes = std::min(extent.bytes - within, part_bytes - staging_cursor);
                batch_reads.push_back(
                    {extent.file, extent.offset + within, {buffer, std::size_t(bytes)},
                     extent.memory ? reinterpret_cast<const std::uint8_t*>(extent.memory + within)
                                   : nullptr});
                batch_copies.push_back({piece.target + destination, buffer, std::size_t(bytes)});
                staging_cursor += bytes;
                destination += bytes;
                within += bytes;
                delta.read_bytes += bytes;
            }
        }
    }

    void flush_pieces(ExpertDeliveryStats& delta, cudaStream_t stream) {
        for (const auto& piece : pieces) {
            if (piece.pinned) {
                transfer(stream, piece.target, piece.pinned, piece.bytes, cudaMemcpyHostToDevice);
            } else {
                stage(piece, delta, stream);
            }
            delta.copied_bytes += piece.bytes;
        }
        flush_reads(stream, direct ? nullptr : share_reads);
        for (const auto& [target, bytes] : zeroes) { zero(stream, target, bytes); }
        pieces.clear();
        zeroes.clear();
    }

    // The bytes an expert's blobs outside pinned memory take of a replayed call's parts.
    [[nodiscard]] std::uint64_t staged_bytes(const std::vector<ExpertBlob>& expert) const {
        std::uint64_t bytes = 0;
        for (const auto& blob : expert) {
            if (blob.pinned) { continue; }
            for (const auto& extent : blob.extents) {
                bytes += direct ? direct_cover(extent.offset, extent.bytes) : extent.bytes;
            }
        }
        return bytes;
    }

    // The lists of copies a captured call of `pairs` pairs of layer li takes: as many as its staged
    // bytes fill parts of the replay staging, were every routed expert to miss. The graph enqueues
    // them all; the service publishes those it does not need empty.
    [[nodiscard]] std::uint32_t list_count(std::size_t li, std::uint32_t pairs) const {
        const auto& layer = layers[li];
        if (layer.staged == 0) { return 1; }
        const std::uint64_t experts = std::min<std::uint64_t>(pairs, layer.source.experts.size());
        const std::uint64_t count   = (experts * layer.staged + list_bytes - 1) / list_bytes;
        if (count >= kListStride) {
            throw std::invalid_argument(
                "expert delivery: a captured call needs more replay staging");
        }
        return std::uint32_t(count);
    }

    [[nodiscard]] static std::uint64_t list_request(std::uint32_t sequence,
                                                    std::uint32_t index) noexcept {
        return std::uint64_t(sequence) * kListStride + index;
    }

    [[nodiscard]] SegmentCopies& filling_list() const {
        return *copy_lists[replay.filling % turns()];
    }

    // The parts that a replayed call's lists take turns in.
    [[nodiscard]] std::uint32_t turns() const noexcept {
        return direct ? 2U : std::uint32_t(kListParts);
    }

    // Begins the lists of a replayed request. The device ran the call before past its lists, so
    // their turns are free, and the split learns the time its copies took.
    void begin_lists(const CudaHostHandshake::Request& request) {
        take_copy_time();
        replay          = {};
        replay.sequence = request.sequence;
        replay.count    = list_count(request.tag, request.width);
        open_list();
        if (product_list) { product_list->restart(); }
    }

    void take_copy_time() {
        if (replay.megabytes <= 0) { return; }
        for (std::uint32_t i = 0; i < std::min(replay.count, turns()); ++i) {
            replay.copied_us += std::max(copy_lists[i]->published_microseconds(), 0.0);
        }
        if (replay.copied_us > 0) { split.copied(replay.megabytes, replay.copied_us); }
        replay.megabytes = 0;
    }

    // The next list, once the device has copied the one that had its turn before.
    void open_list() {
        auto& list = filling_list();
        if (replay.filling >= turns()) {
            const auto before = list_request(replay.sequence, replay.filling - turns());
            // A device that stopped takes none: the destructor still ends this thread.
            while (!list.taken(before) && !stopping.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            replay.copied_us += std::max(list.published_microseconds(), 0.0);
        }
        list.restart();
        replay.used = 0;
    }

    // Hands over the list being filled: the file threads read its staging part while the next one
    // fills, and it is published once they have; the direct window's part is read here. With
    // `share`, the CPU share's reads follow them.
    void close_list(std::vector<FileRead>* share = nullptr) {
        const auto turn = replay.filling % turns();
        if (!direct_reads.empty()) {
            direct->read(direct_reads);
            direct_reads.clear();
        }
        replay.staged[turn] = batch_reads.size();
        if (share != nullptr) {
            batch_reads.insert(batch_reads.end(), share->begin(), share->end());
        }
        replay.reads[turn] = batch_reads.size();
        if (!batch_reads.empty()) { files->begin(on_drives(batch_reads)); }
        batch_reads.clear();
        ++replay.filling;
        // One turn stays free for the list that fills next.
        while (replay.filling - replay.published > turns() - 2) { publish_list(); }
        if (replay.filling < replay.count) { open_list(); }
    }

    // Publishes the oldest list not published yet, as soon as its staged bytes are there; the CPU
    // share's reads behind them end here too, and their time after the staged ones is theirs.
    void publish_list() {
        const auto turn    = replay.published % turns();
        const auto publish = [&] {
            copy_lists[turn]->publish(list_request(replay.sequence, replay.published));
            ++replay.published;
        };
        const std::size_t staged = replay.staged[turn];
        auto since               = std::chrono::steady_clock::now();
        if (staged == 0) { publish(); }
        if (replay.reads[turn] == 0) { return; }
        files->land([&](std::size_t i) {
            if (i + 1 == staged) {
                publish();
                since = std::chrono::steady_clock::now();
            }
        });
        if (replay.reads[turn] > staged) {
            share_read_us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - since)
                    .count();
        }
    }

    // `piece` in the list being filled: read in place where the device can, else through the
    // list's staging part, and on into the next list's once that is full.
    void list_piece(const Piece& piece, ExpertDeliveryStats& delta) {
        delta.copied_bytes += piece.bytes;
        if (piece.pinned) {
            filling_list().queue(piece.target, piece.pinned_device, piece.bytes);
            return;
        }
        std::uint64_t destination = 0;
        for (const auto& extent : piece.extents) {
            std::uint64_t within = 0;
            while (within < extent.bytes) {
                if (replay.used == list_bytes) {
                    if (replay.filling + 1 >= replay.count) {
                        throw std::logic_error(
                            "expert delivery: a replayed call outgrew its lists");
                    }
                    close_list();
                }
                const std::uint64_t offset = extent.offset + within;
                const std::uint64_t at     = (replay.filling % turns()) * list_bytes + replay.used;
                const std::uint64_t lead   = direct ? direct_lead(offset) : 0;
                const auto bytes = std::min(extent.bytes - within, list_bytes - replay.used - lead);
                const std::uint8_t* source = nullptr;
                if (direct) {
                    direct_reads.push_back({window_file(extent.file, offset), offset, bytes, at});
                    source = in_window(at + lead);
                } else {
                    auto* buffer = static_cast<std::uint8_t*>(list_staging->data()) + at;
                    batch_reads.push_back({extent.file,
                                           offset,
                                           {buffer, std::size_t(bytes)},
                                           extent.memory ? reinterpret_cast<const std::uint8_t*>(
                                                               extent.memory + within)
                                                         : nullptr});
                    source = buffer;
                }
                filling_list().queue(piece.target + destination, source, bytes);
                replay.used += direct ? direct_cover(offset, bytes) : bytes;
                destination += bytes;
                within += bytes;
                delta.read_bytes += bytes;
            }
        }
    }

    // The call's pieces and zeros.
    void list_pieces(ExpertDeliveryStats& delta) {
        for (const auto& piece : pieces) { list_piece(piece, delta); }
        for (const auto& [target, bytes] : zeroes) { filling_list().queue(target, nullptr, bytes); }
        pieces.clear();
        zeroes.clear();
    }

    // The oldest candidates of a round, kRoundBytes at a time and within the room of the call's
    // lists. The next call finds them landed: it is published behind this call's copies.
    void list_rounds(ExpertDeliveryStats& delta) {
        const std::uint64_t room =
            list_bytes * (replay.count - replay.filling) - std::min(replay.used, list_bytes);
        std::uint64_t taken = 0, staged = 0;
        std::size_t issued = 0;
        for (; issued < std::min(queued.size(), kListedRounds); ++issued) {
            const auto& d       = queued[issued];
            const auto& expert  = layers[d.layer].source.experts[std::size_t(d.expert)];
            const auto through  = staged_bytes(expert);
            std::uint64_t bytes = 0;
            for (const auto& blob : expert) { bytes += blob.bytes; }
            if ((issued != 0 && taken + bytes > kRoundBytes) ||
                (through != 0 && staged + through > room)) {
                break;
            }
            taken += bytes;
            staged += through;
            for (std::size_t b = 0; b < expert.size(); ++b) {
                add_piece(slot_blob(d.slot, b), expert[b]);
                slot_written(d.slot, b, expert[b].bytes);
            }
            deferred.push_back(d);
        }
        queued.erase(queued.begin(), queued.begin() + std::ptrdiff_t(issued));
        list_pieces(delta);
    }

    // What the call's last list carries besides: the changed tables, read from their mirrors,
    // which only the next request changes, and the lent banks' ranges.
    void list_tables() {
        if (ranges_dirty) {
            filling_list().queue(lent_ranges.p, host_ranges->data(), host_ranges->size());
            ranges_dirty = false;
        }
        for (auto& layer : layers) {
            if (!layer.dirty) { continue; }
            filling_list().queue(layer.tables.p, layer.mirror->data(), layer.mirror->size());
            layer.dirty = false;
        }
    }

    // Publishes every list of the call that is not yet, the ones it did not need empty.
    void end_lists(std::vector<FileRead>* share = nullptr) {
        close_list(share);
        while (replay.filling < replay.count) { close_list(); }
        while (replay.published < replay.filling) { publish_list(); }
    }

    void publish_products() {
        product_list->publish(list_request(replay.sequence, 0));
        replay.products_published = true;
    }

    // A failed replayed call: the device still waits for the lists not published yet, of which the
    // last leaves the call without missing pairs.
    void fail_lists(const CudaHostHandshake::Request& request) {
        if (replay.sequence != request.sequence) { begin_lists(request); }
        const auto clear = [&](SegmentCopies& list) {
            list.queue(missing_ids.p, unrouted->data(), std::size_t(request.width) * 4);
            list.queue(missing_experts, nullptr, 4);
            if (cpu_flag.bytes) { list.queue(cpu_flag.p, nullptr, 4); }
        };
        const bool products = (request.flags & kCpuCall) != 0;
        while (replay.published < replay.count) {
            replay.filling = replay.published;
            open_list();
            if (!products && replay.published + 1 == replay.count) { clear(filling_list()); }
            filling_list().publish(list_request(replay.sequence, replay.published));
            ++replay.published;
        }
        if (products && !replay.products_published) {
            product_list->restart();
            clear(*product_list);
            publish_products();
        }
        replay.megabytes = 0;
    }

    // Bytes of blob b written into slot s: zero what a larger earlier blob left past them, so the
    // slot's tail stays zero.
    void slot_written(std::int32_t s, std::size_t b, std::uint64_t bytes) {
        auto& written = slots[std::size_t(s)].written[b];
        if (written > bytes) { zeroes.push_back({slot_blob(s, b) + bytes, written - bytes}); }
        written = bytes;
    }

    void evict(std::int32_t s, ExpertDeliveryStats& delta) {
        auto& slot = slots[std::size_t(s)];
        auto& layer = layers[std::size_t(slot.layer)];
        layer.slot_of[std::size_t(slot.expert)] = -1;
        --layer.cached;
        point_nowhere(std::size_t(slot.layer), slot.expert);
        tier->set(std::size_t(slot.layer), slot.expert, ExpertTier::State::Out);
        slot.layer = slot.expert = -1;
        slot.pending = false;
        ++delta.evictions;
    }

    // A free slot for the missing expert e of the served call of layer li, else that of the coldest
    // expert the call does not route. -1: none, or the lent slot `lent` (next_lent) is free or
    // holds a colder expert.
    std::int32_t admit_slot(std::size_t li, std::int32_t e, std::int32_t lent,
                            ExpertDeliveryStats& delta) {
        auto& free = pool_of(li, e).free;
        if (!free.empty()) {
            const auto s = free.back();
            free.pop_back();
            return s;
        }
        const auto* other = lent < 0 ? nullptr : &lent_slots[std::size_t(lent)];
        if (other != nullptr && other->layer < 0) { return -1; }
        const auto victim = tier->admission_victim(li, e, call_routed);
        if (victim.expert < 0 ||
            (other != nullptr && tier->score(std::size_t(other->layer), other->expert) <=
                                     tier->score(victim.layer, victim.expert))) {
            return -1;
        }
        const auto s = layers[victim.layer].slot_of[std::size_t(victim.expert)];
        if (s < 0 || slots[std::size_t(s)].pending) { return -1; }
        evict(s, delta);
        return s;
    }

    void occupy(std::int32_t s, std::size_t li, std::int32_t e, bool pending) {
        auto& slot = slots[std::size_t(s)];
        slot.layer = std::int32_t(li);
        slot.expert = e;
        slot.pending = pending;
        layers[li].slot_of[std::size_t(e)] = s;
        ++layers[li].cached;
        tier->set(li, e, pending ? ExpertTier::State::Pending : ExpertTier::State::Held);
    }

    cudaEvent_t take_event() {
        if (!spare_events.empty()) {
            const auto event = spare_events.back();
            spare_events.pop_back();
            return event;
        }
        cudaEvent_t event = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        return event;
    }

    // Promotions of an earlier wide call (their copies precede the next table upload on
    // `copies`) and round candidates whose copies have landed: their entries move to their slots.
    // With `keep_hits`, an expert the served narrow call routes from a lent slot stays there until
    // a later call: the call's cached pairs may still be reading that slot, which a miss of the
    // call would otherwise take once its expert left.
    void land(bool keep_hits = false) {
        std::vector<cudaEvent_t> done;
        for (auto it = deferred.begin(); it != deferred.end();) {
            if (keep_hits && it->layer == call_layer && call_routed[std::size_t(it->expert)] &&
                layers[it->layer].lent_of[std::size_t(it->expert)] >= 0) {
                ++it;
                continue;
            }
            if (it->landed) {
                const cudaError_t status = cudaEventQuery(it->landed);
                if (status == cudaErrorNotReady) {
                    ++it;
                    continue;
                }
                CUDA_CHECK(status);
                if (std::find(done.begin(), done.end(), it->landed) == done.end()) {
                    done.push_back(it->landed);
                }
            }
            auto& slot = slots[std::size_t(it->slot)];
            if (slot.layer == std::int32_t(it->layer) && slot.expert == it->expert && slot.pending) {
                slot.pending = false;
                point_slot(it->layer, it->expert, it->slot);
                tier->set(it->layer, it->expert, ExpertTier::State::Held);
            }
            it = deferred.erase(it);
        }
        for (const auto event : done) {
            const bool used = std::any_of(deferred.begin(), deferred.end(),
                                          [&](const Deferred& d) { return d.landed == event; });
            if (!used) { spare_events.push_back(event); }
        }
    }

    // A pass has ended: the tier's round. Victims leave now (never an expert the served call
    // routes); candidates hold their slots pending until post work has copied them in.
    void round(ExpertDeliveryStats& delta) {
        set_free();
        apply_swaps(tier->end_pass(), delta);
    }

    // A round's swaps: each candidate's copy is queued for issue_rounds.
    void apply_swaps(const std::vector<ExpertTier::Swap>& swaps, ExpertDeliveryStats& delta) {
        for (const auto& swap : swaps) {
            auto& layer = layers[swap.layer];
            if (layer.slot_of[std::size_t(swap.in)] >= 0) { continue; }
            std::int32_t s = -1;
            if (swap.out < 0) {
                auto& free = pool_of(swap.layer, swap.in).free;
                if (free.empty()) { continue; }
                s = free.back();
                free.pop_back();
            } else {
                s = layers[swap.out_layer].slot_of[std::size_t(swap.out)];
                if (s < 0 || slots[std::size_t(s)].pending ||
                    (swap.out_layer == call_layer && call_routed[std::size_t(swap.out)])) {
                    continue;
                }
                evict(s, delta);
            }
            occupy(s, swap.layer, swap.in, true);
            queued.push_back({swap.layer, swap.in, s, nullptr});
            ++delta.admissions;
        }
    }

    // Post work of a narrow call: copies of the oldest queued candidates on the side stream,
    // kRoundBytes at a time, so the next call's misses do not wait behind them.
    void issue_rounds(ExpertDeliveryStats& delta) {
        if (queued.empty()) { return; }
        const cudaEvent_t done = take_event();
        std::uint64_t staged = 0;
        std::size_t issued = 0;
        std::vector<FileRead> reads;
        std::vector<DirectRead> window_reads;
        std::vector<StagedCopy> staged_copies;
        auto* staging = round_staging ? static_cast<std::uint8_t*>(round_staging->data()) : nullptr;
        // Direct reads: the round area follows the window's two parts; `staged` counts covers.
        const std::uint64_t round_base = parts.size() * part_bytes;
        const std::uint64_t room = direct ? round_window : (staging ? round_staging->size() : 0);
        std::uint64_t round_bytes = 0;
        for (; issued < queued.size(); ++issued) {
            const auto& d = queued[issued];
            const auto& expert = layers[d.layer].source.experts[std::size_t(d.expert)];
            std::uint64_t bytes = 0;
            std::uint64_t file_bytes = 0;
            for (const auto& blob : expert) {
                bytes += blob.bytes;
                if (blob.pinned) { continue; }
                if (!direct) {
                    file_bytes += blob.bytes;
                    continue;
                }
                for (const auto& extent : blob.extents) {
                    file_bytes += direct_cover(extent.offset, extent.bytes);
                }
            }
            if (issued != 0 && round_bytes + bytes > kRoundBytes) { break; }
            if (file_bytes != 0 && staged != 0 &&
                (staged + file_bytes > room || staged + file_bytes > kRoundFileBytes)) {
                break;
            }
            round_bytes += bytes;
            if (file_bytes != 0 && staged == 0) {
                CUDA_CHECK(ninfer::wait_for_event(round_staged));
            }
            for (std::size_t b = 0; b < expert.size(); ++b) {
                const auto& blob = expert[b];
                std::byte* target = slot_blob(d.slot, b);
                if (blob.pinned) {
                    transfer(rounds, target, blob.pinned, blob.bytes, cudaMemcpyHostToDevice);
                } else if (direct) {
                    std::uint64_t at = 0;
                    for (const auto& extent : blob.extents) {
                        const std::uint64_t window_at = round_base + staged;
                        window_reads.push_back({window_file(extent.file, extent.offset),
                                                extent.offset, extent.bytes, window_at});
                        staged_copies.push_back({target + at,
                                                 in_window(window_at + direct_lead(extent.offset)),
                                                 std::size_t(extent.bytes)});
                        staged += direct_cover(extent.offset, extent.bytes);
                        at += extent.bytes;
                    }
                    delta.read_bytes += blob.bytes;
                } else {
                    std::uint64_t at = 0;
                    for (const auto& extent : blob.extents) {
                        reads.push_back({extent.file, extent.offset,
                                         {staging + staged + at, std::size_t(extent.bytes)},
                                         reinterpret_cast<const std::uint8_t*>(extent.memory)});
                        at += extent.bytes;
                    }
                    staged_copies.push_back({target, staging + staged, std::size_t(blob.bytes)});
                    staged += blob.bytes;
                    delta.read_bytes += blob.bytes;
                }
                auto& written = slots[std::size_t(d.slot)].written[b];
                if (written > blob.bytes) { zero(rounds, target + blob.bytes, written - blob.bytes); }
                written = blob.bytes;
                delta.copied_bytes += blob.bytes;
            }
        }
        if (!reads.empty() || !window_reads.empty()) {
            if (direct) {
                direct->read(window_reads);
            } else {
                files->read(on_drives(reads));
            }
            for (const auto& copy : staged_copies) {
                transfer(rounds, copy.target, copy.source, copy.bytes,
                         direct ? cudaMemcpyDefault : cudaMemcpyHostToDevice);
            }
            record(round_staged, rounds);
        }
        record(done, rounds);
        for (std::size_t i = 0; i < issued; ++i) {
            auto d = queued[i];
            d.landed = done;
            deferred.push_back(d);
        }
        queued.erase(queued.begin(), queued.begin() + std::ptrdiff_t(issued));
        if (issued == 0) { spare_events.push_back(done); }
    }

    // The cache slots a layer takes at most of the experts of wide calls.
    [[nodiscard]] std::uint64_t cache_share(std::size_t li) const {
        return std::max<std::uint64_t>(1, cache_slots() * layers[li].source.experts.size() /
                                              expert_count);
    }

    [[nodiscard]] int bank_holding(std::size_t li) const {
        for (std::size_t b = 0; b < bank_state.size(); ++b) {
            if (bank_state[b].layer == std::int64_t(li)) { return int(b); }
        }
        return -1;
    }

    // A served call may write any bank: the preceding call's consumers finished before it was
    // published. It takes the bank the last bank-using call did not use, which keeps that layer
    // for an immediate repeat (a second prefill slice, the next draft of the same layer).
    [[nodiscard]] int pick_bank(int avoid) const {
        return bank_state.size() == 1 ? 0 : avoid >= 0 ? 1 - avoid : 1 - last_bank;
    }
    void claim_bank(int k, std::size_t li) {
        auto& bank = bank_state[std::size_t(k)];
        bank.layer = std::int64_t(li);
        std::fill(bank.valid.begin(), bank.valid.end(), 0);
    }

    // Copy experts of layer li into bank k at their indices, one piece per contiguous run, and keep
    // zeros after the last expert of each run that the bank does not already continue.
    void fill_bank(int k, std::size_t li, const std::vector<std::int32_t>& experts) {
        auto& layer = layers[li];
        auto& bank = bank_state[std::size_t(k)];
        const auto blobs = layer.source.experts.front().size();
        for (std::size_t b = 0; b < blobs; ++b) {
            for (const auto e : experts) {
                add_piece(bank_blob(k, li, e, b), layer.source.experts[std::size_t(e)][b]);
            }
        }
        for (const auto e : experts) { bank.valid[std::size_t(e)] = 1; }
        for (std::size_t b = 0; b < blobs; ++b) {
            if (!tail[b]) { continue; }
            for (const auto e : experts) {
                const auto next = std::size_t(e) + 1;
                if (next < layer.source.experts.size() && bank.valid[next]) { continue; }
                const auto end = layer.place[b][std::size_t(e)] +
                                 layer.source.experts[std::size_t(e)][b].bytes;
                const auto room = bank_size[b] - std::min(bank_size[b], end);
                if (room) {
                    zeroes.push_back({static_cast<std::byte*>(banks[std::size_t(k)].p) +
                                          bank_offset[b] + end,
                                      std::min(tail[b], room)});
                }
            }
        }
    }

    // Device copies of bank expert e into slot s.
    void promote(std::int32_t s, std::size_t li, std::int32_t e, int bank, ExpertDeliveryStats& delta) {
        for (std::size_t b = 0; b < layers[li].source.experts[std::size_t(e)].size(); ++b) {
            const auto bytes = layers[li].source.experts[std::size_t(e)][b].bytes;
            transfer(copies, slot_blob(s, b), bank_blob(bank, li, e, b), bytes,
                     cudaMemcpyDeviceToDevice);
            slot_written(s, b, bytes);
            delta.promoted_bytes += bytes;
        }
        ++delta.admissions;
    }

    // The CPU's share of a call's misses that neither a slot nor the layer's bank holds:
    // the last ones of rank_expert_misses' order. Marks them in call_cpu.
    std::vector<std::int32_t> cpu_share(std::size_t li, const std::uint32_t* needed, int held) {
        const auto& layer = layers[li];
        ExpertOrder order;
        for (int e = 0; e < int(layer.source.experts.size()); ++e) {
            if (!(needed[e] & kMiss)) { continue; }
            const auto s = layer.slot_of[std::size_t(e)];
            if (s >= 0 && !slots[std::size_t(s)].pending) { continue; }
            if (held >= 0 && bank_state[std::size_t(held)].valid[std::size_t(e)]) { continue; }
            order.emplace_back(int(needed[e] & kCountMask), e);
        }
        rank_expert_misses(order, [&](std::int32_t e) { return tier->weight(li, e); });
        std::size_t count = 0;
        if (options.cpu.balance) {
            std::vector<int> pairs;
            pairs.reserve(order.size());
            for (const auto& [n, e] : order) { pairs.push_back(n); }
            count = split.cpu_count(pairs, layer.megabytes);
        } else {
            count = std::min(order.size(),
                             std::size_t(std::lround(double(order.size()) * options.cpu.share)));
        }
        std::vector<std::int32_t> out;
        out.reserve(count);
        for (std::size_t i = order.size() - count; i < order.size(); ++i) {
            out.push_back(order[i].second);
            call_cpu[std::size_t(order[i].second)] = 1;
        }
        return out;
    }

    // The experts of a call the CPU computes: where it reads each blob (where host memory holds it
    // whole, else in cpu_bytes) and the reads that fill cpu_bytes.
    struct CpuPart {
        std::vector<std::vector<const std::byte*>> blobs;
        std::vector<FileRead> reads;
        std::uint64_t file_bytes = 0;
    };

    [[nodiscard]] CpuPart cpu_sources(std::size_t li, const std::vector<std::int32_t>& cpu) {
        const auto& layer = layers[li];
        CpuPart part;
        part.blobs.resize(cpu.size());
        const auto in_memory = [](const ExpertBlob& blob) -> const std::byte* {
            if (blob.pinned) { return static_cast<const std::byte*>(blob.pinned); }
            if (blob.extents.empty()) { return nullptr; }
            const std::byte* start = blob.extents.front().memory;
            const std::byte* next  = start;
            for (const auto& extent : blob.extents) {
                if (next == nullptr || extent.memory != next) { return nullptr; }
                next += extent.bytes;
            }
            return start;
        };
        for (const auto e : cpu) {
            for (const auto& blob : layer.source.experts[std::size_t(e)]) {
                part.file_bytes += in_memory(blob) ? 0 : blob.bytes;
            }
        }
        // Grown only: a vector that shrinks and grows again writes zeros over the bytes read next.
        if (cpu_bytes.size() < part.file_bytes) { cpu_bytes.resize(std::size_t(part.file_bytes)); }
        std::uint64_t at = 0;
        for (std::size_t i = 0; i < cpu.size(); ++i) {
            for (const auto& blob : layer.source.experts[std::size_t(cpu[i])]) {
                if (const std::byte* whole = in_memory(blob)) {
                    part.blobs[i].push_back(whole);
                    continue;
                }
                part.blobs[i].push_back(cpu_bytes.data() + at);
                for (const auto& extent : blob.extents) {
                    part.reads.push_back({extent.file,
                                          extent.offset,
                                          {reinterpret_cast<std::uint8_t*>(cpu_bytes.data() + at),
                                           std::size_t(extent.bytes)},
                                          reinterpret_cast<const std::uint8_t*>(extent.memory)});
                    at += extent.bytes;
                }
            }
        }
        return part;
    }

    // The served call's missing set without the CPU's experts, in host_missing: per pair, then as a
    // list. `upload` takes each part's device address, source and bytes.
    template <typename Upload>
    void leave_to_cpu(std::size_t li, std::uint32_t pairs, const std::uint32_t* needed,
                      Upload&& upload) {
        const auto* ids   = static_cast<const std::int32_t*>(host_ids->data());
        auto* missing     = static_cast<std::int32_t*>(host_missing->data());
        auto* listed      = missing + options.pair_capacity;
        const int experts = int(layers[li].source.experts.size());
        const auto left   = [&](std::int32_t e) {
            return e >= 0 && e < experts && (needed[e] & kMiss) && !call_cpu[std::size_t(e)];
        };
        for (std::uint32_t p = 0; p < pairs; ++p) { missing[p] = left(ids[p]) ? ids[p] : -1; }
        listed[0] = 0;
        for (int e = 0; e < experts; ++e) {
            if (left(e)) { listed[1 + listed[0]++] = e; }
        }
        upload(missing_ids.p, missing, std::size_t(pairs) * 4);
        upload(missing_experts, listed, std::size_t(1 + listed[0]) * 4);
    }

    // The CPU's products of `cpu` for the served call of `pairs` pairs, in host_products, whose
    // reads took `read_us` of the split's time; `upload` takes them and the flag that says so.
    template <typename Upload>
    void compute_cpu(std::size_t li, const std::vector<std::int32_t>& cpu, const CpuPart& part,
                     std::uint32_t pairs, const std::uint32_t* needed, double read_us,
                     ExpertDeliveryStats& delta, Upload&& upload) {
        ExpertCpuProducts::Work work;
        work.layer    = li;
        work.experts  = cpu;
        work.blobs    = part.blobs;
        work.ids      = {static_cast<const std::int32_t*>(host_ids->data()), pairs};
        work.inputs   = static_cast<const std::byte*>(host_inputs->data());
        work.products = static_cast<std::byte*>(host_products->data());
        work.pool     = pool.get();
        const auto [used, microseconds] = options.cpu.products->compute(work);
        if (used > options.cpu.product_bytes) {
            throw std::logic_error("expert delivery: CPU products exceed their buffer");
        }
        double work_done = 0;
        for (const auto e : cpu) {
            const int n = int(needed[e] & kCountMask);
            delta.cpu_pairs += std::uint64_t(n);
            work_done += ExpertSplit::cpu_work(layers[li].megabytes, n);
        }
        delta.cpu_experts += cpu.size();
        delta.read_bytes += part.file_bytes;
        if (options.cpu.balance) { split.computed(work_done, microseconds + read_us); }
        if (used != 0) { upload(products.p, host_products->data(), used); }
        set_cpu_flag(1, upload);
    }

    // *Call::cpu, when it changes.
    template <typename Upload>
    void set_cpu_flag(std::int32_t value, Upload&& upload) {
        auto* flag = static_cast<std::int32_t*>(host_flag->data());
        if (*flag == value) { return; }
        *flag = value;
        upload(cpu_flag.p, flag, std::size_t(4));
    }

    // An eager call's copies (`issue`), then the CPU's products of `cpu`: their setup (the
    // activation's repacking, the jobs' buffers) would otherwise delay every copy of the call. A
    // disk expert's reads join the copies' last reads (flush_reads), or follow the copies where no
    // read is staged.
    void issue_with_cpu(std::size_t li, const std::vector<std::int32_t>& cpu, std::uint32_t pairs,
                        const std::uint32_t* needed, ExpertDeliveryStats& delta,
                        const std::function<void()>& issue) {
        const auto upload = [&](void* target, const void* source, std::size_t bytes) {
            transfer(copies, target, source, bytes, cudaMemcpyHostToDevice);
        };
        if (cpu.empty()) {
            issue();
            set_cpu_flag(0, upload);
            return;
        }
        auto part     = cpu_sources(li, cpu);
        share_reads   = part.reads.empty() ? nullptr : &part.reads;
        share_read_us = -1;
        try {
            issue();
        } catch (...) {
            share_reads = nullptr;
            throw;
        }
        share_reads    = nullptr;
        double read_us = share_read_us < 0 ? 0 : share_read_us;
        if (!part.reads.empty() && share_read_us < 0) { // no staged reads took them along
            const auto reading = std::chrono::steady_clock::now();
            files->read(on_drives(part.reads));
            read_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() -
                                                                reading)
                          .count();
        }
        leave_to_cpu(li, pairs, needed, upload);
        compute_cpu(li, cpu, part, pairs, needed, read_us, delta, upload);
    }

    // A replayed call's copies, listed for the kernels of its graph: first those of its missing
    // experts, a round's and the tables, then the CPU's products, which the CPU computes while the
    // device copies. Nothing the device wrote for this request is read once its last list is
    // published: the next request may follow at once.
    void serve_lists(const CudaHostHandshake::Request& request,
                     const std::vector<std::int32_t>& cpu, const std::uint32_t* needed, bool wide,
                     ExpertDeliveryStats& delta) {
        const std::size_t li = request.tag;
        const auto listed    = [](SegmentCopies& list) {
            return [&list](void* target, const void* source, std::size_t bytes) {
                list.queue(target, source, bytes);
            };
        };
        CpuPart part;
        if (!cpu.empty()) {
            part = cpu_sources(li, cpu);
            leave_to_cpu(li, request.width, needed, listed(filling_list()));
        }
        const auto copied_before = delta.copied_bytes;
        list_pieces(delta);
        if (!wide) { list_rounds(delta); }
        list_tables();
        if (options.cpu.balance && !cpu.empty()) {
            replay.megabytes = double(delta.copied_bytes - copied_before) / 1e6;
        }
        share_read_us = 0;
        end_lists(part.reads.empty() ? nullptr : &part.reads);
        if (!(request.flags & kCpuCall)) { return; }
        if (cpu.empty()) {
            set_cpu_flag(0, listed(*product_list));
        } else {
            compute_cpu(li, cpu, part, request.width, needed, share_read_us, delta,
                        listed(*product_list));
        }
        publish_products();
    }

    // The step of a request a stall message names (CudaHostHandshake::phase), with how this
    // delivery copies: a service stuck outside its watched waits shows which CUDA work it began.
    void step(const char* listed, const char* issued) noexcept {
        handshake->phase(call_replayed ? listed : issued);
    }

    void serve(const CudaHostHandshake::Request& request) {
        const auto started = std::chrono::steady_clock::now();
        ExpertDeliveryStats delta;
        const std::size_t li = request.tag;
        auto& layer = layers.at(li);
        call_layer = li;
        call_replayed        = (request.flags & kReplayed) != 0;
        if (!call_replayed) {
            side_copies.store(true, std::memory_order_release);
        } else if (side_copies.load(std::memory_order_acquire)) {
            throw std::logic_error("expert delivery: a graph launched before settle()");
        } else {
            begin_lists(request);
        }
        const auto* needed = static_cast<const std::uint32_t*>(needed_host->data());
        const int experts = int(layer.source.experts.size());
        delta.requests = 1;
        std::uint32_t routes = 0;
        std::fill(call_routed.begin(), call_routed.end(), 0);
        std::fill(call_hit.begin(), call_hit.end(), 0);
        std::fill(call_cpu.begin(), call_cpu.end(), 0);
        for (int e = 0; e < experts; ++e) {
            const std::uint32_t count = needed[e] & kCountMask;
            call_count[std::size_t(e)] = count;
            if (!count) { continue; }
            ++routes;
            call_routed[std::size_t(e)] = 1;
            delta.pairs += count;
            if (needed[e] & kHit) {
                call_hit[std::size_t(e)] = 1;
                ++delta.hits;
                delta.pair_hits += count;
            }
        }
        delta.routes = routes;
        const bool wide = 2 * routes >= std::uint32_t(experts);
        step("serving a replayed call: querying earlier copies' events",
             "serving: querying earlier copies' events");
        land(!wide);
        step("serving a replayed call: assigning its experts",
             "serving: assigning the call's experts");
        ++stamp;
        for (int e = 0; e < experts; ++e) {
            const auto l = layer.lent_of[std::size_t(e)];
            if (call_routed[std::size_t(e)] && l >= 0) { lent_slots[std::size_t(l)].used = stamp; }
        }
        // Only wide calls in a row to two layers set a successor: the narrow calls between prompts
        // and a prompt span's repeated calls to one layer leave the order of its passes.
        if (wide && previous_wide && previous_layer >= 0 && previous_layer != std::int64_t(li)) {
            layers[std::size_t(previous_layer)].successor = std::int64_t(li);
        }
        // The bank filled ahead is this call's, or any other layer's call may take it.
        if (!wide || previous_layer != std::int64_t(li)) { leave_ahead(); }
        previous_layer = std::int64_t(li);
        previous_wide  = wide;
        const bool new_pass = !wide && last_narrow >= 0 && std::int64_t(li) < last_narrow;
        if (wide) { quiet_passes = 0; }
        if (per_bank && new_pass && ++quiet_passes >= 2) {
            // Only narrow calls ran for two passes: the banks become cache slots.
            for (std::size_t b = 0; b < banks.size(); ++b) {
                if (!bank_lent[b]) { lend_bank(int(b)); }
            }
        }
        // A call that came with the CPU's operands (a decode or verification call on the products
        // the CPU reproduces) leaves the CPU its share of the misses however many experts it routes.
        const bool cpu_operands = layer.cpu && (request.flags & kCpuCall);
        const int held = bank_holding(li);
        int k = held;
        if (wide && per_bank) {
            // The wide call's bank: a lent one is taken back first.
            if (k < 0) { k = pick_bank(-1); }
            if (bank_lent[std::size_t(k)]) { reclaim_bank(k, delta); }
            // When a full layer resumes a known prompt order, the next layer needs the
            // other bank. Take it back before this call binds any of its lent rows.
            if (bank_state.size() == 2 && bank_lent[std::size_t(1 - k)] &&
                routes == std::uint32_t(experts) && layer.successor >= 0 && !cpu_operands) {
                reclaim_bank(1 - k, delta);
            }
        }
        const bool lent = !wide && any_lent();
        std::vector<std::int32_t> lent_taken;
        const auto cpu = cpu_operands ? cpu_share(li, needed, held) : std::vector<std::int32_t>{};
        if (!cpu.empty()) { cpu_until = started + std::chrono::milliseconds(500); }
        std::vector<std::int32_t> to_bank;
        for (int e = 0; e < experts; ++e) {
            if (!(needed[e] & kMiss)) { continue; }
            ++delta.misses;
            if (call_cpu[std::size_t(e)]) { continue; }
            const auto s = layer.slot_of[std::size_t(e)];
            if (s >= 0 && !slots[std::size_t(s)].pending) {
                // Promoted or landed after the split read its entry.
                point_slot(li, e, s);
                continue;
            }
            if (held >= 0 && bank_state[std::size_t(held)].valid[std::size_t(e)]) {
                ++delta.bank_reuses;
                point_bank(li, e, held);
                continue;
            }
            // A wide call reads a lent slot's entry as a miss; the slot keeps its bytes until a
            // later call takes its bank back.
            if (layer.lent_of[std::size_t(e)] >= 0) { continue; }
            // A round's candidate whose copy is still in flight is served from the bank. A replayed
            // wide call, whose post work promotes nothing, fills free slots with its misses.
            std::int32_t l = -1;
            if (s < 0 && (!wide || (call_replayed && !pool_of(li, e).free.empty() &&
                                    layer.cached < cache_share(li)))) {
                if (lent && pool_of(li, e).free.empty()) { l = next_lent(li, lent_taken); }
                const auto slot = admit_slot(li, e, l, delta);
                if (slot >= 0) {
                    occupy(slot, li, e, false);
                    for (std::size_t b = 0; b < layer.source.experts[std::size_t(e)].size(); ++b) {
                        const auto& blob = layer.source.experts[std::size_t(e)][b];
                        add_piece(slot_blob(slot, b), blob);
                        slot_written(slot, b, blob.bytes);
                    }
                    ++delta.admissions;
                    tier->admitted(layers[li].pool[std::size_t(e)], 1);
                    point_slot(li, e, slot);
                    continue;
                }
            }
            if (lent) {
                // Lent banks take every miss no cache slot took, so none needs a bank.
                if (l < 0) { l = next_lent(li, lent_taken); }
                if (l < 0) {
                    throw std::logic_error("expert delivery: no lent slot for a narrow call's miss");
                }
                lent_taken.push_back(l);
                admit_lent(l, li, e, delta);
                continue;
            }
            to_bank.push_back(e);
        }
        // The tier learns from decode and verification only; a call below the last narrow one
        // starts a pass (a draft layer's repeated calls do not). An eager call's tier learns once
        // the call's copies are issued, so a pass's round does not hold them back; the call's
        // tables, uploaded after it, carry the round's evictions before any later layer runs. A
        // replayed call lists them with the tables.
        const auto learn = [&] {
            if (wide) { return; }
            if (new_pass && !call_replayed) { round(delta); }
            last_narrow = std::int64_t(li);
            std::lock_guard lock(mutex);
            for (int e = 0; e < experts; ++e) {
                const auto count = call_count[std::size_t(e)];
                if (!count) { continue; }
                tier->route(li, e, float(count));
                layer.total[std::size_t(e)] += count;
            }
        };
        if (!to_bank.empty()) {
            if (k < 0) { k = pick_bank(-1); }
            if (k != held) { claim_bank(k, li); }
        }
        for (const auto e : to_bank) { point_bank(li, e, k); }
        if (k >= 0 && (held >= 0 || !to_bank.empty())) { last_bank = k; }
        call_bank = (held >= 0 || !to_bank.empty()) ? k : -1;
        call_wide         = wide;
        call_cpu_operands = cpu_operands;
        if (!to_bank.empty()) { fill_bank(k, li, to_bank); }
        if (call_replayed) {
            step("serving a replayed call: reading its misses, listing their copies, the CPU share",
                 "");
            if (new_pass) { round(delta); }
            serve_lists(request, cpu, needed, wide, delta);
            learn();
            end_call(delta, started);
            return;
        }
        const bool timed = options.cpu.balance && !cpu.empty() && !pieces.empty();
        const auto copied_before = delta.copied_bytes;

        const auto issue = [&] {
            if (timed) { record(copies_begun, copies); }
            flush_pieces(delta, copies);
            if (timed) { record(copies_done, copies); }
            learn();
        };
        handshake->phase("serving: reading the misses, issuing their copies, the CPU share");
        share_read_us = -1;
        if (layer.cpu && host_flag) {
            issue_with_cpu(li, cpu, request.width, needed, delta, issue);
        } else {
            issue();
        }
        handshake->phase("serving: uploading the call's tables");
        upload_ranges();
        upload_tables();
        handshake->phase("serving: waiting for the call's copies");
        finish(copies);
        if (timed) {
            float milliseconds = 0;
            CUDA_CHECK(cudaEventElapsedTime(&milliseconds, copies_begun, copies_done));
            // The CPU share's reads that joined the last copies' submission delayed them: their
            // part of it counts on the CPU's line, not the copies'.
            const double copy_us = 1e3 * double(milliseconds);
            split.copied(double(delta.copied_bytes - copied_before) / 1e6,
                         std::max(copy_us - std::max(share_read_us, 0.0), 0.5 * copy_us));
        }
        end_call(delta, started);
    }

    // Every served call, eager or replayed, ends here: its routes enter the map and its counts the
    // totals, so the two agree.
    void end_call(ExpertDeliveryStats& delta, std::chrono::steady_clock::time_point started) {
        if (map) {
            for (std::size_t e = 0; e < layers[call_layer].source.experts.size(); ++e) {
                if (!call_routed[e]) { continue; }
                map->add(call_layer, e,
                         call_hit[e] ? ExpertMap::Served::Cached : ExpertMap::Served::Missed,
                         call_count[e]);
                if (call_cpu[e]) {
                    map->add(call_layer, e, ExpertMap::Served::Cpu, call_count[e]);
                }
            }
            map->end_call();
        }
        delta.service_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        add(delta);
    }

    // After the call's experts are ready: a wide call promotes its most routed bank experts into
    // free cache slots by device copies, up to the layer's share of the cache, so a first prompt
    // fills the cache across every layer and evicts nothing, and starts the bank of the layer that
    // followed it last time. Its routes stay out of the tier's counts. A replayed call has none:
    // the device may wait for the next request, and copies issued beside that wait may never run.
    void post(std::uint32_t served) {
        if (call_replayed) { return; }
        const auto started = std::chrono::steady_clock::now();
        ExpertDeliveryStats delta;
        if (!call_wide) {
            if (queued.empty()) { return; }
            issue_rounds(delta);
            delta.service_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();
            add(delta);
            return;
        }
        const std::size_t li = call_layer;
        auto& layer = layers[li];
        if (cache_slots() != 0 && call_bank >= 0) {
            const auto& bank = bank_state[std::size_t(call_bank)];
            std::vector<std::int32_t> candidates;
            for (std::size_t e = 0; e < layer.source.experts.size(); ++e) {
                if (call_routed[e] && bank.valid[e] && layer.slot_of[e] < 0) {
                    candidates.push_back(std::int32_t(e));
                }
            }
            std::sort(candidates.begin(), candidates.end(), [&](std::int32_t a, std::int32_t b) {
                const auto ca = call_count[std::size_t(a)], cb = call_count[std::size_t(b)];
                return ca != cb ? ca > cb : a < b;
            });
            const auto share = cache_share(li);
            for (const auto e : candidates) {
                if (layer.cached >= share) { break; }
                auto& free = pool_of(li, e).free;
                if (free.empty()) { continue; }
                const auto s = free.back();
                free.pop_back();
                occupy(s, li, e, true);
                promote(s, li, e, call_bank, delta);
                deferred.push_back({li, e, s});
            }
        }
        // A wide call with the CPU's operands does not bring in the next layer's bank: the next
        // call's misses are then split between the CPU and the bus by the measured times (a
        // decode round of many requests), where the whole layer would cross the bus.
        // Its copies have a stream of their own, so the calls that follow do not wait for them.
        if (bank_state.size() == 2 && layer.successor >= 0 && !call_cpu_operands) {
            const auto next = std::size_t(layer.successor);
            const bool held = std::any_of(bank_state.begin(), bank_state.end(),
                                          [&](const Bank& b) { return b.layer == std::int64_t(next); });
            std::vector<std::int32_t> experts;
            for (std::size_t e = 0; e < layers[next].source.experts.size() && !held; ++e) {
                if (layers[next].slot_of[e] < 0) { experts.push_back(std::int32_t(e)); }
            }
            // Never the bank this call's consumers are reading, nor a lent one: the next call may
            // be narrow and read its slots.
            const int k = pick_bank(call_bank);
            if (!experts.empty() && !bank_lent[std::size_t(k)]) {
                leave_ahead();
                claim_bank(k, next);
                std::stable_sort(experts.begin(), experts.end(),
                                 [&](std::int32_t a, std::int32_t b) {
                                     return tier->score(next, a) > tier->score(next, b);
                                 });
                ahead.bank    = k;
                ahead.layer   = next;
                ahead.next    = 0;
                ahead.experts = std::move(experts);
                ++delta.prefetched_layers;
            }
        }
        flush_pieces(delta, copies); // tables are unchanged: promoted entries are patched at the next request
        fill_ahead(served, delta);
        delta.service_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
        add(delta);
    }

    // Fills the next layer's bank a batch at a time, after the first one only until a request follows
    // `served`: a call that finds the bank unfinished waits for two batches at most and brings in
    // only what it routes.
    void fill_ahead(std::uint32_t served, ExpertDeliveryStats& delta) {
        for (bool first = true; ahead.bank >= 0 && ahead.next < ahead.experts.size();) {
            const bool asked  = stopping.load(std::memory_order_acquire) ||
                                settling.load(std::memory_order_acquire) ||
                                handshake->pending(served).has_value();
            const auto landed = ahead.landed[ahead.batch];
            const auto status = cudaEventQuery(landed);
            if (asked && (!first || status == cudaErrorNotReady)) { return; }
            if (status == cudaErrorNotReady) {
                std::this_thread::yield();
                continue;
            }
            CUDA_CHECK(status);
            const auto& source = layers[ahead.layer].source.experts;
            std::vector<std::int32_t> batch;
            for (std::uint64_t bytes = 0; ahead.next < ahead.experts.size() && bytes < kAheadBytes;) {
                const auto e = ahead.experts[ahead.next++];
                for (const auto& blob : source[std::size_t(e)]) { bytes += blob.bytes; }
                batch.push_back(e);
            }
            std::sort(batch.begin(), batch.end()); // neighbours copy as one piece
            fill_bank(ahead.bank, ahead.layer, batch);
            flush_pieces(delta, ahead_copies);
            record(landed, ahead_copies);
            ahead.batch = 1 - ahead.batch;
            first       = false;
        }
    }

    // Ends that filling: what follows on `copies` may read and write the bank.
    void leave_ahead() {
        if (ahead.bank < 0) { return; }
        ahead.bank = -1;
        if (call_replayed) { return; } // settle() has seen it land
        CUDA_CHECK(cudaStreamWaitEvent(copies, ahead.landed[1 - ahead.batch], 0));
    }

    void add(const ExpertDeliveryStats& d) {
        std::lock_guard lock(mutex);
        counters = counters + d;
    }

    void discard_transfers() {
        if (files) { files->drop(); }
        reading = 0;
        batch_reads.clear();
        direct_reads.clear();
        batch_copies.clear();
        pieces.clear();
        zeroes.clear();
        staging_cursor = 0;
    }

    void fail(const CudaHostHandshake::Request* request) {
        {
            std::lock_guard lock(mutex);
            if (!failure) { failure = std::current_exception(); }
        }
        discard_transfers();
        ahead.bank = -1;
        if (request && (request->flags & kReplayed)) {
            // The captured decode finishes safely; the caller checks before publishing output.
            fail_lists(*request);
            if (cpu_flag.bytes) { *static_cast<std::int32_t*>(host_flag->data()) = 0; }
            return;
        }
        if (request) {
            cudaMemsetAsync(missing_ids.p, 0xff, std::size_t(request->width) * 4, copies);
            cudaMemsetAsync(missing_experts, 0, 4, copies);
            if (cpu_flag.bytes) {
                cudaMemsetAsync(cpu_flag.p, 0, 4, copies);
                *static_cast<std::int32_t*>(host_flag->data()) = 0;
            }
        }
        ninfer::wait_for_stream(copies);
        ninfer::wait_for_stream(ahead_copies);
    }

    void run() {
        DeviceBinding bind(rank.device);
        std::uint32_t served = 0;
        auto active_until = std::chrono::steady_clock::now();
        while (!stopping.load(std::memory_order_acquire)) {
            const auto request = handshake->pending(served);
            const auto now     = std::chrono::steady_clock::now();
            if (spinning && now >= cpu_until) {
                pool->spin(false);
                spinning = false;
            }
            if (!request) {
                if (now < active_until) { std::this_thread::yield(); }
                else { std::this_thread::sleep_for(std::chrono::microseconds(20)); }
                continue;
            }
            if (pool && !spinning && now < cpu_until) {
                pool->spin(true);
                spinning = true;
            }
            bool served_ok = false;
            handshake->phase("serving the request");
            try { check(); serve(*request); served_ok = true; }
            catch (...) { fail(&*request); }
            handshake->prepared(request->sequence);
            served = request->sequence;
            if (served_ok) {
                handshake->phase("post work: the next layer's bank, promotions, cache rounds");
                try { post(served); }
                catch (...) { fail(nullptr); }
            }
            handshake->phase("waiting for a request");
            finished.store(served, std::memory_order_release);
            active_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        }
    }

    // Before a graph whose calls are replayed: every eager call's post work is done and its copies
    // have landed, as nothing issued beside the graph's waits may run before the graph ends.
    void settle() {
        if (!copy_kernel || !side_copies.load(std::memory_order_acquire)) { return; }
        DeviceBinding bind(rank.device);
        settling.store(true, std::memory_order_release);
        while (handshake->pending(finished.load(std::memory_order_acquire))) {
            std::this_thread::yield();
        }
        settling.store(false, std::memory_order_release);
        for (auto stream : {copies, rounds, ahead_copies}) {
            CUDA_CHECK(ninfer::wait_for_stream(stream));
        }
        // The service idles until the next request, and a replayed one must ask the driver for
        // nothing: the rounds' copies have landed, so their events are spare.
        for (auto& candidate : deferred) {
            const auto event = std::exchange(candidate.landed, nullptr);
            if (event &&
                std::find(spare_events.begin(), spare_events.end(), event) == spare_events.end()) {
                spare_events.push_back(event);
            }
        }
        side_copies.store(false, std::memory_order_release);
    }

    // After the compute stream is idle: the worker has finished every published request,
    // post work included, and its copies are done.
    void quiesce() {
        DeviceBinding bind(rank.device);
        CUDA_CHECK(ninfer::wait_for_stream(rank.stream));
        while (const auto request = handshake->pending(finished.load(std::memory_order_acquire))) {
            (void)request;
            std::this_thread::yield();
        }
        for (auto stream : {copies, rounds, ahead_copies}) {
            CUDA_CHECK(ninfer::wait_for_stream(stream));
        }
    }

    // An elastic cache, quiesced and locked: gives back at least `bytes` of whole granules, or
    // every slot, taking slots from the pools that hold the largest shares (trim_pools). Each
    // pool keeps the warmest experts it holds (the tier's scores, then the routes since
    // prime()), moved into its remaining slots when they sat past them; the others leave, and so
    // do a round's candidates whose copies were not issued yet.
    std::uint64_t shrink(std::uint64_t bytes) {
        const std::uint64_t before = cache.growable.mapped_bytes();
        if (cache_slots() == 0 || bytes == 0) { return 0; }
        const std::uint64_t g    = cache.growable.granule();
        const std::uint64_t drop = (std::min(bytes, before) + g - 1) / g * g;
        std::vector<std::uint32_t> counts;
        for (const auto& pool : pools) { counts.push_back(pool.count); }
        const auto keep = trim_pools(before - std::min(before, drop), counts);
        ExpertDeliveryStats delta;
        land();
        for (const auto& d : queued) {
            if (slots[std::size_t(d.slot)].layer >= 0) { evict(d.slot, delta); }
        }
        queued.clear();
        const auto rank_of = [&](std::int32_t s) {
            const auto& slot = slots[std::size_t(s)];
            return std::pair{tier->score(std::size_t(slot.layer), slot.expert),
                             layers[std::size_t(slot.layer)].total[std::size_t(slot.expert)]};
        };
        for (std::size_t p = 0; p < pools.size(); ++p) {
            auto& pool     = pools[p];
            const auto end = pool.first + std::int32_t(keep[p]);
            std::vector<std::int32_t> held;
            for (std::int32_t s = pool.first; s < pool.first + std::int32_t(pool.count); ++s) {
                if (slots[std::size_t(s)].layer >= 0) { held.push_back(s); }
            }
            std::stable_sort(held.begin(), held.end(), [&](std::int32_t a, std::int32_t b) {
                return rank_of(a) > rank_of(b);
            });
            for (std::size_t i = keep[p]; i < held.size(); ++i) { evict(held[i], delta); }
            held.resize(std::min<std::size_t>(held.size(), keep[p]));
            std::vector<std::int32_t> inside;
            for (std::int32_t s = end - 1; s >= pool.first; --s) {
                if (slots[std::size_t(s)].layer < 0) { inside.push_back(s); }
            }
            for (const auto from : held) {
                if (from < end) { continue; }
                const auto to = inside.back();
                inside.pop_back();
                transfer(copies, slot_base(to), slot_base(from), pool.slot_bytes,
                         cudaMemcpyDeviceToDevice);
                auto& source   = slots[std::size_t(from)];
                auto& target   = slots[std::size_t(to)];
                target.layer   = source.layer;
                target.expert  = source.expert;
                target.pending = false;
                target.written = source.written;
                layers[std::size_t(source.layer)].slot_of[std::size_t(source.expert)] = to;
                point_slot(std::size_t(source.layer), source.expert, to);
                source.layer = source.expert = -1;
            }
            pool.free  = std::move(inside);
            pool.count = keep[p];
        }
        upload_tables();
        finish(copies);
        cache.bytes = 0;
        for (const auto& pool : pools) {
            const std::uint64_t end = std::uint64_t(pool.count) * pool.slot_bytes;
            cache.growable.unmap(pool.base + end, pool.span - end);
            cache.bytes += backing(pool, pool.count);
        }
        set_free();
        allocation.cache_bytes = cache.backing_bytes();
        allocation.cache_slots = cache_slots();
        counters = counters + delta;
        return before - cache.growable.mapped_bytes();
    }

    // An elastic cache, quiesced: gives the second bank back. The experts it held are misses again,
    // and later wide calls share the bank that stays.
    std::uint64_t drop_bank() {
        if (banks.size() < 2) { return 0; }
        ExpertDeliveryStats delta;
        ahead.bank = -1;
        if (bank_lent[1]) { reclaim_bank(1, delta); }
        for (std::size_t li = 0; li < layers.size(); ++li) {
            for (std::size_t e = 0; e < layers[li].bank_of.size(); ++e) {
                if (layers[li].bank_of[e] == 1) { point_nowhere(li, std::int32_t(e)); }
            }
        }
        upload_tables();
        upload_ranges();
        finish(copies);
        const std::uint64_t bytes = banks.back().backing_bytes();
        banks.pop_back();
        bank_state.pop_back();
        bank_lent.pop_back();
        lent_slots.resize(per_bank);
        last_bank = 0;
        std::lock_guard lock(mutex);
        counters         = counters + delta;
        allocation.banks = 1;
        allocation.bank_bytes -= bytes;
        return bytes;
    }

    // Quiesced: at least `bytes` for memory that stays taken. Where the slots hold less, the second
    // bank goes first, and what it frees beyond `bytes` keeps or becomes slots.
    std::uint64_t make_room(std::uint64_t bytes) {
        std::unique_lock lock(mutex);
        std::uint64_t freed = cache.growable.mapped_bytes() < bytes ? 0 : shrink(bytes);
        if (freed >= bytes) { return freed; }
        lock.unlock(); // drop_bank locks what it counts
        freed += drop_bank();
        lock.lock();
        if (freed < bytes) { freed += shrink(bytes - freed); }
        return freed > bytes ? freed - grow_slots(freed - bytes) : freed;
    }

    // Quiesced and locked: takes the bank that drop_bank gave back, from the free device memory and
    // from slots, once the slots then left are half of what they were beside both banks (or half a
    // bank): fewer would shorten the prompt spans that borrow them, and the next growth would take
    // the bank again. After a refused allocation it waits for more memory than there was then.
    // Returns the device bytes it took.
    std::uint64_t restore_bank() {
        if (banks.size() == bank_count) { return 0; }
        const std::uint64_t bank = banks.front().backing_bytes();
        const std::uint64_t room = device_room().available(options.keep_free_bytes);
        const std::uint64_t held = cache.growable.mapped_bytes();
        std::uint64_t freed      = 0;
        if (room + held <= bank_refused) { return 0; }
        if (bank > room) {
            if (room + held < bank + std::min(beside_banks, bank) / 2) { return 0; }
            freed = shrink(bank - room);
        }
        vmm::GranuleExchange::flush(rank.device, bank);
        try {
            banks.emplace_back(bank_bytes, rank.device, options.suspendable);
        } catch (const std::runtime_error&) {
            (void)cudaGetLastError(); // the failed allocation's error
            bank_refused = room + held;
            return 0;
        }
        bank_refused = 0;
        banks.back().fill();
        bank_state.push_back({-1, std::vector<unsigned char>(max_experts, 0)});
        bank_lent.push_back(0);
        lent_slots.resize(std::size_t(per_bank) * banks.size());
        for (auto& slot : lent_slots) { slot.written.resize(slot_offset.size(), 0); }
        const std::uint64_t bytes = banks.back().backing_bytes();
        allocation.banks          = std::uint32_t(banks.size());
        allocation.bank_bytes += bytes;
        return bytes - std::min(bytes, freed);
    }

    // The free device memory that new slots may take. Where a granule from the driver can cost
    // seconds, slots take what an open exchange holds, and the driver's too once that is worth a
    // wait: the granules that no whole slot filled add up there.
    [[nodiscard]] std::uint64_t slot_room() const {
        constexpr std::uint64_t kWorthWait = std::uint64_t(512) << 20;
        const DeviceRoom free              = device_room();
        const std::uint64_t room           = free.available(options.keep_free_bytes);
        if (!serialized_copy_queue() || !vmm::GranuleExchange::open(rank.device)) { return room; }
        const std::uint64_t held = std::min(room, free.held);
        return room - held < kWorthWait ? held : room;
    }

    // An elastic cache, quiesced and locked: first the bank that drop_bank gave back, then empty
    // slots in the free device memory beyond keep_free_bytes.
    std::uint64_t grow() {
        const std::uint64_t bank  = restore_bank();
        const std::uint64_t slots = grow_slots(slot_room());
        if (banks.size() == bank_count) {
            beside_banks = std::max(beside_banks, cache.growable.mapped_bytes());
        }
        return bank + slots;
    }

    // Quiesced and locked: empty slots in `room` bytes, up to every expert (or an explicit cache
    // size), as much of it as the device supplies, to the pools that hold the smallest shares of
    // their experts (fill_pools).
    std::uint64_t grow_slots(std::uint64_t room) {
        const std::uint64_t before = cache.growable.mapped_bytes();
        const std::uint64_t g      = cache.growable.granule();
        std::uint64_t budget       = before + room / g * g;
        if (options.cache_bytes) { budget = std::min(budget, *options.cache_bytes); }
        std::vector<std::uint32_t> counts;
        for (const auto& pool : pools) { counts.push_back(pool.count); }
        const auto target = fill_pools(budget, counts);
        for (std::size_t p = 0; p < pools.size(); ++p) {
            auto& pool     = pools[p];
            const auto old = pool.count;
            auto want      = target[p];
            // The slots that fit in the granules mapped now and in `room` more.
            while (want > old &&
                   !cache.growable.map(pool.base + std::uint64_t(old) * pool.slot_bytes,
                                       std::uint64_t(want - old) * pool.slot_bytes)) {
                want = old + (want - old) / 2;
            }
            if (want <= old) { continue; }
            zero(copies, slot_base(pool.first + std::int32_t(old)),
                 std::uint64_t(want - old) * pool.slot_bytes);
            for (auto s = pool.first + std::int32_t(old); s < pool.first + std::int32_t(want);
                 ++s) {
                std::fill(slots[std::size_t(s)].written.begin(),
                          slots[std::size_t(s)].written.end(), 0);
                pool.free.push_back(s);
            }
            std::sort(pool.free.begin(), pool.free.end(), std::greater<>());
            pool.count = want;
        }
        finish(copies);
        cache.bytes = 0;
        for (const auto& pool : pools) { cache.bytes += backing(pool, pool.count); }
        set_free();
        allocation.cache_bytes = cache.backing_bytes();
        allocation.cache_slots = cache_slots();
        return cache.growable.mapped_bytes() - before;
    }
};

ExpertDelivery::ExpertDelivery(const RankContext& rank, std::vector<std::filesystem::path> files,
                               std::vector<ExpertDeliveryLayer> layers, ExpertDeliveryOptions options)
    : impl_(std::make_unique<Impl>(rank, std::move(files), std::move(layers), options)) {}
ExpertDelivery::~ExpertDelivery() = default;

ExpertDelivery::Call ExpertDelivery::begin(std::size_t index, const std::int32_t* ids,
                                           std::uint32_t pairs, cudaStream_t stream,
                                           std::span<const Input> inputs) {
    auto& p = *impl_;
    p.check();
    if (p.released) { throw std::logic_error("expert delivery: device backing is released"); }
    const auto& layer = p.layers.at(index);
    if (!ids || !pairs || pairs > p.options.pair_capacity || stream != p.rank.stream) {
        throw std::invalid_argument("expert delivery: invalid call or compute stream");
    }
    const auto low = reinterpret_cast<std::uintptr_t>(p.cache.p);
    const int experts = int(layer.source.experts.size());
    Call call{static_cast<const std::int32_t*>(p.cached_ids.p),
              static_cast<const std::int32_t*>(p.missing_ids.p), p.cached_experts,
              p.missing_experts};
    const bool cpu = p.host_flag && layer.cpu && !inputs.empty();
    HostCopies copies;
    if (cpu) {
        // The CPU's operands: the pairs' experts and the family's inputs.
        if (inputs.size() > std::size_t(kCpuInputs)) {
            throw std::invalid_argument("expert delivery: more than three CPU inputs");
        }
        copies.source[0] = reinterpret_cast<const std::byte*>(ids);
        copies.target[0] = static_cast<std::byte*>(p.host_ids_mapped);
        copies.bytes[0]  = pairs * 4;
        std::size_t at = 0;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto& input = inputs[i];
            if (input.bytes > p.options.cpu.input_bytes - std::min(at, p.options.cpu.input_bytes)) {
                throw std::invalid_argument("expert delivery: CPU inputs exceed their buffer");
            }
            copies.source[1 + i] = static_cast<const std::byte*>(input.data);
            copies.target[1 + i] = static_cast<std::byte*>(p.host_inputs_mapped) + at;
            copies.bytes[1 + i]  = std::uint32_t(input.bytes);
            at += input.bytes;
        }
        call.products = p.products.p;
        call.cpu = static_cast<const std::int32_t*>(p.cpu_flag.p);
    }
    const bool replayed = p.copy_kernel && capturing(stream);
    p.awaited_lists     = replayed ? p.list_count(index, pairs) : 0;
    p.awaited_products  = replayed && cpu;
    split_routes<<<1, 1024, std::size_t(experts) * 4, stream>>>(
        ids, pairs, experts, static_cast<const void* const*>(layer.tables.p), low,
        low + p.cache_span, static_cast<const std::uintptr_t*>(p.lent_ranges.p),
        static_cast<std::int32_t*>(p.cached_ids.p), static_cast<std::int32_t*>(p.missing_ids.p),
        p.cached_experts, p.missing_experts, static_cast<std::uint32_t*>(p.needed_mapped), copies,
        p.handshake->device(), std::uint32_t(index),
        (cpu ? kCpuCall : 0) | (replayed ? kReplayed : 0));
    CUDA_CHECK(cudaGetLastError());
    if (replayed) { p.routes_split = capture_dependencies(stream); }
    return call;
}
void ExpertDelivery::await(cudaStream_t stream) {
    auto& p = *impl_;
    if (p.awaited_lists == 0) {
        p.handshake->wait_prepared(stream);
    } else {
        const auto* sequence = p.handshake->device().sequence;
        // Beside the cached experts' kernels captured since begin(), as the copy engine runs: the
        // copies write no slot, table entry or product that those read.
        GraphBranch lists;
        lists.fork(stream, p.routes_split, [&] {
            for (std::uint32_t i = 0; i < p.awaited_lists; ++i) {
                p.copy_lists[i % p.turns()]->launch_published(stream, sequence, kListStride, i);
            }
            if (p.awaited_products) {
                p.product_list->launch_published(stream, sequence, kListStride);
            }
        });
        lists.join(stream);
    }
    p.check();
}

void ExpertDelivery::settle() { impl_->settle(); }
const void* const* ExpertDelivery::tables(std::size_t layer) const {
    return static_cast<const void* const*>(impl_->layers.at(layer).tables.p);
}
ExpertRouteBias ExpertDelivery::route_bias(std::size_t layer, float bias) const {
    const auto low = reinterpret_cast<std::uintptr_t>(impl_->cache.p);
    return {.tables = tables(layer),
            .low    = low,
            .high   = low + impl_->cache_span,
            .ranges = static_cast<const std::uintptr_t*>(impl_->lent_ranges.p),
            .count  = 2,
            .bias   = bias};
}
bool ExpertDelivery::alias_aligned(std::size_t layer, std::size_t alias,
                                   std::uint64_t bytes) const {
    if (bytes == 0 || bytes > 256 || (bytes & (bytes - 1)) != 0) {
        throw std::invalid_argument("expert delivery: an alignment is a power of two up to 256");
    }
    const auto& l = impl_->layers.at(layer);
    const auto& a = l.source.aliases.at(alias);
    return a.offset % bytes == 0 &&
           std::ranges::all_of(l.place.at(a.blob), [&](auto at) { return at % bytes == 0; });
}
void ExpertDelivery::check() const { impl_->check(); }
void ExpertDelivery::drain() {
    impl_->quiesce();
    impl_->check();
}
void ExpertDelivery::invalidate() {
    auto& p = *impl_;
    if (p.released) { throw std::logic_error("expert delivery: restore backing before invalidation"); }
    drain();
    DeviceBinding bind(p.rank.device);
    for (auto& layer : p.layers) {
        layer.tables.fill();
        std::memset(layer.mirror->data(), 0, layer.mirror->size());
        std::fill(layer.slot_of.begin(), layer.slot_of.end(), -1);
        layer.cached = 0;
        layer.dirty = false;
    }
    for (auto& slot : p.slots) {
        slot.layer = slot.expert = -1;
        slot.pending = false;
    }
    for (auto& pool : p.pools) { Impl::reset_free(pool); }
    p.ahead.bank = -1;
    for (auto& bank : p.bank_state) {
        bank.layer = -1;
        std::fill(bank.valid.begin(), bank.valid.end(), 0);
    }
    // No bank stays lent: the split reads an empty range for each.
    for (auto& layer : p.layers) {
        std::fill(layer.lent_of.begin(), layer.lent_of.end(), -1);
        std::fill(layer.bank_of.begin(), layer.bank_of.end(), std::int8_t(-1));
    }
    for (auto& slot : p.lent_slots) { slot.layer = slot.expert = -1; }
    std::fill(p.bank_lent.begin(), p.bank_lent.end(), 0);
    std::memset(p.host_ranges->data(), 0, p.host_ranges->size());
    p.lent_ranges.fill();
    p.ranges_dirty = false;
    p.quiet_passes = 0;
    p.set_lent_count();
    for (const auto& d : p.deferred) {
        if (d.landed && std::find(p.spare_events.begin(), p.spare_events.end(), d.landed) ==
                            p.spare_events.end()) {
            p.spare_events.push_back(d.landed);
        }
    }
    p.deferred.clear();
    p.queued.clear();
    for (std::size_t li = 0; li < p.layers.size(); ++li) {
        for (std::size_t e = 0; e < p.layers[li].source.experts.size(); ++e) {
            p.tier->set(li, std::int32_t(e), ExpertTier::State::Out);
        }
    }
    p.set_free();
    p.previous_layer = -1;
    p.previous_wide  = false;
    p.last_narrow = -1;
    p.all_resident   = false;
    if (p.host_flag) {
        *static_cast<std::int32_t*>(p.host_flag->data()) = 0;
        p.cpu_flag.fill();
    }
}

void ExpertDelivery::recover() {
    auto& p = *impl_;
    p.quiesce();
    try {
        p.check();
        return;
    } catch (const FileReadError&) {}
    {
        std::lock_guard lock(p.mutex);
        p.failure = nullptr;
    }
    invalidate();
}
void ExpertDelivery::release_device_backing() {
    auto& p = *impl_;
    if (!p.options.suspendable) { throw std::logic_error("expert delivery: suspend was not enabled"); }
    if (p.released) { return; }
    drain();
    DeviceBinding bind(p.rank.device);
    p.all_resident = false;
    p.each_storage([](Storage& storage) { storage.release_backing(); });
    p.released = true;
}
void ExpertDelivery::restore_device_backing() {
    auto& p = *impl_;
    if (!p.options.suspendable) { throw std::logic_error("expert delivery: suspend was not enabled"); }
    if (!p.released) { return; }
    DeviceBinding bind(p.rank.device);
    try {
        p.each_storage([](Storage& storage) { storage.restore_backing(); });
        p.each_storage([](Storage& storage) { storage.fill(); });
        p.handshake->resume();
        for (auto& slot : p.slots) { std::fill(slot.written.begin(), slot.written.end(), 0); }
        p.released = false;
        invalidate();
    } catch (...) {
        p.each_storage([](Storage& storage) { storage.release_backing(); });
        p.released = true;
        throw;
    }
}
std::uint64_t ExpertDelivery::state_backing_bytes() const noexcept {
    const auto memory = this->memory();
    return memory.cache_bytes + memory.bank_bytes + memory.metadata_bytes;
}
ExpertDeliveryStats ExpertDelivery::stats() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->counters;
}
ExpertDeliveryMemory ExpertDelivery::memory() const noexcept {
    std::lock_guard lock(impl_->mutex);
    return impl_->allocation;
}

void ExpertDelivery::prime(const std::vector<std::vector<std::uint64_t>>* profile) {
    auto& p = *impl_;
    if (p.all_resident) {
        drain();
    } else {
        invalidate();
    }
    p.tier->reset();
    {
        std::lock_guard lock(p.mutex);
        for (std::size_t li = 0; li < p.layers.size(); ++li) {
            auto& layer = p.layers[li];
            std::fill(layer.total.begin(), layer.total.end(), 0);
            if (p.all_resident) {
                for (std::size_t e = 0; e < layer.slot_of.size(); ++e) {
                    p.tier->set(li, std::int32_t(e), ExpertTier::State::Held);
                }
            }
        }
    }
    if (p.map) { p.map->reset(); }
    p.set_free();
    if (profile == nullptr) { return; }
    const auto& counts = *profile;
    if (counts.size() != p.layers.size()) {
        throw std::invalid_argument("expert delivery: the profile describes other layers");
    }
    // Most routed first over every layer, each into its pool while it has slots; ties keep layer
    // and expert order.
    std::vector<std::tuple<std::uint64_t, std::size_t, std::int32_t>> ranked;
    for (std::size_t li = 0; li < p.layers.size(); ++li) {
        if (counts[li].size() != p.layers[li].source.experts.size()) {
            throw std::invalid_argument("expert delivery: the profile's bank width differs");
        }
        for (std::size_t e = 0; e < counts[li].size(); ++e) {
            if (counts[li][e] != 0 && p.layers[li].slot_of[e] < 0) {
                ranked.emplace_back(counts[li][e], li, std::int32_t(e));
            }
        }
    }
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
    DeviceBinding bind(p.rank.device);
    // The service is idle before the first call; the lock orders these changes before it serves.
    std::lock_guard lock(p.mutex);
    ExpertDeliveryStats delta;
    for (const auto& [count, li, e] : ranked) {
        auto& free = p.pool_of(li, e).free;
        if (free.empty()) { continue; }
        const auto s = free.back();
        free.pop_back();
        p.occupy(s, li, e, false);
        for (std::size_t b = 0; b < p.layers[li].source.experts[std::size_t(e)].size(); ++b) {
            const auto& blob = p.layers[li].source.experts[std::size_t(e)][b];
            p.add_piece(p.slot_blob(s, b), blob);
            p.slot_written(s, b, blob.bytes);
        }
        p.point_slot(li, e, s);
        ++delta.admissions;
    }
    p.flush_pieces(delta, p.copies);
    p.upload_tables();
    p.finish(p.copies);
    p.set_free();
    if (p.options.top_k != 0) {
        for (std::size_t li = 0; li < p.layers.size(); ++li) {
            p.tier->seed(li, counts[li], float(p.options.top_k));
        }
    }
    p.counters = p.counters + delta;
}

void ExpertDelivery::preload_ranks(std::span<ExpertDelivery* const> ranks) {
    std::vector<std::exception_ptr> failures(ranks.size());
    {
        ThreadBatch workers;
        workers.reserve(ranks.size());
        for (std::size_t r = 0; r < ranks.size(); ++r) {
            auto* target       = ranks[r];
            const auto earlier = ranks.first(r);
            if (!target || std::find(earlier.begin(), earlier.end(), target) != earlier.end() ||
                !target->impl_->can_preload_all()) {
                continue;
            }
            workers.start([target, r, &failures] {
                try {
                    (void)target->preload_all();
                } catch (...) { failures[r] = std::current_exception(); }
            });
        }
    }
    for (const auto& failure : failures) {
        if (failure) { std::rethrow_exception(failure); }
    }
}

bool ExpertDelivery::preload_all() {
    auto& p = *impl_;
    if (p.all_resident) { return true; }
    if (!p.can_preload_all()) { return false; }
    DeviceBinding bind(p.rank.device);
    invalidate();
    try {
        std::lock_guard lock(p.mutex);
        ExpertDeliveryStats delta;
        for (std::size_t li = 0; li < p.layers.size(); ++li) {
            auto& layer = p.layers[li];
            for (std::size_t e = 0; e < layer.source.experts.size(); ++e) {
                auto& free   = p.pool_of(li, std::int32_t(e)).free;
                const auto s = free.back();
                free.pop_back();
                p.occupy(s, li, std::int32_t(e), false);
                const auto& blobs = layer.source.experts[e];
                for (std::size_t b = 0; b < blobs.size(); ++b) {
                    p.add_piece(p.slot_blob(s, b), blobs[b]);
                    p.slot_written(s, b, blobs[b].bytes);
                }
                p.point_slot(li, std::int32_t(e), s);
                ++delta.admissions;
            }
            // Bound staging by one layer. Publish the tables only after every read succeeded.
            p.flush_pieces(delta, p.copies);
        }
        p.upload_tables();
        p.finish(p.copies);
        p.set_free();
        p.counters     = p.counters + delta;
        p.all_resident = true;
    } catch (...) {
        // A late short read may leave copies in flight and a partially occupied host mirror.
        p.discard_transfers();
        invalidate(); // drains submitted copies before clearing the tables and freeing the slots
        throw;
    }
    return true;
}

bool ExpertDelivery::fully_resident() const noexcept { return impl_->all_resident; }

std::vector<std::vector<std::uint64_t>> ExpertDelivery::totals() const {
    std::lock_guard lock(impl_->mutex);
    std::vector<std::vector<std::uint64_t>> out;
    for (const auto& layer : impl_->layers) { out.push_back(layer.total); }
    return out;
}

std::uint64_t ExpertDelivery::shrink_cache(std::uint64_t bytes) {
    auto& p = *impl_;
    if (!p.options.elastic) { throw std::logic_error("expert delivery: the cache is not elastic"); }
    if (p.released) { throw std::logic_error("expert delivery: device backing is released"); }
    drain();
    DeviceBinding bind(p.rank.device);
    std::lock_guard lock(p.mutex);
    return p.shrink(bytes);
}

std::uint64_t ExpertDelivery::give_way(std::uint64_t bytes) {
    std::uint64_t room = 0;
    {
        DeviceBinding bind(impl_->rank.device);
        std::lock_guard lock(impl_->mutex);
        const Impl::DeviceRoom free = impl_->device_room();
        room                        = free.available(impl_->options.keep_free_bytes);
        // Where a granule from the driver can cost seconds, the exchange is to hold all of them.
        if (room < bytes && serialized_copy_queue() &&
            vmm::GranuleExchange::open(impl_->rank.device)) {
            room = std::min(room, free.held);
        }
    }
    return room < bytes ? shrink_cache(bytes - room) : 0;
}

std::uint64_t ExpertDelivery::make_room(std::uint64_t bytes) {
    auto& p = *impl_;
    if (!p.options.elastic) { throw std::logic_error("expert delivery: the cache is not elastic"); }
    if (p.released) { throw std::logic_error("expert delivery: device backing is released"); }
    drain();
    DeviceBinding bind(p.rank.device);
    return p.make_room(bytes);
}

std::uint64_t ExpertDelivery::growable_bytes() const {
    const auto& p = *impl_;
    std::lock_guard lock(p.mutex);
    if (!p.options.elastic) { return 0; }
    const std::uint64_t used = p.cache.growable.mapped_bytes();
    const std::uint64_t most = p.options.cache_bytes.value_or(UINT64_MAX);
    std::uint64_t slots      = 0;
    bool fits                = false; // one more slot, of some pool
    for (const auto& pool : p.pools) {
        if (pool.count == pool.capacity) { continue; }
        const std::uint64_t held = p.backing(pool, pool.count);
        slots += p.backing(pool, pool.capacity) - held;
        fits = fits || used + p.backing(pool, pool.count + 1) - held <= most;
    }
    return (p.bank_count - p.banks.size()) * p.banks.front().backing_bytes() +
           (fits ? std::min(slots, most - std::min(most, used)) : 0);
}

std::uint64_t ExpertDelivery::grow_cache() {
    auto& p = *impl_;
    if (!p.options.elastic) { throw std::logic_error("expert delivery: the cache is not elastic"); }
    if (p.released) { throw std::logic_error("expert delivery: device backing is released"); }
    drain();
    DeviceBinding bind(p.rank.device);
    std::lock_guard lock(p.mutex);
    return p.grow();
}

void ExpertDelivery::set_keep_free_bytes(std::uint64_t bytes) {
    std::lock_guard lock(impl_->mutex);
    impl_->options.keep_free_bytes = bytes;
}

std::string ExpertDelivery::cpu_description() const {
    if (!impl_->pool) { return {}; }
    return std::to_string(impl_->pool->threads()) +
           (impl_->pool->pinned() ? " pinned threads" : " threads");
}

} // namespace ninfer
