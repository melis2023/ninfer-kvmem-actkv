#pragma once

// A device cache of the routed experts of host-resident banks. Every expert of a layer is reached
// through device tables of base pointers (one per projection) that the expert kernels read; a
// cached expert's entries point at its copy in a device slot, every other entry at its bytes in the
// pinned host block. The kernels never see the difference, so no pass waits on the cache.
//
// Which experts the slots hold follows the shared expert tier (core/expert_tier.h), one pool per
// layer: decode and verification routes raise decayed counts, a miss that the expert misses copy to
// the GPU takes the slot of the coldest expert its call does not route (admit), and a wide prompt
// call's a free slot (admit_free). Every few decode passes a round swaps the warmest missing
// experts into the slots of the coldest cached ones, as far as the misses did not enter
// themselves. The passes until the next round start an even share of its swaps each, copied on a
// side stream beside the draft and the next pass, so a round never holds the bus for longer than a
// pass's share; a candidate's table entries move to its slot once its copy has landed. A recorded
// routing profile fills the slots at startup and, through the ranking of its counts over every
// layer, sizes each layer's share of them.
//
// Between prompts the cache also holds the device buffers that only wide calls write, those they
// copy a layer's uncached experts into, a prompt span's stack and the workspace that only a span's
// wide expert calls reach (lend): a wide pass takes them back (reclaim), keeping the warmest of
// the experts they held in colder slots of the cache's own, and the next decode pass returns them
// empty (give_back), to fill as decode routes.
//
// Experts that the pinned block could not hold (ExpertBank::located) are read from the artifact's
// files instead (ExpertFiles): a round's and a refill's on a loader thread, so no pass waits for
// them. Such an expert has no host bytes and a null table entry while no slot holds it, which no
// kernel may read.
//
// An expert may live in device memory for good (ExpertBank::fixed: TernaryNet's experts whose gate
// and up are P5_1, beside a layer's T3_2 ones). It counts as cached and takes no slot. The other
// experts' down matrices may still be of both formats (ExpertBank::p51).
//
// An elastic cache (make_elastic) takes its further slots from a growable region: the device memory
// that the sequences' context has not reached holds experts (expand) and goes back to the context
// as it grows (shrink).

#include "core/device.h"
#include "core/expert_tier.h"
#include "core/growable_region.h"
#include "core/host_worker_pool.h"
#include "core/pinned_memory.h"
#include "core/weight.h"
#include "models/qwen4_exp/expert_files.h"
#include "models/qwen4_exp/expert_maps.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace ninfer::models::qwen4_exp {

struct ExpertBank {
    std::int64_t expert_bytes = 0; // one expert's rows in the bank's format
    std::vector<const void*> host; // each expert's rows in the pinned host block, else null
    void* table = nullptr;         // the device table the kernels read
    std::vector<const void*> device; // device aliases for host entries, if distinct
    // Where the experts with a null `host` lie in the files; empty when the block holds them all.
    std::span<const ExpertLocation> located;
    P51Experts p51; // the experts with longer rows; `device` holds their marked entries

    [[nodiscard]] std::int64_t bytes_of(std::size_t expert) const {
        return p51.bytes_of(expert, expert_bytes);
    }

    [[nodiscard]] std::int64_t slot_bytes() const { return p51.widest(expert_bytes); }
    // Whether the expert lives in device memory: a device entry without host bytes.
    [[nodiscard]] bool fixed(std::size_t expert) const {
        return host[expert] == nullptr && !device.empty() && device[expert] != nullptr;
    }
};

struct ExpertCacheLayer {
    std::size_t rank    = 0;
    cudaStream_t stream = nullptr; // the rank's compute stream, which reads the tables
    ExpertBank gate, up, down;
};

struct ExpertCacheStats {
    std::uint64_t routes       = 0; // (token, expert) pairs observed
    std::uint64_t hits         = 0; // of them, served from a slot
    std::uint64_t admitted     = 0; // experts copied into slots
    std::uint64_t copied_bytes = 0;
    std::uint32_t slots        = 0;
    std::uint64_t cpu_routes   = 0; // native hybrid: routed (token, expert) pairs computed on CPU
    std::uint64_t dma_routes   = 0; // native hybrid: uncached pairs staged to GPU slots
    // Flash-Next GGUF. Buffered reads in miss service and in the cache/prompt
    // ring are disjoint. Service time includes those misses' reads.
    std::uint64_t miss_requests        = 0;
    std::uint64_t miss_service_ns      = 0;
    std::uint64_t miss_read_bytes      = 0;
    std::uint64_t miss_read_ns         = 0;
    std::uint64_t cache_read_bytes     = 0;
    std::uint64_t cache_grown_bytes    = 0;
    std::uint64_t cache_released_bytes = 0;
};

class ExpertCache {
public:
    // `bytes_by_rank` is the device memory each rank lends its layers' slots. `profile` (optional,
    // [layer][expert] route counts of the same layers) ranks every (layer, expert) pair: each text
    // layer's slots are its pairs among the top of that ranking, the last layer (the MTP block's,
    // when `last_is_mtp`) keeps an even share. `files` reads the banks' located experts.
    ExpertCache(DeviceContext& device, std::vector<ExpertCacheLayer> layers,
                std::span<const std::uint64_t> bytes_by_rank,
                const std::vector<std::vector<std::uint64_t>>* profile = nullptr,
                bool last_is_mtp = false, ExpertTierOptions tier = {},
                ExpertFiles* files = nullptr);
    ~ExpertCache();
    ExpertCache(const ExpertCache&)            = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    // The routes one pass took through `layer`: `ids` holds every (token, slot) pair's expert.
    // `learn`: a decode or verification pass, whose routes the tier counts (a prompt chunk's only
    // feed the statistics and the recorded totals).
    void observe(std::size_t layer, std::span<const std::int32_t> ids, bool learn);
    // Every later observe() also counts in `maps`, which outlives the cache.
    void map_routes(ExpertMaps* maps) { maps_ = maps; }
    // Ends a decode pass: tables of candidates whose copies have landed move to their slots, every
    // few passes the tier's round queues its swaps, and each pass starts its share of the queue:
    // their victims leave the tables, their candidates' copies start. Between passes only, once the
    // last pass has ended (a draft may run); the next pass on each layer's stream sees every table
    // change.
    void adapt();
    // Projection k (0 gate, 1 up, 2 down) of `expert` in its device slot, or null when the expert
    // is not cached. Slots are zeroed when allocated and 256 zero bytes follow the last, as the
    // expert matrix kernel needs (see moe_experts_gguf).
    [[nodiscard]] const void* cached(std::size_t layer, int k, std::int32_t expert) const;
    [[nodiscard]] ExpertCacheStats stats() const noexcept;
    // Fills every layer's slots with its most routed experts of `counts` (a recorded profile of
    // the same layers), before the first pass. The tier does not count them: seeded with them it
    // kept the profile's experts too long (docs/flash-experts.md#the-expert-cache).
    void seed(const std::vector<std::vector<std::uint64_t>>& counts);
    // Every route each layer's experts took since startup.
    [[nodiscard]] std::vector<std::vector<std::uint64_t>> totals() const;
    // The device memory of `layer`'s slots: its own block, grow's and its share of up to four
    // lent buffers (empty until then), and the gate entries of its fixed experts. A gate entry
    // inside any of them is a cached expert.
    using Ranges = std::array<std::pair<std::uintptr_t, std::uintptr_t>, 7>;
    [[nodiscard]] Ranges storage(std::size_t layer) const;
    // Once startup's allocations are done: more slots for every layer that is not full, from
    // `bytes_by_rank`, as free slots, shared as at construction (a profile's ranking continues
    // where construction stopped). Returns the bytes each rank gave. At most once.
    std::vector<std::uint64_t> grow(std::span<const std::uint64_t> bytes_by_rank);

    // Instead of grow, before lend: every layer reserves addresses for the experts its slots lack,
    // which expand backs and shrink unbacks in whole granules. The slots come in one order, the
    // profile's ranking where there is one and else a slot a layer in turn, and leave in its
    // reverse, so the cache holds the same slots at the same size however it got there. Needs CUDA
    // virtual memory management on every rank's device.
    void make_elastic();

    [[nodiscard]] bool elastic() const noexcept { return !elastic_.empty(); }

    [[nodiscard]] const ExpertReader* reader() const noexcept {
        return files_ ? &files_->reader() : nullptr;
    }

    // Bytes allocated at construction, after rounding to whole slots.
    [[nodiscard]] std::uint64_t base_bytes(std::size_t rank) const;
    // The bytes of `rank`'s elastic slots backed now.
    [[nodiscard]] std::uint64_t elastic_bytes(std::size_t rank) const;
    // Between passes: up to `bytes` more of `rank`'s memory become slots. With `refill` they take
    // the most routed experts the cache lacks (copies on the side stream, landing as a round's
    // do); else, and past those, they are free. Returns the bytes backed.
    std::uint64_t expand(std::size_t rank, std::uint64_t bytes, bool refill);
    // Between passes: at least `bytes` of `rank`'s elastic slots leave, or all of them; their most
    // routed experts move into the slots of colder ones. The rank's streams are done with the
    // memory when it returns. Returns the bytes unbacked.
    std::uint64_t shrink(std::size_t rank, std::uint64_t bytes);

    // Device buffers of a rank that only wide calls write, between decode passes.
    struct Loan {
        std::size_t rank = 0;
        void* base       = nullptr;
        std::uint64_t bytes = 0;
    };

    // After grow, at most once: up to four buffers per rank become free slots of that rank's layers
    // that are not full, shared as grow shares; the cache holds them until a reclaim. Returns the
    // bytes of each rank's slots.
    std::vector<std::uint64_t> lend(std::span<const Loan> loans);
    // Between passes, before a wide pass writes `rank`'s lent buffers: their experts leave, the
    // most routed of them moved into the slots of colder ones in the cache's own blocks (copies on
    // the layers' compute stream), and `transfer` waits for the compute stream to finish with
    // them. Nothing when the buffers are not with the cache.
    void reclaim(std::size_t rank, cudaStream_t transfer);
    // Between passes, before a decode pass: the compute stream waits for `transfer`'s writes, the
    // buffers are zeroed on it and become slots again. They take the most routed experts the cache
    // lacks (copies on the side stream, landing as a round's do); the rest are free.
    void give_back(std::size_t rank, cudaStream_t transfer);

    // Slot admission by the expert misses, whose service thread calls it while the layer's call
    // runs: from now on the misses patch `layer`'s device tables of the experts they admit.
    void hand_over(std::size_t layer);
    struct Admitted {
        std::array<void*, 3> slot{};              // the expert's projections in its slot
        std::int32_t victim = -1;                 // the expert that left the slot, or -1
        std::array<const void*, 3> victim_entry{}; // the victim's entries as the device table named them
    };

    // Takes a slot of a handed-over `layer` for the uncached `expert`, which the call copies to the
    // GPU anyway: a free one, else that of the coldest expert `in_use` (a flag per expert, the
    // call's routes) does not mark. False when none qualifies. The caller copies the expert in and
    // updates the device tables before the layer's next call; a route of the expert counts as a
    // miss until the next observe.
    bool admit(std::size_t layer, std::int32_t expert, std::span<const unsigned char> in_use,
               Admitted& out);
    // The tier's count of each of `experts` by its miss's cost, by expert.
    void counts(std::size_t layer, std::span<const std::int32_t> experts,
                std::span<float> out) const;
    // As admit, but only into a free slot: no expert leaves the cache. A wide prompt call's slot
    // pool copies the uncached experts it routes this way first, while a handed-over layer's slots
    // are not all taken.
    bool admit_free(std::size_t layer, std::int32_t expert, Admitted& out);
    // Takes back admissions whose copies could not be made (a failed read) and whose table entries
    // the caller did not patch: their slots are free, the experts out of the cache, and the
    // layer's tables go up again on its compute stream.
    void revoke(std::size_t layer, std::span<const std::int32_t> experts);
    // The device tables (gate, up, down) of `layer`.
    [[nodiscard]] std::array<void*, 3> tables(std::size_t layer) const;

private:
    struct Layer;
    void upload(Layer& layer, cudaStream_t stream);
    // Moves the candidates of landed round copies into their slots' table entries: every rank's, or
    // only those of `rank`, whose side stream the caller has waited for.
    void land(std::optional<std::size_t> rank = std::nullopt);
    // After land(rank) between passes, with `rank` bound: the tables it changed go up on the rank's
    // compute stream, so that the next pass finds on the device every expert that observe() counts
    // as a hit.
    void upload_landed(std::size_t rank);
    // admit's and admit_free's bookkeeping once `slot` of `layer` takes `expert`.
    void place(Layer& layer, std::size_t index, std::int32_t expert, std::int32_t slot,
               Admitted& out);
    // Empties the slots [first, end) of layer `index`, every cached expert in them moving into an
    // own slot before `limit` that is free or holds a less routed one, else leaving the cache; the
    // copies and the layer's tables go on its compute stream. No copy into the layer is in flight.
    void vacate(std::size_t index, std::uint32_t first, std::uint32_t end, std::uint32_t limit);
    // The empty slots [first, end) of layer `index` take the most routed experts the cache lacks,
    // copied on the rank's side stream; the rest become free slots, taken last.
    void refill(std::size_t index, std::uint32_t first, std::uint32_t end);
    // A spare event of `rank`, or a new one made on its device.
    cudaEvent_t take_event(std::size_t rank);
    DeviceContext& device_;
    std::vector<Layer> layers_;
    std::unique_ptr<PinnedHostBuffer> staging_;
    const std::byte* staging_mapped_ = nullptr; // the device's address of the staging
    std::unique_ptr<ExpertTier> tier_;
    // One side stream per rank for a round's copies, and the event the rank's compute stream
    // records once a round's victims have left its tables.
    std::vector<cudaStream_t> side_;
    std::vector<cudaEvent_t> evicted_;
    // By rank: the side stream has put the text layers' tables up; the compute stream waits on it.
    std::vector<cudaEvent_t> uploaded_;

    // Copies that the loader thread queues once it has read their experts: until then their event
    // is not recorded.
    struct Load {
        enum class State { Reading, Queued, Failed };
        std::atomic<State> state{State::Reading};
    };

    struct Copy {
        std::size_t layer  = 0;
        std::int32_t expert = -1;
        std::int32_t slot   = -1;
        cudaEvent_t done    = nullptr;
        std::shared_ptr<Load> load; // null for a pinned expert's copy
    };

    // Queues the copies of a pinned expert into its slot on `stream`, or appends a located one's to
    // `items`; whether it is pinned.
    bool copy_in(const Layer& layer, std::int32_t expert, std::int32_t slot, cudaStream_t stream,
                 std::vector<ExpertFiles::Item>& items);
    // Has the loader read `items` and queue their copies behind `rank`'s side stream, then record
    // `done`.
    std::shared_ptr<Load> load(std::size_t rank, std::vector<ExpertFiles::Item> items,
                               cudaEvent_t done);
    // Waits until `rank`'s side stream has run every copy, the loader's included.
    void wait_side(std::size_t rank);
    // The slot of `expert` is free again and the expert out of the cache.
    void drop(Layer& layer, std::size_t index, std::int32_t expert);

    std::vector<Copy> copies_;          // a round's copies in flight
    // The last round's swaps that no pass has started yet, best gain first, and how many of them a
    // pass starts.
    std::vector<ExpertTier::Swap> queued_;
    std::size_t share_ = 0;
    std::size_t mtp_ = ~std::size_t{0}; // the MTP block's layer, which the draft reads
    std::vector<std::vector<std::uint64_t>> profile_; // construction's, which grow continues
    // By rank: events of landed copies, reused on that rank's side stream (CUDA records an event
    // only on a stream of the device it was made on).
    std::vector<std::vector<cudaEvent_t>> spare_;
    // By rank: whether the cache holds its lent buffers, and the event a reclaim's transfer
    // stream (or a give_back's compute stream) waits on.
    std::vector<unsigned char> holding_;
    std::vector<cudaEvent_t> handover_;
    std::vector<Loan> loans_;

    // By rank: an elastic cache's region, the layers in the order their slots come and how many
    // slots of that order are backed.
    struct Elastic {
        GrowableRegion region;
        std::vector<std::uint32_t> order;
        std::size_t taken = 0;
    };

    std::vector<Elastic> elastic_;
    ExpertCacheStats stats_;
    ExpertMaps* maps_ = nullptr;
    std::vector<std::uint32_t> missed_, held_; // by expert, a call's pairs for the map
    ExpertFiles* files_ = nullptr;
    // Reads located experts in the order their copies were asked for; the last one asked for.
    std::unique_ptr<HostWorkerPool> loader_;
    std::future<void> loading_;
    // Guards the bookkeeping, which the misses' service thread changes through admit.
    mutable std::mutex mutex_;
};

} // namespace ninfer::models::qwen4_exp
