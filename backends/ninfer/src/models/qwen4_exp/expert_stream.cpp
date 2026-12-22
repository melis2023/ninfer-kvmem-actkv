#include "models/qwen4_exp/expert_stream.h"

#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_direct.h"
#include "core/expert_mirror.h"
#include "core/file_read_error.h"
#include "core/growable_region.h"
#include "core/pinned_memory.h"
#include "core/qtype.h"
#include "core/read_pool.h"
#include "core/stream_copy.h"
#include "core/weight.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <cerrno>
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

namespace ninfer::models::qwen4_exp {
namespace {

constexpr std::uint64_t kAlign = 256;
// Two halves of the page-locked ring: one fills from the files while the other's copies run.
constexpr std::size_t kStagingHalf = 128ULL << 20;
// Reads in flight at once: an NVMe drive reaches its bandwidth only with several requests queued.
constexpr std::size_t kReadThreads = 8;
// Zero bytes after every slot's down matrix. The expert matrix kernel reads whole 256-value K steps
// past a 640-value down row's end and decodes what follows as the down's blocks: another format's
// bytes there (the next slot's gate, or a larger down an earlier layer left) can hold a non-finite
// scale, which times the activation's zero padding is NaN.
constexpr std::uint64_t kTail = 256;
// A route's weight in its expert's share of the layer's routes.
constexpr float kRouteWeight = 1.0F / 256.0F;
// The blocks a pool borrows at most: a span's stack and its expert groups' workspace.
constexpr std::size_t kLoans = 2;

std::uint64_t aligned(std::uint64_t value) { return (value + kAlign - 1) / kAlign * kAlign; }

// A row-scaled FP8 expert's Weight operand for the native kernel: the stored geometry -- the same
// extents core/weight_view.cpp's row-scaled Weight carries (one BF16 scale per output row, scale_nb
// 2 bytes) -- with the code and scale planes pointing into the expert stream's slot: the codes at
// `target`, the BF16 scales immediately after them. The native kernel reads only qdata and scales.
Weight fp8_expert_weight(const ExpertLocation& location, std::byte* target) {
    const auto n = location.rows;
    const auto k = static_cast<std::int32_t>(location.row_bytes);
    Weight out;
    out.qtype       = location.format;
    out.n           = n;
    out.k           = k;
    out.layout      = QuantLayout::RowScale;
    out.scale_dtype = DType::BF16;
    out.group       = k;
    out.group_size  = static_cast<std::uint32_t>(k);
    out.shape[0]    = out.padded_shape[0] = n;
    out.shape[1]    = out.padded_shape[1] = k;
    out.ndim        = 2;
    out.scale_ne[0] = n;
    out.scale_ne[1] = out.scale_ne[2] = out.scale_ne[3] = 1;
    out.scale_nb[0] = 2;
    out.scale_nb[1] = out.scale_nb[2] = out.scale_nb[3] = static_cast<std::int64_t>(n) * 2;
    out.qdata       = target;
    out.scales      = target + location.bytes;
    return out;
}

// A read-only file read at explicit offsets, through the page cache.
class File {
public:
    explicit File(const std::filesystem::path& path) {
#ifdef _WIN32
        handle_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("expert stream: cannot open " + path.string());
        }
#else
        descriptor_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (descriptor_ < 0) {
            throw std::runtime_error("expert stream: cannot open " + path.string() + ": " +
                                     std::strerror(errno));
        }
#    if defined(POSIX_FADV_RANDOM)
        (void)::posix_fadvise(descriptor_, 0, 0, POSIX_FADV_RANDOM);
#    endif
#endif
    }

    ~File() {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
#else
        if (descriptor_ >= 0) ::close(descriptor_);
#endif
    }

    File(const File&)            = delete;
    File& operator=(const File&) = delete;

    void read(std::uint64_t offset, std::byte* destination, std::size_t bytes) const {
        while (bytes > 0) {
#ifdef _WIN32
            OVERLAPPED position{};
            position.Offset     = static_cast<DWORD>(offset & 0xffffffffULL);
            position.OffsetHigh = static_cast<DWORD>(offset >> 32U);
            const DWORD request = static_cast<DWORD>(
                std::min<std::size_t>(bytes, std::numeric_limits<DWORD>::max() / 2));
            DWORD done = 0;
            if (!ReadFile(handle_, destination, request, &done, &position) || done == 0) {
                throw FileReadError("expert stream: read failed");
            }
#else
            const ssize_t done =
                ::pread(descriptor_, destination, bytes, static_cast<off_t>(offset));
            if (done < 0 && errno == EINTR) continue;
            if (done <= 0) {
                throw FileReadError(std::string("expert stream: read failed: ") +
                                    (done < 0 ? std::strerror(errno) : "end of file"));
            }
#endif
            destination += done;
            offset += static_cast<std::uint64_t>(done);
            bytes -= static_cast<std::size_t>(done);
        }
    }

private:
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int descriptor_ = -1;
#endif
};

// One read of a staged batch.
struct Read {
    const File* file       = nullptr;
    std::uint64_t offset   = 0;
    std::byte* destination = nullptr;
    std::size_t bytes      = 0;
    const std::byte* source = nullptr; // ExpertLocation::locked: copied from there, not read
};

struct Slot {
    std::int32_t layer  = -1;
    std::int32_t expert = -1;
    std::uint64_t call  = 0; // the last prepare() that needed it
    // Bytes from the start of the down region that a down has written: past a smaller down, the
    // tail must be zeroed again.
    std::uint64_t down_written = 0;
};

struct Pool {
    // The slots: the pool's own block's, grow's or an elastic pool's after them, and lent_count
    // lent ones from lent_first on, those of each lent block after the one before.
    struct Loan {
        std::byte* base   = nullptr;
        std::size_t count = 0;
    };
    DeviceBuffer storage, grown;
    GrowableRegion elastic;
    std::vector<Loan> loans;
    std::size_t lent_first = 0, lent_count = 0;
    bool holding           = false; // the lent slots may hold experts
    std::size_t rank = 0;
    bool own         = false; // a layer's own slots, sized to its widest call
    std::uint64_t slot_bytes = 0;
    std::array<std::uint64_t, 3> offset{};
    std::vector<Slot> slots;
    std::vector<std::uint32_t> empty; // slots without an expert that calls may take, the next last
    std::vector<std::size_t> members; // the layers whose experts it holds, in order

    // The slots that calls may take now.
    [[nodiscard]] std::size_t live() const {
        return holding ? slots.size() : slots.size() - lent_count;
    }

    void add_empty(std::size_t first, std::size_t last) {
        while (last > first) { empty.push_back(static_cast<std::uint32_t>(--last)); }
    }
};

} // namespace

struct ExpertStream::Impl {
    // A layer's resident with the smallest share of its routes that the running call can spare.
    struct Coldest {
        std::int32_t expert = -1; // none
        float share         = 0.0F;
        std::size_t held    = 0; // the layer's residents
        bool known          = false;
    };

    struct Layer {
        ExpertStreamLayer spec;
        std::size_t pool = 0;
        std::vector<std::int32_t> slot_of;
        // Each expert's share of the layer's routes, averaged over its calls: a route weighs
        // 1/256, a token of 8 about 3 %, and a call half at most, so that a prompt's end counts
        // more than its start and the steps after it soon count more than the prompt.
        std::vector<float> share;
        // As the calls of other layers found it, until the layer's shares or residents change.
        Coldest coldest;
        // A row-scaled FP8 bank materializes the native kernel's Weight operands in the layer
        // table; every other format keeps void* base pointers. `mirror` holds the table's host
        // copy at `entry_size` per expert, `table_staging` the pinned buffer the rewrite copies
        // through.
        bool fp8 = false;
        std::size_t entry_size = sizeof(void*);
        std::array<std::vector<std::byte>, 3> mirror;
        std::unique_ptr<PinnedHostBuffer> table_staging;
        // The last copy out of table_staging, and whether an expert left the layer's slots since
        // the device tables last followed the mirror.
        cudaEvent_t uploaded = nullptr;
        bool stale           = false;
        // ExpertStream::prefetched().
        bool whole = false;
    };

    DeviceContext& device;
    // The misses' service thread admits while the engine's thread may call anything else.
    mutable std::mutex mutex;
    std::vector<std::unique_ptr<File>> files, mirror_files; // the artifact's, a drive mirror's
    std::vector<Layer> layers;
    std::vector<Pool> pools;
    std::unique_ptr<PinnedHostBuffer> staging;
    // Each half's event of every rank: the copies out of a half run on the stream of the rank
    // that filled it, and CUDA records an event only on a stream of the device it was made on.
    std::vector<std::array<cudaEvent_t, 2>> half_done;
    std::array<std::size_t, 2> half_rank{}; // the rank that last filled each half
    std::size_t half         = 0; // the half being filled
    std::size_t cursor       = 0; // bytes used in it
    cudaStream_t half_stream = nullptr;
    std::uint64_t call       = 0;
    bool grew                = false;
    ExpertStreamStats stats;
    ReadPool reads{kReadThreads - 1, "expert stream"}; // the caller reads too

    // One layer at a time. Reuse its routing scratch across calls.
    std::vector<std::int32_t> needed, missing;
    std::vector<std::uint8_t> marks;

    // The batch being staged in the current half: its reads, then the copies out of the half (a
    // copy without a source zeroes its target).
    struct Copy {
        void* target            = nullptr;
        const std::byte* source = nullptr;
        std::size_t bytes       = 0;
    };

    std::vector<Read> batch_reads;
    std::vector<Copy> batch_copies;
    // Direct reads (core/expert_direct.h): a window per rank that serves layers, by rank, in place
    // of the host staging (its halves at the same offsets); the batch's reads, by window file (the
    // artifact's files, then a drive mirror's).
    std::vector<std::unique_ptr<DirectExpertWindow>> windows;
    std::vector<DirectRead> direct_batch;

    Impl(DeviceContext& d, const std::vector<std::filesystem::path>& paths,
         std::vector<ExpertStreamLayer> specs, std::span<const std::uint64_t> bytes_by_rank,
         bool grows, const ExpertDiskReads& disk)
        : device(d) {
        for (const auto& path : paths) { files.push_back(std::make_unique<File>(path)); }
        for (const auto& path : expert_mirror_files(paths, disk.mirror)) {
            mirror_files.push_back(std::make_unique<File>(path));
        }
        for (auto& spec : specs) {
            Layer layer;
            const std::size_t experts = spec.experts[0].size();
            // A row-scaled FP8 bank's scale plane rides with the codes, and its layer table holds
            // the native kernel's Weight operands instead of void* base pointers.
            layer.fp8        = !spec.experts[0].empty() &&
                            spec.experts[0][0].format == QType::FP8_E4M3FN_ROW_BF16;
            layer.entry_size = layer.fp8 ? sizeof(Weight) : sizeof(void*);
            if (layer.fp8) {
                for (const auto& locations : spec.experts) {
                    for (const auto& location : locations) {
                        if (location.scale_bytes == 0) {
                            throw std::invalid_argument("expert stream: a row-scaled FP8 expert "
                                                        "must carry its scale plane");
                        }
                    }
                }
            }
            needed.reserve(experts);
            missing.reserve(experts);
            layer.slot_of.assign(experts, -1);
            layer.share.assign(experts, 0.0F);
            for (auto& mirror : layer.mirror) {
                mirror.assign(experts * layer.entry_size, std::byte{0});
            }
            layer.table_staging =
                std::make_unique<PinnedHostBuffer>(3 * experts * layer.entry_size);
            layer.spec          = std::move(spec);
            layers.push_back(std::move(layer));
        }
        std::map<std::size_t, std::vector<std::size_t>> on_rank;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            on_rank[layers[i].spec.rank].push_back(i);
            RankBinding bind(device, layers[i].spec.rank);
            CUDA_CHECK(cudaEventCreateWithFlags(&layers[i].uploaded, cudaEventDisableTiming));
        }
        for (const auto& [rank, members] : on_rank) {
            const std::uint64_t budget = rank < bytes_by_rank.size() ? bytes_by_rank[rank] : 0;
            // The slots a pool starts with: all of the budget's, or with `grows` those of half the
            // budget (`first`), at least its widest call.
            const std::uint64_t first = grows ? budget / 2 : budget;
            const auto start = [](std::uint64_t count, std::uint64_t bytes, std::uint64_t slot,
                                  std::uint64_t widest) {
                return std::min(count, std::max(widest, bytes / slot));
            };
            // A layer with slots of its own takes as many as its widest call routes to, wider
            // than the shared slots; the shared slots must still hold the widest call of the
            // others. Otherwise every layer of the rank shares slots fitting the widest.
            std::vector<std::size_t> shared, own;
            for (const std::size_t i : members) {
                (layers[i].spec.own_pool ? own : shared).push_back(i);
            }
            std::uint64_t own_bytes = 0, widest_shared_call = 0;
            for (const std::size_t i : own) { own_bytes += slot_shape({i}).first * call_slots(i); }
            for (const std::size_t i : shared) {
                widest_shared_call = std::max<std::uint64_t>(widest_shared_call, call_slots(i));
            }
            const std::uint64_t shared_slot = shared.empty() ? 0 : slot_shape(shared).first;
            bool split = !own.empty() && !shared.empty() && own_bytes < budget &&
                         (budget - own_bytes) / shared_slot >= widest_shared_call;
            for (const std::size_t i : own) {
                split = split && slot_shape({i}).first > shared_slot;
            }
            if (!split) {
                const std::uint64_t slot = slot_shape(members).first;
                std::uint64_t widest     = 0;
                for (const std::size_t i : members) { widest = std::max(widest, call_slots(i)); }
                // Fewer slots would end the first prompt that routes to every expert of a layer.
                if (grows && budget / slot < widest) {
                    throw DeviceMemoryExhausted(
                        "expert stream: the device memory left for disk experts holds " +
                        std::to_string(budget / slot) + " of the " + std::to_string(widest) +
                        " that one call can route to");
                }
                add_pool(rank, members, start(budget / slot, first, slot, widest));
                continue;
            }
            for (const std::size_t i : own) {
                add_pool(rank, {i}, call_slots(i));
                pools.back().own = true;
            }
            add_pool(rank, shared,
                     start((budget - own_bytes) / shared_slot,
                           first > own_bytes ? first - own_bytes : 0, shared_slot,
                           widest_shared_call));
        }
        // Every serving rank reads directly, or none does; experts in the locked block pass through
        // host staging, so with any there none does.
        bool locked = false;
        for (const Layer& layer : layers) {
            for (const auto& projection : layer.spec.experts) {
                for (const ExpertLocation& location : projection) {
                    locked = locked || location.locked != nullptr;
                }
            }
        }
        if (disk.direct != ExpertDirect::Off && !on_rank.empty() && !locked) {
            std::vector<std::filesystem::path> all = paths;
            const auto mirror                      = expert_mirror_files(paths, disk.mirror);
            all.insert(all.end(), mirror.begin(), mirror.end());
            windows.resize(device.size());
            for (const auto& [rank, members] : on_rank) {
                RankBinding bind(device, rank);
                windows[rank] = open_direct_window(disk, device.rank(rank).device, all,
                                                   2 * kStagingHalf, "expert stream");
                if (!windows[rank]) {
                    windows.clear();
                    break;
                }
            }
        }
        if (windows.empty()) { staging = std::make_unique<PinnedHostBuffer>(2 * kStagingHalf); }
        half_done.resize(device.size());
        if (!on_rank.empty()) { half_rank.fill(on_rank.begin()->first); }
        for (const auto& [rank, members] : on_rank) {
            RankBinding bind(device, rank);
            for (auto& event : half_done.at(rank)) {
                CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            }
        }
    }

    // The most experts one call of layer `i` routes to.
    [[nodiscard]] std::uint64_t call_slots(std::size_t i) const {
        const std::size_t experts = layers[i].slot_of.size();
        const std::size_t widest  = layers[i].spec.widest_call;
        return widest == 0 ? experts : std::min(widest, experts);
    }

    // The slot bytes and the offsets of the up and down in a slot that fits every expert of
    // `members`.
    [[nodiscard]] std::pair<std::uint64_t, std::array<std::uint64_t, 3>>
    slot_shape(const std::vector<std::size_t>& members) const {
        std::array<std::uint64_t, 3> sizes{};
        for (const std::size_t i : members) {
            for (int k = 0; k < 3; ++k) {
                for (const auto& location : layers[i].spec.experts[k]) {
                    // Row-scaled FP8 keeps the BF16 scales immediately after the codes.
                    sizes[k] = std::max(sizes[k], location.bytes + location.scale_bytes);
                }
            }
        }
        const std::array<std::uint64_t, 3> offset = {0, aligned(sizes[0]),
                                                     aligned(sizes[0]) + aligned(sizes[1])};
        return {offset[2] + aligned(sizes[2] + kTail), offset};
    }

    void add_pool(std::size_t rank, const std::vector<std::size_t>& members, std::uint64_t count) {
        const auto [slot_bytes, offset] = slot_shape(members);
        Pool pool;
        pool.rank       = rank;
        pool.slot_bytes = slot_bytes;
        pool.members    = members;
        pool.offset     = offset;
        pool.slots.resize(static_cast<std::size_t>(count));
        if (!pool.slots.empty()) {
            // Zeroed, so each slot's tail stays zero: copies write the matrices only.
            RankBinding bind(device, rank);
            pool.storage = DeviceBuffer(pool.slots.size() * pool.slot_bytes);
            CUDA_CHECK(ninfer::fill_and_wait(pool.storage.p, 0, pool.storage.bytes));
        }
        pool.add_empty(0, pool.slots.size());
        stats.slots += static_cast<std::uint32_t>(pool.slots.size());
        for (const std::size_t i : members) { layers[i].pool = pools.size(); }
        pools.push_back(std::move(pool));
    }

    std::vector<std::uint64_t> grow(std::span<const std::uint64_t> bytes_by_rank) {
        if (grew) { throw std::logic_error("expert stream: the pools have grown already"); }
        grew = true;
        std::vector<std::uint64_t> added(device.size(), 0);
        for (Pool& pool : pools) {
            if (pool.own || pool.slots.empty() || pool.rank >= bytes_by_rank.size()) { continue; }
            const std::size_t count =
                (bytes_by_rank[pool.rank] - added[pool.rank]) / pool.slot_bytes;
            if (count == 0) { continue; }
            RankBinding bind(device, pool.rank);
            pool.grown = DeviceBuffer(count * pool.slot_bytes);
            CUDA_CHECK(ninfer::fill_and_wait(pool.grown.p, 0, pool.grown.bytes));
            pool.slots.resize(pool.slots.size() + count);
            pool.add_empty(pool.slots.size() - count, pool.slots.size());
            stats.slots += static_cast<std::uint32_t>(count);
            added[pool.rank] += pool.grown.bytes;
        }
        return added;
    }

    void make_elastic() {
        if (grew) { throw std::logic_error("expert stream: the pools have grown already"); }
        grew = true;
        for (std::size_t p = 0; p < pools.size(); ++p) {
            Pool& pool = pools[p];
            if (pool.own || pool.slots.empty()) { continue; }
            std::size_t experts = 0;
            for (const Layer& layer : layers) {
                if (layer.pool == p) { experts += layer.slot_of.size(); }
            }
            const std::size_t fixed = pool.slots.size() - pool.lent_count;
            if (experts <= fixed) { continue; }
            RankBinding bind(device, pool.rank);
            pool.elastic = GrowableRegion((experts - fixed) * pool.slot_bytes,
                                          {.device = device.rank(pool.rank).device});
        }
    }

    // Beside the fixed and the lent slots `pool` holds those that lie whole in the backed granules
    // of its region, which always are its first ones.
    void count_elastic(Pool& pool) {
        const std::size_t fixed = pool.storage.bytes / pool.slot_bytes;
        std::size_t experts     = 0;
        for (const Layer& layer : layers) {
            if (&pools[layer.pool] == &pool) { experts += layer.slot_of.size(); }
        }
        const std::size_t before = pool.slots.size();
        const std::size_t count =
            pool.lent_count +
            std::min<std::size_t>(fixed + pool.elastic.mapped_bytes() / pool.slot_bytes,
                                  std::max(experts, fixed));
        stats.slots += static_cast<std::uint32_t>(count);
        stats.slots -= static_cast<std::uint32_t>(before);
        pool.slots.resize(count);
        pool.add_empty(before, count);
    }

    std::uint64_t expand(std::size_t rank, std::uint64_t bytes) {
        std::uint64_t added = 0;
        for (Pool& pool : pools) {
            if (pool.rank != rank || !pool.elastic) { continue; }
            const std::uint64_t granule = pool.elastic.granule();
            const std::uint64_t backed  = pool.elastic.mapped_bytes();
            std::uint64_t more = std::min<std::uint64_t>((bytes - added) / granule * granule,
                                                         pool.elastic.bytes() - backed);
            RankBinding bind(device, rank);
            // Another process may have taken the memory since the caller read what is free.
            while (more != 0 && !pool.elastic.map(backed, more)) {
                more = more / 2 / granule * granule;
            }
            if (more == 0) { continue; }
            // Copies write the matrices only: each slot's tail stays zero.
            CUDA_CHECK(ninfer::fill_and_wait(static_cast<std::byte*>(pool.elastic.data()) + backed,
                                             0, more));
            count_elastic(pool);
            added += more;
        }
        return added;
    }

    std::uint64_t shrink(std::size_t rank, std::uint64_t bytes) {
        std::uint64_t freed = 0;
        for (Pool& pool : pools) {
            if (pool.rank != rank || !pool.elastic || freed >= bytes) { continue; }
            const std::uint64_t granule = pool.elastic.granule();
            const std::uint64_t backed  = pool.elastic.mapped_bytes();
            const std::uint64_t less =
                std::min<std::uint64_t>((bytes - freed + granule - 1) / granule * granule, backed);
            if (less == 0) { continue; }
            const std::size_t count = pool.storage.bytes / pool.slot_bytes + pool.lent_count +
                                      (backed - less) / pool.slot_bytes;
            for (std::size_t s = count; s < pool.slots.size(); ++s) { leave(pool.slots[s]); }
            std::erase_if(pool.empty, [&](std::uint32_t s) { return s >= count; });
            forget_coldest(pool);
            upload_stale();
            RankBinding bind(device, rank);
            pool.elastic.unmap(backed - less, less);
            count_elastic(pool);
            freed += less;
        }
        return freed;
    }

    // The pool of `rank` that the budget sizes and grow() adds to, if it has slots.
    [[nodiscard]] Pool* shared_pool(std::size_t rank) {
        for (Pool& pool : pools) {
            if (pool.rank == rank && !pool.own && !pool.slots.empty()) { return &pool; }
        }
        return nullptr;
    }

    [[nodiscard]] cudaStream_t pool_stream(const Pool& pool) const {
        for (const Layer& layer : layers) {
            if (&pools[layer.pool] == &pool) { return layer.spec.stream; }
        }
        throw std::logic_error("expert stream: a pool without layers");
    }

    std::uint64_t lend(std::size_t rank, void* base, std::uint64_t bytes) {
        Pool* const pool = shared_pool(rank);
        if (pool == nullptr || bytes < pool->slot_bytes) { return 0; }
        if (pool->loans.size() == kLoans ||
            (!pool->loans.empty() && pool->lent_first + pool->lent_count != pool->slots.size())) {
            throw std::logic_error("expert stream: a pool lends once more than its blocks allow");
        }
        if (pool->elastic.mapped_bytes() != 0) {
            throw std::logic_error("expert stream: an elastic pool borrows before it expands");
        }
        const auto count = static_cast<std::size_t>(bytes / pool->slot_bytes);
        if (pool->loans.empty()) { pool->lent_first = pool->slots.size(); }
        const std::size_t first = pool->slots.size();
        pool->loans.push_back({static_cast<std::byte*>(base), count});
        pool->lent_count += count;
        pool->slots.resize(pool->slots.size() + count);
        stats.slots += static_cast<std::uint32_t>(count);
        if (pool->holding) {
            // Given back already: the block's slots join the others, zeroed.
            RankBinding bind(device, rank);
            CUDA_CHECK(cudaMemsetAsync(base, 0, count * pool->slot_bytes, pool_stream(*pool)));
            std::vector<std::uint32_t> lent(count);
            std::iota(lent.rbegin(), lent.rend(), static_cast<std::uint32_t>(first));
            pool->empty.insert(pool->empty.begin(), lent.begin(), lent.end());
        } else {
            give_back(rank);
        }
        return count * pool->slot_bytes;
    }

    void reclaim(std::size_t rank) {
        Pool* const pool = shared_pool(rank);
        if (pool == nullptr || !pool->holding) { return; }
        const auto is_lent = [&](std::uint32_t s) {
            return s >= pool->lent_first && s < pool->lent_first + pool->lent_count;
        };
        for (std::size_t i = 0; i < pool->lent_count; ++i) {
            Slot& slot = pool->slots[pool->lent_first + i];
            leave(slot);
            slot = {};
        }
        std::erase_if(pool->empty, is_lent);
        forget_coldest(*pool);
        upload_stale();
        pool->holding = false;
    }

    void give_back(std::size_t rank) {
        Pool* const pool = shared_pool(rank);
        if (pool == nullptr || pool->loans.empty() || pool->holding) { return; }
        // After the span's last calls, on the stream they and the slots' copies run on. Zeroed,
        // as a pool's own slots are: copies write the matrices only.
        RankBinding bind(device, rank);
        for (const Pool::Loan& loan : pool->loans) {
            CUDA_CHECK(cudaMemsetAsync(loan.base, 0, loan.count * pool->slot_bytes,
                                       pool_stream(*pool)));
        }
        // Taken after the pool's own empty slots, which keep their experts through a span.
        std::vector<std::uint32_t> lent(pool->lent_count);
        std::iota(lent.rbegin(), lent.rend(), static_cast<std::uint32_t>(pool->lent_first));
        pool->empty.insert(pool->empty.begin(), lent.begin(), lent.end());
        pool->holding = true;
    }

    // Slot `s` of `pool`: a lent one, its own block's, or grow's or the region's.
    static std::byte* slot_base(const Pool& pool, std::size_t s) {
        if (pool.lent_count != 0 && s >= pool.lent_first) {
            if (s < pool.lent_first + pool.lent_count) {
                std::size_t at = s - pool.lent_first;
                for (const Pool::Loan& loan : pool.loans) {
                    if (at < loan.count) { return loan.base + at * pool.slot_bytes; }
                    at -= loan.count;
                }
            }
            s -= pool.lent_count;
        }
        const std::size_t first = pool.storage.bytes / pool.slot_bytes;
        if (s < first) { return static_cast<std::byte*>(pool.storage.p) + s * pool.slot_bytes; }
        auto* further = static_cast<std::byte*>(pool.elastic ? pool.elastic.data() : pool.grown.p);
        return further + (s - first) * pool.slot_bytes;
    }

    ~Impl() {
        for (const Layer& layer : layers) {
            if (layer.uploaded == nullptr) { continue; }
            RankBinding bind(device, layer.spec.rank);
            cudaEventDestroy(layer.uploaded);
        }
        for (std::size_t rank = 0; rank < half_done.size(); ++rank) {
            for (auto& event : half_done[rank]) {
                if (event == nullptr) { continue; }
                RankBinding bind(device, rank);
                cudaEventDestroy(event);
            }
        }
    }

    // Closes the half being filled behind the copies queued from it and starts the other one,
    // once the copies that last read it have finished (an event never recorded is complete). With
    // windows the half is a rank's own, and stage_direct() waits for that rank's copies.
    void switch_half() {
        if (half_stream != nullptr) {
            RankBinding bind(device, half_rank[half]);
            CUDA_CHECK(cudaEventRecord(half_done.at(half_rank[half])[half], half_stream));
        }
        half   = 1 - half;
        cursor = 0;
        if (windows.empty()) {
            CUDA_CHECK(ninfer::wait_for_event(half_done.at(half_rank[half])[half]));
        }
    }

    // Forgets every resident expert: after a failed read some slot holds an expert it was never
    // given, and the slots do not record which. Later calls read what they route to again. The
    // half being filled keeps its cursor, so no staged byte a queued copy still reads is reused.
    void forget_residents() {
        for (auto& pool : pools) {
            for (Slot& slot : pool.slots) {
                slot.layer  = -1;
                slot.expert = -1;
                slot.call   = 0;
            }
            pool.empty.clear();
            const std::size_t lent = pool.holding ? 0 : pool.lent_count; // the first ones left out
            pool.add_empty(pool.lent_first + lent, pool.slots.size());
            pool.add_empty(0, pool.lent_first);
            forget_coldest(pool);
        }
        for (Layer& layer : layers) {
            std::fill(layer.slot_of.begin(), layer.slot_of.end(), -1);
            for (auto& mirror : layer.mirror) { std::fill(mirror.begin(), mirror.end(), std::byte{0}); }
            layer.stale = true;
            layer.whole = false;
        }
        batch_reads.clear();
        direct_batch.clear();
        batch_copies.clear();
    }

    // Reads the staged batch in parallel and queues its copies on `stream`.
    void flush(cudaStream_t stream) {
        try {
            if (!windows.empty()) {
                if (!direct_batch.empty()) { windows.at(half_rank[half])->read(direct_batch); }
            } else {
                reads.run(batch_reads.size(), [&](std::size_t i) {
                    const Read& read = batch_reads[i];
                    if (read.source != nullptr) {
                        stream_copy(read.destination, read.source, read.bytes);
                    } else {
                        read.file->read(read.offset, read.destination, read.bytes);
                    }
                });
            }
        } catch (const FileReadError&) {
            forget_residents();
            throw;
        }
        for (const Copy& copy : batch_copies) {
            if (copy.source == nullptr) {
                CUDA_CHECK(cudaMemsetAsync(copy.target, 0, copy.bytes, stream));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(
                    copy.target, copy.source, copy.bytes,
                    windows.empty() ? cudaMemcpyHostToDevice : cudaMemcpyDefault, stream));
            }
        }
        batch_reads.clear();
        direct_batch.clear();
        batch_copies.clear();
    }

    // Direct reads: `cover` window bytes (whole blocks) in the half being filled of `rank`'s
    // window, after that half's last copies on the rank have finished; their window offset.
    std::uint64_t stage_direct(std::uint64_t cover, std::size_t rank, cudaStream_t stream) {
        if (cover > kStagingHalf) {
            throw std::logic_error("expert stream: an expert exceeds the staging half");
        }
        if (cursor + cover > kStagingHalf || (half_stream != nullptr && half_stream != stream)) {
            flush(half_stream != nullptr ? half_stream : stream);
            switch_half();
        }
        if (cursor == 0) { CUDA_CHECK(ninfer::wait_for_event(half_done.at(rank)[half])); }
        half_stream            = stream;
        half_rank[half]        = rank;
        const std::uint64_t at = half * kStagingHalf + cursor;
        cursor += static_cast<std::size_t>(cover);
        return at;
    }

    std::byte* stage(std::size_t bytes, std::size_t rank, cudaStream_t stream) {
        if (bytes > kStagingHalf) {
            throw std::logic_error("expert stream: an expert exceeds the staging half");
        }
        if (cursor + bytes > kStagingHalf || (half_stream != nullptr && half_stream != stream)) {
            // The half closes behind the batch staged in it.
            flush(half_stream != nullptr ? half_stream : stream);
            switch_half();
        }
        half_stream     = stream;
        half_rank[half] = rank;
        std::byte* out  = static_cast<std::byte*>(staging->data()) + half * kStagingHalf + cursor;
        cursor += aligned(bytes);
        return out;
    }

    void forget_coldest(const Pool& pool) {
        for (const std::size_t m : pool.members) { layers[m].coldest.known = false; }
    }

    // The slot's expert leaves it: its layer's mirror names no slot for it, and the layer's device
    // tables follow at its next upload().
    void leave(Slot& slot) {
        if (slot.expert < 0) { return; }
        Layer& owner = layers[std::size_t(slot.layer)];
        forget_entries(owner, slot.expert);
        owner.stale  = true;
        slot.layer   = -1;
        slot.expert  = -1;
    }

    static void forget_entries(Layer& layer, std::int32_t expert) {
        layer.whole = false;
        layer.slot_of[std::size_t(expert)] = -1;
        for (auto& mirror : layer.mirror) {
            std::memset(mirror.data() + std::size_t(expert) * layer.entry_size, 0, layer.entry_size);
        }
    }

    // The layer's device tables from its mirror, on its stream, once the last copy out of its
    // pinned staging has run.
    void upload(Layer& layer) {
        RankBinding bind(device, layer.spec.rank);
        CUDA_CHECK(ninfer::wait_for_event(layer.uploaded));
        auto* tables = static_cast<std::byte*>(layer.table_staging->data());
        for (int k = 0; k < 3; ++k) {
            // The whole mirror per projection: void* base pointers, or the FP8 kernel's Weight
            // operands, at the layer's entry size.
            const std::size_t bytes = layer.mirror[k].size();
            std::memcpy(tables + k * bytes, layer.mirror[k].data(), bytes);
            CUDA_CHECK(cudaMemcpyAsync(layer.spec.tables[k], tables + k * bytes, bytes,
                                       cudaMemcpyHostToDevice, layer.spec.stream));
        }
        CUDA_CHECK(cudaEventRecord(layer.uploaded, layer.spec.stream));
        layer.stale = false;
    }

    void upload_stale() {
        for (Layer& layer : layers) {
            if (layer.stale) { upload(layer); }
        }
    }

    [[nodiscard]] Coldest find_coldest(const Layer& layer, const Pool& pool) const {
        Coldest out;
        out.known = true;
        for (std::size_t id = 0; id < layer.slot_of.size(); ++id) {
            const std::int32_t slot = layer.slot_of[id];
            if (slot < 0) { continue; }
            ++out.held;
            if (pool.slots[slot].call != call && (out.expert < 0 || layer.share[id] < out.share)) {
                out.expert = static_cast<std::int32_t>(id);
                out.share  = layer.share[id];
            }
        }
        return out;
    }

    // The slot a miss of layer `index` takes: an empty one, or that of the expert with the smallest
    // share of its layer's routes. A span runs the layers in order and each of them routes to
    // nearly all its experts, so there the layers that already ran give theirs first, beginning
    // with what they hold beyond three quarters of an equal part of the pool, and then those still
    // to run, the last one first. None when the running call holds every slot.
    std::optional<std::size_t> victim(Pool& pool, std::size_t index, SpanCall span) {
        if (!pool.empty.empty()) {
            const auto slot = pool.empty.back();
            pool.empty.pop_back();
            return slot;
        }
        const std::size_t part = pool.live() * 3 / (4 * pool.members.size());
        // The smallest pair wins: whose turn it is, then the expert's share or the layer's place.
        std::pair<int, float> least{3, 0.0F};
        Layer* from         = nullptr;
        std::int32_t expert = -1;
        for (const std::size_t m : pool.members) {
            Layer& layer = layers[m];
            Coldest own;
            if (m == index) {
                own = find_coldest(layer, pool);
            } else if (!layer.coldest.known) {
                layer.coldest = find_coldest(layer, pool);
            }
            const Coldest& coldest = m == index ? own : layer.coldest;
            if (coldest.expert < 0) { continue; }
            std::pair<int, float> key{0, coldest.share};
            if (span != SpanCall::None) {
                if (m > index) {
                    key = {2, -static_cast<float>(m)};
                } else if (m == index && span == SpanCall::Inner) {
                    key = {2, 0.0F};
                } else {
                    key.first = coldest.held > part ? 0 : 1;
                }
            }
            if (key < least) {
                least  = key;
                from   = &layer;
                expert = coldest.expert;
            }
        }
        if (from == nullptr) { return std::nullopt; }
        from->coldest.known = false;
        return static_cast<std::size_t>(from->slot_of[expert]);
    }

    // A call's routes join the layer's shares: each weighs kRouteWeight, a call half at most.
    static void route(Layer& layer, std::span<const std::int32_t> ids) {
        const auto experts = static_cast<std::int32_t>(layer.slot_of.size());
        if (!ids.empty()) {
            const auto routes  = static_cast<float>(ids.size());
            const float weight = std::min(kRouteWeight, 0.5F / routes);
            // The small term ends a decay at zero, before its numbers turn subnormal and slow.
            for (float& share : layer.share) {
                share = std::max(share * (1.0F - weight * routes) - 1e-20F, 0.0F);
            }
            for (const std::int32_t id : ids) {
                if (id >= 0 && id < experts) { layer.share[id] += weight; }
            }
        }
        layer.coldest.known = false;
    }

    void prepare(std::size_t index, std::span<const std::int32_t> ids, SpanCall span) {
        Layer& layer = layers.at(index);
        Pool& pool   = pools.at(layer.pool);
        ++call;
        needed.clear();
        const auto experts = static_cast<std::int32_t>(layer.slot_of.size());
        route(layer, ids);
        if (ids.size() >= layer.slot_of.size()) {
            // Prompts repeat experts. Emit their IDs in the same order as the short path.
            marks.assign(layer.slot_of.size(), 0);
            for (const std::int32_t id : ids) {
                if (id >= 0 && id < experts) { marks[id] = 1; }
            }
            needed.resize(layer.slot_of.size());
            std::size_t count = 0;
            for (std::int32_t id = 0; id < experts; ++id) {
                needed[count] = id;
                count += marks[id];
            }
            needed.resize(count);
        } else {
            for (const std::int32_t id : ids) {
                if (id >= 0 && id < experts) { needed.push_back(id); }
            }
            std::sort(needed.begin(), needed.end());
            needed.erase(std::unique(needed.begin(), needed.end()), needed.end());
        }
        if (needed.size() > pool.live()) {
            throw std::runtime_error("expert stream: one layer routes to " +
                                     std::to_string(needed.size()) +
                                     " experts but its device slots hold " +
                                     std::to_string(pool.live()));
        }
        missing.clear();
        for (const std::int32_t expert : needed) {
            ++stats.routes;
            const std::int32_t slot = layer.slot_of[expert];
            if (slot >= 0) {
                ++stats.hits;
                pool.slots[slot].call = call;
            } else {
                missing.push_back(expert);
            }
        }
        if (missing.empty()) { return; }
        load_missing(index, span, layer.spec.stream);
    }

    // A prompt call's whole layer ahead of its call (ExpertStream::prefetch).
    bool prefetch(std::size_t index, std::size_t keep, cudaStream_t copies, cudaEvent_t after,
                  cudaEvent_t ready) {
        Layer& layer = layers.at(index);
        Pool& pool   = pools.at(layer.pool);
        Layer& kept            = layers.at(keep);
        const bool keeps       = keep != index && kept.pool == layer.pool;
        const std::size_t need = layer.slot_of.size() + (keeps ? kept.slot_of.size() : 0);
        if (layer.fp8 || pool.live() < need) { return false; }
        ++call;
        if (keeps) {
            for (const std::int32_t slot : kept.slot_of) {
                if (slot >= 0) { pool.slots[std::size_t(slot)].call = call; }
            }
            // Its coldest expert, found before, now runs in this call.
            kept.coldest.known = false;
        }
        missing.clear();
        for (std::size_t e = 0; e < layer.slot_of.size(); ++e) {
            ++stats.routes;
            const std::int32_t slot = layer.slot_of[e];
            if (slot >= 0) {
                ++stats.hits;
                pool.slots[std::size_t(slot)].call = call;
            } else {
                missing.push_back(static_cast<std::int32_t>(e));
            }
        }
        layer.coldest.known = false;
        RankBinding bind(device, layer.spec.rank);
        if (!missing.empty()) {
            CUDA_CHECK(cudaStreamWaitEvent(copies, after, 0));
            load_missing(index, SpanCall::Inner, copies);
            // Victim selection can cache an empty candidate for the protected layer.
            // Its slots are eligible again on the next call.
            if (keeps) { kept.coldest.known = false; }
        }
        CUDA_CHECK(cudaEventRecord(ready, copies));
        layer.whole = true;
        return true;
    }

    // The experts of `missing` into slots of layer `index`'s pool, read now and copied on
    // `stream`; then the layer's tables and those of the layers that gave slots go up on their
    // streams.
    void load_missing(std::size_t index, SpanCall span, cudaStream_t stream) {
        Layer& layer = layers.at(index);
        Pool& pool   = pools.at(layer.pool);
        RankBinding bind(device, layer.spec.rank);
        const auto start = std::chrono::steady_clock::now();
        for (const std::int32_t expert : missing) {
            // The size check above leaves a slot the call does not hold for each miss.
            const auto taken = victim(pool, index, span);
            if (!taken) { throw std::logic_error("expert stream: no eligible slot for a miss"); }
            const std::size_t s = *taken;
            Slot& slot          = pool.slots[s];
            leave(slot);
            auto* base = slot_base(pool, s);
            for (int k = 0; k < 3; ++k) {
                const ExpertLocation& location = layer.spec.experts[k][expert];
                std::byte* target              = base + pool.offset[k];
                if (location.pinned != nullptr) {
                    batch_copies.push_back(
                        {target, location.pinned, static_cast<std::size_t>(location.bytes)});
                    if (location.scale_bytes != 0) {
                        if (!location.pinned_scales) {
                            throw std::invalid_argument("expert stream: missing pinned FP8 scales");
                        }
                        batch_copies.push_back({target + location.bytes, location.pinned_scales,
                                                static_cast<std::size_t>(location.scale_bytes)});
                    }
                } else if (!windows.empty()) {
                    // Each run's cover in the rank's window, and its copy out of it. A row-scaled
                    // FP8 expert's scale plane follows its codes in the slot, read the same way.
                    const DirectExpertWindow& window = *windows.at(layer.spec.rank);
                    std::uint64_t at                 = 0;
                    for (const auto& run : location.runs) {
                        if (run.bytes == 0) { continue; }
                        const std::uint64_t window_at = stage_direct(
                            direct_cover(run.offset, run.bytes), layer.spec.rank, stream);
                        const bool mirrored =
                            !mirror_files.empty() && expert_mirror_copy(run.offset) == 1;
                        direct_batch.push_back({run.file + (mirrored ? files.size() : 0),
                                                run.offset, run.bytes, window_at});
                        batch_copies.push_back({target + at,
                                                window.data() + window_at + direct_lead(run.offset),
                                                static_cast<std::size_t>(run.bytes)});
                        at += run.bytes;
                    }
                    std::uint64_t scale_at = location.bytes;
                    for (const auto& run : location.scale_runs) {
                        if (run.bytes == 0) { continue; }
                        const std::uint64_t window_at = stage_direct(
                            direct_cover(run.offset, run.bytes), layer.spec.rank, stream);
                        const bool mirrored =
                            !mirror_files.empty() && expert_mirror_copy(run.offset) == 1;
                        direct_batch.push_back({run.file + (mirrored ? files.size() : 0),
                                                run.offset, run.bytes, window_at});
                        batch_copies.push_back({target + scale_at,
                                                window.data() + window_at + direct_lead(run.offset),
                                                static_cast<std::size_t>(run.bytes)});
                        scale_at += run.bytes;
                    }
                } else {
                    const std::size_t region =
                        static_cast<std::size_t>(location.bytes + location.scale_bytes);
                    std::byte* buffer = stage(region, layer.spec.rank, stream);
                    std::uint64_t at   = 0;
                    if (location.locked != nullptr) {
                        // The locked block holds the codes, and a row-scaled FP8 expert's scales.
                        if (location.scale_bytes != 0 && !location.locked_scales) {
                            throw std::invalid_argument("expert stream: missing locked FP8 scales");
                        }
                        batch_reads.push_back({nullptr, 0, buffer,
                                               static_cast<std::size_t>(location.bytes),
                                               location.locked});
                        if (location.scale_bytes != 0) {
                            batch_reads.push_back(
                                {nullptr, 0, buffer + location.bytes,
                                 static_cast<std::size_t>(location.scale_bytes),
                                 location.locked_scales});
                        }
                    }
                    for (const auto& run : location.runs) {
                        if (run.bytes == 0 || location.locked != nullptr) { continue; }
                        const auto& copies =
                            mirror_files.empty() || expert_mirror_copy(run.offset) == 0
                                ? files
                                : mirror_files;
                        batch_reads.push_back({copies.at(run.file).get(), run.offset, buffer + at,
                                               static_cast<std::size_t>(run.bytes)});
                        at += run.bytes;
                    }
                    // The BF16 scale plane follows the codes in the staging buffer, so the one copy
                    // out of it carries both into the slot.
                    std::uint64_t scale_at = location.bytes;
                    for (const auto& run : location.scale_runs) {
                        if (run.bytes == 0 || location.locked != nullptr) { continue; }
                        const auto& copies =
                            mirror_files.empty() || expert_mirror_copy(run.offset) == 0
                                ? files
                                : mirror_files;
                        batch_reads.push_back({copies.at(run.file).get(), run.offset,
                                               buffer + scale_at,
                                               static_cast<std::size_t>(run.bytes)});
                        scale_at += run.bytes;
                    }
                    batch_copies.push_back({target, buffer, region});
                }
                if (k == 2 && !layer.fp8) {
                    // The GGUF matrix kernel reads past a down row's end into the slot's tail, so a
                    // smaller down's tail is zeroed again. A row-scaled FP8 expert's kernel reads
                    // no further than its scales -- and the bytes past its codes are the scale
                    // plane, which must stay -- so its tail is never read and needs no zeroing.
                    if (slot.down_written > location.bytes) {
                        batch_copies.push_back({target + location.bytes, nullptr,
                                                static_cast<std::size_t>(std::min(
                                                    slot.down_written - location.bytes, kTail))});
                    }
                    slot.down_written = std::max(slot.down_written, location.bytes);
                }
                if (layer.fp8) {
                    const Weight operand = fp8_expert_weight(location, target);
                    std::memcpy(layer.mirror[k].data() + std::size_t(expert) * sizeof(Weight),
                                &operand, sizeof(Weight));
                } else {
                    const void* entry = target;
                    std::memcpy(layer.mirror[k].data() + std::size_t(expert) * sizeof(void*),
                                &entry, sizeof(void*));
                }
                stats.read_bytes += location.bytes + location.scale_bytes;
            }
            slot.layer            = static_cast<std::int32_t>(index);
            slot.expert           = expert;
            slot.call             = call;
            layer.slot_of[expert] = static_cast<std::int32_t>(s);
        }
        flush(stream);
        // This layer's tables, and those of the layers whose experts gave their slots, before any
        // later call reads them (one the misses serve splits by them).
        upload(layer);
        upload_stale();
        stats.read_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    bool admit(std::size_t index, std::int32_t expert, std::span<const unsigned char> in_use,
               Admitted& out) {
        Layer& layer = layers.at(index);
        Pool& pool   = pools.at(layer.pool);
        const std::size_t experts = layer.slot_of.size();
        if (layer.fp8 || expert < 0 || std::size_t(expert) >= experts ||
            layer.slot_of[std::size_t(expert)] >= 0 || in_use.size() < experts ||
            pool.live() == 0) {
            return false;
        }
        // The call's resident experts are protected as prepare() protects a call's; its routes
        // counted before its admissions (observe()).
        ++call;
        for (std::size_t e = 0; e < experts; ++e) {
            if (in_use[e] != 0 && layer.slot_of[e] >= 0) {
                pool.slots[std::size_t(layer.slot_of[e])].call = call;
            }
        }
        layer.coldest.known = false;
        const auto taken = victim(pool, index, SpanCall::None);
        if (!taken) { return false; }
        Slot& slot = pool.slots[*taken];
        out        = Admitted{};
        if (slot.expert >= 0) {
            // The caller patches the victim's device entries (to none) with the expert's.
            out.victim       = slot.expert;
            out.victim_layer = std::size_t(slot.layer);
            forget_entries(layers[std::size_t(slot.layer)], slot.expert);
        }
        auto* base = slot_base(pool, *taken);
        for (int k = 0; k < 3; ++k) {
            std::byte* target = base + pool.offset[k];
            out.slot[std::size_t(k)] = target;
            const void* entry = target;
            std::memcpy(layer.mirror[k].data() + std::size_t(expert) * sizeof(void*), &entry,
                        sizeof(void*));
        }
        const std::uint64_t down = layer.spec.experts[2][std::size_t(expert)].bytes;
        if (slot.down_written > down) {
            out.zero       = base + pool.offset[2] + down;
            out.zero_bytes = std::min(slot.down_written - down, kTail);
        }
        slot.down_written     = std::max(slot.down_written, down);
        slot.layer            = static_cast<std::int32_t>(index);
        slot.expert           = expert;
        slot.call             = call;
        layer.slot_of[std::size_t(expert)] = static_cast<std::int32_t>(*taken);
        return true;
    }

    // A call the misses serve: its routes join the shares, and its distinct experts the counts,
    // as prepare() counts them; `missing` of them the device did not hold.
    void observe(std::size_t index, std::span<const std::int32_t> ids, std::uint32_t missing) {
        Layer& layer = layers.at(index);
        route(layer, ids);
        const auto experts = static_cast<std::int32_t>(layer.slot_of.size());
        needed.clear();
        for (const std::int32_t id : ids) {
            if (id >= 0 && id < experts) { needed.push_back(id); }
        }
        std::sort(needed.begin(), needed.end());
        needed.erase(std::unique(needed.begin(), needed.end()), needed.end());
        const std::uint64_t missed = std::min<std::uint64_t>(missing, needed.size());
        stats.routes += needed.size();
        stats.hits += needed.size() - missed;
        stats.served += missed;
    }

    void revoke(std::size_t index, std::span<const std::int32_t> experts) {
        Layer& layer = layers.at(index);
        Pool& pool   = pools.at(layer.pool);
        for (const std::int32_t expert : experts) {
            if (expert < 0 || std::size_t(expert) >= layer.slot_of.size()) { continue; }
            const std::int32_t s = layer.slot_of[std::size_t(expert)];
            if (s < 0) { continue; }
            leave(pool.slots[std::size_t(s)]);
            pool.slots[std::size_t(s)].call = 0;
            pool.empty.push_back(static_cast<std::uint32_t>(s));
        }
        // The admissions' victims left the mirror while the device tables still name their slots:
        // every layer of the pool goes up again at the next publish(), after the pass still
        // queued (this one's later calls patch theirs).
        for (const std::size_t m : pool.members) { layers[m].stale = true; }
        forget_coldest(pool);
    }
};

ExpertStream::ExpertStream(DeviceContext& device, const std::vector<std::filesystem::path>& files,
                           std::vector<ExpertStreamLayer> layers,
                           std::span<const std::uint64_t> bytes_by_rank, bool grows,
                           const ExpertDiskReads& disk)
    : impl_(std::make_unique<Impl>(device, files, std::move(layers), bytes_by_rank, grows, disk)) {}

ExpertStream::~ExpertStream() = default;

void ExpertStream::prepare(std::size_t layer, std::span<const std::int32_t> ids,
                           SpanCall span) {
    std::lock_guard lock(impl_->mutex);
    impl_->prepare(layer, ids, span);
}

bool ExpertStream::admit(std::size_t layer, std::int32_t expert,
                         std::span<const unsigned char> in_use, Admitted& out) {
    std::lock_guard lock(impl_->mutex);
    return impl_->admit(layer, expert, in_use, out);
}

bool ExpertStream::prefetch(std::size_t layer, std::size_t keep, cudaStream_t copies,
                            cudaEvent_t after, cudaEvent_t ready) {
    std::lock_guard lock(impl_->mutex);
    return impl_->prefetch(layer, keep, copies, after, ready);
}

bool ExpertStream::prefetched(std::size_t layer) const {
    std::lock_guard lock(impl_->mutex);
    return impl_->layers.at(layer).whole;
}

void ExpertStream::learn(std::size_t layer, std::span<const std::int32_t> ids) {
    std::lock_guard lock(impl_->mutex);
    Impl::route(impl_->layers.at(layer), ids);
}

void ExpertStream::revoke(std::size_t layer, std::span<const std::int32_t> experts) {
    std::lock_guard lock(impl_->mutex);
    impl_->revoke(layer, experts);
}

void ExpertStream::observe(std::size_t layer, std::span<const std::int32_t> ids,
                           std::uint32_t missing) {
    std::lock_guard lock(impl_->mutex);
    impl_->observe(layer, ids, missing);
}

void ExpertStream::publish() {
    std::vector<cudaStream_t> queued;
    {
        std::lock_guard lock(impl_->mutex);
        for (const auto& layer : impl_->layers) {
            if (layer.stale &&
                std::find(queued.begin(), queued.end(), layer.spec.stream) == queued.end()) {
                queued.push_back(layer.spec.stream);
            }
        }
    }
    if (queued.empty()) { return; }
    // Outside the lock: the queued passes' calls wait for admissions, which take it.
    for (const cudaStream_t stream : queued) { CUDA_CHECK(ninfer::wait_for_stream(stream)); }
    std::lock_guard lock(impl_->mutex);
    impl_->upload_stale();
}

std::array<void*, 3> ExpertStream::tables(std::size_t layer) const {
    return impl_->layers.at(layer).spec.tables;
}

ExpertStreamStats ExpertStream::stats() const noexcept {
    std::lock_guard lock(impl_->mutex);
    return impl_->stats;
}

ExpertStream::Ranges ExpertStream::storage(std::size_t layer) const {
    std::lock_guard lock(impl_->mutex);
    const auto& pool  = impl_->pools.at(impl_->layers.at(layer).pool);
    const auto range = [](const DeviceBuffer& block) {
        const auto begin = reinterpret_cast<std::uintptr_t>(block.p);
        return std::pair<std::uintptr_t, std::uintptr_t>{begin, begin + block.bytes};
    };
    const auto lent = [&](std::size_t i) {
        if (i >= pool.loans.size()) { return std::pair<std::uintptr_t, std::uintptr_t>{}; }
        const auto begin = reinterpret_cast<std::uintptr_t>(pool.loans[i].base);
        return std::pair<std::uintptr_t, std::uintptr_t>{
            begin, begin + pool.loans[i].count * pool.slot_bytes};
    };
    auto further = range(pool.grown);
    if (pool.elastic) {
        // The whole region: an entry names a slot only while it holds the expert, so the backed
        // part need not be followed as it grows and shrinks.
        const auto begin = reinterpret_cast<std::uintptr_t>(pool.elastic.data());
        further          = {begin, begin + pool.elastic.bytes()};
    }
    return {range(pool.storage), further, lent(0), lent(1)};
}

std::vector<std::uint64_t> ExpertStream::grow(std::span<const std::uint64_t> bytes_by_rank) {
    std::lock_guard lock(impl_->mutex);
    return impl_->grow(bytes_by_rank);
}

std::uint64_t ExpertStream::lend(std::size_t rank, void* base, std::uint64_t bytes) {
    std::lock_guard lock(impl_->mutex);
    return impl_->lend(rank, base, bytes);
}

void ExpertStream::reclaim(std::size_t rank) {
    std::lock_guard lock(impl_->mutex);
    impl_->reclaim(rank);
}

void ExpertStream::give_back(std::size_t rank) {
    std::lock_guard lock(impl_->mutex);
    impl_->give_back(rank);
}

void ExpertStream::make_elastic() {
    std::lock_guard lock(impl_->mutex);
    impl_->make_elastic();
}

std::uint64_t ExpertStream::elastic_bytes(std::size_t rank) const {
    std::lock_guard lock(impl_->mutex);
    std::uint64_t bytes = 0;
    for (const auto& pool : impl_->pools) {
        if (pool.rank == rank) { bytes += pool.elastic.mapped_bytes(); }
    }
    return bytes;
}

std::uint64_t ExpertStream::expand(std::size_t rank, std::uint64_t bytes) {
    std::lock_guard lock(impl_->mutex);
    return impl_->expand(rank, bytes);
}

std::uint64_t ExpertStream::shrink(std::size_t rank, std::uint64_t bytes) {
    std::lock_guard lock(impl_->mutex);
    return impl_->shrink(rank, bytes);
}

std::uint64_t ExpertStream::pool_bytes(std::size_t rank) const {
    std::uint64_t bytes = elastic_bytes(rank);
    std::lock_guard lock(impl_->mutex);
    for (const auto& pool : impl_->pools) {
        if (pool.rank == rank) { bytes += pool.storage.bytes + pool.grown.bytes; }
    }
    return bytes;
}

} // namespace ninfer::models::qwen4_exp
