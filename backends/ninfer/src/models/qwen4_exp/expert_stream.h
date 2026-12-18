#pragma once

// Disk-resident experts stay in the artifact files. Before a layer runs, prepare() fills
// device slots for all its routed experts and updates the layer's pointer tables on its stream.
// Parallel reads use the OS page cache and a page-locked staging ring for buffered I/O.
//
// A call protects the slots it needs. It takes empty slots first, then those of the experts with
// the smallest share of their layers' routes, averaged over the layers' calls. A prompt span runs
// the layers one after another and routes to nearly every expert of each, an order in which any
// recency rule evicts the next layers' experts for the current layer's. So in a span the layers
// that already ran give their experts first. Each device shares a pool sized for its widest
// expert. A wider own_pool layer can have separate slots if the budget also covers the
// widest call of the other layers.
//
// An elastic stream (make_elastic) takes its further slots from a growable region: the device
// memory that the sequences' context has not reached holds experts (expand) and goes back to the
// context as it grows (shrink).

#include "core/device.h"
#include "core/expert_disk.h"
#include "models/qwen4_exp/model.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace ninfer::models::qwen4_exp {

struct ExpertStreamLayer {
    std::size_t rank    = 0;
    cudaStream_t stream = nullptr;
    // Gate, up and down: every expert's location, and the device table the kernels read.
    std::array<std::span<const ExpertLocation>, 3> experts;
    std::array<void*, 3> tables{};
    // The most experts one call routes to, 0 for every expert of the layer.
    std::size_t widest_call = 0;
    // The MTP block, whose experts may be stored wider than the text layers': with slots of their
    // own, the text layers' slots are not sized for them.
    bool own_pool = false;
};

// Where a call of prepare() stands: outside the prompt spans, or one of its layer's calls in a
// span, or the last of them.
enum class SpanCall : std::uint8_t { None, Inner, Last };

struct ExpertStreamStats {
    std::uint64_t routes     = 0; // distinct (call, expert) needs
    std::uint64_t hits       = 0; // of them, already resident
    std::uint64_t read_bytes = 0;
    std::uint32_t slots      = 0;
    double read_seconds      = 0.0;
};

class ExpertStream {
public:
    // With `grows` (the Engine) the pools are laid out as `bytes_by_rank` lays them, but
    // start at half of it, or at the widest call of their layers if that is more; grow() or
    // expand() adds to them once startup is done. A budget short of that call is
    // DeviceMemoryExhausted. `disk`: a drive mirror whose copies the reads of odd stripes go to,
    // and the direct path (core/expert_disk.h).
    ExpertStream(DeviceContext& device, const std::vector<std::filesystem::path>& files,
                 std::vector<ExpertStreamLayer> layers,
                 std::span<const std::uint64_t> bytes_by_rank, bool grows = false,
                 const ExpertDiskReads& disk = {});
    ~ExpertStream();
    ExpertStream(const ExpertStream&)            = delete;
    ExpertStream& operator=(const ExpertStream&) = delete;

    // Makes every expert in `ids` resident for `layer` and its tables point at them, on the
    // layer's stream. Returns once the copies are queued; the staging ring is reused only after
    // the copies that read it finish. Once every slot holds an expert, a miss takes that of the
    // expert with the smallest share of its layer's latest routes; in a span, first one of a layer
    // the span has passed.
    void prepare(std::size_t layer, std::span<const std::int32_t> ids, SpanCall span);
    [[nodiscard]] ExpertStreamStats stats() const noexcept;
    // The device memory of `layer`'s slots: its pool's own block, grow's or the elastic one, and
    // the lent one (empty until then).
    using Ranges = std::array<std::pair<std::uintptr_t, std::uintptr_t>, 3>;
    [[nodiscard]] Ranges storage(std::size_t layer) const;
    // Once startup's allocations are done: more empty slots for the pool of each rank that the
    // budget sizes (not a layer's own slots, which hold its widest call), from `bytes_by_rank`,
    // taken before any slot that holds an expert. Returns the bytes each rank gave. At most once.
    std::vector<std::uint64_t> grow(std::span<const std::uint64_t> bytes_by_rank);
    // Instead of grow: the pool of each rank that the budget sizes reserves addresses for every
    // expert its slots lack, which expand backs and shrink unbacks in whole granules. Needs CUDA
    // virtual memory management on every rank's device.
    void make_elastic();
    // The bytes of `rank`'s elastic slots backed now.
    [[nodiscard]] std::uint64_t elastic_bytes(std::size_t rank) const;
    // Between passes: up to `bytes` more of `rank`'s memory become empty slots. Returns the bytes
    // backed.
    std::uint64_t expand(std::size_t rank, std::uint64_t bytes);
    // Between passes, once the rank's streams are done with the slots: at least `bytes` of its
    // elastic slots leave with their experts, or all of them. Returns the bytes unbacked.
    std::uint64_t shrink(std::size_t rank, std::uint64_t bytes);
    // Once, for an elastic stream before its first expand: `bytes` at `base`, which the rank's
    // layers use on their stream only while a prompt span runs, become slots of the pool that
    // grow() or expand() adds to. Returns the bytes they take. The stream holds them until
    // reclaim(), which forgets their experts; give_back() returns them empty, to be taken after the
    // pool's other empty slots. Both are no-ops when they change nothing.
    std::uint64_t lend(std::size_t rank, void* base, std::uint64_t bytes);
    void reclaim(std::size_t rank);
    void give_back(std::size_t rank);
    // The device memory the pools of `rank` own, the lent slots not included.
    [[nodiscard]] std::uint64_t pool_bytes(std::size_t rank) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::qwen4_exp
