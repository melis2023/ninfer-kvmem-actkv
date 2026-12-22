#pragma once

#include "artifact/schema.h"
#include "artifact/selection.h"
#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/host_pages.h"
#include "core/device.h"
#include "core/evictable_weight_pool.h"
#include "core/pinned_memory.h"
#include "core/vmm.h"
#include "core/weight_view.h"
#include "ninfer/startup.h"

#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::artifact {

class Reader;

// A device's weights need more than its free memory. The device's memory runs short, so an Engine
// that chose a drafter or a resident Vision tower by itself loads again without it
// (Engine::Impl::construct).
class DeviceWeightShortage : public DeviceMemoryExhausted {
public:
    using DeviceMemoryExhausted::DeviceMemoryExhausted;
};

struct DevicePlacement {
    ObjectHandle object;
    std::uint64_t offset    = 0;
    std::uint64_t bytes     = 0;
    std::uint64_t alignment = 256;
    // Set when the stored row-split Q8 object is requantized at load: `bytes` is then the target
    // encoding's size and the device parent carries the target geometry (see artifact/transcode.h).
    std::optional<QType> transcode;
    // Which pipeline rank's device arena holds the object; `offset` is relative to that arena.
    // Rank 0 is the primary device, and is the only rank a single-device load ever uses.
    std::size_t rank = 0;
    // Zero bytes reserved right after the object (Binder::device_tail), written by every upload.
    std::uint64_t tail = 0;
    // Set when the row-split object is permuted into the panel layout after every upload
    // (Binder::panel_device); the device parent then carries QuantLayout::RowSplitPanel.
    bool panel = false;
    // Set for a piece of a stored object (Binder::select_device): `object` is then a handle past
    // the artifact's objects, and the bytes are `selection` of `source`.
    std::optional<ObjectHandle> source;
    std::optional<ObjectSelection> selection;
};

// Offset inside the one page-locked Host block (Residency::Pinned), or inside the mapped Host
// block (Residency::Mapped).
struct PinnedPlacement {
    ObjectHandle object;
    std::uint64_t offset    = 0;
    std::uint64_t bytes     = 0;
    std::uint64_t alignment = 256;
    // Residency::PinnedOrFiles: the object may stay in the artifact's files. Such placements
    // follow every other one in the pinned block.
    bool files_fallback = false;
};

// A run of a Residency::PinnedOrFiles object's stored bytes (an expert's rows of its layer's bank,
// say) that the pinned block can hold without the rest of the object.
struct PinnedPiece {
    ObjectHandle object;
    std::uint64_t begin = 0; // in the object's stored bytes
    std::uint64_t bytes = 0;
};

struct HostPlacement {
    ObjectHandle object;
    // Already-read resources move into final storage without invalidating their byte views.
    std::vector<std::byte> data;
    bool registered = false;
};

struct MaterializationPlan {
    const Reader* source            = nullptr;
    std::size_t object_count        = 0;
    // Pieces of stored objects, handles [object_count, object_count + selected_count).
    std::size_t selected_count      = 0;
    std::uint64_t prior_read_bytes  = 0;
    std::uint64_t owned_value_bytes = 0;
    // One device arena per pipeline rank. Entry 0 is the primary device and always exists, so a
    // single-device plan has exactly one entry and rank 0 owns every device object.
    std::vector<std::uint64_t> device_capacity_by_rank{0};
    // Evict-ranked objects occupy [evictable_tail_offset, device_capacity(0)) on rank 0; the offset
    // is aligned as Binder::finish was asked. Both are zero without ranked objects. The evictable
    // tail is a rank-0 feature: an offloaded rank holds nothing a Vision window may borrow.
    std::uint64_t evictable_tail_offset = 0;
    std::uint64_t evictable_tail_bytes  = 0;
    std::uint64_t pinned_capacity_bytes = 0;
    std::uint64_t mapped_capacity_bytes = 0;
    std::vector<DevicePlacement> device_objects;
    std::vector<PinnedPlacement> pinned_objects;
    std::vector<PinnedPlacement> mapped_objects;
    std::vector<HostPlacement> host_objects;
    // What the pinned block takes when it cannot hold every Residency::PinnedOrFiles object:
    // these pieces of them, the first ones first, in place of whole objects. Empty: whole objects
    // in their own order.
    std::vector<PinnedPiece> pinned_pieces;

    [[nodiscard]] std::size_t device_rank_count() const noexcept {
        return device_capacity_by_rank.empty() ? 1 : device_capacity_by_rank.size();
    }

    [[nodiscard]] std::uint64_t device_capacity(std::size_t rank = 0) const noexcept {
        return rank < device_capacity_by_rank.size() ? device_capacity_by_rank[rank] : 0;
    }
};

// Kept free of the GPU's shared memory segment for what startup pins after the weights, where the
// platform reports what that segment can still lock (pinnable_host_memory_bytes).
inline constexpr std::uint64_t kPinnedHeadroomBytes = 4ULL << 30;

// Kept free of the host's available memory by the locked block of host experts the pinned block
// does not hold (MaterializeOptions::locked_after_bytes), for what startup and requests allocate
// after the weights.
inline constexpr std::uint64_t kLockedHeadroomBytes = 4ULL << 30;

// What ended the pinned block of Residency::PinnedOrFiles objects.
enum class PinnedBlockEnd : std::uint8_t {
    Complete,  // it holds every such object, or there is none
    Cap,       // MaterializeOptions::files_after_bytes
    Available, // the host's available memory, MaterializationStats::pinned_block_limit_bytes
    Pinnable,  // the registration allowance per adapter, pinned_block_limit_bytes,
               // less kPinnedHeadroomBytes
    Refused,   // the host refused to pin the next part, and up to kPinnedHeadroomBytes of the
               // parts before it went back
};

struct MaterializationStats {
    std::uint64_t file_bytes = 0; // Declared container file set, including framing.
    std::uint64_t read_bytes = 0; // Actual payload reads, including direct-I/O alignment.
    std::uint64_t h2d_bytes  = 0;
    std::uint64_t device_capacity_bytes = 0; // primary device (rank 0)
    // The weight arena of every rank, the primary device's first; one entry on one device.
    std::vector<std::uint64_t> device_capacity_by_rank;
    // The weight arena of `rank`.
    [[nodiscard]] std::uint64_t device_bytes(std::size_t rank) const noexcept {
        return rank < device_capacity_by_rank.size() ? device_capacity_by_rank[rank]
                                                     : (rank == 0 ? device_capacity_bytes : 0);
    }
    std::uint64_t retained_host_bytes   = 0;
    std::uint64_t owned_value_bytes     = 0;
    std::uint64_t pinned_bytes          = 0; // pinned and mapped blocks plus registered Host objects
    // Payload admitted under files_after_bytes. Excludes required pins, mappings and padding.
    std::uint64_t pinned_or_files_bytes = 0;
    std::uint64_t mapped_bytes          = 0; // the mapped block alone
    std::uint64_t peak_staging_bytes    = 0;
    std::size_t device_object_count     = 0;
    std::size_t pinned_object_count     = 0;
    // Residency::PinnedOrFiles objects the pinned block does not hold, which stay in the files.
    std::uint64_t files_bytes           = 0;
    std::size_t files_object_count      = 0;
    // Of files_bytes, those the locked block holds in host memory, and whether the host refused to
    // lock its pages, which it may then page out.
    std::uint64_t locked_bytes          = 0;
    bool locked_pageable                = false;
    PinnedBlockEnd pinned_block_end     = PinnedBlockEnd::Complete;
    std::uint64_t pinned_block_limit_bytes = 0; // the memory figure that ended it, if any
    std::size_t mapped_object_count     = 0;
    std::size_t host_object_count       = 0;
    double upload_seconds               = 0;
};

struct MaterializeOptions {
    // Device arenas at fixed addresses whose physical memory a model suspend can release; the
    // device objects are then uploaded again from `retained_reader` when the model resumes. The
    // reader keeps the artifact's files open, so the bytes it restores are the ones it loaded even
    // if a path is replaced meanwhile.
    bool suspendable = false;
    std::shared_ptr<const Reader> retained_reader;
    // At most this many bytes of Residency::PinnedOrFiles objects are pinned; the rest stay in the
    // artifact's files (--expert-host-mib). It replaces the estimate of what the GPU's shared memory
    // segment can still lock: the host's available memory and its first refusal still end the
    // block. Unset: as many as the host can pin, within that estimate less kPinnedHeadroomBytes.
    std::optional<std::uint64_t> files_after_bytes;
    // Of the Residency::PinnedOrFiles objects (or MaterializationPlan::pinned_pieces) the pinned
    // block leaves, the next ones in the same order are read into a block of ordinary pages, locked
    // in physical memory where the host allows (MaterializedArtifact::locked_bytes), while they fit
    // this many bytes (--expert-locked-mib) and the host's available memory beyond the pinned block
    // less kLockedHeadroomBytes; readers copy them from there instead of the artifact's files.
    // Unset: within that memory alone. 0: none.
    std::optional<std::uint64_t> locked_after_bytes;
    // Appended to the refusal when a device's weights need more than its free memory: what the
    // caller's options could keep off that device (its routed experts, for example).
    std::string device_shortage_hint;
};

class MaterializedArtifact {
public:
    MaterializedArtifact()                                           = default;
    ~MaterializedArtifact()                                          = default;
    MaterializedArtifact(MaterializedArtifact&&) noexcept            = default;
    MaterializedArtifact& operator=(MaterializedArtifact&&) noexcept = default;
    MaterializedArtifact(const MaterializedArtifact&)                = delete;
    MaterializedArtifact& operator=(const MaterializedArtifact&)     = delete;

    [[nodiscard]] const WeightParent& device_parent(ObjectHandle handle) const;
    [[nodiscard]] const WeightParent& host_parent(ObjectHandle handle) const;
    [[nodiscard]] std::span<const std::byte> host_bytes(ObjectHandle handle) const;
    [[nodiscard]] bool has_device(ObjectHandle handle) const noexcept;
    [[nodiscard]] const WeightParent& pinned_parent(ObjectHandle handle) const;
    // Whether the pinned block holds the object (a Residency::PinnedOrFiles object may stay in the
    // artifact's files).
    [[nodiscard]] bool pinned(ObjectHandle handle) const noexcept;
    // Where the pinned block holds `bytes` of the object's stored bytes from `begin` on, in the whole
    // object or in one of MaterializationPlan::pinned_pieces; null when it does not hold them.
    [[nodiscard]] const std::byte* pinned_bytes(ObjectHandle handle, std::uint64_t begin,
                                                std::uint64_t bytes) const noexcept;
    [[nodiscard]] std::span<const std::byte> pinned_block() const noexcept;
    // Where the locked block holds `bytes` of the object's stored bytes from `begin` on: ordinary
    // host memory, which the CPU reads in place and copies to pinned memory for a device; null when
    // it does not hold them.
    [[nodiscard]] const std::byte* locked_bytes(ObjectHandle handle, std::uint64_t begin,
                                                std::uint64_t bytes) const noexcept;
    // Device address for a subrange within a single registration of the pinned host block.
    // nullptr means the input is not in that block; crossing registration boundaries is rejected.
    [[nodiscard]] const void* pinned_device_alias(const void* data, std::size_t bytes) const;
    // Where the registration of the pinned host block that holds `data` begins; nullptr outside it.
    // One copy may read across neighbours of one registration.
    [[nodiscard]] const std::byte* pinned_registration(const void* data) const;
    // A Residency::Mapped object: its data addresses the primary device's mapping of the mapped
    // Host block, which only device code may dereference.
    [[nodiscard]] const WeightParent& mapped_parent(ObjectHandle handle) const;
    // Present when the device backing was supplied by an eviction pool.
    [[nodiscard]] EvictableWeightPool* weight_pool() const noexcept { return pool_.get(); }

    [[nodiscard]] const MaterializationStats& stats() const noexcept { return stats_; }

    // Model suspend. Only a suspendable materialization supports these.
    [[nodiscard]] bool suspendable() const noexcept;
    [[nodiscard]] bool device_backed() const noexcept;
    // Device bytes the release gives back: every rank's reserved weight arena.
    [[nodiscard]] std::uint64_t device_backing_bytes() const noexcept;
    struct RankArena {
        std::size_t rank = 0;
        DeviceSpan span;
    };
    // Every rank's weight arena, the bytes a host copy of the weights would hold.
    [[nodiscard]] std::vector<RankArena> device_arenas() const;
    // Releases the physical memory behind every rank's weight arena; the caller has drained every
    // stream that reads the weights.
    void release_device_backing();
    // Maps fresh memory at the same addresses; the bytes are undefined until uploaded. A failure
    // leaves the arenas released, so the call may be retried.
    void restore_device_backing(DeviceContext& device);
    // Uploads every device object again from the retained artifact, through the same direct-I/O
    // staging the load used.
    MaterializationStats upload_device_objects_again(DeviceContext& device);

private:
    friend MaterializedArtifact materialize(const Reader&, MaterializationPlan&&, DeviceContext&,
                                            const StartupObserver*,
                                            std::unique_ptr<EvictableWeightPool>,
                                            const MaterializeOptions&);

    [[nodiscard]] std::vector<std::byte*> arena_bases() const;

    struct ObjectStorage {
        std::optional<WeightParent> device;
        std::optional<WeightParent> pinned;
        std::optional<WeightParent> mapped;
        std::optional<WeightParent> host;
        std::vector<std::byte> host_data;
        // Unregister before freeing host_data. Moving ObjectStorage keeps the vector's address.
        std::unique_ptr<HostMemoryRegistration> registration;
    };

    // The pool owns the physical memory behind a pool-backed arena; destroy the arena first.
    std::unique_ptr<EvictableWeightPool> pool_;
    // Suspendable materializations: the fixed-address memory behind each rank's arena (rank 0's is
    // the pool's when there is one), the reader the weights are restored from and where each device
    // object goes. Declared before the arenas, which only view this memory.
    std::vector<VmmRegion> regions_;
    std::shared_ptr<const Reader> reader_;
    std::vector<DevicePlacement> device_placements_;
    std::uint64_t device_payload_ = 0;
    // One arena per pipeline rank, allocated on that rank's device. Index 0 is the primary device;
    // a single-device load holds exactly one entry, which is the only one an offload-free model
    // ever touches.
    std::vector<std::unique_ptr<DeviceArena>> arenas_;
    std::unique_ptr<HostPages> pinned_;
    struct HeldPiece {
        PinnedPiece piece;
        const std::byte* data = nullptr;
    };
    std::vector<HeldPiece> held_pieces_; // by object, then by begin
    std::unique_ptr<HostPages> locked_;
    std::vector<HeldPiece> locked_pieces_; // by object, then by begin
    // The piece of `pieces` (by object, then by begin) that holds the range; null without one.
    [[nodiscard]] static const std::byte* held_at(const std::vector<HeldPiece>& pieces,
                                                  ObjectHandle handle, std::uint64_t begin,
                                                  std::uint64_t bytes) noexcept;
    // Never released by a model suspend: a captured graph keeps reading it at the same address.
    std::unique_ptr<HostPages> mapped_;
    std::vector<ObjectStorage> objects_;
    MaterializationStats stats_;
};

// `backing`, when given, supplies the device arena (its arena must cover the plan) and is owned by
// the result. Its window mirror is captured later by the owner, once the window is known.
[[nodiscard]] MaterializedArtifact
materialize(const Reader& reader, MaterializationPlan&& plan, DeviceContext& device,
            const StartupObserver* startup_observer      = nullptr,
            std::unique_ptr<EvictableWeightPool> backing = nullptr,
            const MaterializeOptions& options           = {});

} // namespace ninfer::artifact
