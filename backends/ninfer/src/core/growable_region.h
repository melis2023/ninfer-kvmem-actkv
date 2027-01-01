#pragma once

#include "core/vmm.h"

#include <cuda.h>
#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <optional>
#include <vector>

namespace ninfer {

// Physical device memory in granules (vmm::granularity) created up front, which growable regions
// map behind their reservations (GrowableRegion::Options::pool): a budget that several regions
// share, so a region that maps from it never asks the device for memory, and a map fails only when
// every granule is in use.
class GranulePool {
public:
    GranulePool(std::size_t granules, int device);
    ~GranulePool();

    GranulePool(const GranulePool&)            = delete;
    GranulePool& operator=(const GranulePool&) = delete;

    [[nodiscard]] int device() const noexcept { return device_; }
    [[nodiscard]] std::size_t granule() const noexcept { return granule_; }
    [[nodiscard]] std::size_t total() const noexcept { return total_; }
    [[nodiscard]] std::size_t available() const noexcept { return free_.size(); }

    // A granule, or zero when every one is in use.
    [[nodiscard]] CUmemGenericAllocationHandle take() noexcept;
    void give(CUmemGenericAllocationHandle handle) noexcept;

private:
    int device_          = 0;
    std::size_t granule_ = 0;
    std::size_t total_   = 0;
    std::vector<CUmemGenericAllocationHandle> free_;
};

// KVMem's Host tier: one budget of pinned-host granules shared by the regions of a pool, so the
// tier's limit is the pool's and not each region's. A spill takes a granule and the region that
// unmap()s or restore()s a host granule gives it back.
class HostGranuleBudget {
public:
    explicit HostGranuleBudget(std::size_t total = 0) noexcept : total_(total) {}

    HostGranuleBudget(const HostGranuleBudget&)            = delete;
    HostGranuleBudget& operator=(const HostGranuleBudget&) = delete;

    void set_total(std::size_t total) noexcept { total_ = total; }
    [[nodiscard]] std::size_t total() const noexcept { return total_; }
    [[nodiscard]] std::size_t used() const noexcept { return used_; }
    [[nodiscard]] std::size_t available() const noexcept { return used_ < total_ ? total_ - used_ : 0; }

    [[nodiscard]] bool take() noexcept {
        if (used_ >= total_) { return false; }
        ++used_;
        return true;
    }
    void give() noexcept {
        if (used_ != 0) { --used_; }
    }

private:
    std::size_t total_ = 0;
    std::size_t used_  = 0;
};

// Device memory at addresses fixed for the region's lifetime whose physical backing follows what
// its owner uses: whole granules map and unmap anywhere inside the reservation when the owner asks,
// so a cache sized for a whole context costs only the granules its positions have reached, and an
// elastic cache gives granules back. Tensors, tables and captured CUDA Graphs keep addresses inside
// it; work may touch mapped bytes only, and the owner drains every stream that addresses granules
// before it unmaps them. Freshly mapped bytes are undefined.
class GrowableRegion {
public:
    struct Options {
        int device = 0;
        std::vector<int> peers; // further devices granted direct access
        // Where the granules come from: the device, or a pool on the same device that outlives
        // the region, whose granules return to it when unmapped.
        GranulePool* pool = nullptr;
        // KVMem's Host tier: the shared host-granule budget the region's spills draw from (none:
        // set_host_granule_limit() bounds this region alone).
        HostGranuleBudget* host = nullptr;
        // Back every mapped granule with pinned Host NUMA memory from the outset. Intended for
        // long-lived KV arrays that are explicitly staged into device memory before attention.
        bool host_vmm = false;
        // The size of a granule, a multiple of the device's: larger ones map faster, but come from
        // the device and go back to it, past any exchange. 0 is the device's own.
        std::size_t granule = 0;
    };

    GrowableRegion() noexcept = default;
    GrowableRegion(std::size_t bytes, Options options);
    ~GrowableRegion();

    GrowableRegion(const GrowableRegion&)            = delete;
    GrowableRegion& operator=(const GrowableRegion&) = delete;
    GrowableRegion(GrowableRegion&& other) noexcept;
    GrowableRegion& operator=(GrowableRegion&& other) noexcept;

    [[nodiscard]] void* data() const noexcept { return reinterpret_cast<void*>(base_); }
    [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] std::size_t granule() const noexcept { return granule_; }
    [[nodiscard]] int device() const noexcept { return options_.device; }
    [[nodiscard]] std::size_t mapped_bytes() const noexcept { return mapped_ * granule_; }
    [[nodiscard]] explicit operator bool() const noexcept { return base_ != 0; }

    // Maps every granule [offset, offset + bytes) touches that is not mapped yet, and with a stream
    // zeroes them on it. False when the device cannot supply them: the granules this call mapped
    // are unmapped again, so the region is as it was. Other driver failures throw.
    [[nodiscard]] bool map(std::size_t offset, std::size_t bytes, cudaStream_t zero = nullptr);
    // Unmaps the mapped granules that lie wholly inside [offset, offset + bytes).
    void unmap(std::size_t offset, std::size_t bytes);
    // Whether every granule [offset, offset + bytes) touches is mapped.
    [[nodiscard]] bool mapped(std::size_t offset, std::size_t bytes) const noexcept;
    // Bytes of the granules [offset, offset + bytes) touches that are not mapped.
    [[nodiscard]] std::size_t unmapped_bytes(std::size_t offset, std::size_t bytes) const noexcept;

    // Host tier: at most `count` mapped granules may live in pinned host memory, read and written
    // in place across the bus (KVMem's Host tier). Zero (default) keeps every granule on the
    // device. A spilled granule keeps its address, so kernels need no change.
    // The limit of this region alone; ignored when the region draws from a shared HostGranuleBudget.
    void set_host_granule_limit(std::size_t count) noexcept { host_limit_ = count; }
    [[nodiscard]] std::size_t host_granules() const noexcept { return host_count_; }
    [[nodiscard]] std::size_t host_granule_limit() const noexcept {
        return host_budget_ != nullptr ? host_budget_->total() : host_limit_;
    }
    [[nodiscard]] bool host_vmm() const noexcept { return options_.host_vmm; }
    [[nodiscard]] bool mapped_granule(std::size_t index) const noexcept {
        return index < handles_.size() && handles_[index] != 0;
    }
    [[nodiscard]] bool host_granule(std::size_t index) const noexcept {
        return index < on_host_.size() && on_host_[index];
    }
    // Moves granule `index` to pinned host memory (false at the limit, or when it is not mapped).
    // `stream` must be drained of every work that addresses the granule.
    [[nodiscard]] bool spill_granule(std::size_t index, cudaStream_t stream);
    // Moves it back to device memory; false when no device granule can be supplied.
    [[nodiscard]] bool restore_granule(std::size_t index, cudaStream_t stream);
    // Spills the lowest mapped device granule to host memory (the oldest rows of a FIFO cache);
    // the index, or nothing when the limit is reached or nothing is left to spill.
    [[nodiscard]] std::optional<std::size_t> spill_lowest(cudaStream_t stream);

    // Model suspend: every granule goes back to the device (or its pool), then the same granules
    // map again. restore_backing throws (leaving nothing mapped) when they cannot be supplied.
    void release_backing();
    void restore_backing();

private:
    void reset() noexcept;
    bool map_granule(std::size_t index, cudaStream_t stream);
    void unmap_granule(std::size_t index) noexcept;

    CUdeviceptr base_    = 0;
    std::size_t bytes_   = 0;
    std::size_t granule_ = 0;
    std::size_t mapped_  = 0;
    Options options_{};
    std::vector<int> access_; // owner first, then peers
    std::vector<CUmemGenericAllocationHandle> handles_;
    std::vector<bool> wanted_; // the granules restore_backing maps again
    std::vector<bool> on_host_; // the granules spilled to pinned host memory
    std::size_t host_limit_ = 0;
    std::size_t host_count_ = 0;
    HostGranuleBudget* host_budget_ = nullptr;
    bool released_ = false;
};

} // namespace ninfer
