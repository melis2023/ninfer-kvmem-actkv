#include "core/growable_region.h"

#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/pinned_memory.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer {

GranulePool::GranulePool(std::size_t granules, int device) : device_(device) {
    granule_ = vmm::granularity(device);
    if (granule_ == 0) {
        throw std::invalid_argument("a granule pool requires CUDA virtual memory management on "
                                    "device " + std::to_string(device));
    }
    vmm::ensure_driver_initialized();
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = device;
    free_.reserve(granules);
    try {
        for (std::size_t i = 0; i < granules; ++i) {
            CUmemGenericAllocationHandle handle{};
            vmm::check_device_allocation(cuMemCreate(&handle, granule_, &prop, 0),
                                         "cuMemCreate(granule pool)");
            free_.push_back(handle);
        }
    } catch (...) {
        for (const auto handle : free_) { (void)cuMemRelease(handle); }
        throw;
    }
    total_ = granules;
}

GranulePool::~GranulePool() {
    // Every region that maps from the pool has given its granules back.
    for (const auto handle : free_) { (void)cuMemRelease(handle); }
}

CUmemGenericAllocationHandle GranulePool::take() noexcept {
    if (free_.empty()) { return 0; }
    const auto handle = free_.back();
    free_.pop_back();
    return handle;
}

void GranulePool::give(CUmemGenericAllocationHandle handle) noexcept { free_.push_back(handle); }

GrowableRegion::GrowableRegion(std::size_t bytes, Options options) : options_(std::move(options)) {
    if (bytes == 0) { throw std::invalid_argument("a growable region must not be empty"); }
    granule_ = vmm::granularity(options_.device);
    if (granule_ == 0) {
        throw std::invalid_argument("a growable region requires CUDA virtual memory management "
                                    "on device " + std::to_string(options_.device));
    }
    if (options_.granule != 0) {
        if (options_.granule % granule_ != 0) {
            throw std::invalid_argument("a growable region's granule splits a device granule");
        }
        granule_ = options_.granule;
    }
    if (options_.pool != nullptr &&
        (options_.pool->device() != options_.device || options_.pool->granule() != granule_)) {
        throw std::invalid_argument("a growable region maps from a pool of another device");
    }
    if (options_.host_vmm) {
        const std::size_t host_granule = vmm::host_granularity(options_.device);
        if (options_.pool != nullptr || host_granule == 0 || granule_ % host_granule != 0) {
            throw std::invalid_argument(
                "a Host-VMM growable region requires mappable pinned Host memory and no device pool");
        }
    }
    bytes_ = (bytes + granule_ - 1) / granule_ * granule_;
    access_.push_back(options_.device);
    for (const int peer : options_.peers) {
        if (std::find(access_.begin(), access_.end(), peer) == access_.end()) {
            access_.push_back(peer);
        }
    }
    vmm::ensure_driver_initialized();
    NINFER_CU_CHECK(cuMemAddressReserve(&base_, bytes_, granule_, 0, 0));
    handles_.assign(bytes_ / granule_, 0);
    wanted_.assign(bytes_ / granule_, false);
    on_host_.assign(bytes_ / granule_, false);
    host_budget_ = options_.host;
}

GrowableRegion::~GrowableRegion() { reset(); }

GrowableRegion::GrowableRegion(GrowableRegion&& other) noexcept
    : base_(std::exchange(other.base_, 0)), bytes_(std::exchange(other.bytes_, 0)),
      granule_(std::exchange(other.granule_, 0)), mapped_(std::exchange(other.mapped_, 0)),
      options_(std::move(other.options_)), access_(std::move(other.access_)),
      handles_(std::move(other.handles_)), wanted_(std::move(other.wanted_)),
      on_host_(std::move(other.on_host_)), host_limit_(std::exchange(other.host_limit_, 0)),
      host_count_(std::exchange(other.host_count_, 0)),
      host_budget_(std::exchange(other.host_budget_, nullptr)),
      released_(std::exchange(other.released_, false)) {}

GrowableRegion& GrowableRegion::operator=(GrowableRegion&& other) noexcept {
    if (this != &other) {
        reset();
        base_     = std::exchange(other.base_, 0);
        bytes_    = std::exchange(other.bytes_, 0);
        granule_  = std::exchange(other.granule_, 0);
        mapped_   = std::exchange(other.mapped_, 0);
        options_  = std::move(other.options_);
        access_   = std::move(other.access_);
        handles_  = std::move(other.handles_);
        wanted_   = std::move(other.wanted_);
        on_host_  = std::move(other.on_host_);
        host_limit_ = std::exchange(other.host_limit_, 0);
        host_count_ = std::exchange(other.host_count_, 0);
        host_budget_ = std::exchange(other.host_budget_, nullptr);
        released_ = std::exchange(other.released_, false);
    }
    return *this;
}

void GrowableRegion::reset() noexcept {
    if (base_ == 0) { return; }
    for (std::size_t index = 0; index < handles_.size(); ++index) { unmap_granule(index); }
    (void)cuMemAddressFree(base_, bytes_);
    base_ = 0;
}

bool GrowableRegion::map_granule(std::size_t index, cudaStream_t stream) {
    if (handles_[index] != 0) { return true; }
    if (options_.host_vmm) {
        const CUmemGenericAllocationHandle handle = vmm::create_host(granule_);
        try {
            vmm::map(base_ + index * granule_, granule_, handle, access_);
        } catch (...) {
            (void)cuMemRelease(handle);
            throw;
        }
        handles_[index] = handle;
        on_host_[index] = true;
        ++host_count_;
        ++mapped_;
        return true;
    }
    if (options_.pool != nullptr) {
        auto handle = options_.pool->take();
        const bool host_room = host_budget_ != nullptr ? host_budget_->available() != 0
                                                       : host_count_ < host_limit_;
        if (handle == 0 && host_room) {
            // The device pool is spent: the oldest mapped granule moves to pinned host memory,
            // keeping its address, and its device granule funds this one.
            if (spill_lowest(stream)) { handle = options_.pool->take(); }
        }
        if (handle == 0) { return false; }
        try {
            vmm::map(base_ + index * granule_, granule_, handle, access_);
        } catch (...) {
            options_.pool->give(handle);
            throw;
        }
        handles_[index] = handle;
        ++mapped_;
        return true;
    }
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = options_.device;
    CUmemGenericAllocationHandle handle{};
    if (options_.granule != 0) {
        try {
            handle = vmm::create(granule_, options_.device);
        } catch (const DeviceMemoryExhausted&) { return false; }
    } else {
        const CUresult created = cuMemCreate(&handle, granule_, &prop, 0);
        if (created == CUDA_ERROR_OUT_OF_MEMORY) { return false; }
        NINFER_CU_CHECK(created);
    }
    try {
        vmm::map(base_ + index * granule_, granule_, handle, access_);
    } catch (...) {
        (void)cuMemRelease(handle);
        throw;
    }
    handles_[index] = handle;
    ++mapped_;
    return true;
}

void GrowableRegion::unmap_granule(std::size_t index) noexcept {
    if (handles_[index] == 0) { return; }
    (void)vmm::unmap(base_ + index * granule_, granule_);
    if (on_host_[index]) {
        (void)cuMemRelease(handles_[index]);
        on_host_[index] = false;
        --host_count_;
        if (host_budget_ != nullptr) { host_budget_->give(); }
    } else if (options_.pool != nullptr) {
        options_.pool->give(handles_[index]);
    } else {
        (void)cuMemRelease(handles_[index]);
    }
    handles_[index] = 0;
    --mapped_;
}

namespace {
void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("growable region: ") + what + ": " +
                                 cudaGetErrorString(status));
    }
}
} // namespace

bool GrowableRegion::spill_granule(std::size_t index, cudaStream_t stream) {
    if (index >= handles_.size() || handles_[index] == 0 || on_host_[index]) { return false; }
    if (host_budget_ != nullptr) {
        if (!host_budget_->take()) { return false; }
    } else if (host_count_ >= host_limit_) {
        return false;
    }
    try {
        // Stage the bytes, swap the mapping for pinned host memory and copy them back: the address
        // stays the same, so kernels read and write it across the bus in place.
        PinnedHostBuffer staging(granule_);
        check_cuda(cudaMemcpyAsync(staging.data(), reinterpret_cast<void*>(base_ + index * granule_),
                                  granule_, cudaMemcpyDeviceToHost, stream), "spill read");
        check_cuda(cudaStreamSynchronize(stream), "spill read");
        const CUmemGenericAllocationHandle device_handle = handles_[index];
        NINFER_CU_CHECK(vmm::unmap(base_ + index * granule_, granule_));
        const CUmemGenericAllocationHandle host_handle = vmm::create_host(granule_);
        vmm::map(base_ + index * granule_, granule_, host_handle, access_);
        check_cuda(cudaMemcpyAsync(reinterpret_cast<void*>(base_ + index * granule_), staging.data(),
                                  granule_, cudaMemcpyHostToDevice, stream), "spill write");
        check_cuda(cudaStreamSynchronize(stream), "spill write");
        if (options_.pool != nullptr) {
            options_.pool->give(device_handle);
        } else {
            (void)cuMemRelease(device_handle);
        }
        handles_[index] = host_handle;
        on_host_[index] = true;
        ++host_count_;
        return true;
    } catch (...) {
        if (host_budget_ != nullptr) { host_budget_->give(); }
        throw;
    }
}

bool GrowableRegion::restore_granule(std::size_t index, cudaStream_t stream) {
    if (index >= handles_.size() || handles_[index] == 0 || !on_host_[index]) { return false; }
    CUmemGenericAllocationHandle device_handle = 0;
    if (options_.pool != nullptr) {
        device_handle = options_.pool->take();
        if (device_handle == 0) { return false; }
    } else {
        CUmemAllocationProp prop{};
        prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id   = options_.device;
        NINFER_CU_CHECK(cuMemCreate(&device_handle, granule_, &prop, 0));
    }
    PinnedHostBuffer staging(granule_);
    check_cuda(cudaMemcpyAsync(staging.data(), reinterpret_cast<void*>(base_ + index * granule_),
                              granule_, cudaMemcpyDeviceToHost, stream), "restore read");
    check_cuda(cudaStreamSynchronize(stream), "restore read");
    const CUmemGenericAllocationHandle host_handle = handles_[index];
    NINFER_CU_CHECK(vmm::unmap(base_ + index * granule_, granule_));
    vmm::map(base_ + index * granule_, granule_, device_handle, access_);
    check_cuda(cudaMemcpyAsync(reinterpret_cast<void*>(base_ + index * granule_), staging.data(),
                              granule_, cudaMemcpyHostToDevice, stream), "restore write");
    check_cuda(cudaStreamSynchronize(stream), "restore write");
    (void)cuMemRelease(host_handle);
    handles_[index] = device_handle;
    on_host_[index] = false;
    --host_count_;
    if (host_budget_ != nullptr) { host_budget_->give(); }
    return true;
}

std::optional<std::size_t> GrowableRegion::spill_lowest(cudaStream_t stream) {
    for (std::size_t index = 0; index < handles_.size(); ++index) {
        if (handles_[index] != 0 && !on_host_[index] && spill_granule(index, stream)) {
            return index;
        }
    }
    return std::nullopt;
}

bool GrowableRegion::map(std::size_t offset, std::size_t bytes, cudaStream_t zero) {
    if (bytes == 0) { return true; }
    if (offset > bytes_ || bytes > bytes_ - offset) {
        throw std::out_of_range("growable region: a range past the reservation");
    }
    // A suspend released the device granules at fixed virtual addresses. Reproduce them on the
    // first subsequent map instead of failing startup when a graph or cache grows the arena.
    if (released_) { restore_backing(); }
    const std::size_t first = offset / granule_;
    const std::size_t end   = (offset + bytes + granule_ - 1) / granule_;
    std::vector<std::size_t> created;
    for (std::size_t index = first; index < end; ++index) {
        if (handles_[index] != 0) { continue; }
        bool ok = false;
        try {
            ok = map_granule(index, zero);
        } catch (...) {
            for (const std::size_t undo : created) { unmap_granule(undo); }
            throw;
        }
        if (!ok) {
            for (const std::size_t undo : created) { unmap_granule(undo); }
            return false;
        }
        created.push_back(index);
    }
    for (const std::size_t index : created) { wanted_[index] = true; }
    if (zero != nullptr) {
        // One memset per run of consecutive granules.
        for (std::size_t i = 0; i < created.size();) {
            std::size_t j = i + 1;
            while (j < created.size() && created[j] == created[j - 1] + 1) { ++j; }
            CUDA_CHECK(cudaMemsetAsync(reinterpret_cast<void*>(base_ + created[i] * granule_), 0,
                                       (j - i) * granule_, zero));
            i = j;
        }
    }
    return true;
}

void GrowableRegion::unmap(std::size_t offset, std::size_t bytes) {
    if (bytes == 0 || offset >= bytes_) { return; }
    bytes                   = std::min(bytes, bytes_ - offset);
    const std::size_t first = (offset + granule_ - 1) / granule_;
    const std::size_t end   = (offset + bytes) / granule_;
    for (std::size_t index = first; index < end; ++index) {
        unmap_granule(index);
        wanted_[index] = false;
    }
}

bool GrowableRegion::mapped(std::size_t offset, std::size_t bytes) const noexcept {
    if (bytes == 0) { return true; }
    if (offset > bytes_ || bytes > bytes_ - offset || released_) { return false; }
    const std::size_t end = (offset + bytes + granule_ - 1) / granule_;
    for (std::size_t index = offset / granule_; index < end; ++index) {
        if (handles_[index] == 0) { return false; }
    }
    return true;
}

std::size_t GrowableRegion::unmapped_bytes(std::size_t offset, std::size_t bytes) const noexcept {
    if (bytes == 0 || offset >= bytes_) { return 0; }
    bytes                 = std::min(bytes, bytes_ - offset);
    const std::size_t end = (offset + bytes + granule_ - 1) / granule_;
    std::size_t missing   = 0;
    for (std::size_t index = offset / granule_; index < end; ++index) {
        missing += handles_[index] == 0 ? granule_ : 0;
    }
    return missing;
}

void GrowableRegion::release_backing() {
    if (released_) { return; }
    for (std::size_t index = 0; index < handles_.size(); ++index) { unmap_granule(index); }
    released_ = true;
}

void GrowableRegion::restore_backing() {
    if (!released_) { return; }
    try {
        for (std::size_t index = 0; index < wanted_.size(); ++index) {
            if (wanted_[index] && !map_granule(index, nullptr)) {
                throw std::runtime_error("growable region: the device cannot restore " +
                                         std::to_string(granule_ >> 20) + " MiB pieces");
            }
        }
    } catch (...) {
        for (std::size_t index = 0; index < handles_.size(); ++index) { unmap_granule(index); }
        throw;
    }
    released_ = false;
}

} // namespace ninfer
