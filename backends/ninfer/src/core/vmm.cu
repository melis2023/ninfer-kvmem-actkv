#include "core/vmm.h"

#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/gpu_socket.h"
#include "core/mapped_host_copy.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef __linux__
#    include <sys/random.h>
#endif

namespace ninfer {
namespace vmm {

void check(CUresult result, const char* expression) {
    if (result == CUDA_SUCCESS) { return; }
    const char* name = nullptr;
    (void)cuGetErrorName(result, &name);
    throw std::runtime_error(std::string(expression) + " failed: " +
                             (name != nullptr ? name : "unknown CUresult"));
}

void check_device_allocation(CUresult result, const char* expression) {
    if (result == CUDA_ERROR_OUT_OF_MEMORY || result == CUDA_ERROR_NOT_READY) {
        throw DeviceMemoryExhausted(std::string(expression) +
                                    (result == CUDA_ERROR_NOT_READY
                                         ? " failed: CUDA_ERROR_NOT_READY"
                                         : " failed: CUDA_ERROR_OUT_OF_MEMORY"));
    }
    check(result, expression);
}

void ensure_driver_initialized() {
    static std::once_flag once;
    std::call_once(once, [] { NINFER_CU_CHECK(cuInit(0)); });
}

bool supported(int device) {
    ensure_driver_initialized();
    CUdevice handle = 0;
    if (cuDeviceGet(&handle, device) != CUDA_SUCCESS) { return false; }
    int value = 0;
    if (cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                             handle) != CUDA_SUCCESS) {
        return false;
    }
    return value != 0;
}

namespace {

CUmemAllocationProp allocation_properties(int device) {
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = device;
    return prop;
}

std::size_t align_up(std::size_t value, std::size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

using Clock = std::chrono::steady_clock;

// The driver changes address maps one call at a time, so a change of a device's map waits while
// another thread makes host memory: up to 71 ms beside 64 MiB pieces (RTX 4090, EPYC 7742). Host
// blocks therefore come in small pieces, each once the devices' changes have been over for a while.
std::atomic<int> device_changes{0};
std::atomic<Clock::rep> last_device_change{0};

class DeviceChange {
public:
    DeviceChange() noexcept { ++device_changes; }
    ~DeviceChange() {
        last_device_change = Clock::now().time_since_epoch().count();
        --device_changes;
    }
    DeviceChange(const DeviceChange&)            = delete;
    DeviceChange& operator=(const DeviceChange&) = delete;
};

void let_device_changes_pass() {
    constexpr auto kQuiet    = std::chrono::milliseconds(2);
    constexpr auto kPatience = std::chrono::milliseconds(100);
    const auto start         = Clock::now();
    for (auto now = start; now - start < kPatience; now = Clock::now()) {
        const Clock::time_point last{Clock::duration(last_device_change.load())};
        if (device_changes == 0 && now - last >= kQuiet) { return; }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}

} // namespace

std::size_t granularity(int device) {
    if (!supported(device)) { return 0; }
    const CUmemAllocationProp prop = allocation_properties(device);
    std::size_t value              = 0;
    if (cuMemGetAllocationGranularity(&value, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
        CUDA_SUCCESS) {
        return 0;
    }
    return value;
}

CUmemGenericAllocationHandle create(std::size_t bytes, int device) {
    const CUmemAllocationProp prop = allocation_properties(device);
    CUmemGenericAllocationHandle handle{};
    const DeviceChange change;
    check_device_allocation(cuMemCreate(&handle, bytes, &prop, 0), "cuMemCreate");
    return handle;
}

namespace {

// The calling thread's innermost exchange.
thread_local GranuleExchange* exchange = nullptr;

} // namespace

GranuleExchange::GranuleExchange(int device) : GranuleExchange(std::span(&device, 1)) {}

GranuleExchange::GranuleExchange(std::span<const int> devices) : outer_(exchange) {
    for (const int device : devices) {
        if (of(device) == nullptr) { shares_.push_back({device, granularity(device), {}}); }
    }
    exchange = this;
}

GranuleExchange::~GranuleExchange() {
    exchange = outer_;
    for (const Share& share : shares_) {
        for (const auto handle : share.held) { (void)cuMemRelease(handle); }
    }
}

GranuleExchange::Share* GranuleExchange::of(int device) noexcept {
    for (GranuleExchange* at = exchange; at != nullptr; at = at->outer_) {
        for (Share& share : at->shares_) {
            if (share.device == device) { return &share; }
        }
    }
    return nullptr;
}

std::uint64_t GranuleExchange::held_bytes(int device) noexcept {
    const Share* const share = of(device);
    return share == nullptr ? 0 : share->held.size() * share->granule;
}

void GranuleExchange::flush(int device, std::uint64_t bytes) noexcept {
    Share* const share = of(device);
    if (share == nullptr) { return; }
    for (std::uint64_t given = 0; given < bytes && !share->held.empty(); given += share->granule) {
        (void)cuMemRelease(share->held.back());
        share->held.pop_back();
    }
}

CUmemGenericAllocationHandle create_granule(std::size_t granule, int device) {
    if (GranuleExchange::Share* const share = GranuleExchange::of(device);
        share != nullptr && !share->held.empty()) {
        const auto handle = share->held.back();
        share->held.pop_back();
        return handle;
    }
    return create(granule, device);
}

void release_granule(CUmemGenericAllocationHandle handle, int device) noexcept {
    if (GranuleExchange::Share* const share = GranuleExchange::of(device)) {
        try {
            share->held.push_back(handle);
            return;
        } catch (const std::bad_alloc&) {} // the device takes it
    }
    (void)cuMemRelease(handle);
}

namespace {

CUmemAllocationProp host_properties(const CUmemLocation& location) {
    CUmemAllocationProp prop{};
    prop.type     = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = location;
    return prop;
}

// Whether the CPU can write at `address`: a system call reports a page that it cannot, where a
// store would end the process.
bool cpu_writes(std::byte* address) noexcept {
#ifdef __linux__
    if (getrandom(address, 1, GRND_NONBLOCK) != 1) { return false; }
    *address = std::byte{0};
    return true;
#else
    (void)address;
    return false;
#endif
}

// Read and write access for the devices with an active context, which serve this process.
std::vector<CUmemAccessDesc> active_devices() {
    std::vector<CUmemAccessDesc> access;
    int count = 0;
    if (cuDeviceGetCount(&count) != CUDA_SUCCESS) { return access; }
    for (int device = 0; device < count; ++device) {
        CUdevice handle = 0;
        unsigned flags  = 0;
        int active      = 0;
        if (cuDeviceGet(&handle, device) != CUDA_SUCCESS ||
            cuDevicePrimaryCtxGetState(handle, &flags, &active) != CUDA_SUCCESS || active == 0) {
            continue;
        }
        CUmemAccessDesc desc{};
        desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        desc.location.id   = device;
        desc.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        access.push_back(desc);
    }
    return access;
}

} // namespace

std::optional<CUmemLocation> HostBlock::location() {
    static std::mutex mutex;
    static bool tried = false;
    static std::optional<CUmemLocation> found;
    const std::lock_guard lock(mutex);
    if (tried || serialized_copy_queue()) { return found; }
    ensure_driver_initialized();
    // Access is for the devices in use: before the first one is, nothing can be tried.
    const std::vector<CUmemAccessDesc> devices = active_devices();
    if (devices.empty()) { return found; }
    tried = true;
    if (!std::ranges::all_of(devices, [](const CUmemAccessDesc& device) {
            return supported(device.location.id);
        })) {
        return found;
    }
    // The host as a whole, and for the drivers that refuse it (CUDA 12) its NUMA node nearest
    // the first device.
    CUmemLocation host{}, node{};
    host.type       = CU_MEM_LOCATION_TYPE_HOST;
    node.type       = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    CUdevice device = 0;
    if (cuDeviceGet(&device, devices.front().location.id) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&node.id, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, device) != CUDA_SUCCESS ||
        node.id < 0) {
        node.id = 0;
    }
    for (const CUmemLocation& location : {host, node}) {
        if (create_at(location, 1)) {
            found = location;
            break;
        }
    }
    return found;
}

bool HostBlock::available() { return location().has_value(); }

std::unique_ptr<HostBlock> HostBlock::create(std::size_t bytes) {
    const auto where = location();
    return bytes != 0 && where ? create_at(*where, bytes) : nullptr;
}

std::unique_ptr<HostBlock> HostBlock::create_at(const CUmemLocation& location, std::size_t bytes) {
    const CUmemAllocationProp prop      = host_properties(location);
    std::vector<CUmemAccessDesc> access = active_devices();
    std::size_t granule                 = 0;
    if (cuMemGetAllocationGranularity(&granule, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
            CUDA_SUCCESS ||
        granule == 0) {
        return nullptr;
    }
    CUmemAccessDesc cpu{};
    cpu.location = location;
    cpu.flags    = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    access.push_back(cpu);

    constexpr std::size_t kPieceBytes = std::size_t{8} << 20;
    const std::size_t piece_bytes     = align_up(kPieceBytes, granule);
    std::unique_ptr<HostBlock> block(new HostBlock);
    block->bytes_ = align_up(bytes, granule);
    block->pieces_.reserve((block->bytes_ + piece_bytes - 1) / piece_bytes);
    if (cuMemAddressReserve(&block->base_, block->bytes_, 0, 0, 0) != CUDA_SUCCESS) {
        block->base_ = 0;
        return nullptr;
    }
    NodeTurns nodes;
    while (block->mapped_ != block->bytes_) {
        const std::size_t size = std::min(piece_bytes, block->bytes_ - block->mapped_);
        const CUdeviceptr at   = block->base_ + block->mapped_;
        let_device_changes_pass();
        nodes.next();
        CUmemGenericAllocationHandle piece{};
        if (cuMemCreate(&piece, size, &prop, 0) != CUDA_SUCCESS) { return nullptr; }
        block->pieces_.push_back(piece);
        if (cuMemMap(at, size, 0, piece, 0) != CUDA_SUCCESS) { return nullptr; }
        block->mapped_ += size;
        const DeviceWaitScope waiting("a change of memory access");
        if (cuMemSetAccess(at, size, access.data(), access.size()) != CUDA_SUCCESS) {
            return nullptr;
        }
    }
    return cpu_writes(block->data()) ? std::move(block) : nullptr;
}

HostBlock::~HostBlock() {
    if (mapped_ != 0) { (void)vmm::unmap(base_, mapped_); }
    for (const auto piece : pieces_) { (void)cuMemRelease(piece); }
    if (base_ != 0) { (void)cuMemAddressFree(base_, bytes_); }
}

std::size_t host_granularity(int device) {
    const auto where = HostBlock::location();
    if (!supported(device) || !where) { return 0; }
    const CUmemAllocationProp prop = host_properties(*where);
    std::size_t value              = 0;
    if (cuMemGetAllocationGranularity(&value, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
        CUDA_SUCCESS) {
        return 0;
    }
    return value;
}

CUmemGenericAllocationHandle create_host(std::size_t bytes) {
    const auto where = HostBlock::location();
    if (!where) { throw std::runtime_error("the driver maps no host memory"); }
    const CUmemAllocationProp prop = host_properties(*where);
    CUmemGenericAllocationHandle handle{};
    NINFER_CU_CHECK(cuMemCreate(&handle, bytes, &prop, 0));
    return handle;
}

void set_access(CUdeviceptr va, std::size_t bytes, std::span<const int> devices) {
    std::vector<CUmemAccessDesc> access(devices.size());
    for (std::size_t index = 0; index < devices.size(); ++index) {
        access[index].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access[index].location.id   = devices[index];
        access[index].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    const DeviceWaitScope waiting("a change of memory access");
    const DeviceChange change;
    check_device_allocation(cuMemSetAccess(va, bytes, access.data(), access.size()),
                            "cuMemSetAccess");
}

CUresult unmap(CUdeviceptr va, std::size_t bytes) noexcept {
    const DeviceWaitScope waiting("an unmap");
    const DeviceChange change;
    return cuMemUnmap(va, bytes);
}

void map(CUdeviceptr va, std::size_t bytes, CUmemGenericAllocationHandle handle,
         std::span<const int> devices) {
    {
        const DeviceChange change;
        check_device_allocation(cuMemMap(va, bytes, 0, handle, 0), "cuMemMap");
    }
    try {
        set_access(va, bytes, devices);
    } catch (...) {
        (void)vmm::unmap(va, bytes);
        throw;
    }
}

} // namespace vmm

namespace {

constexpr std::size_t kDefaultPieceBytes = 256ULL * 1024ULL * 1024ULL;

} // namespace

VmmRegion::VmmRegion(std::size_t bytes, Options options) : options_(std::move(options)) {
    if (bytes == 0) { throw std::invalid_argument("a suspendable region must not be empty"); }
    const std::size_t granule = vmm::granularity(options_.device);
    if (granule == 0) {
        throw std::invalid_argument(
            "model suspend requires CUDA virtual memory management on device " +
            std::to_string(options_.device));
    }
    piece_ = options_.piece_bytes == 0 ? kDefaultPieceBytes : options_.piece_bytes;
    piece_ = (piece_ + granule - 1) / granule * granule;
    bytes_ = bytes;
    // The reservation is rounded to whole granules only; the last piece is shortened to it, so a
    // small region does not hold a full piece of physical memory.
    reserved_ = (bytes + granule - 1) / granule * granule;
    access_.push_back(options_.device);
    for (const int peer : options_.peers) {
        if (std::find(access_.begin(), access_.end(), peer) == access_.end()) {
            access_.push_back(peer);
        }
    }
    vmm::ensure_driver_initialized();
    NINFER_CU_CHECK(cuMemAddressReserve(&base_, reserved_, granule, 0, 0));
    try {
        restore_backing();
    } catch (...) {
        (void)cuMemAddressFree(base_, reserved_);
        base_ = 0;
        throw;
    }
}

VmmRegion::~VmmRegion() { reset(); }

VmmRegion::VmmRegion(VmmRegion&& other) noexcept
    : base_(std::exchange(other.base_, 0)), bytes_(std::exchange(other.bytes_, 0)),
      reserved_(std::exchange(other.reserved_, 0)), piece_(std::exchange(other.piece_, 0)),
      options_(std::move(other.options_)), access_(std::move(other.access_)),
      handles_(std::move(other.handles_)), backed_(std::exchange(other.backed_, false)) {}

VmmRegion& VmmRegion::operator=(VmmRegion&& other) noexcept {
    if (this != &other) {
        reset();
        base_     = std::exchange(other.base_, 0);
        bytes_    = std::exchange(other.bytes_, 0);
        reserved_ = std::exchange(other.reserved_, 0);
        piece_    = std::exchange(other.piece_, 0);
        options_  = std::move(other.options_);
        access_   = std::move(other.access_);
        handles_  = std::move(other.handles_);
        backed_   = std::exchange(other.backed_, false);
    }
    return *this;
}

void VmmRegion::reset() noexcept {
    if (base_ == 0) { return; }
    try {
        release_backing();
    } catch (...) {}
    (void)cuMemAddressFree(base_, reserved_);
    base_   = 0;
    backed_ = false;
}

DeviceSpan VmmRegion::span() const noexcept {
    return DeviceSpan{reinterpret_cast<void*>(base_), bytes_};
}

void VmmRegion::release_backing() {
    if (!backed_) { return; }
    std::size_t offset = 0;
    for (const CUmemGenericAllocationHandle handle : handles_) {
        const std::size_t size = std::min(piece_, reserved_ - offset);
        (void)vmm::unmap(base_ + offset, size);
        (void)cuMemRelease(handle);
        offset += size;
    }
    handles_.clear();
    backed_ = false;
}

void VmmRegion::restore_backing() {
    if (backed_) { return; }
    handles_.clear();
    std::size_t offset = 0;
    try {
        while (offset < reserved_) {
            const std::size_t size = std::min(piece_, reserved_ - offset);
            const CUmemGenericAllocationHandle handle = vmm::create(size, options_.device);
            try {
                vmm::map(base_ + offset, size, handle, access_);
            } catch (...) {
                (void)cuMemRelease(handle);
                throw;
            }
            handles_.push_back(handle);
            offset += size;
        }
    } catch (...) {
        std::size_t undo = 0;
        for (const CUmemGenericAllocationHandle handle : handles_) {
            const std::size_t size = std::min(piece_, reserved_ - undo);
            (void)vmm::unmap(base_ + undo, size);
            (void)cuMemRelease(handle);
            undo += size;
        }
        handles_.clear();
        throw;
    }
    backed_ = true;
}

} // namespace ninfer
