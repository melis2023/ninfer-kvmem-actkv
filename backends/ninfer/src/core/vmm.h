#pragma once

#include "core/arena.h"

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer {

// CUDA virtual memory management, shared by every owner of fixed-address device memory: the
// suspendable regions below and the eviction pools a Vision window borrows from. A reservation
// fixes the addresses that tensors, block tables and CUDA Graphs capture; the physical pieces
// mapped behind it can be unmapped, moved or released and recreated without any of those
// addresses changing.
namespace vmm {

void check(CUresult result, const char* expression);

// check() of a call that takes device memory: DeviceMemoryExhausted (core/device_buffer.h) when the
// device lacks it. cuMemCreate need not be the one that says so: a driver may accept a piece past
// what the device has free and refuse its mapping or the access to it. WDDM words its first refusal
// CUDA_ERROR_NOT_READY and the following ones CUDA_ERROR_OUT_OF_MEMORY.
void check_device_allocation(CUresult result, const char* expression);

void ensure_driver_initialized();

// Whether `device` supports cuMemCreate/cuMemMap. Pools and suspendable regions refuse to start on
// a device without it rather than silently falling back to an allocation that cannot be released.
[[nodiscard]] bool supported(int device);

// Minimum physical allocation granularity of `device`, or zero without virtual memory management.
[[nodiscard]] std::size_t granularity(int device);

[[nodiscard]] CUmemGenericAllocationHandle create(std::size_t bytes, int device);

// Pinned host memory that cuMemMap places in a device's address range, where kernels read and
// write it across the bus in place. Its granularity, or zero when the driver maps no host memory
// (no virtual memory management, or an old driver: a Tesla P100 had none with driver 535 and
// memory of the device's NUMA node with 550).
[[nodiscard]] std::size_t host_granularity(int device);
[[nodiscard]] CUmemGenericAllocationHandle create_host(std::size_t bytes);

// Pinned host memory from cuMemCreate, which the CPU and the devices of this process read and write
// at one address, as they do registered pages. The driver makes it without the lock that launches
// and copies take: 2 GiB kept the launches beside them waiting for 0.02 ms at most, where a first
// touch and cudaHostRegister kept them for up to 28 ms (RTX 4090, EPYC 7742, driver 610). Changes
// of the devices' maps do wait for it, so a block comes in 8 MiB pieces that let them pass, from
// each NUMA node of the thread's CPUs in turn (NodeTurns). The kernel does not charge it to the
// process's control group.
class HostBlock {
public:
    // Whether the driver makes such memory: tried once a device's context is active, false before
    // that. False under WDDM, WSL2 included, which charges pinned memory to the shared GPU memory.
    [[nodiscard]] static bool available();
    // `bytes` of zeroed memory for every device with an active context. Null where it is not
    // available or the driver has none left: registered pages serve there.
    [[nodiscard]] static std::unique_ptr<HostBlock> create(std::size_t bytes);
    ~HostBlock();
    HostBlock(const HostBlock&)            = delete;
    HostBlock& operator=(const HostBlock&) = delete;

    [[nodiscard]] std::byte* data() const noexcept { return reinterpret_cast<std::byte*>(base_); }

private:
    HostBlock() = default;
    static std::unique_ptr<HostBlock> create_at(const CUmemLocation& location, std::size_t bytes);
    static std::optional<CUmemLocation> location();
    friend std::size_t host_granularity(int device);
    friend CUmemGenericAllocationHandle create_host(std::size_t bytes);

    CUdeviceptr base_   = 0;
    std::size_t bytes_  = 0; // whole granules
    std::size_t mapped_ = 0; // of those, from the start
    std::vector<CUmemGenericAllocationHandle> pieces_;
};

// Grants read/write access to `[va, va + bytes)` for each device in `devices`. The first device is
// the one that owns the physical memory; the rest are peers that address it directly.
void set_access(CUdeviceptr va, std::size_t bytes, std::span<const int> devices);

void map(CUdeviceptr va, std::size_t bytes, CUmemGenericAllocationHandle handle,
         std::span<const int> devices);

// cuMemUnmap, which CUDA documents as synchronous for most uses: a device wait of the calling
// thread (core/device_wait.h), as is the cuMemSetAccess of set_access().
CUresult unmap(CUdeviceptr va, std::size_t bytes) noexcept;

// Memory that changes hands between owners on one device: while an exchange lives, the granules
// (granularity(device)) of its devices that growable regions and evictable KV pools release on its
// thread stay in it, and those that they create there come out of it before the device is asked.
// Its end gives the devices what nobody took. Under WDDM a cuMemCreate that follows work of the GPU
// can wait for seconds. An exchange inside another adds nothing on the devices of the outer one.
class GranuleExchange {
public:
    explicit GranuleExchange(int device);
    explicit GranuleExchange(std::span<const int> devices);
    ~GranuleExchange();

    GranuleExchange(const GranuleExchange&)            = delete;
    GranuleExchange& operator=(const GranuleExchange&) = delete;

    // Whether the calling thread has an exchange for `device`, and what that holds of it: memory
    // that is free for the next owner and that cudaMemGetInfo counts as used.
    [[nodiscard]] static bool open(int device) noexcept { return of(device) != nullptr; }

    [[nodiscard]] static std::uint64_t held_bytes(int device) noexcept;
    // Gives `device` at least `bytes` of what the exchange holds of it, or all, for an allocation
    // that is no granule.
    static void flush(int device, std::uint64_t bytes) noexcept;

private:
    friend CUmemGenericAllocationHandle create_granule(std::size_t granule, int device);
    friend void release_granule(CUmemGenericAllocationHandle handle, int device) noexcept;

    struct Share {
        int device            = 0;
        std::uint64_t granule = 0;
        std::vector<CUmemGenericAllocationHandle> held;
    };

    [[nodiscard]] static Share* of(int device) noexcept;

    std::vector<Share> shares_;
    GranuleExchange* outer_ = nullptr;
};

// One granule (granularity(device) bytes) of device memory, and its release (GranuleExchange).
[[nodiscard]] CUmemGenericAllocationHandle create_granule(std::size_t granule, int device);
void release_granule(CUmemGenericAllocationHandle handle, int device) noexcept;

} // namespace vmm

#define NINFER_CU_CHECK(expr) ::ninfer::vmm::check((expr), #expr)

// Device memory at an address fixed for the region's lifetime whose physical backing can be released
// and recreated: suspending a model gives its memory back to the device without invalidating
// anything that captured an address inside it. Contents do not survive a release; an owner that
// needs them copies them out first.
class VmmRegion {
public:
    struct Options {
        int device = 0;
        // Further devices granted direct access, for memory a peer reads or writes across the bus.
        std::vector<int> peers;
        // Physical allocation unit, a multiple of the device granularity. Larger pieces map and
        // release faster; the last piece is shortened to the reservation. Zero picks 256 MiB.
        std::size_t piece_bytes = 0;
    };

    VmmRegion() noexcept = default;
    VmmRegion(std::size_t bytes, Options options);
    ~VmmRegion();

    VmmRegion(const VmmRegion&)            = delete;
    VmmRegion& operator=(const VmmRegion&) = delete;
    VmmRegion(VmmRegion&& other) noexcept;
    VmmRegion& operator=(VmmRegion&& other) noexcept;

    // The usable extent, `bytes` from the constructor; the reservation is rounded up past it.
    [[nodiscard]] DeviceSpan span() const noexcept;
    [[nodiscard]] std::size_t reserved_bytes() const noexcept { return reserved_; }
    [[nodiscard]] int device() const noexcept { return options_.device; }
    [[nodiscard]] bool backed() const noexcept { return backed_; }
    [[nodiscard]] explicit operator bool() const noexcept { return base_ != 0; }

    // Unmaps and frees every physical piece. The caller has drained all work that addresses the
    // region. Idempotent.
    void release_backing();

    // Maps fresh physical pieces at the same addresses; their contents are undefined. When the
    // device cannot supply them, every piece this call created is released again before it throws,
    // so the region stays unbacked and the caller may retry once memory is free. Idempotent.
    void restore_backing();

private:
    void reset() noexcept;

    CUdeviceptr base_      = 0;
    std::size_t bytes_     = 0;
    std::size_t reserved_  = 0;
    std::size_t piece_     = 0;
    Options options_{};
    std::vector<int> access_; // owner first, then peers
    std::vector<CUmemGenericAllocationHandle> handles_;
    bool backed_ = false;
};

} // namespace ninfer
