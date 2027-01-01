#pragma once

#include "core/host_memory.h"
#include "core/pinned_memory.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer {

namespace vmm {
class HostBlock;
}

// Whether the IOMMU translates the DMA of the PCI device at `device`, a /sys/bus/pci/devices entry:
// its group's type is DMA or DMA-FQ. False without an IOMMU group and in identity (passthrough)
// mode.
[[nodiscard]] bool iommu_translates_dma(const std::filesystem::path& device);

// Whether the IOMMU translates the DMA of a visible CUDA device, read once (Linux; false elsewhere).
// A device copy from 4 KiB pages then translates every page: a 128 MiB registered buffer copied to
// an RTX 3090 behind DMA-FQ at 13.06 GB/s, and from huge pages at 24.49 GB/s (#1034). Behind an
// identity IOMMU both copied at 26.3 GB/s; there huge pages speed only the touch, the registration
// and the release, and where the kernel compacted memory for them they delayed the start: 51.2 GiB
// of Flash-Next host experts loaded in 19.3 s against 13.8 s.
[[nodiscard]] bool dma_translated_devices();

// Each NUMA node's free memory in blocks of at least `huge_bytes`, from `buddyinfo` (the text of
// /proc/buddyinfo: per node and zone, the free blocks of 1, 2, 4, ... pages of `page_bytes`).
[[nodiscard]] std::map<int, std::uint64_t> free_huge_block_bytes(std::istream& buddyinfo,
                                                                 std::uint64_t page_bytes,
                                                                 std::uint64_t huge_bytes);

// The free memory in blocks of one transparent huge page or more that this process's threads find
// on their own NUMA nodes, where the kernel serves a huge-page fault first: the nodes of the CPUs
// the process may run on, each counted as its share, so the node with the fewest blocks decides.
// nullopt where transparent huge pages are off or the kernel's counts cannot be read (Windows, a
// container that hides /proc/buddyinfo).
[[nodiscard]] std::optional<std::uint64_t> free_huge_page_bytes();

// Large page-locked host memory: ordinary anonymous pages, faulted in on several threads (by the
// writers that fill them, or by pin() itself), then registered with every device context at once.
// A large block pins several times faster this way than through cudaHostAlloc, which zeroes and
// locks it on one thread (16 GiB on a Threadripper 3960X: 10.5 s for cudaHostAlloc, 2.9 s for an
// 8-thread first touch and cudaHostRegister), and is released faster. A first touch cannot fail
// cleanly, so a block larger than the memory the host still has available is refused before it is
// mapped. The pages start zeroed. On Linux, where the IOMMU translates a visible device's DMA,
// the block asks for transparent huge pages before its first touch (dma_translated_devices).
// Elsewhere it asks for them over the part that three quarters of the free huge blocks cover
// (free_huge_page_bytes): there they only speed the touch, the registration and the release, and
// a fault the free blocks cannot serve waits for the kernel to compact memory. A block from
// allocate_mapped always asks.
class HostPages {
public:
    explicit HostPages(std::size_t bytes);
    ~HostPages();
    HostPages(const HostPages&)            = delete;
    HostPages& operator=(const HostPages&) = delete;

    // A new block mapped for device reads. Its first touch can write directly because
    // nobody has filled the pages yet.
    [[nodiscard]] static std::unique_ptr<HostPages> allocate_mapped(std::size_t bytes);

    // A new pinned block: the driver's own host memory (vmm::HostBlock), or where that is missing
    // pages whose first touch writes directly, registered after it. 64 MiB took 12 ms to touch on
    // eight threads of an EPYC 7742 (39 ms where pin() reads each page before it writes it), and
    // the registration held the launches of other threads for 8 ms more.
    [[nodiscard]] static std::unique_ptr<HostPages> allocate_pinned(std::size_t bytes);

    // Whether allocate_pinned() holds no launch up, so that a cache can grow while requests run.
    // Elsewhere a cache pins at startup. Asked with a device's context active.
    [[nodiscard]] static bool pins_beside_work();

    // Faults in the pages nobody wrote yet, on several threads, keeping what writers put there,
    // then locks and registers them; transfers may treat the block as pinned from then on.
    // `device_mapped` also maps the block into the device address space (see
    // HostMemoryRegistration).
    void pin(bool device_mapped = false);

    // Pins the block from its start in parts that end at `ends` (ascending, past each other, the
    // last at most size()), one registration each, until a part would end past `limit` or the host
    // refuses one (Windows charges page-locked memory to a GPU's shared segment, about half the
    // RAM). After a refusal the pinned parts that begin at or past `floor` go back too, the last
    // first, until they free at least `refusal_headroom` bytes, so what the process pins later
    // still finds memory the host locks. Returns the bytes pinned: the end of the last pinned
    // part, or 0. The pages past them go back to the system and size() becomes that end; their
    // bytes are lost. Faults in the pages nobody wrote first, as pin().
    std::size_t pin_prefix(std::span<const std::size_t> ends, std::size_t limit,
                           bool device_mapped = false, std::size_t refusal_headroom = 0,
                           std::size_t floor = 0);

    // Keeps the pages of an unpinned block in physical memory where the host allows
    // (HostMemoryLock). True when every page is locked; the pages stay usable either way.
    [[nodiscard]] bool lock() noexcept;

    [[nodiscard]] std::byte* data() const noexcept { return data_; }

    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }

    // Translate a range inside one independently registered part to its device address.
    [[nodiscard]] const std::byte* device_alias(std::size_t offset, std::size_t bytes) const;
    // Where the registered part that holds `offset` begins.
    [[nodiscard]] std::size_t registration_begin(std::size_t offset) const;

private:
    HostPages(std::unique_ptr<vmm::HostBlock> block, std::size_t bytes);
    void register_block(bool device_mapped);
    struct RegistrationRange { std::size_t begin, end; };
    [[nodiscard]] const RegistrationRange& range_at(std::size_t offset) const;
    std::vector<RegistrationRange> ranges_;
    std::byte* data_   = nullptr;
    std::size_t bytes_ = 0;
    std::size_t mapping_bytes_ = 0; // the reservation, which size() may end before
    std::vector<std::unique_ptr<HostMemoryRegistration>> registrations_;
    std::unique_ptr<vmm::HostBlock> block_; // owns data_ where the driver made it
    HostMemoryLock lock_; // after the destructor has freed the pages
};

} // namespace ninfer
