#include "core/host_pages.h"

#include "core/host_memory.h"
#include "core/pinned_memory.h"
#include "core/zero_pages.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <istream>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <sched.h>
#    include <sys/mman.h>
#    include <sys/resource.h>
#    include <unistd.h>
#endif

namespace ninfer {
namespace {

std::string mib(std::size_t bytes) { return std::to_string((bytes + (1ULL << 20) - 1) >> 20); }

#ifdef _WIN32
// A refused commit: still a std::bad_alloc for the callers that back off on one, with a message
// that names the commit limit.
class CommitRefused : public std::bad_alloc {
public:
    explicit CommitRefused(std::string message) : message_(std::move(message)) {}
    [[nodiscard]] const char* what() const noexcept override { return message_.c_str(); }

private:
    std::string message_;
};
#endif

std::size_t page_bytes() noexcept {
#ifdef _WIN32
    return 4096;
#else
    const long page = sysconf(_SC_PAGESIZE);
    return page > 0 ? static_cast<std::size_t>(page) : 4096;
#endif
}

// Touch one byte per page on up to 16 threads. Reading a fresh page first can map
// the shared zero page and force a second fault on write. Preserve bytes only
// where a caller may already have written them.
enum class Contents { Fresh, Preserve };

void touch_pages(std::byte* data, std::size_t first, std::size_t last, Contents contents) {
    const std::size_t page  = page_bytes();
    const std::size_t begin = first / page, pages = (last + page - 1) / page - begin;
    const std::size_t count = std::clamp<std::size_t>(
        std::min<std::size_t>(std::thread::hardware_concurrency(), (last - first) >> 23U), 1, 16);
    const auto touch = [&](std::size_t from, std::size_t to) {
        for (std::size_t index = begin + from; index < begin + to; ++index) {
            auto* const byte = reinterpret_cast<volatile unsigned char*>(data + index * page);
            *byte            = contents == Contents::Fresh ? 0 : *byte;
        }
    };
    std::vector<std::thread> threads;
    try {
        for (std::size_t i = 1; i < count; ++i) {
            threads.emplace_back(touch, pages * i / count, pages * (i + 1) / count);
        }
    } catch (...) {
        // Fewer threads only slow the touch; this thread finishes the share it could not hand out.
        touch(pages * (threads.size() + 1) / count, pages);
    }
    touch(0, pages / count);
    for (auto& thread : threads) { thread.join(); }
}

} // namespace

bool iommu_translates_dma(const std::filesystem::path& device) {
    std::ifstream file(device / "iommu_group" / "type");
    std::string type;
    if (!(file >> type)) { return false; }
    return type == "DMA" || type == "DMA-FQ";
}

bool dma_translated_devices() {
#ifdef _WIN32
    return false;
#else
    static const bool translated = [] {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        for (int device = 0; device < count; ++device) {
            char bus[64] = {};
            unsigned domain = 0, number = 0, slot = 0, function = 0;
            if (cudaDeviceGetPCIBusId(bus, sizeof(bus), device) != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
            if (std::sscanf(bus, "%x:%x:%x.%x", &domain, &number, &slot, &function) != 4) {
                continue;
            }
            char name[32] = {};
            std::snprintf(name, sizeof(name), "%04x:%02x:%02x.%x", domain, number, slot, function);
            if (iommu_translates_dma(std::filesystem::path("/sys/bus/pci/devices") / name)) {
                return true;
            }
        }
        return false;
    }();
    return translated;
#endif
}

std::map<int, std::uint64_t> free_huge_block_bytes(std::istream& buddyinfo,
                                                   std::uint64_t page_bytes,
                                                   std::uint64_t huge_bytes) {
    std::map<int, std::uint64_t> nodes;
    if (page_bytes == 0 || huge_bytes < page_bytes) { return nodes; }
    std::string line;
    while (std::getline(buddyinfo, line)) {
        // "Node 0, zone   Normal  c0 c1 c2 ...": the count of order k holds blocks of 2^k pages.
        int node = 0;
        if (std::sscanf(line.c_str(), "Node %d,", &node) != 1) { continue; }
        const auto zone = line.find("zone");
        if (zone == std::string::npos) { continue; }
        std::istringstream fields(line.substr(zone + 4));
        std::string name;
        if (!(fields >> name)) { continue; }
        std::uint64_t block = page_bytes, count = 0, sum = 0;
        while (fields >> count) {
            if (block >= huge_bytes) { sum += count * block; }
            block *= 2;
        }
        nodes[node] += sum;
    }
    return nodes;
}

#ifndef _WIN32
namespace {

// The size of a transparent huge page: 2 MiB where the kernel does not say.
std::uint64_t huge_page_bytes() {
    std::uint64_t huge = 0;
    std::ifstream size("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size");
    return size >> huge && huge != 0 ? huge : 2ULL << 20U;
}

// The NUMA nodes of the CPUs this process may run on; empty where sysfs does not say.
std::vector<int> process_nodes() {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) { return {}; }
    std::vector<int> nodes;
    std::error_code error;
    for (const auto& entry :
         std::filesystem::directory_iterator("/sys/devices/system/node", error)) {
        int node = 0;
        if (std::sscanf(entry.path().filename().c_str(), "node%d", &node) != 1) { continue; }
        std::ifstream file(entry.path() / "cpulist");
        std::string list;
        if (!std::getline(file, list)) { continue; }
        // "0-63,128-191"
        std::istringstream ranges(list);
        std::string range;
        bool found = false;
        while (!found && std::getline(ranges, range, ',')) {
            unsigned first = 0, last = 0;
            const int fields = std::sscanf(range.c_str(), "%u-%u", &first, &last);
            if (fields < 1) { continue; }
            if (fields == 1) { last = first; }
            for (unsigned cpu = first; cpu <= last && cpu < CPU_SETSIZE; ++cpu) {
                if (CPU_ISSET(cpu, &allowed)) { found = true; break; }
            }
        }
        if (found) { nodes.push_back(node); }
    }
    return nodes;
}

} // namespace
#endif

std::optional<std::uint64_t> free_huge_page_bytes() {
#ifdef _WIN32
    return std::nullopt;
#else
    std::ifstream enabled("/sys/kernel/mm/transparent_hugepage/enabled");
    std::string modes;
    if (!std::getline(enabled, modes) || modes.find("[never]") != std::string::npos) {
        return std::nullopt;
    }
    std::ifstream buddyinfo("/proc/buddyinfo");
    if (!buddyinfo) { return std::nullopt; }
    const auto free = free_huge_block_bytes(buddyinfo, page_bytes(), huge_page_bytes());
    if (free.empty()) { return std::nullopt; }
    std::vector<int> nodes = process_nodes();
    if (nodes.empty()) {
        for (const auto& [node, bytes] : free) { nodes.push_back(node); }
    }
    std::uint64_t fewest = UINT64_MAX;
    for (const int node : nodes) {
        const auto found = free.find(node);
        fewest           = std::min(fewest, found == free.end() ? 0 : found->second);
    }
    return fewest * nodes.size();
#endif
}

HostPages::HostPages(std::size_t bytes) {
    if (bytes == 0) { throw std::invalid_argument("HostPages size must be nonzero"); }
    if (const auto available = available_host_memory_bytes(); available && bytes > *available) {
        throw std::runtime_error("failed to pin " + mib(bytes) +
                                 " MiB of host memory: the host has " +
                                 std::to_string(*available >> 20) + " MiB available");
    }
#ifdef _WIN32
    void* mapping = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (mapping == nullptr) {
        // Committed memory counts against the commit limit (the RAM plus the pagefile), not
        // against free RAM: a small or system-managed pagefile refuses it while RAM is free.
        throw CommitRefused("failed to pin " + mib(bytes) +
                            " MiB of host memory: Windows refused to commit it (error " +
                            std::to_string(GetLastError()) +
                            "); committed memory counts against the commit limit, the RAM plus "
                            "the pagefile, which a larger fixed pagefile raises");
    }
#else
    void* mapping =
        mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping == MAP_FAILED) { throw std::bad_alloc(); }
    // Every page is touched before the block is pinned, so huge pages cost no extra memory. Where
    // the IOMMU translates, they nearly double a copy's rate whatever compacting memory costs.
    // Elsewhere the block asks for them only over what free huge blocks cover, a quarter of the
    // blocks left to the kernel's other allocations meanwhile.
    if (dma_translated_devices()) {
        advise_huge_pages(mapping, bytes);
    } else if (const auto free = free_huge_page_bytes(); free && *free != 0) {
        const std::uint64_t huge    = huge_page_bytes();
        const std::uint64_t covered = std::min<std::uint64_t>(bytes, *free / 4 * 3) / huge * huge;
        if (covered != 0) { advise_huge_pages(mapping, static_cast<std::size_t>(covered)); }
    }
#endif
    data_          = static_cast<std::byte*>(mapping);
    bytes_         = bytes;
    mapping_bytes_ = bytes;
}

HostPages::~HostPages() {
    registrations_.clear();
    if (data_ == nullptr) { return; }
#ifdef _WIN32
    (void)VirtualFree(data_, 0, MEM_RELEASE);
#else
    (void)munmap(data_, mapping_bytes_);
#endif
}

std::unique_ptr<HostPages> HostPages::allocate_mapped(std::size_t bytes) {
    auto pages = std::make_unique<HostPages>(bytes);
    advise_huge_pages(pages->data_, bytes);
    touch_pages(pages->data_, 0, bytes, Contents::Fresh);
    pages->register_block(true);
    return pages;
}

void HostPages::pin(bool device_mapped) {
    if (!registrations_.empty()) { return; }
    touch_pages(data_, 0, bytes_, Contents::Preserve);
    register_block(device_mapped);
}

void HostPages::register_block(bool device_mapped) {
    ranges_.reserve(1);
    try {
        registrations_.push_back(
            std::make_unique<HostMemoryRegistration>(data_, bytes_, device_mapped));
        ranges_.push_back({0, bytes_});
    } catch (const std::exception& error) {
        throw std::runtime_error("failed to pin " + mib(bytes_) + " MiB of host memory (" +
                                 error.what() + ")");
    }
}

std::size_t HostPages::pin_prefix(std::span<const std::size_t> ends, std::size_t limit,
                                  bool device_mapped, std::size_t refusal_headroom,
                                  std::size_t floor) {
    if (!registrations_.empty()) { throw std::logic_error("HostPages: the block is pinned"); }
    // Two registrations may not share a page, so each part but the block's last ends on one.
    const std::size_t page = page_bytes();
    ranges_.reserve(ends.size());
    std::vector<std::size_t> pinned_before; // `pinned` before each registration
    pinned_before.reserve(ends.size());
    std::size_t pinned = 0, registered = 0;
    bool refused = false;
    for (std::size_t i = 0; i < ends.size(); ++i) {
        const std::size_t end = ends[i];
        if (end <= pinned || end > bytes_) {
            throw std::invalid_argument("HostPages: part ends must ascend within the block");
        }
        if (end > limit) { break; }
        const std::size_t through = std::min((end + page - 1) / page * page, bytes_);
        if (through > registered) {
            touch_pages(data_, registered, through, Contents::Preserve);
            try {
                registrations_.push_back(std::make_unique<HostMemoryRegistration>(
                    data_ + registered, through - registered, device_mapped));
                ranges_.push_back({registered, through});
                pinned_before.push_back(pinned);
            } catch (const std::exception&) {
                refused = true;
                break;
            }
            registered = through;
        }
        pinned = end;
    }
    if (refused) {
        std::size_t released = 0;
        while (released < refusal_headroom && !ranges_.empty() && ranges_.back().begin >= floor) {
            released += ranges_.back().end - ranges_.back().begin;
            pinned = pinned_before.back();
            registrations_.pop_back();
            ranges_.pop_back();
            pinned_before.pop_back();
        }
    }
    // The pages past the pinned bytes go back; one a pinned part shares stays.
    const std::size_t kept = (pinned + page - 1) / page * page;
    if (kept < mapping_bytes_) {
#ifdef _WIN32
        (void)VirtualFree(data_ + kept, mapping_bytes_ - kept, MEM_DECOMMIT);
#else
        (void)madvise(data_ + kept, mapping_bytes_ - kept, MADV_DONTNEED);
#endif
    }
    bytes_ = pinned;
    return pinned;
}

bool HostPages::lock() noexcept {
    if (data_ == nullptr || bytes_ == 0) { return false; }
#ifdef _WIN32
    // VirtualLock holds at most the working set's minimum, less a few pages.
    const HANDLE process = GetCurrentProcess();
    SIZE_T minimum = 0, maximum = 0;
    if (!GetProcessWorkingSetSize(process, &minimum, &maximum)) { return false; }
    constexpr SIZE_T kSlack = SIZE_T{64} << 20;
    if (!SetProcessWorkingSetSize(process, minimum + bytes_ + kSlack, maximum + bytes_ + kSlack)) {
        return false;
    }
    if (VirtualLock(data_, bytes_)) { return true; }
    (void)SetProcessWorkingSetSize(process, minimum, maximum);
    return false;
#else
    rlimit limit{};
    if (getrlimit(RLIMIT_MEMLOCK, &limit) == 0 && limit.rlim_cur != RLIM_INFINITY &&
        limit.rlim_cur < limit.rlim_max) {
        limit.rlim_cur = limit.rlim_max;
        (void)setrlimit(RLIMIT_MEMLOCK, &limit);
    }
    return mlock(data_, bytes_) == 0;
#endif
}

const HostPages::RegistrationRange& HostPages::range_at(std::size_t offset) const {
    const auto it = std::upper_bound(ranges_.begin(), ranges_.end(), offset,
                                     [](std::size_t value, const RegistrationRange& range) {
                                         return value < range.begin;
                                     });
    if (it == ranges_.begin() || offset >= std::prev(it)->end) {
        throw std::out_of_range("HostPages: range is not registered");
    }
    return *std::prev(it);
}

std::size_t HostPages::registration_begin(std::size_t offset) const {
    return range_at(offset).begin;
}

const std::byte* HostPages::device_alias(std::size_t offset, std::size_t bytes) const {
    if (bytes == 0 || offset >= bytes_ || bytes > bytes_ - offset) {
        throw std::out_of_range("HostPages: device alias range is outside pinned bytes");
    }
    const auto& range = range_at(offset);
    if (bytes > range.end - offset) {
        throw std::out_of_range("HostPages: device alias crosses registrations");
    }
    void* alias = nullptr;
    const cudaError_t error = cudaHostGetDevicePointer(&alias, data_ + range.begin, 0);
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("HostPages: cudaHostGetDevicePointer: ") +
                                 cudaGetErrorString(error));
    }
    return static_cast<const std::byte*>(alias) + (offset - range.begin);
}

} // namespace ninfer
