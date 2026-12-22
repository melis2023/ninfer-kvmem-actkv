#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/host_pages.h"
#include "core/pinned_memory.h"
#include "cuda_availability.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <new>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {

int fail(const char* message) {
    std::cerr << message << '\n';
    return 1;
}

using ninfer::test::cuda_unavailable;

template <typename Exception, typename Fn>
int expect_throws(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const Exception&) { return 0; }
    std::cerr << label << " did not throw expected exception\n";
    return 1;
}

int expect_size(std::size_t actual, std::size_t expected, const char* label) {
    if (actual == expected) { return 0; }
    std::cerr << label << " expected " << expected << ", got " << actual << '\n';
    return 1;
}

int expect_ptr(void* actual, void* expected, const char* label) {
    if (actual == expected) { return 0; }
    std::cerr << label << " expected " << expected << ", got " << actual << '\n';
    return 1;
}

} // namespace

#if defined(NINFER_TEST_LINK_WRAP)
namespace {
struct PinTrace {
    bool refuse_registration = false;
    bool refuse_allocation   = false;
    int registrations        = 0;
    int allocations          = 0;
};

PinTrace pins;
} // namespace

extern "C" {
cudaError_t CUDARTAPI __real_cudaHostRegister(void*, std::size_t, unsigned int);
cudaError_t CUDARTAPI __real_cudaHostAlloc(void**, std::size_t, unsigned int);

cudaError_t CUDARTAPI __wrap_cudaHostRegister(void* ptr, std::size_t bytes, unsigned int flags) {
    ++pins.registrations;
    if (pins.refuse_registration) { return cudaErrorMemoryAllocation; }
    return __real_cudaHostRegister(ptr, bytes, flags);
}

cudaError_t CUDARTAPI __wrap_cudaHostAlloc(void** ptr, std::size_t bytes, unsigned int flags) {
    ++pins.allocations;
    if (pins.refuse_allocation) { return cudaErrorMemoryAllocation; }
    return __real_cudaHostAlloc(ptr, bytes, flags);
}
}
#endif

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (count_err != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(count_err) << '\n';
        return 1;
    }
    if (count == 0) {
        std::cout << "SKIP: no CUDA devices\n";
        return 77;
    }

    int failures = 0;
    // An IOMMU group's type decides whether pinned blocks ask for huge pages: DMA and DMA-FQ
    // translate each page a device reads, identity passes DMA through, and no group means no IOMMU.
    {
        const std::filesystem::path root =
            std::filesystem::temp_directory_path() / "ninfer_arena_test_iommu";
        std::filesystem::remove_all(root);
        const auto device = [&](const char* name, const char* type) {
            const std::filesystem::path path = root / name;
            std::filesystem::create_directories(path / "iommu_group");
            if (type != nullptr) { std::ofstream(path / "iommu_group" / "type") << type; }
            return path;
        };
        const struct {
            const char* name;
            const char* type;
            bool translates;
        } cases[] = {{"fq", "DMA-FQ\n", true},
                     {"dma", "DMA\n", true},
                     {"identity", "identity\n", false},
                     {"blocked", "blocked\n", false},
                     {"empty", "", false},
                     {"none", nullptr, false}};
        for (const auto& entry : cases) {
            if (ninfer::iommu_translates_dma(device(entry.name, entry.type)) != entry.translates) {
                std::cerr << "iommu group type " << entry.name << " read wrong\n";
                ++failures;
            }
        }
        if (ninfer::iommu_translates_dma(root / "missing")) {
            std::cerr << "a device without a sysfs entry reads as translated\n";
            ++failures;
        }
        std::filesystem::remove_all(root);
    }
    // Behind an identity IOMMU a pinned block asks for huge pages only over the free huge blocks:
    // per NUMA node, every zone's blocks of at least the huge size.
    {
        std::istringstream text("Node 0, zone      DMA      1      1      1      1      1      1      "
                                "1      1      1      1      2\n"
                                "Node 0, zone   Normal    100      0      0      0      0      0      "
                                "0      0      0      3      5\n"
                                "Node 1, zone   Normal      7      7      7      7      7      7      "
                                "7      7      7      0      0\n");
        const auto nodes = ninfer::free_huge_block_bytes(text, 4096, 2ULL << 20U);
        const std::map<int, std::uint64_t> expected{{0, 36ULL << 20U}, {1, 0}};
        if (nodes != expected) {
            std::cerr << "free huge blocks per node read wrong\n";
            ++failures;
        }
        std::istringstream wide("Node 0, zone   Normal  0 0 0 0 0 0 0 0 0 3 5\n");
        if (ninfer::free_huge_block_bytes(wide, 4096, 4ULL << 20U) !=
            std::map<int, std::uint64_t>{{0, 20ULL << 20U}}) {
            std::cerr << "free blocks smaller than the huge size counted\n";
            ++failures;
        }
        std::istringstream other("no zones here\n");
        if (!ninfer::free_huge_block_bytes(other, 4096, 2ULL << 20U).empty()) {
            std::cerr << "a text without zone lines reads as free blocks\n";
            ++failures;
        }
    }
    CUDA_CHECK(cudaSetDevice(0));

    ninfer::DeviceBuffer empty;
    failures += expect_ptr(empty.p, nullptr, "empty device buffer pointer");
    failures += expect_size(empty.bytes, 0, "empty device buffer size");

    const std::array<std::uint8_t, 8> host_source{0, 1, 2, 3, 4, 5, 6, 7};
    std::array<std::uint8_t, 8> host_destination{};
    ninfer::DeviceBuffer buffer(host_source.size());
    buffer.copy_from_host(host_source.data(), host_source.size());
    buffer.copy_to_host(host_destination.data(), host_destination.size());
    if (host_destination != host_source) {
        ++failures;
        std::cerr << "device buffer round trip changed payload\n";
    }
    failures += expect_throws<std::out_of_range>(
        [&] { buffer.copy_from_host(host_source.data(), 2, buffer.bytes - 1); },
        "device buffer upload range");
    ninfer::DeviceBuffer moved_buffer(std::move(buffer));
    failures += expect_ptr(buffer.p, nullptr, "moved-from device buffer pointer");
    failures += expect_size(buffer.bytes, 0, "moved-from device buffer size");
    failures += expect_size(moved_buffer.bytes, host_source.size(), "moved device buffer size");

    ninfer::DeviceArena arena(1024);
    failures += expect_size(arena.capacity(), 1024, "arena.capacity");
    failures += expect_size(arena.used(), 0, "arena.used initial");
    failures += expect_size(arena.peak_used(), 0, "arena.peak initial");
    if (arena.base() == nullptr) {
        ++failures;
        std::cerr << "arena base is null\n";
    }

    auto* base       = static_cast<unsigned char*>(arena.base());
    ninfer::Tensor a = arena.alloc(ninfer::DType::BF16, {3, 5});
    failures += expect_ptr(a.data, base, "first allocation pointer");
    failures += expect_size(a.bytes(), 30, "first allocation bytes");
    failures += expect_size(arena.used(), 30, "arena.used after first allocation");
    failures += expect_size(arena.peak_used(), 30, "arena.peak after first allocation");

    ninfer::Tensor b = arena.alloc(ninfer::DType::U8, {17}, 64);
    failures += expect_ptr(b.data, base + 64, "second allocation pointer");
    if (reinterpret_cast<std::uintptr_t>(b.data) % 64 != 0) {
        ++failures;
        std::cerr << "second allocation is not 64-byte aligned\n";
    }
    failures += expect_size(arena.used(), 81, "arena.used after second allocation");
    failures += expect_size(arena.peak_used(), 81, "arena.peak after second allocation");

    const std::size_t used_before_scope = arena.used();
    void* transient_ptr                 = nullptr;
    std::size_t peak_after_transient    = 0;
    {
        auto outer_scope         = arena.scope();
        ninfer::Tensor transient = arena.alloc(ninfer::DType::U8, {11}, 128);
        transient_ptr            = transient.data;
        const std::size_t used   = arena.used();
        if (used <= used_before_scope) {
            ++failures;
            std::cerr << "transient allocation did not advance arena cursor\n";
        }
        {
            auto inner_scope = arena.scope();
            (void)arena.alloc(ninfer::DType::U8, {7}, 64);
        }
        failures += expect_size(arena.used(), used, "arena.used after nested scope");
        peak_after_transient = arena.peak_used();
    }
    failures += expect_size(arena.peak_used(), peak_after_transient, "arena.peak after scope exit");
    failures += expect_size(arena.used(), used_before_scope, "arena.used after scope exit");
    ninfer::Tensor reused = arena.alloc(ninfer::DType::U8, {5}, 128);
    failures += expect_ptr(reused.data, transient_ptr, "allocation after scope pointer");

    const std::size_t used_before_exception_scope = arena.used();
    failures += expect_throws<std::runtime_error>(
        [&] {
            auto exception_scope = arena.scope();
            (void)arena.alloc(ninfer::DType::U8, {9}, 64);
            throw std::runtime_error("scope unwind");
        },
        "arena scope exception");
    failures +=
        expect_size(arena.used(), used_before_exception_scope, "arena.used after exception scope");

    const std::size_t used_before_failures = arena.used();
    const std::size_t peak_before_failures = arena.peak_used();
    failures += expect_throws<std::bad_alloc>(
        [&] { (void)arena.alloc(ninfer::DType::FP32, {300}, 256); }, "arena oom");
    failures += expect_size(arena.used(), used_before_failures, "arena.used after oom");
    failures += expect_size(arena.peak_used(), peak_before_failures, "arena.peak after oom");

    arena.reset();
    failures += expect_size(arena.used(), 0, "arena.used after reset");
    failures += expect_size(arena.peak_used(), peak_before_failures, "arena.peak after reset");
    arena.reset_peak();
    failures += expect_size(arena.peak_used(), 0, "arena.peak after reset_peak on empty arena");
    ninfer::Tensor c = arena.alloc(ninfer::DType::U8, {4});
    failures += expect_ptr(c.data, base, "allocation after reset pointer");
    failures += expect_size(arena.peak_used(), 4, "arena.peak after reset allocation");

    ninfer::DeviceArena moved(std::move(arena));
    if (arena.base() != nullptr || arena.capacity() != 0 || arena.used() != 0) {
        ++failures;
        std::cerr << "move construction did not clear source arena\n";
    }
    failures += expect_size(arena.peak_used(), 0, "moved-from arena peak");
    failures += expect_size(moved.capacity(), 1024, "moved arena capacity");
    failures += expect_size(moved.peak_used(), 4, "moved arena peak");

    void* external = nullptr;
    CUDA_CHECK(cudaMalloc(&external, 512));
    {
        ninfer::DeviceArena borrowed(ninfer::DeviceSpan{external, 512});
        failures += expect_ptr(borrowed.base(), external, "borrowed arena base");
        failures += expect_size(borrowed.capacity(), 512, "borrowed arena capacity");
        const ninfer::Tensor item = borrowed.alloc(ninfer::DType::U8, {17}, 64);
        failures += expect_ptr(item.data, external, "borrowed arena allocation");
        failures += expect_size(borrowed.used(), 17, "borrowed arena used");
    }
    CUDA_CHECK(cudaMemset(external, 0, 512));
    CUDA_CHECK(cudaFree(external));

    ninfer::PinnedHostBuffer pinned(128);
    if (pinned.data() == nullptr) {
        ++failures;
        std::cerr << "pinned data is null\n";
    }
    failures += expect_size(pinned.size(), 128, "pinned.size");
    std::memset(pinned.data(), 0x5a, pinned.size());

#if defined(NINFER_TEST_LINK_WRAP)
    bool can_register = true;
    for (int rank = 0; rank < count; ++rank) {
        int usable = 0;
        CUDA_CHECK(
            cudaDeviceGetAttribute(&usable, cudaDevAttrCanUseHostPointerForRegisteredMem, rank));
        can_register = can_register && usable;
    }
#endif
    {
        // A large buffer pins through HostPages where every device reads registered memory at its
        // host address, and through cudaHostAlloc elsewhere; either way it counts as pinned and a
        // device reads it at its host address.
        constexpr std::size_t kLarge = 64ULL << 20U;
#if defined(NINFER_TEST_LINK_WRAP)
        pins = {};
#endif
        ninfer::PinnedHostBuffer large(kLarge);
        failures += expect_size(large.size(), kLarge, "large pinned size");
#if defined(NINFER_TEST_LINK_WRAP)
        failures += expect_size(pins.registrations, can_register ? 1 : 0, "registration attempts");
        std::cout << "64 MiB pin: registrations=" << pins.registrations
                  << " allocations=" << pins.allocations << '\n';
#endif
        // Every rank must be able to use the original pointer, even for the final page.
        auto* const tail = static_cast<unsigned char*>(large.data()) + kLarge - 4096;
        std::memset(tail, 0x3c, 4096);
        for (int rank = 0; rank < count; ++rank) {
            CUDA_CHECK(cudaSetDevice(rank));
            cudaPointerAttributes attributes{};
            CUDA_CHECK(cudaPointerGetAttributes(&attributes, large.data()));
            if (attributes.type != cudaMemoryTypeHost || attributes.devicePointer != large.data()) {
                return fail("large pinned buffer is not device-readable at its host address");
            }
            ninfer::DeviceBuffer device(4096);
            CUDA_CHECK(cudaMemcpy(device.p, tail, 4096, cudaMemcpyDeviceToDevice));
            std::array<unsigned char, 4096> back{};
            CUDA_CHECK(cudaMemcpy(back.data(), device.p, back.size(), cudaMemcpyDeviceToHost));
            if (std::memcmp(back.data(), tail, back.size()) != 0) {
                return fail("a device copy from the large pinned buffer read other bytes");
            }
        }
        CUDA_CHECK(cudaSetDevice(0));
        void* const address = large.data();
        ninfer::PinnedHostBuffer moved(std::move(large));
        failures += expect_ptr(moved.data(), address, "moved large pinned data");
        failures += expect_ptr(large.data(), nullptr, "moved-from large pinned data");
        ninfer::PinnedHostBuffer target(kLarge);
        target = std::move(moved);
        failures += expect_ptr(target.data(), address, "move-assigned large pinned data");
        // Move assignment between a small buffer and a large one releases each kind of block.
        ninfer::PinnedHostBuffer small(128);
        small = std::move(target);
        failures +=
            expect_ptr(small.data(), address, "large buffer move-assigned over a small one");
        ninfer::PinnedHostBuffer other_small(128);
        void* const other_address = other_small.data();
        small                     = std::move(other_small);
        failures +=
            expect_ptr(small.data(), other_address, "small buffer move-assigned over a large one");
    }

#if defined(NINFER_TEST_LINK_WRAP)
    // Refusing a registration must leave a usable portable allocation. Refusing both
    // must preserve the exception that lets the caller retry with a smaller pool.
    constexpr std::size_t bytes = (64ULL << 20U) + 1;
    pins                        = {.refuse_registration = true};
    {
        ninfer::PinnedHostBuffer retry(bytes);
        failures += expect_size(pins.registrations, can_register ? 1 : 0, "registration refused");
        failures += expect_size(pins.allocations, 1, "portable allocation after refusal");
        cudaPointerAttributes attributes{};
        CUDA_CHECK(cudaPointerGetAttributes(&attributes, retry.data()));
        failures += expect_ptr(attributes.devicePointer, retry.data(), "retry device address");
    }
    pins = {.refuse_registration = true, .refuse_allocation = true};
    failures += expect_throws<ninfer::HostMemoryExhausted>(
        [&] { ninfer::PinnedHostBuffer refused(bytes); }, "both pin methods refused");
    CUDA_CHECK(cudaGetLastError());
    pins = {};
#endif
    return failures == 0 ? 0 : fail("arena test failed");
}
