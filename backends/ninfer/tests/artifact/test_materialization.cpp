#include "artifact/binder.h"
#include "artifact/fixture.h"
#include "artifact/selection.h"
#include "artifact/transcode.h"
#include "artifact/views.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/evictable_weight_pool.h"
#include "core/host_pages.h"
#include "core/qtype.h"
#include "cuda_availability.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::test {
void materialization_cuda_errors(DeviceContext& device);
}

namespace {

using namespace ninfer;
using namespace ninfer::artifact;
using namespace ninfer::test::artifact_fixture;

void materialization(DeviceContext& device) {
    Fixture fixture;
    fixture.write(true);
    std::optional<MaterializedArtifact> backing;
    ParameterReference row;
    ObjectHandle quantized;
    ObjectHandle divisors;
    ObjectHandle resource;
    const std::byte* original_host = nullptr;
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        (void)binder.parameter("matrix", {2, 130});
        row       = binder.parameter("row", {1, 130});
        quantized = reader.find("q5");
        divisors  = reader.find("divisors");
        (void)binder.parameter("values", {2}, Residency::Host, QType::FP32);
        binder.require_device(divisors);
        resource      = binder.resource("text", "tokenizer.json");
        original_host = binder.host_object(divisors).data();
        backing.emplace(materialize(reader, std::move(binder).finish(), device));
    }
    const auto& stats = backing->stats();
    require(stats.device_object_count == 2 && stats.h2d_bytes == 536 &&
                stats.device_capacity_bytes == 776 && stats.retained_host_bytes == 13,
            "resident parents were duplicated or file gaps were allocated");
    require(backing->host_bytes(divisors).data() == original_host,
            "retained Host bytes moved after creating borrowed resource views");
    require(backing->host_bytes(resource).size() == 5,
            "Host resource was lost after Reader destruction");
    const auto view   = bind_view(row, *backing);
    const auto native = native_weight(view);
    require(native.n == 1 && native.k == 130 &&
                native.payload == backing->device_parent(quantized).data,
            "row view no longer refers to its owning parent");
    std::vector<std::byte> downloaded(528);
    CUDA_CHECK(cudaMemcpy(downloaded.data(), backing->device_parent(quantized).data,
                          downloaded.size(), cudaMemcpyDeviceToHost));
    require(std::equal(downloaded.begin(), downloaded.end(), fixture.payload.begin() + 256),
            "cross-file upload changed encoded parent bytes");
    std::array<std::byte, 8> values{};
    CUDA_CHECK(cudaMemcpy(values.data(), backing->device_parent(divisors).data, values.size(),
                          cudaMemcpyDeviceToHost));
    require(std::equal(values.begin(), values.end(), backing->host_bytes(divisors).begin()),
            "Host/device demand did not retain identical bytes");
    std::array<std::byte, 1> code{};
    CUDA_CHECK(cudaMemcpy(code.data(), native.qdata, 1, cudaMemcpyDeviceToHost));
    require(code[0] == std::byte{0x52}, "native row pointer addressed a different row");
}

// WeightValues::Zero: the same arenas and pinned block as a stored load, without the weights'
// bytes. Host objects and resources keep theirs.
void zero_weights(DeviceContext& device) {
    Fixture fixture;
    fixture.write(true);
    const auto load = [&](WeightValues weights) {
        Reader reader(fixture.entry, {}, weights);
        Binder binder(reader);
        (void)binder.parameter("matrix", {2, 130});
        binder.require_pinned(reader.find("divisors"), false);
        (void)binder.resource("text", "tokenizer.json");
        return materialize(reader, std::move(binder).finish(), device);
    };
    Reader reader(fixture.entry);
    const auto matrix   = reader.find("q5");
    const auto divisors = reader.find("divisors");
    const auto stored   = load(WeightValues::Stored);
    const auto zero     = load(WeightValues::Zero);
    require(zero.stats().device_capacity_bytes == stored.stats().device_capacity_bytes &&
                zero.stats().device_object_count == stored.stats().device_object_count &&
                zero.stats().pinned_bytes == stored.stats().pinned_bytes &&
                zero.stats().retained_host_bytes == stored.stats().retained_host_bytes,
            "zero weights took other memory than stored ones");
    require(zero.stats().h2d_bytes == 0 && stored.stats().h2d_bytes != 0,
            "zero weights were uploaded");
    std::vector<std::byte> actual(528, std::byte{1});
    CUDA_CHECK(cudaMemcpy(actual.data(), zero.device_parent(matrix).data, actual.size(),
                          cudaMemcpyDeviceToHost));
    require(
        std::all_of(actual.begin(), actual.end(), [](std::byte b) { return b == std::byte{0}; }),
        "a zero device weight holds other bytes");
    const std::byte* pinned = zero.pinned_parent(divisors).data;
    require(std::all_of(pinned, pinned + 8, [](std::byte b) { return b == std::byte{0}; }),
            "a zero pinned weight holds other bytes");
}

// Residency::PinnedOrFiles: objects that may stay in the artifact's files follow the required
// ones, the block ends where MaterializeOptions::files_after_bytes does, and an object it does not
// hold has no pinned parent and an empty view. HostPages pins a prefix in parts and gives the rest
// back.
void pinned_or_files(DeviceContext& device) {
    Fixture fixture;
    fixture.write(true);
    const auto page_locked = [](const void* p) {
        cudaPointerAttributes attributes{};
        CUDA_CHECK(cudaPointerGetAttributes(&attributes, p));
        return attributes.type == cudaMemoryTypeHost;
    };
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        const auto divisors = reader.find("divisors");
        binder.require_pinned(divisors, true);
        const auto row  = binder.parameter("row", {1, 130}, Residency::Pinned);
        const auto plan = std::move(binder).finish();
        require(plan.pinned_objects.size() == 2 && plan.pinned_objects[0].object == reader.find("q5") &&
                    !plan.pinned_objects[0].files_fallback && plan.pinned_objects[1].files_fallback,
                "an object that may stay in the files was planned ahead of a required one");
        auto backing = materialize(reader, MaterializationPlan(plan), device, nullptr, nullptr,
                                   {.files_after_bytes = 0});
        require(backing.pinned(reader.find("q5")) && !backing.pinned(divisors) &&
                    backing.stats().files_bytes == 8 && backing.stats().files_object_count == 1 &&
                    backing.stats().pinned_bytes == 528 &&
                    backing.stats().pinned_or_files_bytes == 0 &&
                    backing.stats().pinned_block_end == PinnedBlockEnd::Cap,
                "a zero budget pinned an object that may stay in the files");
        const auto view = bind_view(row, backing);
        // Pinned parents are used by CPU consumers as well as CUDA. They must address the host
        // block, even on devices where a registered allocation has a different device alias.
        require(view.parts.front().parent->data == backing.pinned_block().data(),
                "pinned parent does not point to the CPU-readable host block");
        require(page_locked(view.parts.front().parent->data) &&
                    std::equal(backing.pinned_block().begin(), backing.pinned_block().end(),
                               fixture.payload.begin() + 256),
                "the required object lost its pinned bytes beside a file object");
    }
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        const auto row      = binder.parameter("row", {1, 130}, Residency::PinnedOrFiles);
        const auto divisors = reader.find("divisors");
        binder.require_pinned(divisors, true);
        const auto plan = std::move(binder).finish();
        auto held = materialize(reader, MaterializationPlan(plan), device, nullptr, nullptr,
                                {.files_after_bytes = 528});
        require(held.pinned(reader.find("q5")) && !held.pinned(divisors) &&
                    held.stats().files_bytes == 8 && held.stats().pinned_object_count == 1 &&
                    held.stats().pinned_or_files_bytes == 528 &&
                    held.stats().pinned_block_end == PinnedBlockEnd::Cap,
                "the budget did not end the block after the objects it holds");
        const auto view = bind_view(row, held);
        require(!view.parts.empty() && page_locked(view.parts.front().parent->data) &&
                    std::equal(view.parts.front().parent->data,
                               view.parts.front().parent->data + 528,
                               fixture.payload.begin() + 256),
                "a pinned PinnedOrFiles object does not hold its bytes");
        auto files = materialize(reader, MaterializationPlan(plan), device, nullptr, nullptr,
                                 {.files_after_bytes = 0});
        require(!files.pinned(reader.find("q5")) && files.pinned_block().empty() &&
                    files.stats().files_object_count == 2 && files.stats().pinned_bytes == 0 &&
                    bind_view(row, files).parts.empty(),
                "an object left in the files kept a pinned parent or a view");
        auto all = materialize(reader, MaterializationPlan(plan), device);
        require(all.pinned(reader.find("q5")) && all.pinned(divisors) &&
                    all.stats().files_bytes == 0 && all.stats().files_object_count == 0 &&
                    all.stats().pinned_or_files_bytes == 536 &&
                    all.stats().pinned_block_end == PinnedBlockEnd::Complete,
                "without a budget the host left objects it could pin in the files");
    }
    {
        // Pieces of such objects take the block's room when the whole objects do not fit.
        Reader reader(fixture.entry);
        Binder binder(reader);
        const auto row      = binder.parameter("row", {1, 130}, Residency::PinnedOrFiles);
        const auto divisors = reader.find("divisors");
        const auto q5       = reader.find("q5");
        binder.require_pinned(divisors, true);
        auto plan           = std::move(binder).finish();
        plan.pinned_pieces  = {{q5, 128, 256}, {divisors, 0, 8}, {q5, 0, 128}};
        auto some = materialize(reader, MaterializationPlan(plan), device, nullptr, nullptr,
                                {.files_after_bytes = 300});
        const std::array pieces{some.pinned_bytes(q5, 128, 256), some.pinned_bytes(divisors, 0, 8)};
        require(pieces[0] && pieces[1] && !some.pinned_bytes(q5, 0, 128),
                "the block did not take the leading pieces that fit");
        require(some.pinned_bytes(q5, 200, 184) == pieces[0] + 72 &&
                    !some.pinned_bytes(q5, 200, 185) && !some.pinned_bytes(q5, 127, 8) &&
                    !some.pinned_bytes(q5, 384, 8) && !some.pinned_bytes(divisors, 4, 8),
                "bytes outside the held pieces count as pinned");
        const auto stored = [&](ObjectHandle object, std::size_t begin) {
            return fixture.payload.begin() +
                   std::ptrdiff_t(reader.directory().tensor(object).offset + begin);
        };
        require(page_locked(pieces[0]) && page_locked(pieces[1]) &&
                    std::equal(pieces[0], pieces[0] + 256, stored(q5, 128)) &&
                    std::equal(pieces[1], pieces[1] + 8, stored(divisors, 0)),
                "a pinned piece does not hold its stored bytes");
        std::array<std::byte, 256> read{};
        CUDA_CHECK(cudaMemcpy(read.data(), some.pinned_device_alias(pieces[0], read.size()),
                              read.size(), cudaMemcpyDefault));
        require(std::equal(read.begin(), read.end(), pieces[0]),
                "a pinned piece's device alias reads other bytes");
        require(!some.pinned(q5) && !some.pinned(divisors) && bind_view(row, some).parts.empty() &&
                    some.stats().files_bytes == 528 + 8 - 264 &&
                    some.stats().pinned_or_files_bytes == 264 &&
                    some.stats().pinned_block_end == PinnedBlockEnd::Cap,
                "an object held in pieces counts as pinned whole");
        auto more = materialize(reader, MaterializationPlan(plan), device, nullptr, nullptr,
                                {.files_after_bytes = 400});
        const auto* first = more.pinned_bytes(q5, 0, 128);
        require(first && first + 128 == more.pinned_bytes(q5, 128, 256) &&
                    std::equal(first, first + 384, stored(q5, 0)) &&
                    more.pinned_registration(first) == more.pinned_block().data() &&
                    !more.pinned_registration(fixture.payload.data()),
                "neighbouring pieces do not lie as they are stored");
        auto all = materialize(reader, MaterializationPlan(plan), device);
        const auto* whole = all.pinned_parent(q5).data;
        require(all.pinned(q5) && all.pinned(divisors) &&
                    all.pinned_bytes(q5, 0, 528) == whole &&
                    !all.pinned_bytes(q5, 400, 129),
                "the block took pieces though the whole objects fit");
        plan.pinned_pieces = {{q5, 400, 129}};
        rejects<ArtifactError>(
            [&] {
                (void)materialize(reader, MaterializationPlan(plan), device, nullptr, nullptr,
                                  {.files_after_bytes = 0});
            },
            "a piece past its object's end was accepted");
    }
    {
        // The pieces the pinned block leaves go to the locked block, in the same order, while they
        // fit MaterializeOptions::locked_after_bytes and the available memory: ordinary host
        // memory that holds their stored bytes. Without pieces it holds whole objects.
        Reader reader(fixture.entry);
        Binder binder(reader);
        (void)binder.parameter("row", {1, 130}, Residency::PinnedOrFiles);
        const auto divisors = reader.find("divisors");
        const auto q5       = reader.find("q5");
        binder.require_pinned(divisors, true);
        auto plan          = std::move(binder).finish();
        const auto stored  = [&](ObjectHandle object, std::size_t begin) {
            return fixture.payload.begin() +
                   std::ptrdiff_t(reader.directory().tensor(object).offset + begin);
        };
        plan.pinned_pieces = {{q5, 128, 256}, {divisors, 0, 8}, {q5, 384, 144}, {q5, 0, 128}};
        // A piece costs its bytes and an alignment's 64 of the budget.
        auto one = materialize(reader, MaterializationPlan(plan), device, nullptr, nullptr,
                               {.files_after_bytes = 300, .locked_after_bytes = 144 + 64});
        const auto* tail = one.locked_bytes(q5, 384, 144);
        require(tail && !one.locked_bytes(q5, 0, 128) && !one.locked_bytes(q5, 128, 256) &&
                    one.pinned_bytes(q5, 128, 256) && !one.pinned_bytes(q5, 384, 144),
                "the locked block did not take the next piece the pinned block left");
        require(std::equal(tail, tail + 144, stored(q5, 384)) && !page_locked(tail) &&
                    one.locked_bytes(q5, 400, 128) == tail + 16 && !one.locked_bytes(q5, 400, 129),
                "a locked piece does not hold its stored bytes in ordinary memory");
        require(one.stats().locked_bytes == 144 && one.stats().files_bytes == 528 + 8 - 264,
                "the locked bytes are not counted among those the pinned block left");
        auto both = materialize(reader, MaterializationPlan(plan), device, nullptr, nullptr,
                                {.files_after_bytes = 300});
        const auto* head = both.locked_bytes(q5, 0, 128);
        require(head && std::equal(head, head + 128, stored(q5, 0)) &&
                    both.locked_bytes(q5, 384, 144) && both.stats().locked_bytes == 272,
                "the available memory did not hold every piece the pinned block left");
        auto none = materialize(reader, MaterializationPlan(plan), device, nullptr, nullptr,
                                {.files_after_bytes = 300, .locked_after_bytes = 0});
        require(!none.locked_bytes(q5, 0, 128) && !none.locked_bytes(q5, 384, 144) &&
                    none.stats().locked_bytes == 0,
                "a zero locked budget held pieces");
        plan.pinned_pieces.clear();
        auto whole = materialize(reader, MaterializationPlan(plan), device, nullptr, nullptr,
                                 {.files_after_bytes = 0});
        const auto* object = whole.locked_bytes(q5, 0, 528);
        require(object && std::equal(object, object + 528, stored(q5, 0)) &&
                    whole.locked_bytes(divisors, 0, 8) && !whole.pinned(q5) &&
                    whole.stats().locked_bytes == 536 && whole.stats().files_bytes == 536,
                "the locked block did not hold the whole objects the pinned block left");
    }
    {
        // What the pinned block leaves of a Windows budget: 4 GiB for later pins, or what a KV
        // cache that streams from host memory needs with its margin where that is more. An explicit
        // cap replaces the estimate but leaves that cache its room.
        constexpr std::uint64_t kMiB = 1ULL << 20;
        require(block_headroom({}) == 4096 * kMiB &&
                    block_headroom({.later_pins_bytes = 100 * kMiB}) == 4196 * kMiB,
                "the automatic headroom changed");
        require(block_headroom({.required_pins_bytes = 1000 * kMiB}) == 4096 * kMiB &&
                    block_headroom({.required_pins_bytes = 7594 * kMiB}) == (7594 + 512) * kMiB,
                "a streamed KV cache larger than the automatic headroom lost its room");
        require(!block_headroom({.files_after_bytes = 14000 * kMiB}) &&
                    block_headroom({.files_after_bytes   = 14000 * kMiB,
                                    .required_pins_bytes = 3797 * kMiB}) == (3797 + 512) * kMiB,
                "an explicit cap took the room of a streamed KV cache");
    }
    {
        constexpr std::size_t kPart = 64 << 10;
        HostPages pages(3 * kPart);
        for (std::size_t i = 0; i < pages.size(); i += 4096) { pages.data()[i] = std::byte(i >> 12); }
        const std::array<std::size_t, 3> ends{kPart, 2 * kPart, 3 * kPart};
        require(pages.pin_prefix(ends, 2 * kPart + 100, true) == 2 * kPart && pages.size() == 2 * kPart,
                "pin_prefix pinned past its limit");
        require(page_locked(pages.data()) && page_locked(pages.data() + kPart + 8) &&
                    pages.data()[kPart] == std::byte(kPart >> 12),
                "pin_prefix lost a part's pages or bytes");
        for (const std::size_t offset : {std::size_t{0}, kPart - 1, kPart, 2 * kPart - 1}) {
            void* part_alias = nullptr;
            const std::size_t part_start = offset < kPart ? 0 : kPart;
            CUDA_CHECK(cudaHostGetDevicePointer(&part_alias, pages.data() + part_start, 0));
            require(pages.device_alias(offset, 1) ==
                        static_cast<const std::byte*>(part_alias) + (offset - part_start),
                    "mapped prefix used the wrong part's device alias");
            std::byte actual{};
            CUDA_CHECK(cudaMemcpy(&actual, pages.device_alias(offset, 1), 1, cudaMemcpyDefault));
            require(actual == pages.data()[offset], "device alias reads the wrong pinned byte");
        }
        rejects<std::out_of_range>([&] { (void)pages.device_alias(kPart - 1, 2); },
                "mapped alias crossing separate registrations was accepted");
    }
    {
        // A part the host refuses (here: already registered) ends the block, and the refusal is
        // not left as the thread's last CUDA error for the next launch check to fail on.
        constexpr std::size_t kPart = 64 << 10;
        HostPages pages(3 * kPart);
        CUDA_CHECK(cudaHostRegister(pages.data() + kPart, kPart, cudaHostRegisterDefault));
        const std::array<std::size_t, 3> ends{kPart, 2 * kPart, 3 * kPart};
        const std::size_t pinned  = pages.pin_prefix(ends, 3 * kPart);
        const cudaError_t pending = cudaGetLastError();
        CUDA_CHECK(cudaHostUnregister(pages.data() + kPart));
        require(pinned == kPart && pages.size() == kPart && page_locked(pages.data()),
                "a refused part did not end the pinned block after the parts before it");
        require(pending == cudaSuccess, "a refused part left its error pending");
    }
    {
        // After a refusal the parts before it give back at least the headroom, the last first,
        // and none that begins below the floor; without a refusal the headroom stays pinned.
        constexpr std::size_t kPart = 64 << 10;

        struct Case {
            std::size_t headroom, floor, refused_at, pinned;
        };

        for (const Case c : {Case{kPart, 0, 3, 2 * kPart}, Case{kPart + 1, 0, 3, kPart},
                             Case{3 * kPart, kPart, 3, kPart}, Case{0, 0, 3, 3 * kPart},
                             Case{kPart, 0, 4, 4 * kPart}}) {
            HostPages pages(4 * kPart);
            if (c.refused_at < 4) {
                CUDA_CHECK(cudaHostRegister(pages.data() + c.refused_at * kPart, kPart,
                                            cudaHostRegisterDefault));
            }
            const std::array<std::size_t, 4> ends{kPart, 2 * kPart, 3 * kPart, 4 * kPart};
            const std::size_t pinned =
                pages.pin_prefix(ends, 4 * kPart, false, c.headroom, c.floor);
            const bool released_locked = pinned < 3 * kPart && page_locked(pages.data() + pinned);
            if (c.refused_at < 4) {
                CUDA_CHECK(cudaHostUnregister(pages.data() + c.refused_at * kPart));
            }
            require(pinned == c.pinned && pages.size() == c.pinned &&
                        (pinned == 0 || page_locked(pages.data())),
                    "a refusal gave back the wrong parts");
            require(!released_locked, "a part given back after a refusal stayed page-locked");
        }
    }
}

// Overlay Vision residency plans: an evict-ranked object lands in a chunk-aligned arena tail that
// an eviction pool can borrow whole, and a pinned object lands in the page-locked block instead of
// device memory.
void overlay_placement(DeviceContext& device) {
    constexpr std::uint64_t kChunk = EvictableWeightPool::kChunkBytes;
    Fixture fixture;
    fixture.write(true);
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        const auto matrix   = binder.parameter("matrix", {2, 130});
        const auto divisors = reader.find("divisors");
        binder.require_device(divisors);
        binder.evict_device(divisors, 700);
        const auto plan = std::move(binder).finish(kChunk);
        require(plan.device_objects.size() == 2 && plan.device_objects.front().offset == 0 &&
                    plan.evictable_tail_offset == kChunk && plan.evictable_tail_bytes == 8 &&
                    plan.device_objects.back().offset == kChunk &&
                    plan.device_capacity(0) == kChunk + 8,
                "evict-ranked object was not planned into a chunk-aligned arena tail");
        if (!EvictableWeightPool::supported(device)) {
            std::cout << "note: VMM unsupported, overlay transaction not exercised\n";
        } else {
            auto pool = std::make_unique<EvictableWeightPool>(
                device, EvictableWeightPool::Config{
                            .arena_bytes = static_cast<std::size_t>(plan.device_capacity(0)),
                            .evictable_tail_bytes =
                                static_cast<std::size_t>(plan.evictable_tail_bytes),
                        });
            auto backing = materialize(reader, MaterializationPlan(plan), device, nullptr,
                                       std::move(pool));
            EvictableWeightPool* const live = backing.weight_pool();
            require(live != nullptr, "pool-backed materialization dropped its pool");
            live->capture_window_mirror(kChunk, device.transfer_stream);
            const std::byte* const resident  = backing.device_parent(reader.find("q5")).data;
            const std::byte* const evictable = backing.device_parent(divisors).data;
            std::array<std::byte, 8> before{};
            CUDA_CHECK(cudaMemcpy(before.data(), evictable, before.size(),
                                  cudaMemcpyDeviceToHost));
            {
                auto transaction = live->evict(kChunk, device.stream);
                require(transaction.leased().bytes == kChunk,
                        "overlay window borrowed an unexpected extent");
                CUDA_CHECK(cudaMemsetAsync(transaction.leased().data, 0x5A, kChunk, device.stream));
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
            }
            require(!live->poisoned(), "closing the overlay window poisoned the pool");
            require(backing.device_parent(divisors).data == evictable &&
                        backing.device_parent(reader.find("q5")).data == resident,
                    "weight addresses moved across an overlay window");
            std::array<std::byte, 8> after{};
            CUDA_CHECK(cudaMemcpy(after.data(), evictable, after.size(), cudaMemcpyDeviceToHost));
            require(after == before, "evict-ranked bytes were not restored from the mirror");
            std::array<std::byte, 4> head{};
            CUDA_CHECK(cudaMemcpy(head.data(), resident, head.size(), cudaMemcpyDeviceToHost));
            require(head[0] == std::byte{0x31}, "a resident object was inside the borrowed chunk");
            (void)matrix;
        }
    }
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        const auto row = binder.parameter("row", {1, 130}, Residency::Pinned);
        const auto plan = std::move(binder).finish();
        require(plan.device_capacity(0) == 0 && plan.pinned_objects.size() == 1 &&
                    plan.pinned_capacity_bytes == 528,
                "pinned residency did not plan the page-locked block");
        auto backing = materialize(reader, MaterializationPlan(plan), device);
        require(backing.stats().pinned_bytes == 528 && backing.pinned_block().size() == 528 &&
                    !backing.has_device(reader.find("q5")),
                "pinned object received device backing or was not accounted");
        const auto view = bind_view(row, backing);
        require(view.parts.front().parent->data == backing.pinned_block().data(),
                "pinned view does not address the pinned block");
        require(std::equal(backing.pinned_block().begin(), backing.pinned_block().end(),
                           fixture.payload.begin() + 256),
                "pinned block content differs from the artifact payload");
        cudaPointerAttributes attributes{};
        CUDA_CHECK(cudaPointerGetAttributes(&attributes, backing.pinned_block().data()));
        require(attributes.type == cudaMemoryTypeHost, "the pinned block was not page-locked");
    }
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        (void)binder.parameter("matrix", {2, 130});
        binder.require_pinned(reader.find("q5"));
        rejects([&] { (void)std::move(binder).finish(); },
                "an object with both device and pinned placement was accepted");
    }
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        const auto row  = binder.parameter("row", {1, 130}, Residency::Mapped);
        const auto plan = std::move(binder).finish();
        require(plan.device_capacity(0) == 0 && plan.pinned_objects.empty() &&
                    plan.mapped_objects.size() == 1 && plan.mapped_capacity_bytes == 528,
                "mapped residency did not plan the mapped block");
        auto backing = materialize(reader, MaterializationPlan(plan), device);
        require(backing.stats().mapped_bytes == 528 && backing.stats().pinned_bytes == 528 &&
                    backing.pinned_block().empty() && !backing.has_device(reader.find("q5")),
                "mapped object received other backing or was not accounted");
        const auto view   = bind_view(row, backing);
        const auto* alias = view.parts.front().parent->data;
        cudaPointerAttributes attributes{};
        CUDA_CHECK(cudaPointerGetAttributes(&attributes, alias));
        require(attributes.type == cudaMemoryTypeHost && attributes.devicePointer == alias,
                "the mapped view does not address the device's mapping of page-locked memory");
        // Read the bytes back through the device address the kernels use.
        std::vector<std::byte> read(528);
        CUDA_CHECK(cudaMemcpy(read.data(), alias, read.size(), cudaMemcpyDeviceToHost));
        require(std::equal(read.begin(), read.end(), fixture.payload.begin() + 256),
                "mapped block content differs from the artifact payload");
    }
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        (void)binder.parameter("matrix", {2, 130});
        binder.require_mapped(reader.find("q5"));
        rejects([&] { (void)std::move(binder).finish(); },
                "an object with both device and mapped placement was accepted");
    }
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        binder.require_pinned(reader.find("q5"));
        binder.require_mapped(reader.find("q5"));
        rejects([&] { (void)std::move(binder).finish(); },
                "an object with both pinned and mapped placement was accepted");
    }
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        const auto row = binder.parameter("row", {1, 130}, Residency::Registered);
        (void)binder.parameter("matrix", {2, 130}, Residency::Registered);
        const auto* original = binder.host_object(reader.find("q5")).data();
        auto backing = materialize(reader, std::move(binder).finish(), device);
        auto moved = std::move(backing);
        const auto view = bind_view(row, moved);
        require(view.parts.front().parent->data == original && moved.stats().pinned_object_count == 1 &&
                    moved.stats().pinned_bytes == 528 && moved.stats().retained_host_bytes == 528,
                "registered parent moved, duplicated or lost its accounting");
        cudaPointerAttributes attributes{};
        CUDA_CHECK(cudaPointerGetAttributes(&attributes, original));
        require(attributes.type == cudaMemoryTypeHost, "Host object was not registered for DMA");
        DeviceBuffer copied(528);
        CUDA_CHECK(cudaMemcpyAsync(copied.p, original, 528, cudaMemcpyHostToDevice, device.transfer_stream));
        CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
        std::vector<std::byte> actual(528);
        copied.copy_to_host(actual.data(), actual.size());
        require(std::equal(actual.begin(), actual.end(), fixture.payload.begin() + 256),
                "registered object DMA changed its encoded bytes");
    }
}

void failure_and_host_only(DeviceContext& device) {
    Fixture fixture;
    fixture.write();
    {
        std::fstream part(fixture.directory / "weights-second.bin",
                          std::ios::binary | std::ios::in | std::ios::out);
        part.seekp(16);
        part.put(0);
    }
    {
        Reader reader(fixture.entry);
        Binder binder(reader);
        (void)binder.parameter("matrix", {2, 130});
        rejects([&] { (void)materialize(reader, std::move(binder).finish(), device); },
                "invalid required continuation was uploaded");
    }
    fixture.write();
    Reader reader(fixture.entry);
    Binder binder(reader);
    const auto resource = binder.resource("text", "tokenizer.json");
    auto backing        = materialize(reader, std::move(binder).finish(), device);
    require(backing.stats().device_capacity_bytes == 0 && backing.stats().h2d_bytes == 0 &&
                backing.host_bytes(resource).size() == 5,
            "Host-only demand allocated device weights");
    materialization(device);
}

// Column halves of a row-split object, as tensor-parallel ranks select them, on one device. One
// half alone has back-to-back destination lines, packed on the host before one copy; both halves
// interleave their lines in the file, which leave as 2D copies. Two rows leave alignment between
// a piece's planes that no run fills: each piece must hold exactly its selected bytes and zeros.
void selected_upload(DeviceContext& device) {
    Fixture fixture;
    fixture.write(true);
    const ObjectSelection halves[] = {{.rows = {{0, 2}}, .columns = {{0, 128}}},
                                      {.rows = {{0, 2}}, .columns = {{128, 130}}}};
    for (const std::size_t count : {1U, 2U}) {
        Reader reader(fixture.entry);
        Binder binder(reader);
        const ObjectHandle q5 = reader.find("q5");
        std::vector<ObjectHandle> pieces;
        for (std::size_t i = 0; i < count; ++i) {
            pieces.push_back(binder.select_device(q5, halves[i], 0));
        }
        const auto stored    = reader.read_object(q5);
        const auto& geometry = reader.geometry(q5);
        auto backing         = materialize(reader, std::move(binder).finish(), device);
        for (std::size_t i = 0; i < count; ++i) {
            std::vector<std::byte> want(selected_geometry(geometry, halves[i]).bytes);
            for (const auto& run : selected_runs(geometry, halves[i])) {
                std::memcpy(want.data() + run.destination, stored.data() + run.source, run.bytes);
            }
            std::vector<std::byte> got(want.size());
            CUDA_CHECK(cudaMemcpy(got.data(), backing.device_parent(pieces[i]).data, got.size(),
                                  cudaMemcpyDeviceToHost));
            if (got != want) {
                const auto mismatch = std::mismatch(got.begin(), got.end(), want.begin());
                std::cerr << "selection " << count << '/' << i << " mismatch byte "
                          << (mismatch.first - got.begin()) << " got="
                          << std::to_integer<unsigned>(*mismatch.first) << " expected="
                          << std::to_integer<unsigned>(*mismatch.second) << '\n';
            }
            require(got == want, "a selected piece differs from its selected bytes");
        }
    }
}

// Pieces of an NVFP4 object on one rank, as tensor-parallel shares of q, k and v from one stored
// object: a piece of several row ranges, and a second piece of the same object. Each piece holds
// its selected bytes, its divisor words among them (a single-divisor object's word goes to both
// pieces, read once), and binds the divisor of its first stored row.
void selected_nvfp4(DeviceContext& device) {
    const std::uint64_t shape[] = {512, 128};
    const std::array divisor_values{0.5F, 1.5F, 2.5F, 3.5F};
    for (const std::uint64_t divisors : {1U, 4U}) {
        const auto geometry = weight_geometry(QType::NVFP4, QuantLayout::BlockScaleK16M128x4, shape,
                                              divisors);
        Fixture fixture;
        constexpr std::uint64_t offset = 4096;
        fixture.root["objects"].push_back({{"id", "nvfp4"},
                                           {"kind", "tensor"},
                                           {"shape", {shape[0], shape[1]}},
                                           {"format", "nvfp4"},
                                           {"layout", "block_scale_k16_m128x4_v1"},
                                           {"offset", offset},
                                           {"bytes", geometry.bytes},
                                           {"divisors", divisors}});
        fixture.payload.resize(offset + geometry.bytes);
        for (std::uint64_t i = 0; i < geometry.divisor_offset; ++i) {
            fixture.payload[offset + i] = std::byte((i * 2654435761ULL) >> 13);
        }
        for (std::uint64_t d = 0; d < divisors; ++d) {
            put_word(fixture.payload, offset + geometry.divisor_offset + d * 4,
                     std::bit_cast<std::uint32_t>(divisor_values[d]), 4);
        }
        fixture.root["files"] = Json::array({{{"path", nullptr},
                                              {"payload_bytes", fixture.payload.size()}}});
        fixture.write();
        const ObjectSelection selections[] = {
            {.rows = {{0, 128}, {256, 384}}, .columns = {{0, 128}}},
            {.rows = {{128, 256}, {384, 512}}, .columns = {{0, 128}}}};
        Reader reader(fixture.entry);
        Binder binder(reader);
        const ObjectHandle object = reader.find("nvfp4");
        std::vector<ObjectHandle> pieces;
        for (const auto& selection : selections) {
            pieces.push_back(binder.select_device(object, selection, 0));
        }
        const auto stored = reader.read_object(object);
        auto backing      = materialize(reader, std::move(binder).finish(), device);
        for (std::size_t i = 0; i < pieces.size(); ++i) {
            std::vector<std::byte> want(selected_geometry(geometry, selections[i]).bytes);
            for (const auto& run : selected_runs(geometry, selections[i])) {
                std::memcpy(want.data() + run.destination, stored.data() + run.source, run.bytes);
            }
            const auto& parent = backing.device_parent(pieces[i]);
            std::vector<std::byte> got(want.size());
            CUDA_CHECK(cudaMemcpy(got.data(), parent.data, got.size(), cudaMemcpyDeviceToHost));
            require(got == want, "an NVFP4 piece differs from its selected bytes");
            const std::uint64_t first = selections[i].rows.front().first;
            require(parent.weight_scale_divisor == divisor_values[first / (shape[0] / divisors)],
                    "an NVFP4 piece bound another row's divisor");
        }
    }
}

// A selected piece takes the panel layout as a stored object does: uploaded row-split, then
// permuted in place (a V100 tensor-parallel rank's projections). The piece is judged by its own
// rows: two rows are no whole panel. The fixture's object read as four rows of 65 columns has the
// same planes and bytes as two rows of 130.
void selected_panel(DeviceContext& device) {
    {
        Fixture fixture;
        fixture.write(true);
        Reader reader(fixture.entry);
        Binder binder(reader);
        const ObjectHandle piece = binder.select_device(
            reader.find("q5"), {.rows = {{0, 2}}, .columns = {{0, 128}}}, 0);
        rejects([&] { binder.panel_device(piece); }, "a piece of two rows took the panel layout");
    }
    Fixture fixture;
    fixture.root["objects"][1]["shape"] = {4, 65};
    fixture.root["bindings"]            = {{"matrix", {{"object", "q5"}}}};
    fixture.root["uses"]                = Json::array();
    fixture.write(true);
    Reader reader(fixture.entry);
    // Two loads: the piece as stored, then with the panel layout.
    const ObjectSelection rows{.rows = {{0, 4}}, .columns = {{0, 65}}};
    const auto source = reader.read_object(reader.find("q5"));
    const auto geometry = selected_geometry(reader.geometry(reader.find("q5")), rows);
    std::vector<std::byte> want(geometry.bytes);
    for (const auto& run : selected_runs(reader.geometry(reader.find("q5")), rows)) {
        std::memcpy(want.data() + run.destination, source.data() + run.source, run.bytes);
    }
    auto panel_want = want;
    const auto groups = geometry.padded_columns / geometry.group_size;
    const auto permute_plane = [&](std::uint64_t offset, std::uint64_t row_bytes) {
        const auto record = row_bytes / groups;
        for (std::uint64_t row = 0; row < 4; ++row) {
            for (std::uint64_t group = 0; group < groups; ++group) {
                for (std::uint64_t byte = 0; byte < record; ++byte) {
                    panel_want[offset + (group * 4 + row) * record + byte] =
                        want[offset + row * row_bytes + group * record + byte];
                }
            }
        }
    };
    permute_plane(0, geometry.code_bytes_per_row);
    permute_plane(geometry.high_offset, geometry.high_bytes_per_row);
    for (const bool panel : {false, true}) {
        Binder binder(reader);
        const ObjectHandle piece = binder.select_device(reader.find("q5"), rows, 0);
        if (panel) { binder.panel_device(piece); }
        auto backing       = materialize(reader, std::move(binder).finish(), device);
        const auto& parent = backing.device_parent(piece);
        require(parent.geometry.layout ==
                    (panel ? QuantLayout::RowSplitPanel : QuantLayout::RowSplit),
                "a selected piece's layout ignored its panel request");
        std::vector<std::byte> got(parent.geometry.bytes);
        CUDA_CHECK(cudaMemcpy(got.data(), parent.data, got.size(), cudaMemcpyDeviceToHost));
        const auto& expected = panel ? panel_want : want;
        if (got != expected) {
            const auto mismatch = std::mismatch(got.begin(), got.end(), expected.begin());
            std::cerr << "selected panel=" << panel << " mismatch byte "
                      << (mismatch.first - got.begin())
                      << " got=" << std::to_integer<unsigned>(*mismatch.first)
                      << " expected=" << std::to_integer<unsigned>(*mismatch.second) << '\n';
        }
        require(got == expected, "a selected piece differs from its independently permuted bytes");
    }
}

// A transcode-only rank has no file-upload ranges. Its reserved tail still belongs to the
// completed upload transaction and must be zero when materialize returns.
void transcode_tail(DeviceContext& device) {
    Fixture fixture;
    const std::uint64_t shape[] = {2, 128};
    const auto source_geometry = weight_geometry(QType::Q8_G32_FP16, QuantLayout::RowSplit, shape);
    fixture.root["objects"][1]["shape"] = {2, 128};
    fixture.root["objects"][1]["format"] = "q8_g32_fp16";
    fixture.root["objects"][1]["bytes"] = source_geometry.bytes;
    fixture.root["bindings"] = {{"matrix", {{"object", "q5"}}}};
    fixture.root["uses"] = Json::array();
    std::vector<std::byte> source(source_geometry.bytes);
    for (std::size_t i = 0; i < source_geometry.code_bytes; ++i) {
        source[i] = std::byte(static_cast<unsigned char>(static_cast<int>(i % 31) - 15));
    }
    for (std::size_t at = source_geometry.scale_offset; at < source.size(); at += 2) {
        source[at] = std::byte{0};
        source[at + 1] = std::byte{0x38}; // FP16 0.5.
    }
    std::copy(source.begin(), source.end(), fixture.payload.begin() + 256);
    fixture.write(true);
    Reader reader(fixture.entry);
    Binder binder(reader);
    const auto object = reader.find("q5");
    binder.require_device(object);
    binder.transcode_device(object, QType::Q4_G64_FP16);
    binder.device_tail(object, 64);
    auto backing = materialize(reader, std::move(binder).finish(), device);
    const auto& parent = backing.device_parent(object);
    // This is an upload/order check: the transcode's mathematical oracle lives in the Op test.
    std::vector<std::byte> expected(parent.geometry.bytes + 64);
    transcode_row_split(QType::Q4_G64_FP16, shape, source,
                        std::span<std::byte>(expected).first(parent.geometry.bytes));
    std::vector<std::byte> actual(expected.size());
    CUDA_CHECK(cudaMemcpy(actual.data(), parent.data, actual.size(), cudaMemcpyDeviceToHost));
    require(actual == expected, "a transcode-only upload lost its encoded bytes or zero tail");
}

void file_roundtrip(DeviceContext& device, const std::filesystem::path& path, bool writer_fixture) {
    std::optional<MaterializedArtifact> storage;
    std::map<std::size_t, std::vector<std::byte>> expected;
    std::vector<ParameterReference> parameters;
    {
        Reader reader(path);
        require(reader.file_bytes() < 32ULL * 1024 * 1024,
                "this complete-byte fixture check is limited to small artifacts");
        Binder binder(reader);
        for (const auto& [name, binding] : reader.directory().bindings) {
            auto shape = binding.whole_object
                             ? reader.directory().tensor(binding.parts.front().object).shape
                             : Shape{binding.elements};
            parameters.push_back(binder.parameter(name, std::move(shape)));
        }
        for (const auto& [key, use] : reader.directory().uses) {
            for (const auto& [name, auxiliary] : use.auxiliaries) {
                (void)binder.values(auxiliary);
            }
        }
        for (const auto& [name, component] : reader.directory().components) {
            for (const auto& [role, object] : component.resources) {
                (void)binder.resource(name, role);
            }
        }
        auto plan = std::move(binder).finish();
        for (const auto& placement : plan.device_objects) {
            auto bytes = reader.read_object(placement.object);
            if (writer_fixture && reader.directory().tensor(placement.object).id == "matrix") {
                require(bytes.size() == 130 * 130 * 2, "Python writer changed tensor dimensions");
                for (std::size_t i = 0; i < bytes.size(); ++i) {
                    require(bytes[i] == std::byte((i * 37 + 11) % 251),
                            "C++ reading differs from known Python writer input bytes");
                }
            }
            expected.emplace(placement.object.index, std::move(bytes));
        }
        storage.emplace(materialize(reader, std::move(plan), device));
    }
    for (const auto& [index, bytes] : expected) {
        std::vector<std::byte> actual(bytes.size());
        CUDA_CHECK(cudaMemcpy(actual.data(), storage->device_parent({index}).data, actual.size(),
                              cudaMemcpyDeviceToHost));
        require(actual == bytes, "small artifact upload differs from source bytes");
    }
    for (const auto& parameter : parameters) {
        const auto view        = bind_view(parameter, *storage);
        std::uint64_t elements = 0;
        for (const auto& part : view.parts) {
            elements += part.end - part.begin;
            require(part.parent->data != nullptr, "resolved view lost its parent");
        }
        require(elements == weight_element_count(view.shape),
                "resolved view lost logical coverage");
        if (writer_fixture && parameter.name == "native_q2") {
            const Weight w = native_weight(view);
            require(w.qtype == QType::Q2_G64_FP16 && w.n == 2 && w.k == 65 &&
                        w.group_size == 64 && w.padded_shape[1] == 128 && w.qhigh == nullptr,
                    "Python Q2 object lost its native format or geometry during binding");
            std::array<unsigned char, 2> code{};
            CUDA_CHECK(cudaMemcpy(code.data(), w.qdata, code.size(), cudaMemcpyDeviceToHost));
            std::array<std::uint16_t, 4> scales{};
            CUDA_CHECK(cudaMemcpy(scales.data(), w.scales, sizeof(scales),
                                  cudaMemcpyDeviceToHost));
            require(code[0] == 0xe4 && code[1] == 0xe4 &&
                        scales == std::array<std::uint16_t, 4>{0x3800, 0xbc00, 0x0001, 0x8000},
                    "Python Q2 offset codes or signed scale words changed on upload");
        }
    }
    std::cout << path.filename().string() << ": all bound parent bytes and logical views passed\n";
}

void staging_reuse(DeviceContext& device) {
    // More than one full staging ring, with distinct pages and a partial final block.
    constexpr std::size_t bytes = 5ULL * 64 * 1024 * 1024 + 1024;
    Fixture fixture;
    fixture.payload.clear();
    fixture.root    = {{"components", {{"text", {{"config", Json::object()}}}}},
                       {"objects", Json::array({{{"id", "large"},
                                                 {"kind", "tensor"},
                                                 {"shape", {bytes / 2}},
                                                 {"format", "bf16"},
                                                 {"layout", "contiguous_le_v1"},
                                                 {"offset", 0},
                                                 {"bytes", bytes}}})},
                       {"bindings", {{"large", {{"object", "large"}}}}},
                       {"uses", Json::array()},
                       {"files", Json::array({{{"path", nullptr}, {"payload_bytes", bytes}}})}};
    const auto text = fixture.root.dump();
    std::array<std::byte, 4096> header{};
    const std::array<unsigned char, 8> magic{'N', 'I', 'N', 'F', 'E', 'R', 0, 3};
    for (std::size_t i = 0; i < magic.size(); ++i) { header[i] = std::byte(magic[i]); }
    put_word(header, 8, text.size(), 8);
    std::memcpy(header.data() + 32, text.data(), text.size());
    std::ofstream file(fixture.entry, std::ios::binary | std::ios::trunc);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(header.data()), header.size());
    std::array<std::byte, 4096> page{};
    for (std::size_t offset = 0; offset < bytes; offset += page.size()) {
        for (std::size_t i = 0; i < page.size(); ++i) {
            page[i] = std::byte(((offset + i) * 17 + (offset / 4096) * 13) % 251);
        }
        file.write(reinterpret_cast<const char*>(page.data()),
                   std::min(page.size(), bytes - offset));
    }
    file.close();
    Reader reader(fixture.entry);
    Binder binder(reader);
    (void)binder.parameter("large", {bytes / 2});
    auto backing     = materialize(reader, std::move(binder).finish(), device);
    const auto* base = backing.device_parent(reader.find("large")).data;
    std::vector<std::byte> chunk(1024 * 1024);
    for (std::size_t offset = 0; offset < bytes; offset += chunk.size()) {
        const auto count = std::min(chunk.size(), bytes - offset);
        CUDA_CHECK(cudaMemcpy(chunk.data(), base + offset, count, cudaMemcpyDeviceToHost));
        for (std::size_t i = 0; i < count; ++i) {
            const auto position = offset + i;
            require(chunk[i] == std::byte((position * 17 + (position / 4096) * 13) % 251),
                    "staging slot reuse overwrote an in-flight or later block");
        }
    }
}

// Two ranks on one card: the expert-offload split's planning, its separate per-rank arenas and its
// per-rank upload stream, exercised without a second GPU. A repeated device id is supported for
// exactly this reason -- it frees no memory, but every placement and transfer path is the real one.
void pipeline_rank_placement() {
    const std::array<int, 2> ids{0, 0};
    DeviceContext split{std::span<const int>(ids)};
    Fixture fixture;
    fixture.write(true);
    Reader reader(fixture.entry);
    const auto matrix   = reader.find("q5");
    const auto divisors = reader.find("divisors");
    std::vector<std::byte> expected = reader.read_object(divisors);

    Binder binder(reader);
    (void)binder.parameter("matrix", {2, 130});
    binder.require_device(divisors);
    binder.device_rank(divisors, 1);
    const auto plan = std::move(binder).finish();
    require(plan.device_rank_count() == 2 && plan.device_capacity(0) == 528 &&
                plan.device_capacity(1) == 8,
            "per-rank device capacities were not planned independently");
    {
        // A selected piece without a rank takes the one it is given later, or the first.
        for (const bool placed : {false, true}) {
            Binder late(reader);
            const ObjectHandle piece =
                late.select_device(matrix, {.rows = {{0, 2}}, .columns = {{0, 130}}}, std::nullopt);
            if (placed) {
                late.device_rank(piece, 1);
                rejects([&] { late.device_rank(piece, 0); },
                        "one piece was accepted on two different devices");
            }
            const auto pieces = std::move(late).finish();
            require(pieces.device_rank_count() == (placed ? 2 : 1) &&
                        pieces.device_capacity(placed ? 1 : 0) > 0,
                    "a selected piece did not follow its rank");
        }
    }
    for (const auto& placement : plan.device_objects) {
        require((placement.object.index == divisors.index) == (placement.rank == 1) &&
                    placement.offset == 0,
                "each rank's objects must start at the base of that rank's own arena");
    }

    auto backing = materialize(reader, MaterializationPlan(plan), split);
    require(backing.stats().device_capacity_bytes == 528 &&
                backing.stats().device_capacity_by_rank == std::vector<std::uint64_t>{528, 8} &&
                backing.stats().h2d_bytes == 536,
            "split materialization did not report one arena per rank");
    require(backing.device_parent(matrix).data != backing.device_parent(divisors).data,
            "both ranks were served from one allocation");
    std::vector<std::byte> actual(expected.size());
    CUDA_CHECK(cudaMemcpy(actual.data(), backing.device_parent(divisors).data, actual.size(),
                          cudaMemcpyDeviceToHost));
    require(actual == expected, "the offloaded rank received the wrong bytes");

    {
        Binder rejected(reader);
        rejects([&] { rejected.device_rank(divisors, 1); },
                "a pipeline rank was accepted without a device placement");
    }
    {
        Binder rejected(reader);
        rejected.require_device(divisors);
        rejected.device_rank(divisors, 1);
        rejects([&] { rejected.device_rank(divisors, 0); },
                "one object was accepted on two different devices");
    }
    {
        // An offloaded rank holds expert blocks and nothing a Vision window could borrow, so the
        // evictable tail and a non-primary rank must not be planned together.
        Binder rejected(reader);
        rejected.require_device(divisors);
        rejected.evict_device(divisors, 1);
        rejected.device_rank(divisors, 1);
        rejects([&] { (void)std::move(rejected).finish(); },
                "an evictable placement was accepted away from the primary device");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        int count         = 0;
        const auto result = cudaGetDeviceCount(&count);
        if (ninfer::test::cuda_unavailable(result) ||
            (result == cudaSuccess && count == 0)) {
            return 77;
        }
        CUDA_CHECK(result);
        DeviceContext device;
        if (argc == 4 && std::string_view(argv[1]) == "--overlay-fixture") {
            const std::filesystem::path overlay(argv[3]);
            Reader reader(argv[2], {&overlay, 1});
            const auto& d     = reader.directory();
            const auto matrix = reader.read_object(d.bindings.at("text/w").parts.front().object);
            require(matrix.size() == 33800, "wrong base size");
            for (std::size_t i = 0; i < matrix.size(); ++i) {
                require(matrix[i] == std::byte((i * 37 + 11) % 251), "incorrect mapped base bytes");
            }
            const auto layer = reader.read_object(d.bindings.at("loop/w").parts.front().object);
            const auto hot   = reader.read_object(d.component("text").resources.at("hot_profile"));
            require(layer.size() == 4 && std::memcmp(layer.data(), "loop", 4) == 0 &&
                        hot.size() == 8 && std::memcmp(hot.data(), "NFNGHOT1", 8) == 0 &&
                        d.uses.at({"text/w", "a"}).activation_policy == ActivationPolicy::AllowA8,
                    "overlay changed the base or lost the profile");
            if (!d.extents.empty()) {
                require(d.expert_counts.size() == 1 &&
                            d.expert_counts[0] == std::vector<std::uint64_t>{3, 8},
                        "incorrect binary expert counts");
            }
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--selected-stress") {
            for (int round = 0; round < 256; ++round) {
                selected_upload(device);
                selected_panel(device);
            }
            std::cout << "selected materialization stress passed\n";
            return 0;
        }
        if (argc == 3 && (std::string_view(argv[1]) == "--artifact" ||
                          std::string_view(argv[1]) == "--writer-fixture")) {
            file_roundtrip(device, argv[2], std::string_view(argv[1]) == "--writer-fixture");
            return 0;
        }
        if (argc != 1) {
            throw std::invalid_argument("expected [--artifact PATH|--writer-fixture PATH|--selected-stress]");
        }
        materialization(device);
        failure_and_host_only(device);
        overlay_placement(device);
        pinned_or_files(device);
        zero_weights(device);
        selected_upload(device);
        selected_nvfp4(device);
        selected_panel(device);
        transcode_tail(device);
        pipeline_rank_placement();
#if defined(NINFER_TEST_LINK_WRAP)
        ninfer::test::materialization_cuda_errors(device);
#else
        // CUDA fault injection needs GNU ld --wrap; MSVC has no link-time interposition, so those
        // cases are not built here. The remaining checks still run against the real runtime.
        std::cout << "artifact materialization CUDA fault injection skipped (no --wrap)\n";
#endif
        staging_reuse(device);
        std::cout << "artifact materialization checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
