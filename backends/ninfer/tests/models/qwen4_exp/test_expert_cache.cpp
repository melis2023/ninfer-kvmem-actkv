// The expert cache must never change what a kernel reads: after any sequence of routes, rounds,
// admissions and growth, every table entry points either at the expert's bytes in the pinned host
// block or at a device slot holding the same bytes, a cached down matrix followed by zeros (the
// expert matrix kernel reads past a down row's end). Its rounds must fill free slots with the
// experts decode routes most and swap a much more routed expert for a cold one, with the victim's
// entries back on the host at once and the candidate's moved only once its copy has landed; prompt
// routes must not steer them. A routing profile must size each layer's share of the slots and fill
// them. An admission takes a free slot, else that of the coldest expert its call does not route,
// and counts the newcomer's routes in that call as misses; a free
// admission (a wide prompt call's) takes only a free slot. Lent buffers are free slots until a
// wide pass reclaims them: their most routed experts move into colder slots of the cache's own,
// no entry points inside them while the pass writes them, and they come back
// zeroed, refilled with the most routed experts outside the cache and free for admissions past
// those. A round's swaps start over the passes until the next round, a share of them a pass.
// Experts in the artifact's files enter by rounds, a profile and a refill as pinned ones do; while
// no slot holds one its entry is null, and one whose read fails stays out and frees its slot.
// Experts that live in device memory for good count as cached, take no slot and never leave. A down
// bank may mix two sizes, the longer matrices' entries marked: the slots have room for either. With
// two devices, rounds that copy into one rank's slots, then the other's, then both, reuse each
// copy's event on the device it was made on.
#include "expert_map_file.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/pinned_memory.h"
#include "core/vmm.h"
#include "models/qwen4_exp/expert_cache.h"
#include "models/qwen4_exp/expert_files.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace ninfer;
using namespace ninfer::models::qwen4_exp;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

constexpr int kExperts = 64;

struct Bank {
    std::int64_t bytes;
    std::unique_ptr<PinnedHostBuffer> host;
    DeviceBuffer table;
    std::vector<const void*> pointers;
    // The entries of uncached experts: the bytes above, or null for one in a file (spill).
    std::vector<const void*> homes;
    std::vector<ExpertLocation> located;
    // The rows of the experts that live in device memory (settle), longer than the others'.
    DeviceBuffer settled;
    // Longer rows of experts that move (lengthen).
    std::unique_ptr<PinnedHostBuffer> longer;
    P51Experts p51;

    Bank(std::int64_t expert_bytes, std::mt19937& random)
        : bytes(expert_bytes), host(std::make_unique<PinnedHostBuffer>(expert_bytes * kExperts)),
          table(kExperts * sizeof(void*)) {
        auto* data = static_cast<std::uint8_t*>(host->data());
        for (std::int64_t i = 0; i < expert_bytes * kExperts; ++i) {
            data[i] = std::uint8_t(random());
        }
        for (int e = 0; e < kExperts; ++e) { pointers.push_back(data + e * expert_bytes); }
        table.copy_from_host(pointers.data(), pointers.size() * sizeof(void*));
        homes = pointers;
    }

    // Appends the experts to `file` at `offset`; two of three lose their pinned bytes.
    void spill(std::ofstream& file, std::uint64_t& offset) {
        for (int e = 0; e < kExperts; ++e) {
            file.write(static_cast<const char*>(pointers[e]), bytes);
            ExpertLocation location;
            location.runs[0] = {0, offset, std::uint64_t(bytes)};
            location.bytes   = std::uint64_t(bytes);
            if (e % 3 == 0) {
                location.pinned = static_cast<const std::byte*>(pointers[e]);
            } else {
                homes[e] = nullptr;
            }
            located.push_back(location);
            offset += std::uint64_t(bytes);
        }
        table.copy_from_host(homes.data(), homes.size() * sizeof(void*));
    }

    // Every eighth expert lives in device memory from now on, its entry marked in the lowest bit as
    // a P5_1 expert's is.
    static bool settles(int e) { return e % 8 == 3; }
    void settle() {
        const std::int64_t rows = bytes / 2 * 3;
        settled                 = DeviceBuffer(std::size_t(rows) * kExperts / 8);
        for (int e = 3; e < kExperts; e += 8) {
            pointers[e] = nullptr;
            homes[e]    = static_cast<const std::byte*>(settled.p) + e / 8 * rows + 1;
        }
        table.copy_from_host(homes.data(), homes.size() * sizeof(void*));
    }

    // Two of four experts that move have rows half again as long from now on, their entries marked.
    static bool longer_rows(int e) { return e % 4 < 2; }

    void lengthen(std::mt19937& random) {
        p51.bytes = bytes / 2 * 3;
        p51.mask.assign(kExperts, 0);
        longer     = std::make_unique<PinnedHostBuffer>(std::size_t(p51.bytes) * kExperts);
        auto* data = static_cast<std::uint8_t*>(longer->data());
        for (std::int64_t i = 0; i < p51.bytes * kExperts; ++i) {
            data[i] = std::uint8_t(random());
        }
        for (int e = 0; e < kExperts; ++e) {
            if (!longer_rows(e)) { continue; }
            p51.mask[e] = 1;
            pointers[e] = data + e * p51.bytes;
            homes[e]    = data + e * p51.bytes + 1;
        }
        table.copy_from_host(homes.data(), homes.size() * sizeof(void*));
    }

    [[nodiscard]] ExpertBank view() const {
        if (settled.p != nullptr) {
            return {.expert_bytes = bytes,
                    .host         = pointers,
                    .table        = table.p,
                    .device       = homes,
                    .p51          = p51};
        }
        return {.expert_bytes = bytes, .host = homes, .table = table.p, .located = located};
    }

    // Every entry's bytes equal the expert's, and `tail` zero bytes follow a cached one; returns
    // the experts whose entries point at device memory.
    std::vector<int> verify(const std::string& label, std::size_t tail = 0) const {
        require(cudaDeviceSynchronize() == cudaSuccess, label + ": the device failed");
        std::vector<const void*> entries(kExperts);
        table.copy_to_host(entries.data(), entries.size() * sizeof(void*));
        std::vector<int> cached;
        const std::int64_t widest = p51.widest(bytes);
        std::vector<std::uint8_t> bytes_read(static_cast<std::size_t>(widest) + tail);
        for (int e = 0; e < kExperts; ++e) {
            if (entries[e] == homes[e]) { continue; }
            cached.push_back(e);
            const void* at = P51Experts::address(entries[e]);
            require((at != entries[e]) == p51.has(std::size_t(e)),
                    label + ": a slot's entry carries its expert's mark");
            require(cudaMemcpy(bytes_read.data(), at, bytes_read.size(), cudaMemcpyDeviceToHost) ==
                        cudaSuccess,
                    label + ": a cached entry is not readable");
            const std::int64_t own = p51.bytes_of(std::size_t(e), bytes);
            require(std::memcmp(bytes_read.data(), pointers[e], std::size_t(own)) == 0,
                    label + ": a slot differs from its expert's bytes");
            // Past a shorter matrix in a slot for the longer ones lie another expert's bytes.
            require(std::all_of(bytes_read.begin() + widest, bytes_read.end(),
                                [](std::uint8_t b) { return b == 0; }),
                    label + ": a cached down matrix is not followed by zeros");
        }
        return cached;
    }
};

// Two layers whose banks have different expert sizes, as mixed block types do: slots of 4096 +
// 4096 + 2304 bytes for layer 0 and 1536 + 3072 + 1280 for layer 1 (each down followed by its 256
// zero bytes, aligned), 16,384 bytes a slot pair.
struct Model {
    std::mt19937 random{9100u};
    Bank g0{4096, random}, u0{4096, random}, d0{2048, random};
    Bank g1{1536, random}, u1{3072, random}, d1{1024, random};

    std::vector<ExpertCacheLayer> layers(const DeviceContext& device) const {
        return {
            {.rank = 0, .stream = device.stream, .gate = g0.view(), .up = u0.view(), .down = d0.view()},
            {.rank = 0, .stream = device.stream, .gate = g1.view(), .up = u1.view(), .down = d1.view()},
        };
    }

    // The experts layer `l` caches, after checking that its three banks agree and hold their bytes.
    std::vector<int> cached(int l, const std::string& label) const {
        const Bank* banks[3] = {l == 0 ? &g0 : &g1, l == 0 ? &u0 : &u1, l == 0 ? &d0 : &d1};
        const auto gate = banks[0]->verify(label + " gate");
        require(banks[1]->verify(label + " up") == gate && banks[2]->verify(label + " down", 256) == gate,
                label + ": a layer's three banks cache the same experts");
        return gate;
    }
};

bool holds(const std::vector<int>& set, int expert) {
    return std::find(set.begin(), set.end(), expert) != set.end();
}

// Rounds every four decode passes, each pass starting sixteen swaps of a small round.
void rounds(DeviceContext& device) {
    Model model;
    ExpertCache cache(device, model.layers(device), std::vector<std::uint64_t>{2 * 102400}, nullptr,
                      false, ExpertTierOptions{.every = 4, .swaps = 256});
    require(cache.stats().slots == 12 + 12,
            "without a profile every layer gets the same slots: " + std::to_string(cache.stats().slots));
    const auto pass = [&](const std::vector<std::int32_t>& ids, bool learn) {
        cache.observe(0, ids, learn);
        cache.adapt();
    };
    // Layer 0 routes experts 5 and 7 forty times a pass and 0..39 once each.
    std::vector<std::int32_t> hot;
    for (int t = 0; t < 40; ++t) {
        hot.push_back(5);
        hot.push_back(7);
        hot.push_back(t);
    }
    for (int p = 0; p < 3; ++p) { pass(hot, true); }
    require(model.cached(0, "before a round").empty(), "nothing enters before the first round");
    pass(hot, true);
    require(model.cached(0, "copies in flight").empty() && cache.cached(0, 0, 5) == nullptr,
            "a candidate's entries stay on the host until its copy has landed");
    require(cudaDeviceSynchronize() == cudaSuccess, "the round's copies");
    pass({}, true);
    const auto first = model.cached(0, "first round");
    require(first.size() == 12 && holds(first, 5) && holds(first, 7),
            "the round fills the free slots, the most routed experts first");
    require(cache.cached(0, 0, 5) != nullptr, "a landed candidate is cached");
    require(model.cached(1, "an idle layer").empty(), "a layer without routes takes nothing");

    // Experts 50..53 now route forty times a pass: the next round swaps them for four of the
    // coldest held experts (routed four times), never for 5 or 7.
    const std::vector<std::int32_t> fresh = [] {
        std::vector<std::int32_t> ids;
        for (int t = 0; t < 40; ++t) {
            for (int e = 50; e < 54; ++e) { ids.push_back(e); }
        }
        return ids;
    }();
    for (int p = 0; p < 3; ++p) { pass(fresh, true); }
    const auto swapped = model.cached(0, "victims left");
    require(swapped.size() == 8 && holds(swapped, 5) && holds(swapped, 7),
            "the victims' entries return to the host at once: " + std::to_string(swapped.size()));
    require(cudaDeviceSynchronize() == cudaSuccess, "the round's copies");
    pass({}, true);
    const auto second = model.cached(0, "second round");
    require(second.size() == 12 && holds(second, 50) && holds(second, 53) && holds(second, 5),
            "the candidates take the victims' slots");

    // Prompt routes do not steer the rounds: expert 60, routed only by prompts, never enters.
    const std::vector<std::int32_t> prompt(400, 60);
    for (int p = 0; p < 8; ++p) { pass(prompt, false); }
    require(cudaDeviceSynchronize() == cudaSuccess, "the rounds' copies");
    pass({}, true);
    require(!holds(model.cached(0, "prompt routes"), 60), "prompt routes are not counted");
    const auto stats = cache.stats();
    require(stats.admitted == 16 && stats.routes == 4 * 120 + 3 * 160 + 8 * 400,
            "the cache counts routes and admissions");
    cache.observe(0, std::vector<std::int32_t>{5, 7, 50, 60}, false);
    require(cache.stats().hits == stats.hits + 3 && cache.stats().routes == stats.routes + 4,
            "a route to a cached expert is a hit");
}

// A round's swaps start over the passes until the next round, an even share a pass (rounds every
// four passes of up to eight swaps: two a pass), best gain first, so one pass never copies a whole
// round.
void paced(DeviceContext& device) {
    Model model;
    ExpertCache cache(device, model.layers(device), std::vector<std::uint64_t>{2 * 102400}, nullptr,
                      false, ExpertTierOptions{.every = 4, .swaps = 8});
    // Layer 0 routes experts 0..9, expert e 10 + e times a pass.
    std::vector<std::int32_t> ids;
    for (int e = 0; e < 10; ++e) { ids.insert(ids.end(), std::size_t(10 + e), e); }
    const auto pass = [&] {
        cache.observe(0, ids, true);
        cache.adapt();
        require(cudaDeviceSynchronize() == cudaSuccess, "a pass's copies");
    };
    for (int p = 0; p < 4; ++p) { pass(); }
    require(model.cached(0, "round started").empty(), "the round's first share is in flight");
    // Each later pass lands the share before it and starts the next: 9 8, then 7 6, 5 4, 3 2.
    const std::vector<std::vector<int>> landed = {{8, 9}, {6, 7, 8, 9}, {4, 5, 6, 7, 8, 9}};
    for (const auto& expected : landed) {
        pass();
        auto cached = model.cached(0, "paced");
        std::sort(cached.begin(), cached.end());
        require(cached == expected,
                "a pass starts two swaps, the most routed first: " + std::to_string(cached.size()));
    }
    // The fifth pass after the round lands its last share; the next round takes 1 and 0.
    pass();
    require(model.cached(0, "round done").size() == 8, "the round's eight swaps have landed");
    // It has two swaps, and a round starts at least a sixteenth of the tier's swaps a pass: one.
    pass();
    require(model.cached(0, "next round").size() == 9, "a small round starts one swap a pass");
    pass();
    require(model.cached(0, "next round done").size() == 10, "the next round fills the rest");
    require(cache.stats().admitted == 10, "every swap started once");
}

// Admits `expert` into layer `l` and copies it in and patches its entries, as the expert misses
// do; the result's slot is null when the cache refused it.
void fill(const Model& model, std::size_t l, std::int32_t expert, const ExpertCache::Admitted& out) {
    const Bank* banks[3] = {l == 0 ? &model.g0 : &model.g1, l == 0 ? &model.u0 : &model.u1,
                            l == 0 ? &model.d0 : &model.d1};
    for (int k = 0; k < 3; ++k) {
        require(cudaMemcpy(out.slot[k], banks[k]->pointers[expert], banks[k]->bytes,
                           cudaMemcpyHostToDevice) == cudaSuccess,
                "copy an admitted expert");
        auto* table = static_cast<const void**>(banks[k]->table.p);
        require(cudaMemcpy(table + expert, &out.slot[k], sizeof(void*), cudaMemcpyHostToDevice) ==
                    cudaSuccess,
                "patch an admitted entry");
        if (out.victim >= 0) {
            require(cudaMemcpy(table + out.victim, &out.victim_entry[k], sizeof(void*),
                               cudaMemcpyHostToDevice) == cudaSuccess,
                    "patch a victim entry");
        }
    }
}

ExpertCache::Admitted admit(ExpertCache& cache, const Model& model, std::size_t l,
                            std::int32_t expert, const std::vector<unsigned char>& in_use) {
    ExpertCache::Admitted out;
    if (cache.admit(l, expert, in_use, out)) { fill(model, l, expert, out); }
    return out;
}

// A wide prompt call's admissions take free slots only: once a handed-over layer's slots are all
// taken, no expert leaves for a newcomer.
void free_admissions(DeviceContext& device) {
    Model model;
    ExpertCache cache(device, model.layers(device), std::vector<std::uint64_t>{2 * 102400});
    const auto admit_free = [&](std::int32_t expert) {
        ExpertCache::Admitted out;
        if (cache.admit_free(1, expert, out)) { fill(model, 1, expert, out); }
        return out;
    };
    require(admit_free(0).slot[0] == nullptr, "a layer not handed over admits nothing");
    cache.hand_over(1);
    int slots = 0;
    for (std::int32_t e = 0; e < kExperts; ++e) {
        const auto out = admit_free(e);
        if (out.slot[0] == nullptr) { break; }
        require(out.victim < 0, "a free admission evicts nothing");
        ++slots;
    }
    require(slots > 0 && slots < kExperts, "free admissions fill the free slots and stop: " +
                                               std::to_string(slots));
    require(int(model.cached(1, "free admissions").size()) == slots,
            "every admitted expert's entries point at its slot");
    require(admit_free(0).slot[0] == nullptr, "a cached expert is not admitted twice");
    const auto refused = admit_free(std::int32_t(kExperts - 1));
    const auto cached  = model.cached(1, "full");
    require(refused.slot[0] == nullptr && int(cached.size()) == slots && holds(cached, 0) &&
                !holds(cached, kExperts - 1),
            "a full layer admits nothing and keeps its experts");
    require(cache.stats().admitted == std::uint64_t(slots), "each free admission counts once");
}

void loans(DeviceContext& device) {
    Model model;
    // Four slots a layer of the cache's own, and a buffer of four more a layer (and slack).
    ExpertCache cache(device, model.layers(device), std::vector<std::uint64_t>{4 * 16384});
    DeviceBuffer buffer(4 * 16384 + 1000);
    cudaStream_t transfer = nullptr;
    require(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking) == cudaSuccess, "a stream");
    const auto lent = cache.lend(std::vector<ExpertCache::Loan>{{.rank = 0, .base = buffer.p, .bytes = buffer.bytes}});
    require(lent.size() == 1 && lent[0] == 4 * 16384 && cache.stats().slots == 16,
            "a lent buffer gives each layer the same free slots: " + std::to_string(cache.stats().slots));
    const auto ranges = cache.storage(0);
    const auto inside = [&](const void* at) {
        const auto a = reinterpret_cast<std::uintptr_t>(at);
        return a >= reinterpret_cast<std::uintptr_t>(buffer.p) &&
               a < reinterpret_cast<std::uintptr_t>(buffer.p) + buffer.bytes;
    };
    require(ranges[2].second - ranges[2].first == 4 * 10496 && inside(reinterpret_cast<void*>(ranges[2].first)),
            "layer 0's lent block lies in the buffer");
    cache.hand_over(0);
    std::vector<unsigned char> in_use(kExperts, 0);
    // Experts 0..3 take the cache's own slots, 4..7 the lent ones; expert e routes 5(e + 1) times.
    for (std::int32_t e = 0; e < 8; ++e) {
        const auto out = admit(cache, model, 0, e, in_use);
        require(out.slot[0] != nullptr && inside(out.slot[0]) == (e >= 4),
                "the cache's own free slots come before the lent ones");
    }
    std::vector<std::int32_t> routes;
    for (int e = 0; e < 8; ++e) { routes.insert(routes.end(), std::size_t(5 * (e + 1)), e); }
    cache.observe(0, routes, true);
    cache.adapt();
    require(model.cached(0, "lent and filled").size() == 8, "eight slots hold their experts");

    // A wide pass takes the buffer back: 4..7 move into the slots of 0..3, which leave.
    cache.reclaim(0, transfer);
    require(cudaStreamSynchronize(transfer) == cudaSuccess, "the handover");
    const auto kept = model.cached(0, "reclaimed");
    require(kept == std::vector<int>({4, 5, 6, 7}), "the most routed experts stay in the cache's own slots");
    for (std::int32_t e = 4; e < 8; ++e) {
        require(cache.cached(0, 0, e) != nullptr && !inside(cache.cached(0, 0, e)), "kept outside the buffer");
    }
    require(cudaMemsetAsync(buffer.p, 0xab, buffer.bytes, transfer) == cudaSuccess, "a wide pass writes it");
    require(cudaStreamSynchronize(transfer) == cudaSuccess, "the wide pass");
    require(model.cached(0, "written").size() == 4, "the buffer's writes reach no cached expert");
    std::vector<unsigned char> held(kExperts, 0);
    std::fill(held.begin() + 4, held.begin() + 8, 1);
    require(admit(cache, model, 0, 20, held).slot[0] == nullptr,
            "no admission into a reclaimed buffer or a slot of the call's experts");

    // The next decode pass returns it zeroed. Layer 0's returned slots take the experts that left
    // (0..3, the most routed outside the cache), which serve once their copies have landed.
    const auto admitted = cache.stats().admitted;
    cache.give_back(0, transfer);
    require(cudaDeviceSynchronize() == cudaSuccess, "the zeroing and the copies");
    require(model.cached(0, "refilling") == std::vector<int>({4, 5, 6, 7}),
            "a refilled expert's entries stay on the host until its copy has landed");
    cache.adapt();
    const auto refilled = model.cached(0, "refilled");
    require(refilled.size() == 8 && holds(refilled, 0) && holds(refilled, 3), "the returned slots are refilled");
    for (std::int32_t e = 0; e < 4; ++e) {
        require(inside(cache.cached(0, 0, e)), "a refilled expert lies in a returned slot");
    }
    require(cache.stats().admitted == admitted + 4, "the refill copies four experts");
    // Layer 1 routed nothing: its returned slots stay free for the admissions past its own.
    cache.hand_over(1);
    for (std::int32_t e = 0; e < 5; ++e) {
        const auto out = admit(cache, model, 1, 9 + e, in_use);
        require(out.slot[0] != nullptr && inside(out.slot[0]) == (e == 4),
                "a returned slot takes a miss after the cache's own free slots");
    }
    require(model.cached(1, "returned").size() == 5,
            "returned slots hold their experts, followed by zeros");
    cache.give_back(0, transfer);
    require(cache.stats().slots == 16, "a second return changes nothing");
    cudaStreamDestroy(transfer);
}

// An elastic cache: its further slots lie in granules that expand backs and shrink gives back, the
// layers' slots in turn, so the same memory always holds the same slots. Experts that leave move
// into colder slots, most routed first; new slots start empty or take the most routed experts the
// cache lacks; no entry ever points at memory that is gone (verify reads every one).
void elastic(DeviceContext& device) {
    const std::uint64_t granule = vmm::granularity(device.rank(0).device);
    if (granule == 0) {
        std::cout << "elastic cache skipped: the device has no virtual memory management\n";
        return;
    }
    std::mt19937 random{77u};
    const auto unit = std::int64_t(granule / 16);
    // Slots of 5/16 of a granule and a little more for layer 0, 3/16 for layer 1.
    Bank g0{2 * unit, random}, u0{2 * unit, random}, d0{unit, random};
    Bank g1{unit, random}, u1{unit, random}, d1{unit, random};
    const Bank* banks[2][3]                    = {{&g0, &u0, &d0}, {&g1, &u1, &d1}};
    const std::vector<ExpertCacheLayer> layers = {
        {.rank = 0, .stream = device.stream, .gate = g0.view(), .up = u0.view(), .down = d0.view()},
        {.rank = 0, .stream = device.stream, .gate = g1.view(), .up = u1.view(), .down = d1.view()},
    };
    const auto cached = [&](int l, const std::string& label) {
        const auto gate = banks[l][0]->verify(label + " gate");
        require(banks[l][1]->verify(label + " up") == gate &&
                    banks[l][2]->verify(label + " down", 256) == gate,
                label + ": a layer's three banks cache the same experts");
        return gate;
    };
    const auto put = [&](ExpertCache& cache, std::size_t l, std::int32_t expert) {
        ExpertCache::Admitted out;
        if (!cache.admit_free(l, expert, out)) { return false; }
        for (int k = 0; k < 3; ++k) {
            const Bank& bank = *banks[l][k];
            auto* table      = static_cast<const void**>(bank.table.p);
            require(cudaMemcpy(out.slot[k], bank.pointers[expert], std::size_t(bank.bytes),
                               cudaMemcpyHostToDevice) == cudaSuccess &&
                        cudaMemcpy(table + expert, &out.slot[k], sizeof(void*),
                                   cudaMemcpyHostToDevice) == cudaSuccess,
                    "admit an expert");
        }
        return true;
    };
    const auto free_memory = [] {
        std::size_t free = 0, total = 0;
        require(cudaDeviceSynchronize() == cudaSuccess &&
                    cudaMemGetInfo(&free, &total) == cudaSuccess,
                "free memory");
        return free;
    };
    // The driver's page tables take a little more or less than the granules.
    const auto near = [&](std::uint64_t a, std::uint64_t b) {
        return (a > b ? a - b : b - a) <= 2 * granule;
    };
    ExpertCache cache(device, layers, std::vector<std::uint64_t>{2 * granule});
    const auto own = cache.stats().slots;
    cache.make_elastic();
    require(cache.elastic() && cache.stats().slots == own && cache.elastic_bytes(0) == 0,
            "an elastic cache starts with its own slots");
    const auto ranges = cache.storage(0);
    const auto before = free_memory();
    const auto added  = cache.expand(0, 9 * granule + granule / 2, false);
    const auto grown  = cache.stats().slots;
    require(added > 6 * granule && added <= 9 * granule && added % granule == 0 && grown > own,
            "expand backs whole granules within its bytes: " + std::to_string(added / granule));
    require(near(before - free_memory(), added),
            "the backed granules are the device memory it takes");
    require(cache.storage(0) == ranges, "growing moves no address range");
    cache.hand_over(0);
    cache.hand_over(1);
    for (std::size_t l = 0; l < 2; ++l) {
        for (std::int32_t e = 0; e < kExperts && put(cache, l, e); ++e) {}
    }
    const auto full0 = cached(0, "expanded").size(), full1 = cached(1, "expanded").size();
    require(full0 + full1 == grown, "every slot takes an expert");
    // Expert e of both layers routes e + 1 times: the last ones are the ones to keep.
    std::vector<std::int32_t> routes;
    for (int e = 0; e < kExperts; ++e) { routes.insert(routes.end(), std::size_t(e + 1), e); }
    cache.observe(0, routes, true);
    cache.observe(1, routes, true);
    const auto gave = cache.shrink(0, 3 * granule);
    require(gave >= 3 * granule && gave < added && near(before - free_memory(), added - gave),
            "shrink returns the granules to the device: " + std::to_string(gave / granule));
    const auto less0 = cached(0, "shrunk"), less1 = cached(1, "shrunk");
    require(less0.size() + less1.size() == cache.stats().slots && cache.stats().slots < grown,
            "the remaining slots are full");
    require(holds(less0, int(full0) - 1) && !holds(less0, 0) && holds(less1, int(full1) - 1) &&
                !holds(less1, 0),
            "the most routed experts stay");
    require(cache.expand(0, gave, true) == gave && cache.stats().slots == grown,
            "the same bytes back the same slots");
    require(cudaDeviceSynchronize() == cudaSuccess, "the refill's copies");
    cache.adapt();
    const auto back0 = cached(0, "refilled");
    require(back0.size() == full0 && holds(back0, kExperts - 1) && !holds(less0, kExperts - 1),
            "the returned slots take the most routed experts outside the cache");
    require(cache.shrink(0, ~std::uint64_t{0}) == added && cache.elastic_bytes(0) == 0 &&
                cache.stats().slots == own && near(free_memory(), before),
            "a cache gives back everything it took");
    require(cached(0, "own slots").size() + cached(1, "own slots").size() == own,
            "its own slots stay full");
    require(cache.shrink(0, granule) == 0, "nothing more to give");

    // Lent buffers come after the elastic addresses and leave them alone.
    DeviceBuffer buffer(std::size_t(3 * granule));
    cudaStream_t transfer = nullptr;
    require(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking) == cudaSuccess, "a stream");
    cache.lend(
        std::vector<ExpertCache::Loan>{{.rank = 0, .base = buffer.p, .bytes = buffer.bytes}});
    const auto lent = cache.stats().slots;
    require(lent > own, "a lent buffer adds slots to an elastic cache");
    require(cache.expand(0, 4 * granule, true) > 0, "an elastic cache with lent buffers grows");
    require(cudaDeviceSynchronize() == cudaSuccess, "the refill's copies");
    cache.adapt();
    cache.reclaim(0, transfer);
    require(cudaStreamSynchronize(transfer) == cudaSuccess &&
                cudaMemsetAsync(buffer.p, 0xab, buffer.bytes, transfer) == cudaSuccess &&
                cudaStreamSynchronize(transfer) == cudaSuccess,
            "a wide pass writes the buffer");
    (void)cached(0, "lent away");
    (void)cached(1, "lent away");
    require(cache.shrink(0, ~std::uint64_t{0}) > 0, "it shrinks while its buffers are away");
    (void)cached(0, "shrunk while away");
    cache.give_back(0, transfer);
    require(cudaDeviceSynchronize() == cudaSuccess, "the buffer's refill");
    cache.adapt();
    require(cached(0, "returned").size() + cached(1, "returned").size() == lent,
            "every slot it owns or borrows holds an expert");
    cudaStreamDestroy(transfer);
}

// Three lent buffers of a rank (the two pool buffers and a span's stack): their slots follow one
// another, and a reclaim and a return treat them as one.
void three_loans(DeviceContext& device) {
    Model model;
    ExpertCache cache(device, model.layers(device), std::vector<std::uint64_t>{4 * 16384});
    std::array<DeviceBuffer, 3> buffers{DeviceBuffer(2 * 16384), DeviceBuffer(2 * 16384 + 500),
                                        DeviceBuffer(2 * 16384)};
    cudaStream_t transfer = nullptr;
    require(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking) == cudaSuccess, "a stream");
    std::vector<ExpertCache::Loan> loans;
    for (const auto& buffer : buffers) { loans.push_back({.rank = 0, .base = buffer.p, .bytes = buffer.bytes}); }
    const auto lent = cache.lend(loans);
    require(lent.size() == 1 && lent[0] == 6 * 16384 && cache.stats().slots == 20,
            "three lent buffers give each layer two slots each: " + std::to_string(cache.stats().slots));
    const auto which = [&](const void* at) {
        const auto a = reinterpret_cast<std::uintptr_t>(at);
        for (int b = 0; b < 3; ++b) {
            const auto base = reinterpret_cast<std::uintptr_t>(buffers[std::size_t(b)].p);
            if (a >= base && a < base + buffers[std::size_t(b)].bytes) { return b; }
        }
        return -1;
    };
    const auto ranges = cache.storage(0);
    for (int b = 0; b < 3; ++b) {
        const auto& range = ranges[std::size_t(2 + b)];
        require(range.second - range.first == 2 * 10496 && which(reinterpret_cast<void*>(range.first)) == b,
                "layer 0's lent block " + std::to_string(b) + " lies in its buffer");
    }
    cache.hand_over(0);
    std::vector<unsigned char> in_use(kExperts, 0);
    // Experts 0..3 take the cache's own slots, 4..9 the lent ones, buffer by buffer.
    for (std::int32_t e = 0; e < 10; ++e) {
        const auto out = admit(cache, model, 0, e, in_use);
        require(out.slot[0] != nullptr && which(out.slot[0]) == (e < 4 ? -1 : (e - 4) / 2),
                "expert " + std::to_string(e) + " takes the next slot in order");
    }
    std::vector<std::int32_t> routes;
    for (int e = 0; e < 10; ++e) { routes.insert(routes.end(), std::size_t(5 * (e + 1)), e); }
    cache.observe(0, routes, true);
    cache.adapt();
    require(model.cached(0, "three lent and filled").size() == 10, "ten slots hold their experts");

    // A wide pass takes the three back: the four most routed stay, in the cache's own slots.
    cache.reclaim(0, transfer);
    require(cudaStreamSynchronize(transfer) == cudaSuccess, "the handover");
    require(model.cached(0, "three reclaimed") == std::vector<int>({6, 7, 8, 9}),
            "the most routed experts stay in the cache's own slots");
    for (const auto& buffer : buffers) {
        require(cudaMemsetAsync(buffer.p, 0xab, buffer.bytes, transfer) == cudaSuccess, "a wide pass writes it");
    }
    require(cudaStreamSynchronize(transfer) == cudaSuccess, "the wide pass");
    require(model.cached(0, "three written").size() == 4, "the buffers' writes reach no cached expert");

    // The next decode pass returns them zeroed, and the six that left come back into them.
    cache.give_back(0, transfer);
    require(cudaDeviceSynchronize() == cudaSuccess, "the zeroing and the copies");
    cache.adapt();
    const auto refilled = model.cached(0, "three refilled");
    require(refilled.size() == 10, "the returned slots are refilled: " + std::to_string(refilled.size()));
    for (std::int32_t e = 0; e < 6; ++e) {
        require(which(cache.cached(0, 0, e)) >= 0, "a refilled expert lies in a returned slot");
    }
    require(which(cache.cached(0, 0, 5)) != which(cache.cached(0, 0, 0)) ||
                which(cache.cached(0, 0, 5)) != which(cache.cached(0, 0, 3)),
            "the refill spans more than one buffer");
    cudaStreamDestroy(transfer);
}

// The experts in files: two of three of every bank.
void located(DeviceContext& device) {
    const auto path = std::filesystem::current_path() /
                      ("ninfer_expert_cache_" + std::to_string(std::random_device{}()) + ".experts");
    struct Remove {
        std::filesystem::path path;
        ~Remove() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } remove{path};

    Model model;
    {
        std::ofstream file(path, std::ios::binary);
        std::uint64_t offset = 0;
        for (Bank* bank : {&model.g0, &model.u0, &model.d0, &model.g1, &model.u1, &model.d1}) {
            bank->spill(file, offset);
        }
        require(bool(file), "write the experts' file");
    }
    const std::vector<std::filesystem::path> paths{path};
    ExpertFiles files(device, paths, {});
    bool refused = false;
    try {
        ExpertCache none(device, model.layers(device), std::vector<std::uint64_t>{2 * 102400});
    } catch (const std::invalid_argument&) { refused = true; }
    require(refused, "located experts without their files are refused");

    ExpertCache cache(device, model.layers(device), std::vector<std::uint64_t>{4 * 16384}, nullptr,
                      false, ExpertTierOptions{}, &files);
    DeviceBuffer buffer(4 * 16384);
    cudaStream_t transfer = nullptr;
    require(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking) == cudaSuccess, "a stream");
    cache.lend(
        std::vector<ExpertCache::Loan>{{.rank = 0, .base = buffer.p, .bytes = buffer.bytes}});
    // Expert e of 0..15 routes 60 - 3e times a pass. A miss on one in the files costs four times
    // a pinned one's (0, 3, 6, ...), so the files' warmest eight score above every pinned expert.
    std::vector<std::int32_t> ids;
    for (int e = 0; e < 16; ++e) { ids.insert(ids.end(), std::size_t(60 - 3 * e), e); }
    const auto until = [&](std::size_t l, std::size_t size, const std::string& label) {
        std::vector<int> held;
        for (int tries = 0; tries < 400; ++tries) {
            cache.adapt();
            held = model.cached(int(l), label);
            if (held.size() == size) { break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        require(held.size() == size, label + ": " + std::to_string(held.size()) + " experts held");
        return held;
    };
    for (int p = 0; p < 4; ++p) {
        cache.observe(0, ids, true);
        cache.adapt();
    }
    const std::vector<int> costly{1, 2, 4, 5, 7, 8, 10, 11};
    require(until(0, 8, "a round from the files") == costly,
            "a round fills the slots with the experts whose misses would cost the most");
    require(files.read_bytes() >= 5 * 10240 && cache.stats().admitted == 8,
            "the files serve the experts without pinned bytes");

    // A wide pass takes the lent half back; its return refills it.
    cache.reclaim(0, transfer);
    require(cudaMemsetAsync(buffer.p, 0xab, buffer.bytes, transfer) == cudaSuccess &&
                cudaStreamSynchronize(transfer) == cudaSuccess,
            "a wide pass writes the buffer");
    require(model.cached(0, "reclaimed") == std::vector<int>({1, 2, 4, 5}),
            "the costliest experts stay");
    cache.give_back(0, transfer);
    require(until(0, 8, "a refill from the files") == costly,
            "the returned slots take the costliest experts again");

    // An admission taken back leaves its slot and a null entry; a pinned expert's is its bytes.
    cache.hand_over(1);
    ExpertCache::Admitted out;
    require(cache.admit_free(1, 1, out) && out.slot[0] != nullptr, "an admission");
    const std::int32_t taken[] = {1};
    cache.revoke(1, taken);
    require(model.cached(1, "revoked").empty() && cache.cached(1, 0, 1) == nullptr,
            "a revoked expert is out of the cache");
    const auto slot = out.slot[0];
    require(cache.admit_free(1, 2, out) && out.slot[0] == slot, "its slot is free again");
    const std::int32_t next[] = {2};
    cache.revoke(1, next);

    // A read that fails: experts 16 and 17 (no pinned bytes) stay out, 18 (pinned) enters.
    std::filesystem::resize_file(path, 0);
    std::vector<std::int32_t> late;
    for (int e = 16; e < 19; ++e) { late.insert(late.end(), 4000, e); }
    for (int p = 0; p < 8; ++p) {
        cache.observe(0, late, true);
        cache.adapt();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    cache.adapt();
    require(cudaDeviceSynchronize() == cudaSuccess, "the round's copies");
    cache.adapt();
    const auto after = model.cached(0, "failed reads");
    require(holds(after, 18) && !holds(after, 16) && !holds(after, 17) &&
                cache.cached(0, 0, 16) == nullptr,
            "an expert whose read failed stays out");
    cudaStreamDestroy(transfer);

    // A profile fills the slots from both places.
    {
        std::ofstream file(path, std::ios::binary);
        for (const Bank* bank : {&model.g0, &model.u0, &model.d0, &model.g1, &model.u1, &model.d1}) {
            for (const void* at : bank->pointers) {
                file.write(static_cast<const char*>(at), bank->bytes);
            }
        }
        require(bool(file), "write the experts' file again");
    }
    for (Bank* bank : {&model.g0, &model.u0, &model.d0, &model.g1, &model.u1, &model.d1}) {
        bank->table.copy_from_host(bank->homes.data(), bank->homes.size() * sizeof(void*));
    }
    std::vector<std::vector<std::uint64_t>> counts(2, std::vector<std::uint64_t>(kExperts, 0));
    for (int e = 0; e < 8; ++e) { counts[0][std::size_t(e)] = 100; }
    for (int e = 0; e < 32; ++e) { counts[1][std::size_t(e)] = 50; }
    ExpertCache seeded(device, model.layers(device), std::vector<std::uint64_t>{2 * 102400},
                       &counts, false, ExpertTierOptions{}, &files);
    seeded.seed(counts);
    require(model.cached(0, "seeded from the files").size() == 8 &&
                model.cached(1, "seeded from the files").size() == 20,
            "a profile fills the slots from the files");
    std::vector<float> routed(kExperts, 0);
    seeded.counts(0, std::vector<std::int32_t>{0, 8}, routed);
    require(routed[0] == 0 && routed[8] == 0, "and leaves the tier's counts to the conversation");
}

void admissions(DeviceContext& device) {
    Model model;
    ExpertCache cache(device, model.layers(device), std::vector<std::uint64_t>{2 * 102400});
    // Layer 1 admits from now on: the caller copies the expert in and patches the tables, as the
    // expert misses do.
    cache.hand_over(1);
    const auto admit = [&](std::int32_t expert, const std::vector<unsigned char>& in_use) {
        return ::admit(cache, model, 1, expert, in_use);
    };
    std::vector<unsigned char> in_use(kExperts, 0);
    // Free slots take any miss.
    for (std::int32_t e = 0; e < 12; ++e) {
        const auto out = admit(e, in_use);
        require(out.slot[0] != nullptr && out.victim < 0, "a free slot takes a miss");
    }
    require(model.cached(1, "filled").size() == 12, "every free slot holds its expert");
    const std::vector<std::int32_t> zeros(10, 0);
    const auto before = cache.stats();
    cache.observe(1, zeros, true);
    require(cache.stats().hits == before.hits, "an admitted expert's routes in its call are misses");
    // Expert e of 1..11 routed e times, expert 0 ten more: coldest first 1, 2, 3, ...
    std::vector<std::int32_t> spread(zeros);
    for (int e = 1; e < 12; ++e) { spread.insert(spread.end(), std::size_t(e), e); }
    cache.observe(1, spread, true);
    require(cache.stats().hits == before.hits + spread.size(), "afterwards they are hits");
    cache.adapt(); // a pass ends: the tier ranks the held experts

    std::vector<float> counts(kExperts, -1.0F);
    cache.counts(1, std::vector<std::int32_t>{0, 3, 40}, counts);
    require(counts[0] == 20 && counts[3] == 3 && counts[40] == 0 && counts[1] == -1,
            "the counts of the listed experts");
    const std::vector<unsigned char> all(kExperts, 1);
    require(admit(40, all).slot[0] == nullptr && cache.cached(1, 0, 40) == nullptr,
            "a call whose experts hold every slot admits none");
    in_use[1] = 1;
    const auto taken = admit(41, in_use);
    require(taken.slot[0] != nullptr && taken.victim == 2,
            "the coldest expert the call does not route leaves");
    require(cache.cached(1, 0, 41) == taken.slot[0] && cache.cached(1, 0, 2) == nullptr,
            "the newcomer holds the victim's slot");
    const auto next = admit(42, in_use);
    require(next.victim == 3, "each victim leaves once; the next coldest follows");
    const auto cached = model.cached(1, "admitted");
    require(cached.size() == 12 && holds(cached, 41) && holds(cached, 42) && !holds(cached, 2) &&
                !holds(cached, 3),
            "admitted slots hold their experts");

    // Growth after startup: both layers gain the same number of free slots in a second block,
    // which the next admissions fill.
    const auto ranges_before = cache.storage(1);
    require(ranges_before[1].first == ranges_before[1].second, "no second block before growth");
    const auto added = cache.grow(std::vector<std::uint64_t>{4 * 16384});
    require(added.size() == 1 && added[0] == 4 * 16384 && cache.stats().slots == 24 + 8,
            "growth gives each growing layer the same slots: " + std::to_string(cache.stats().slots));
    const auto ranges_after = cache.storage(1);
    require(ranges_after[1].second - ranges_after[1].first == 4 * 5888, "layer 1's second block");
    std::fill(in_use.begin(), in_use.end(), 0);
    const auto grown = admit(43, in_use);
    const auto at    = reinterpret_cast<std::uintptr_t>(grown.slot[0]);
    require(grown.victim < 0 && at >= ranges_after[1].first && at < ranges_after[1].second,
            "a grown layer admits into a free slot of its second block");
    require(model.cached(1, "grown").size() == 13, "the grown layer stays consistent");
}

void profile(DeviceContext& device) {
    Model model;
    // Layer 0 routed experts 0..7 a hundred times each, layer 1 experts 0..31 fifty times: the
    // ranking gives layer 0 its eight slots (83,968 bytes) and layer 1 twenty of the rest.
    std::vector<std::vector<std::uint64_t>> counts(2, std::vector<std::uint64_t>(kExperts, 0));
    for (int e = 0; e < 8; ++e) { counts[0][std::size_t(e)] = 100; }
    for (int e = 0; e < 32; ++e) { counts[1][std::size_t(e)] = 50; }
    ExpertCache cache(device, model.layers(device), std::vector<std::uint64_t>{2 * 102400}, &counts);
    require(cache.stats().slots == 8 + 20,
            "a profile sizes each layer's share: " + std::to_string(cache.stats().slots));
    cache.seed(counts);
    const auto zero = model.cached(0, "seeded 0");
    const auto one  = model.cached(1, "seeded 1");
    require(zero.size() == 8 && holds(zero, 0) && holds(zero, 7), "seeding fills layer 0 by its counts");
    require(one.size() == 20 && holds(one, 0) && holds(one, 19) && !holds(one, 20),
            "seeding fills layer 1 with its most routed experts");
    const auto stats = cache.stats();
    require(stats.admitted == 28 && stats.copied_bytes == 8 * 10240 + 20 * 5632,
            "seeding counts its copies");

    // Growth continues the ranking where construction stopped: half of layer 0's share first,
    // then the rest of the budget, gives each layer what the whole budget gave above.
    Model fresh;
    ExpertCache halves(device, fresh.layers(device), std::vector<std::uint64_t>{4 * 10496},
                       &counts);
    require(halves.stats().slots == 4, "the first part takes layer 0's top experts");
    const auto added = halves.grow(std::vector<std::uint64_t>{2 * 102400 - 4 * 10496});
    const auto zero_block = halves.storage(0)[1];
    const auto one_block  = halves.storage(1)[1];
    require(added.size() == 1 && added[0] == 4 * 10496 + 20 * 5888 &&
                halves.stats().slots == 8 + 20 &&
                zero_block.second - zero_block.first == 4 * 10496 &&
                one_block.second - one_block.first == 20 * 5888,
            "growth continues a profile's ranking: " + std::to_string(halves.stats().slots));
}

// Experts of layer 0 that live in device memory: hits that no slot serves, never victims, never
// candidates, and no share of the slots counts them. The others' downs have two sizes, the slots
// 1,024 bytes more for the longer ones: 11,520 bytes, 17,408 a slot pair.
void settled_experts(DeviceContext& device) {
    Model model;
    for (Bank* bank : {&model.g0, &model.u0, &model.d0}) { bank->settle(); }
    model.d0.lengthen(model.random);
    // Room for every expert, with a profile that routes the settled ones most.
    std::vector<std::vector<std::uint64_t>> counts(2, std::vector<std::uint64_t>(kExperts, 1));
    for (int e = 0; e < kExperts; ++e) { counts[0][e] = Bank::settles(e) ? 1000 : e + 1; }
    {
        ExpertCache cache(device, model.layers(device), std::vector<std::uint64_t>{64 * 16384}, &counts);
        require(cache.stats().slots == 56 + 64,
                "slots for the experts that move: " + std::to_string(cache.stats().slots));
        cache.seed(counts);
        const auto cached = model.cached(0, "seeded");
        require(cached.size() == 56 && std::none_of(cached.begin(), cached.end(), Bank::settles),
                "a profile fills the slots with the experts that move");
        require(model.cached(1, "seeded").size() == 64, "the other layer holds every expert");
    }
    const std::uint64_t granule = vmm::granularity(device.rank(0).device);
    if (granule != 0) {
        ExpertCache cache(device, model.layers(device), std::vector<std::uint64_t>{12 * 17408});
        cache.make_elastic();
        const auto range = cache.storage(0)[1];
        require(range.second - range.first == 44 * 11520,
                "an elastic region for the experts that move");
    }
    ExpertCache cache(device, model.layers(device), std::vector<std::uint64_t>{12 * 17408}, nullptr,
                      false, ExpertTierOptions{.every = 4, .swaps = 256});
    cache.hand_over(0);
    std::vector<std::int32_t> ids;
    for (int t = 0; t < 40; ++t) {
        for (const int e : {3, 11, 5, 7}) { ids.push_back(e); }
        ids.push_back(t);
    }
    for (int pass = 0; pass < 12; ++pass) {
        cache.observe(0, ids, true);
        cache.adapt();
        require(cudaDeviceSynchronize() == cudaSuccess, "the round's copies");
    }
    const auto held = model.cached(0, "rounds");
    require(held.size() == 12 && holds(held, 5) && holds(held, 7) &&
                std::none_of(held.begin(), held.end(), Bank::settles),
            "rounds fill the slots with the experts that move");
    const auto before = cache.stats();
    cache.observe(0, std::vector<std::int32_t>{3, 11, 3}, true);
    require(cache.stats().hits == before.hits + 3, "a settled expert's routes are hits");
    const auto ranges = cache.storage(0);
    for (int e = 0; e < kExperts; ++e) {
        const void* const entry = cache.cached(0, 0, e);
        require((entry != nullptr) == (Bank::settles(e) || holds(held, e)), "the cached experts");
        const auto at = reinterpret_cast<std::uintptr_t>(entry);
        require(entry == nullptr || std::any_of(ranges.begin(), ranges.end(),
                                                [&](const auto& range) {
                                                    return at >= range.first && at < range.second;
                                                }),
                "a cached expert's gate entry lies in the layer's ranges");
    }
    // Misses take the slots of every other expert in turn, never a settled one's place.
    std::vector<unsigned char> in_use(kExperts, 0);
    for (const std::int32_t e : {40, 41, 42, 44, 45, 46, 47, 48, 49, 50, 52, 53}) {
        ExpertCache::Admitted out;
        require(cache.admit(0, e, in_use, out) && out.victim >= 0 && !Bank::settles(out.victim),
                "a miss takes the slot of an expert that moves");
        require(out.victim_entry[2] == model.d0.homes[std::size_t(out.victim)],
                "the victim's down entry returns with its mark");
        in_use[std::size_t(e)] = 1;
    }
    ExpertCache::Admitted none;
    require(!cache.admit(0, 3, in_use, none), "a settled expert is no miss");
}

// A layer on each of two devices: a round copies only into the second rank's slots, the next only
// into the first's (with the second rank's landed event spare), the third into both.
void two_ranks(int devices) {
    if (devices < 2) {
        std::cout << "two ranks skipped: one CUDA device\n";
        return;
    }
    const std::array<int, 2> ids{0, 1};
    DeviceContext pair(ids);
    std::mt19937 random{9200u};
    const std::int64_t sizes[6] = {4096, 4096, 2048, 1536, 3072, 1024};
    std::vector<std::unique_ptr<Bank>> banks;
    for (int i = 0; i < 6; ++i) {
        RankBinding bind(pair, i < 3 ? 0 : 1);
        banks.push_back(std::make_unique<Bank>(sizes[i], random));
    }
    {
        std::vector<ExpertCacheLayer> layers;
        for (std::size_t l = 0; l < 2; ++l) {
            layers.push_back({.rank   = l,
                              .stream = pair.rank(l).stream,
                              .gate   = banks[3 * l]->view(),
                              .up     = banks[3 * l + 1]->view(),
                              .down   = banks[3 * l + 2]->view()});
        }
        // Twelve slots a layer (10,496 and 5,888 bytes a slot).
        ExpertCache cache(pair, std::move(layers),
                          std::vector<std::uint64_t>{12 * 10496, 12 * 5888}, nullptr, false,
                          ExpertTierOptions{.every = 4, .swaps = 256});
        require(cache.stats().slots == 24, "each rank's layer takes its own budget");
        const auto cached = [&](std::size_t l, const std::string& label) {
            RankBinding bind(pair, l);
            const auto gate = banks[3 * l]->verify(label + " gate");
            require(banks[3 * l + 1]->verify(label + " up") == gate &&
                        banks[3 * l + 2]->verify(label + " down", 256) == gate,
                    label + ": a layer's three banks cache the same experts");
            return gate;
        };
        const auto hot = [](std::int32_t a, std::int32_t b) {
            std::vector<std::int32_t> out;
            for (std::int32_t t = 0; t < 40; ++t) {
                out.push_back(a);
                out.push_back(b);
                out.push_back(t);
            }
            return out;
        };
        // Four passes end in a round; its copies land at the pass after them.
        const auto round = [&](const std::vector<std::int32_t>& first,
                               const std::vector<std::int32_t>& second) {
            for (int p = 0; p < 4; ++p) {
                cache.observe(0, first, true);
                cache.observe(1, second, true);
                cache.adapt();
            }
            for (std::size_t r = 0; r < 2; ++r) {
                RankBinding bind(pair, r);
                require(cudaDeviceSynchronize() == cudaSuccess, "a round's copies");
            }
            cache.adapt();
        };
        round({}, hot(9, 11));
        const auto second = cached(1, "the second rank's round");
        require(cached(0, "an idle first rank").empty() && holds(second, 9) && holds(second, 11),
                "the second rank's round fills its slots");
        round(hot(5, 7), {});
        const auto first = cached(0, "the first rank's round");
        require(holds(first, 5) && holds(first, 7) && cached(1, "an idle second rank") == second,
                "the first rank's round fills its slots and leaves the second's");
        round(hot(50, 51), hot(60, 61));
        require(holds(cached(0, "both ranks, first"), 50) && holds(cached(1, "both ranks, second"), 60),
                "a round over both ranks fills both");
    }
    for (std::size_t r = 0; r < 2; ++r) {
        RankBinding bind(pair, r);
        banks[3 * r].reset();
        banks[3 * r + 1].reset();
        banks[3 * r + 2].reset();
    }
    std::cout << "two ranks checked\n";
}

} // namespace

// Giving memory back lands a round's copies in every layer, also in one that gives nothing: the
// device's tables name them before the next pass, whose routes to them observe() counts as hits.
// Another rank's copies wait for that rank's own turn: its streams may still read its tables.
void landed_by_giving_back(DeviceContext& device, bool elastic) {
    const bool two = device.size() > 1;
    const std::uint64_t granule = vmm::granularity(device.rank(0).device);
    if (elastic && granule == 0) { return; }
    const std::string label =
        std::string(elastic ? "shrink" : "reclaim") + (two ? ", two ranks" : "");
    Model model;
    for (Bank* bank : {&model.g1, &model.u1, &model.d1}) { bank->settle(); }
    // Layer 1 has a slot for each expert that moves, so the added slots all go to layer 0.
    auto layers = model.layers(device);
    std::vector<std::uint64_t> bytes{56 * 16384};
    if (two) {
        layers[1].rank   = 1;
        layers[1].stream = device.rank(1).stream;
        bytes            = {12 * 10496, 12 * 5888};
    }
    ExpertCache cache(device, std::move(layers), bytes, nullptr, false,
                      ExpertTierOptions{.every = 4, .swaps = 256});
    DeviceBuffer buffer(4 * 16384);
    const auto slots = cache.stats().slots;
    if (elastic) {
        cache.make_elastic();
        require(cache.expand(0, granule, false) == granule, "the cache grows by a granule");
    } else {
        cache.lend(
            std::vector<ExpertCache::Loan>{{.rank = 0, .base = buffer.p, .bytes = buffer.bytes}});
        const auto lent = cache.storage(1)[2];
        require(lent.first == lent.second, "only layer 0 borrows");
    }
    require(cache.stats().slots > slots, label + ": the added memory holds slots");
    const std::vector<std::int32_t> routes(40, 5);
    for (int p = 0; p < 4; ++p) {
        cache.observe(1, routes, true);
        cache.adapt();
    }
    require(model.cached(1, "copies in flight").empty(), "the round's copy has not landed");
    if (elastic) {
        require(cache.shrink(0, granule) == granule && cache.stats().slots == slots,
                "the cache gives the granule back");
    } else {
        cudaStream_t transfer = nullptr;
        require(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking) == cudaSuccess,
                "a stream");
        cache.reclaim(0, transfer);
        require(cudaStreamDestroy(transfer) == cudaSuccess, "the stream");
    }
    const auto hits = cache.stats().hits;
    if (two) {
        cache.observe(1, routes, false);
        require(cache.stats().hits == hits && model.cached(1, "the other rank's copy").empty(),
                label + ": the other rank's copy is neither a hit nor in its table");
        cache.adapt();
    }
    cache.observe(1, routes, false);
    require(cache.stats().hits == hits + routes.size(), label + " lands the copy");
    require(holds(model.cached(1, "landed by " + label), 5),
            label + ": a hit's table entry points at its slot on the device");
}

// Each observe() enters cache lookups (Cached, Missed) into the map where it enters the
// statistics; CPU pairs are counted separately by ExpertMisses.
void mapped(DeviceContext& device) {
    Model model;
    const auto path = test::expert_map_path();
    ExpertMaps maps(path, std::vector<ExpertMaps::Layer>{{0, kExperts}, {0, kExperts}});
    ExpertCache cache(device, model.layers(device), std::vector<std::uint64_t>{2 * 102400});
    cache.map_routes(&maps);
    cache.hand_over(0);
    std::vector<unsigned char> in_use(kExperts);
    ExpertCache::Admitted admitted;
    require(cache.admit(0, 3, in_use, admitted), "the map's test has a free slot");
    // Expert 3 was admitted during the call, so its routes were misses on this call and hits next.
    using Counts = std::array<std::uint64_t, 3>;
    cache.observe(0, std::vector<std::int32_t>{3, 3, 5, 5, 5, 9, -1, kExperts}, true);
    {
        const test::ExpertMapFile map(path);
        require(map.of(0, 3) == Counts{0, 2, 0} && map.of(0, 5) == Counts{0, 3, 0} &&
                    map.of(0, 9) == Counts{0, 1, 0},
                "the map counts a call's cache hits and misses");
    }
    cache.observe(0, std::vector<std::int32_t>{3, 9, 9}, true);
    cache.observe(1, std::vector<std::int32_t>{3}, false);
    const test::ExpertMapFile map(path);
    require(map.header.layers == 2 && map.header.experts == kExperts && map.header.calls == 3,
            "the map has the cache's layers and one call for each observe");
    require(map.of(0, 3) == Counts{1, 2, 0} && map.of(0, 9) == Counts{0, 3, 0} &&
                map.of(1, 3) == Counts{0, 1, 0},
            "the map counts by layer and expert");
    const auto stats = cache.stats();
    require(map.sums()[0] == stats.hits && map.routes() == stats.routes && map.sums()[2] == 0,
            "the map's sums are the cache's");
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        DeviceContext device;
        rounds(device);
        paced(device);
        admissions(device);
        free_admissions(device);
        profile(device);
        located(device);
        loans(device);
        three_loans(device);
        elastic(device);
        settled_experts(device);
        two_ranks(devices);
        std::cout << "PASS qwen4_exp expert cache\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
