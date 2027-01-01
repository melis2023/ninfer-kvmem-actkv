// Disk-resident experts: after prepare(), every table entry of an expert the call routed to points
// at a device slot holding exactly that expert's bytes from the files, including experts that
// straddle the boundary between two files, whatever was evicted to make room, and every down
// matrix is followed by zero bytes even where a larger down of another layer was before (the
// expert matrix kernel reads past a down row's end); a call that routes to more experts than the
// cache holds is refused; experts already resident are not read again; a miss takes an empty slot
// first and then that of the expert with the smallest share of its layer's routes, the latest
// counting most, and in a prompt span first one of a layer the span has passed, the evicted
// experts' entries then naming no slot; a layer with
// slots of its own (the MTP block's wider experts) evicts only its own, and shares the others'
// when the budget cannot hold both; a pool that starts at half its budget keeps the budget's
// layout, and growing it adds empty slots to the shared pool, which misses take before any
// resident's; lent slots do too, until they are taken back, and nothing writes them then; a read
// that fails raises FileReadError and leaves no slot taken for an expert it did not finish
// reading; and with two devices, layers of two ranks that alternate through the one staging ring
// each read their experts into slots on their own device; and experts of a layer that live in
// device memory keep their table entries, take no slot and count as hits, beside downs of two sizes
// whose entries carry the longer ones' mark. All of it holds with direct reads (through the host
// window), with a drive mirror (the first file's experts lie in its second stripe, which the mirror
// serves), and with both.
#include "expert_map_file.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/file_read_error.h"
#include "core/pinned_memory.h"
#include "core/qtype.h"
#include "core/vmm.h"
#include "core/weight.h"
#include "models/qwen4_exp/expert_stream.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <numeric>
#include <vector>

using namespace ninfer;
using namespace ninfer::models::qwen4_exp;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

constexpr int kExperts = 32;

int run(int devices, bool direct, bool mirror) {
    DeviceContext device;
    std::mt19937 random(9300u);
    const std::string stem = "ninfer_expert_stream_" + std::to_string(std::random_device{}());
    ExpertDiskReads reads;
    reads.direct      = direct ? ExpertDirect::On : ExpertDirect::Off;
    reads.host_window = direct;
    if (mirror) { reads.mirror = std::filesystem::temp_directory_path() / (stem + ".mirror"); }
    // Three layers; layer 1's experts are smaller, as mixed block types are, and layer 2's wider,
    // as the MTP block's can be. Each projection of each expert is a distinct random byte run at
    // its own offset of one logical byte stream.
    const std::int64_t sizes[3][3] = {{3000, 3000, 1500}, {1200, 2400, 900}, {6000, 6000, 3000}};
    // The experts start past the first MiB: a drive mirror serves the first file's reads.
    std::vector<std::uint8_t> file_bytes(std::size_t(1) << 20);
    std::vector<std::vector<std::uint64_t>> logical(9);
    for (int layer = 0; layer < 3; ++layer) {
        for (int k = 0; k < 3; ++k) {
            for (int e = 0; e < kExperts; ++e) {
                const std::uint64_t offset = file_bytes.size() + 17; // unaligned on purpose
                file_bytes.resize(offset + sizes[layer][k]);
                for (std::int64_t i = 0; i < sizes[layer][k]; ++i) {
                    file_bytes[offset + i] = std::uint8_t(random());
                }
                logical[layer * 3 + k].push_back(offset);
            }
        }
    }
    // The stream is stored as three files cut inside two experts (layer 0's up of expert 5 and
    // layer 1's down of expert 20), which then straddle a file boundary.
    const std::vector<std::uint64_t> cuts = {logical[1][5] + 1234, logical[5][20] + 450,
                                             file_bytes.size()};
    std::vector<std::filesystem::path> paths;
    for (std::size_t f = 0; f < cuts.size(); ++f) {
        const std::uint64_t begin = f == 0 ? 0 : cuts[f - 1];
        paths.push_back(std::filesystem::temp_directory_path() /
                        (stem + "." + std::to_string(f) + ".bin"));
        std::ofstream out(paths.back(), std::ios::binary);
        out.write(reinterpret_cast<const char*>(file_bytes.data() + begin),
                  static_cast<std::streamsize>(cuts[f] - begin));
    }
    if (mirror) {
        std::filesystem::create_directories(reads.mirror);
        for (const auto& path : paths) {
            std::filesystem::copy_file(path, reads.mirror / path.filename(),
                                       std::filesystem::copy_options::overwrite_existing);
        }
    }
    std::vector<std::vector<ExpertLocation>> locations(9);
    int straddling = 0;
    for (int i = 0; i < 9; ++i) {
        const std::int64_t bytes = sizes[i / 3][i % 3];
        for (const std::uint64_t offset : logical[i]) {
            ExpertLocation location{.runs      = {},
                                    .bytes     = std::uint64_t(bytes),
                                    .format    = QType::GGUF_Q8_0,
                                    .row_bytes = 34,
                                    .rows      = 1};
            std::size_t run = 0;
            for (std::size_t f = 0; f < cuts.size(); ++f) {
                const std::uint64_t begin = f == 0 ? 0 : cuts[f - 1];
                const std::uint64_t lo    = std::max(begin, offset);
                const std::uint64_t hi    = std::min(cuts[f], offset + bytes);
                if (lo < hi) { location.runs.at(run++) = {f, lo - begin, hi - lo}; }
            }
            straddling += run == 2 ? 1 : 0;
            locations[i].push_back(location);
        }
    }
    require(straddling == 2, "two experts straddle a file boundary");
    std::vector<DeviceBuffer> tables;
    for (int i = 0; i < 9; ++i) { tables.emplace_back(kExperts * sizeof(void*)); }
    // Layers 0 and 1 route to at most ten experts a call, layer 2 to four, in slots of its own.
    const auto stream_layers = [&] {
        std::vector<ExpertStreamLayer> layers;
        for (int layer = 0; layer < 3; ++layer) {
            layers.push_back(ExpertStreamLayer{
                .rank        = 0,
                .stream      = device.stream,
                .experts     = {locations[layer * 3], locations[layer * 3 + 1],
                                locations[layer * 3 + 2]},
                .tables      = {tables[layer * 3].p, tables[layer * 3 + 1].p,
                                tables[layer * 3 + 2].p},
                .widest_call = std::size_t(layer == 2 ? 4 : 10),
                .own_pool    = layer == 2});
        }
        return layers;
    };
    // Slots are sized for the widest projections and the zeros after the down: ten of 3072 + 3072
    // + 1792 bytes for layers 0 and 1, four of 6144 + 6144 + 3328 for layer 2.
    constexpr std::uint64_t kShared = 3072 + 3072 + 1792, kOwn = 6144 + 6144 + 3328;
    // Owned so it closes its files before they are removed: Windows cannot delete an open file.
    const std::vector<std::uint64_t> budget = {10 * kShared + 4 * kOwn};
    auto owner =
        std::make_unique<ExpertStream>(device, paths, stream_layers(), budget, false, reads);
    ExpertStream& stream = *owner;
    ExpertStream* checked = &stream; // the stream check() prepares and reads
    require(stream.stats().slots == 14, "ten shared slots and four of layer 2's own");
    require(stream.storage(0) == stream.storage(1) && stream.storage(0) != stream.storage(2),
            "layer 2 has slots of its own");

    // Every expert of `ids` that layer `layer`'s tables in `in` point at holds its bytes, each
    // down followed by zeros.
    const auto verify = [&](const std::vector<DeviceBuffer>& in, int layer,
                            const std::vector<std::int32_t>& ids, const std::string& label) {
        for (int k = 0; k < 3; ++k) {
            std::vector<const void*> entries(kExperts);
            in[layer * 3 + k].copy_to_host(entries.data(), entries.size() * sizeof(void*));
            for (const std::int32_t e : ids) {
                const auto& location = locations[layer * 3 + k][e];
                const std::uint64_t offset = logical[layer * 3 + k][e];
                const std::size_t tail     = k == 2 ? 256 : 0;
                std::vector<std::uint8_t> got(location.bytes + tail);
                require(entries[e] != nullptr, label + ": a routed expert has no slot");
                require(cudaMemcpy(got.data(), entries[e], got.size(), cudaMemcpyDeviceToHost) ==
                            cudaSuccess,
                        label + ": a slot is not readable");
                require(std::memcmp(got.data(), file_bytes.data() + offset, location.bytes) == 0,
                        label + ": a slot differs from the expert's bytes");
                require(std::all_of(got.begin() + location.bytes, got.end(),
                                    [](std::uint8_t b) { return b == 0; }),
                        label + ": a down matrix is not followed by zeros");
            }
        }
    };
    const auto check = [&](int layer, const std::vector<std::int32_t>& ids,
                           const std::string& label, SpanCall span = SpanCall::None) {
        checked->prepare(layer, ids, span);
        device.synchronize();
        verify(tables, layer, ids, label);
    };
    check(0, {3, 7, 3, 12}, "first call");
    check(1, {20, 5}, "straddling experts");
    check(0, {5}, "a straddling expert");
    const auto after_first = stream.stats();
    require(after_first.routes == 6 && after_first.hits == 0, "six distinct experts read");
    check(0, {7, 12, 3}, "resident again");
    require(stream.stats().hits == 3 && stream.stats().read_bytes == after_first.read_bytes,
            "resident experts are not read again");
    // Layer 1 and more layer-0 calls churn through the ten slots.
    for (int round = 0; round < 12; ++round) {
        std::vector<std::int32_t> ids;
        for (int i = 0; i < 6; ++i) { ids.push_back(std::int32_t(random() % kExperts)); }
        check(round % 2, ids, "churn " + std::to_string(round));
    }
    // Layer 2 evicts only its own slots: layer 1's ten experts stay resident.
    check(1, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, "layer 1 fills the slots");
    check(2, {0, 1, 2, 3}, "layer 2's own slots");
    check(2, {4, 30}, "layer 2 evicts its own");
    const auto before = stream.stats();
    check(1, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, "layer 1 beside layer 2");
    require(stream.stats().hits - before.hits == 10, "layer 2 takes none of the shared slots");
    bool refused = false;
    try {
        std::vector<std::int32_t> too_many;
        for (int e = 0; e < 11; ++e) { too_many.push_back(e); }
        stream.prepare(1, too_many, SpanCall::None);
    } catch (const std::runtime_error&) { refused = true; }
    require(refused, "a call that needs more experts than slots is refused");
    refused = false;
    try {
        stream.prepare(2, std::vector<std::int32_t>{0, 1, 2, 3, 4}, SpanCall::None);
    } catch (const std::runtime_error&) { refused = true; }
    require(refused, "a call that needs more experts than its own slots is refused");
    {
        // The map: each need where the statistics count it (Cached / Missed), including a call
        // whose experts left before it was counted (`missing` decides); CPU pairs are counted
        // separately by ExpertMisses.
        const auto map_path = test::expert_map_path();
        ExpertMaps maps(map_path, std::vector<ExpertMaps::Layer>(3, {0, kExperts}));
        ExpertStream fresh(device, paths, stream_layers(), budget, false, reads);
        fresh.map_routes(&maps);
        using Counts = std::array<std::uint64_t, 3>;
        using Ids    = std::vector<std::int32_t>;
        fresh.prepare(0, Ids{3, 7, 3}, SpanCall::None);
        fresh.prepare(0, Ids{3}, SpanCall::None);
        fresh.observe(0, Ids{3, 9, 9, 12}, 2);
        require(test::ExpertMapFile(map_path).of(0, 9) == Counts{0, 1, 0} &&
                    test::ExpertMapFile(map_path).of(0, 12) == Counts{0, 1, 0},
                "a served call's misses enter the map immediately");
        fresh.observe(1, Ids{5}, 1);
        fresh.observe(1, Ids{6}, 0); // resident when it ran, though no slot holds it now
        fresh.prepare(1, Ids{6}, SpanCall::None);
        fresh.observe(1, Ids{6, 8}, 1);
        device.synchronize();
        const test::ExpertMapFile map(map_path);
        require(map.of(0, 3) == Counts{2, 1, 0} && map.of(0, 7) == Counts{0, 1, 0} &&
                    map.of(0, 9) == Counts{0, 1, 0} && map.of(0, 12) == Counts{0, 1, 0} &&
                    map.of(1, 5) == Counts{0, 1, 0} && map.of(1, 6) == Counts{2, 1, 0} &&
                    map.of(1, 8) == Counts{0, 1, 0} && map.header.calls == 7,
                "the map counts each need as a cache hit or miss");
        require(map.sums()[0] == fresh.stats().hits && map.routes() == fresh.stats().routes &&
                    map.sums()[2] == 0,
                "the map's sums are the stream's");
    }
    {
        // A wide prompt can contain repeats, masked routes and experts from other ranks.
        ExpertStream fresh(device, paths, stream_layers(), budget, false, reads);
        std::vector<std::int32_t> ids(kExperts, -1);
        ids.front() = kExperts - 1;
        ids[1] = kExperts;
        ids[3] = 0;
        ids[4] = kExperts - 1;
        ids.back() = 7;
        fresh.prepare(0, ids, SpanCall::Inner);
        device.synchronize();
        verify(tables, 0, {0, 7, kExperts - 1}, "wide masked routes");
        require(fresh.stats().routes == 3 && fresh.stats().hits == 0,
                "load each local expert once");
        ids.insert(ids.end(), 2 * kExperts, 7);
        fresh.prepare(0, ids, SpanCall::Last);
        require(fresh.stats().routes == 6 && fresh.stats().hits == 3,
                "repeated prompt routes reuse the three slots");
    }
    {
        // The shared pool's ten slots hold five experts of each layer. Layer 0 routes to 0-2 again
        // and layer 1 to all of its own, so two misses of layer 0 take the slots of 3 and 4.
        ExpertStream fresh(device, paths, stream_layers(), budget, false, reads);
        checked = &fresh;
        check(0, {0, 1, 2, 3, 4}, "layer 0 takes half the slots");
        check(1, {0, 1, 2, 3, 4}, "layer 1 takes the others");
        check(0, {0, 1, 2}, "three experts again");
        check(1, {0, 1, 2, 3, 4}, "five experts again");
        check(0, {5, 6}, "two misses");
        {
            std::vector<const void*> entries(kExperts);
            tables[0].copy_to_host(entries.data(), entries.size() * sizeof(void*));
            require(entries[3] == nullptr && entries[4] == nullptr,
                    "the experts that left their slots name none");
        }
        auto hits = fresh.stats().hits;
        check(0, {0, 1, 2, 5, 6}, "layer 0 after the misses");
        check(1, {0, 1, 2, 3, 4}, "layer 1 after the misses");
        require(fresh.stats().hits - hits == 10, "a miss takes the coldest expert's slot");
        // A wide call to one expert of layer 1 halves the shares of its others, and the next misses
        // of layer 0 take two of their slots.
        check(1, std::vector<std::int32_t>(800, 0), "layer 1 narrows to one expert");
        check(0, {7, 8}, "two more misses");
        hits = fresh.stats().hits;
        check(0, {0, 1, 2, 5, 6, 7, 8}, "layer 0 keeps its experts");
        check(1, {0}, "layer 1 keeps its expert");
        require(fresh.stats().hits - hits == 8, "a miss takes another layer's slot");
        checked = &stream;
    }
    {
        // The misses count a call's routes (observe()) before its admissions. Layer 2's four slots
        // hold 0-3, which one call routes to; 0-2 have a second call's routes. A call to 4 takes
        // the slot of 3, and the next one, to 5, the slot of 4, which has fewer routes than 0-2.
        ExpertStream fresh(device, paths, stream_layers(), budget, false, reads);
        checked = &fresh;
        check(2, {0, 1, 2, 3}, "layer 2 fills its slots");
        check(2, {0, 1, 2}, "three of them again");
        const ExpertStreamStats before = fresh.stats();
        fresh.observe(2, std::vector<std::int32_t>{4, 0}, 1);
        require(fresh.stats().routes - before.routes == 2 && fresh.stats().hits - before.hits == 1,
                "a counted call's distinct experts and its resident ones");
        std::vector<unsigned char> in_use(kExperts, 0);
        in_use[0] = in_use[4] = 1;
        ExpertStream::Admitted admitted;
        require(fresh.admit(2, 4, in_use, admitted) && admitted.victim == 3 &&
                    admitted.victim_layer == 2,
                "a miss takes the coldest expert's slot");
        fresh.observe(2, std::vector<std::int32_t>{5}, 1);
        in_use.assign(kExperts, 0);
        in_use[5] = 1;
        require(fresh.admit(2, 5, in_use, admitted) && admitted.victim == 4,
                "an admitted expert holds its call's routes");
        checked = &stream;
    }
    {
        // A wide call takes half of the average: 0-4 have all of one call's routes and 5-9 all of
        // the next one's, and five misses take the slots of 0-4.
        ExpertStream fresh(device, paths, stream_layers(), budget, false, reads);
        checked = &fresh;
        std::vector<std::int32_t> first, second;
        for (int i = 0; i < 160; ++i) {
            first.insert(first.end(), {0, 1, 2, 3, 4});
            second.insert(second.end(), {5, 6, 7, 8, 9});
        }
        check(0, first, "a wide call");
        check(0, second, "the next one");
        check(1, {10, 11, 12, 13, 14}, "five misses after them");
        const auto hits = fresh.stats().hits;
        check(0, {5, 6, 7, 8, 9}, "the latest experts again");
        require(fresh.stats().hits - hits == 5, "the latest routes count most");
        checked = &stream;
    }
    {
        // Two spans over layers 0 and 1 and ten slots, so three quarters of an equal part are
        // three. In the first one layer 0 holds seven experts, routed to 3-6 more, and layer 1's
        // three misses past the empty slots take 0, 1 and 2. In the second, misses of layer 0 take
        // slots of layer 1, which the span still comes to, before 3-6, which layer 0's last call
        // routes to; and of layer 1 the coldest ones.
        ExpertStream fresh(device, paths, stream_layers(), budget, false, reads);
        checked = &fresh;
        check(0, {0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6}, "a span's start", SpanCall::Inner);
        check(0, {3, 4, 5, 6}, "its end", SpanCall::Last);
        check(1, {0, 1, 2, 3, 4, 2, 3, 4}, "the next layer's start", SpanCall::Inner);
        check(1, {2, 3, 4, 5}, "its end", SpanCall::Last);
        check(0, {7, 8}, "the next span's start", SpanCall::Inner);
        auto hits = fresh.stats().hits;
        check(0, {3, 4, 5, 6}, "its end", SpanCall::Last);
        require(fresh.stats().hits - hits == 4, "a span's later calls find their experts");
        hits = fresh.stats().hits;
        check(1, {2, 3, 4, 5}, "the next layer", SpanCall::Last);
        require(fresh.stats().hits - hits == 4, "the coldest experts leave first");
        checked = &stream;
    }
    {
        // Empty slots go first: with three of them left, layer 1's three misses evict nothing.
        ExpertStream fresh(device, paths, stream_layers(), budget, false, reads);
        fresh.prepare(0, std::vector<std::int32_t>{0, 1, 2, 3, 4, 5, 6}, SpanCall::Last);
        fresh.prepare(1, std::vector<std::int32_t>{0, 1, 2}, SpanCall::Last);
        const auto hits = fresh.stats().hits;
        fresh.prepare(0, std::vector<std::int32_t>{0, 1, 2, 3, 4, 5, 6}, SpanCall::None);
        require(fresh.stats().hits - hits == 7, "empty slots are taken before residents'");
        device.synchronize();
    }
    {
        // A budget short of four own slots beside ten shared ones: one pool of the wider slots.
        ExpertStream narrow(device, paths, stream_layers(),
                            std::vector<std::uint64_t>{10 * kShared + 3 * kOwn}, false, reads);
        require(narrow.stats().slots == (10 * kShared + 3 * kOwn) / kOwn,
                "a short budget shares slots fitting the widest expert");
        require(narrow.storage(0) == narrow.storage(2), "layer 2 shares the slots");
        narrow.prepare(2, std::vector<std::int32_t>{0, 1, 2, 3}, SpanCall::None);
        narrow.prepare(0, std::vector<std::int32_t>{3, 7}, SpanCall::None);
        narrow.prepare(2, std::vector<std::int32_t>{0, 1, 2, 3}, SpanCall::None);
        require(narrow.stats().hits == 4, "the shared slots hold both layers' experts");
        device.synchronize();
    }
    {
        // Started at half the budget: the same layout, layer 2's four own slots and the shared
        // pool at its widest call (ten slots, more than half the budget's). Growth adds whole
        // shared slots only; five misses take them, so layer 1's ten experts stay resident and
        // every expert reads as stored.
        ExpertStream half(device, paths, stream_layers(),
                          std::vector<std::uint64_t>{20 * kShared + 4 * kOwn}, true, reads);
        require(half.stats().slots == 14 && half.pool_bytes(0) == 10 * kShared + 4 * kOwn &&
                    half.storage(0) != half.storage(2),
                "a pool that grows starts at its widest call in the budget's layout");
        checked = &half;
        check(1, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, "layer 1 fills the started slots");
        const auto added = half.grow(std::vector<std::uint64_t>{5 * kShared + kShared / 2});
        require(added.size() == 1 && added[0] == 5 * kShared && half.stats().slots == 19 &&
                    half.storage(0)[1].second - half.storage(0)[1].first == 5 * kShared &&
                    half.storage(2)[1].first == half.storage(2)[1].second,
                "growth adds whole slots to the shared pool only");
        check(0, {10, 11, 12, 13, 14}, "misses into the grown slots");
        const auto hits = half.stats().hits;
        check(1, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, "layer 1 after growth");
        require(half.stats().hits - hits == 10, "grown slots are taken before residents'");
        // Two lent slots and a part of a third, dirty: misses take them empty and zeroed. Taken
        // back, they hold nothing, and the calls meanwhile leave them alone.
        DeviceBuffer lent(2 * kShared + 100);
        require(fill_and_wait(lent.p, 0x5a, lent.bytes) == cudaSuccess,
                "the lent block is writable");
        require(half.lend(0, lent.p, lent.bytes) == 2 * kShared && half.stats().slots == 21 &&
                    half.storage(0)[2].second - half.storage(0)[2].first == 2 * kShared &&
                    half.storage(2)[2].first == half.storage(2)[2].second &&
                    half.pool_bytes(0) == 15 * kShared + 4 * kOwn,
                "whole lent slots join the shared pool only");
        // A second block, lent while the pool holds the first: its slot follows theirs, empty.
        DeviceBuffer second(kShared);
        require(fill_and_wait(second.p, 0x5a, second.bytes) == cudaSuccess,
                "the second lent block is writable");
        require(half.lend(0, second.p, second.bytes) == kShared && half.stats().slots == 22 &&
                    half.storage(0)[3].second - half.storage(0)[3].first == kShared &&
                    half.storage(0)[3].first == reinterpret_cast<std::uintptr_t>(second.p) &&
                    half.storage(2)[3].first == half.storage(2)[3].second &&
                    half.pool_bytes(0) == 15 * kShared + 4 * kOwn,
                "a second lent block joins the shared pool after the first");
        check(0, {15, 16}, "misses into the lent slots");
        auto mark = half.stats().hits;
        check(1, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, "layer 1 beside the lent slots");
        check(0, {10, 11, 12, 13, 14}, "layer 0 beside the lent slots");
        require(half.stats().hits - mark == 15, "lent slots are taken before residents'");
        half.reclaim(0);
        half.reclaim(0);
        device.synchronize();
        require(fill_and_wait(lent.p, 0x5a, lent.bytes) == cudaSuccess,
                "the lent block is writable");
        require(fill_and_wait(second.p, 0x5a, second.bytes) == cudaSuccess,
                "the second lent block is writable");
        mark = half.stats().hits;
        check(1, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, "layer 1 without the lent slots");
        require(half.stats().hits - mark == 10, "the pool's own slots keep their experts");
        check(0, {15, 16, 20, 21, 22}, "the lent slots' experts read again");
        require(half.stats().hits - mark == 10, "slots taken back hold no expert");
        for (int round = 0; round < 6; ++round) {
            std::vector<std::int32_t> ids;
            for (int i = 0; i < 8; ++i) { ids.push_back(std::int32_t(random() % kExperts)); }
            check(round % 2, ids, "churn without the lent slots " + std::to_string(round));
        }
        check(0, {23, 24, 25}, "misses beside both blocks taken back");
        for (const DeviceBuffer* block : {&lent, &second}) {
            std::vector<std::uint8_t> kept(block->bytes);
            block->copy_to_host(kept.data(), kept.size());
            require(std::all_of(kept.begin(), kept.end(), [](std::uint8_t b) { return b == 0x5a; }),
                    "nothing writes the slots taken back");
        }
        half.give_back(0);
        half.give_back(0);
        for (int round = 0; round < 12; ++round) {
            std::vector<std::int32_t> ids;
            for (int i = 0; i < 8; ++i) { ids.push_back(std::int32_t(random() % kExperts)); }
            check(round % 2, ids, "churn with the lent slots " + std::to_string(round));
        }
        device.synchronize();
        checked = &stream;
        device.synchronize();
    }
    {
        // A span's prefetch: every expert of layer 1 that no slot holds, copied on another stream
        // behind `after`, while layer 0's stay; a layer already resident reads nothing, and a pool
        // that cannot hold both layers refuses.
        cudaStream_t copies = nullptr;
        cudaEvent_t after = nullptr, ready = nullptr;
        require(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking) == cudaSuccess &&
                    cudaEventCreateWithFlags(&after, cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) == cudaSuccess,
                "the prefetch's stream and events");
        require(cudaEventRecord(after, nullptr) == cudaSuccess, "the prefetch's start");
        require(!stream.prefetch(1, 0, copies, after, ready) && stream.stats().slots == 14,
                "ten shared slots hold no two layers of 32 experts");
        ExpertStream wide(device, paths, stream_layers(),
                          std::vector<std::uint64_t>{64 * kShared + 4 * kOwn}, false, reads);
        checked = &wide;
        std::vector<std::int32_t> every(kExperts);
        std::iota(every.begin(), every.end(), 0);
        check(0, every, "layer 0 fills half the pool", SpanCall::Inner);
        check(1, {0, 1, 2, 3}, "layer 1 holds four", SpanCall::Inner);
        const auto map_path = test::expert_map_path();
        ExpertMaps maps(map_path, std::vector<ExpertMaps::Layer>(3, {0, kExperts}));
        wide.map_routes(&maps);
        const auto before = wide.stats();
        require(cudaEventRecord(after, nullptr) == cudaSuccess, "the calls before the prefetch");
        require(!wide.prefetched(1), "calls alone prefetch no layer");
        require(wide.prefetch(1, 0, copies, after, ready), "64 slots hold two layers");
        require(wide.prefetched(1) && !wide.prefetched(0), "the prefetched layer is whole");
        require(cudaEventSynchronize(ready) == cudaSuccess, "the prefetch's copies finish");
        device.synchronize();
        verify(tables, 1, every, "the prefetched layer");
        verify(tables, 0, every, "the kept layer");
        require(wide.stats().routes - before.routes == kExperts &&
                    wide.stats().hits - before.hits == 4,
                "the prefetch counts the layer's experts and the four it held");
        {
            using Counts = std::array<std::uint64_t, 3>;
            const test::ExpertMapFile map(map_path);
            require(map.sums() == Counts{4, kExperts - 4, 0} && map.of(1, 3) == Counts{1, 0, 0} &&
                        map.of(1, 4) == Counts{0, 1, 0},
                    "the map counts the prefetch as the statistics do");
        }
        wide.map_routes(nullptr);
        const auto resident = wide.stats();
        require(wide.prefetch(0, 1, copies, after, ready) &&
                    cudaEventSynchronize(ready) == cudaSuccess &&
                    wide.stats().read_bytes == resident.read_bytes,
                "a resident layer reads nothing");
        wide.learn(1, every);
        require(wide.stats().routes == resident.routes + kExperts &&
                    wide.stats().hits == resident.hits + kExperts,
                "learned routes count nowhere");
        check(1, every, "layer 1 after the prefetches", SpanCall::Last);
        require(wide.stats().hits == resident.hits + 2 * kExperts &&
                    wide.stats().read_bytes == resident.read_bytes,
                "prefetched experts stay resident");
        // A pool that holds exactly two layers must release the previously protected layer
        // when the next pair needs its slots. Duplicate layer 0 with independent tables.
        {
            auto layers = stream_layers();
            layers.push_back(layers.front());
            std::array<DeviceBuffer, 3> other;
            for (int k = 0; k < 3; ++k) {
                other[k] = DeviceBuffer(kExperts * sizeof(void*));
                layers.back().tables[k] = other[k].p;
            }
            ExpertStream tight(device, paths, std::move(layers),
                               std::vector<std::uint64_t>{64 * kShared + 4 * kOwn}, false, reads);
            std::size_t keep = 0;
            for (const std::size_t layer : {0, 1, 3, 0, 1}) {
                require(tight.prefetch(layer, keep, copies, after, ready),
                        "two complete layers fit");
                require(cudaEventSynchronize(ready) == cudaSuccess, "prefetch completes");
                device.synchronize();
                if (keep < 2) { verify(tables, int(keep), every, "previous layer stays resident"); }
                if (layer < 2) { verify(tables, int(layer), every, "new layer is resident"); }
                keep = layer;
            }
        }
#ifndef _WIN32
        // A failed read of the next layer empties every slot, so the layer prefetched before it is
        // no longer whole: a call that skipped prepare() would run on empty tables.
        {
            ExpertStream failing(device, paths, stream_layers(),
                                 std::vector<std::uint64_t>{64 * kShared + 4 * kOwn}, false, reads);
            require(failing.prefetch(0, 0, copies, after, ready) && failing.prefetched(0),
                    "a layer before the failure");
            std::filesystem::resize_file(paths[2], 0);
            bool failed = false;
            try {
                (void)failing.prefetch(1, 0, copies, after, ready);
            } catch (const FileReadError&) { failed = true; }
            {
                std::fstream out(paths[2], std::ios::binary | std::ios::in | std::ios::out);
                out.write(reinterpret_cast<const char*>(file_bytes.data() + cuts[1]),
                          static_cast<std::streamsize>(cuts[2] - cuts[1]));
            }
            require(failed && !failing.prefetched(0) && !failing.prefetched(1),
                    "a failed prefetch leaves no layer whole");
            device.synchronize();
            checked = &failing;
            check(0, every, "layer 0 after a failed prefetch", SpanCall::Inner);
            check(1, every, "layer 1 after a failed prefetch", SpanCall::Last);
        }
#endif
        checked = &stream;
        cudaEventDestroy(ready);
        cudaEventDestroy(after);
        cudaStreamDestroy(copies);
        device.synchronize();
    }
    {
        // Experts of layer 0 that live in device memory (every eighth), and downs of two sizes: the
        // odd experts' of layer 0 are P5_1. Fourteen slots hold a layer's 28 other experts in turn.
        auto layers = stream_layers();
        layers.pop_back();
        DeviceBuffer home(kExperts * 16);
        const auto settled                              = [](std::int32_t e) { return e % 8 == 3; };
        const auto marked                               = [](std::int32_t e) { return e % 2 == 1; };
        std::array<std::vector<ExpertLocation>, 3> bank = {locations[0], locations[1],
                                                           locations[2]};
        for (int e = 0; e < kExperts; ++e) {
            if (marked(e)) { bank[2][e] = locations[0][e]; } // 3,000 bytes, not 1,500
            for (int k = 0; k < 3; ++k) {
                bank[k][e].format = k == 2 && marked(e) ? QType::GGUF_P5_1 : QType::GGUF_T3_2;
                layers[0].fixed[k].push_back(
                    settled(e) ? static_cast<const std::byte*>(home.p) + 16 * e + 4 * k : nullptr);
            }
        }
        layers[0].experts             = {bank[0], bank[1], bank[2]};
        layers[0].widest_call         = 14;
        constexpr std::uint64_t kLong = 3072 + 3072 + 3328;
        ExpertStream mixed(device, paths, std::move(layers), std::vector<std::uint64_t>{14 * kLong},
                           false, reads);
        require(mixed.stats().slots == 14, "slots hold the longer downs");
        const auto entries_of = [&](int k) {
            std::vector<const void*> entries(kExperts);
            tables[k].copy_to_host(entries.data(), entries.size() * sizeof(void*));
            return entries;
        };
        const auto matches = [&](const std::vector<std::int32_t>& ids, const std::string& label) {
            device.synchronize();
            for (int k = 0; k < 3; ++k) {
                const auto entries = entries_of(k);
                for (int e = 0; e < kExperts; ++e) {
                    if (settled(e)) {
                        require(entries[e] ==
                                    static_cast<const std::byte*>(home.p) + 16 * e + 4 * k,
                                label + ": an expert in device memory keeps its entry");
                    }
                }
                for (const std::int32_t e : ids) {
                    if (settled(e)) { continue; }
                    const bool longer    = k == 2 && marked(e);
                    const void* const at = P51Experts::address(entries[e]);
                    require(at != nullptr && (at != entries[e]) == longer,
                            label + ": a P5_1 down's entry carries its mark");
                    const std::uint64_t offset = logical[longer ? 0 : k][e];
                    const std::size_t size     = std::size_t(longer ? sizes[0][0] : sizes[0][k]);
                    std::vector<std::uint8_t> got(size);
                    require(cudaMemcpy(got.data(), at, size, cudaMemcpyDeviceToHost) ==
                                    cudaSuccess &&
                                std::memcmp(got.data(), file_bytes.data() + offset, size) == 0,
                            label + ": a slot differs from the expert's bytes");
                }
            }
        };
        const std::vector<std::int32_t> first = {0, 1, 2, 3, 4, 5, 11};
        mixed.prepare(0, first, SpanCall::None);
        matches(first, "beside experts in device memory");
        require(mixed.stats().routes == 7 && mixed.stats().hits == 2,
                "experts in device memory count as hits");
        const auto ranges = mixed.storage(0);
        const auto gates  = entries_of(0);
        for (const std::int32_t e : first) {
            const auto at = reinterpret_cast<std::uintptr_t>(gates[e]);
            require(std::any_of(
                        ranges.begin(), ranges.end(),
                        [&](const auto& range) { return at >= range.first && at < range.second; }),
                    "a resident expert's gate entry lies in the layer's ranges");
        }
        // Fourteen movable experts and all the fixed ones in one call, which take every slot.
        std::vector<std::int32_t> wide;
        for (int e = 0; e < kExperts; ++e) {
            if (settled(e) ||
                int(wide.size()) < 14 + int(std::count_if(wide.begin(), wide.end(), settled))) {
                wide.push_back(e);
            }
        }
        mixed.prepare(0, wide, SpanCall::None);
        matches(wide, "a call as wide as the slots");
        for (int round = 0; round < 12; ++round) {
            std::vector<std::int32_t> ids;
            for (int i = 0; i < 8; ++i) { ids.push_back(std::int32_t(random() % kExperts)); }
            mixed.prepare(0, ids, SpanCall::None);
            matches(ids, "churn of two sizes " + std::to_string(round));
        }
        std::vector<unsigned char> in_use(kExperts, 0);
        ExpertStream::Admitted admitted;
        require(!mixed.admit(0, 3, in_use, admitted), "an expert in device memory is no miss");
        device.synchronize();
    }
    {
        bool refused = false;
        try {
            ExpertStream small(device, paths, stream_layers(), std::vector<std::uint64_t>{9 * kOwn},
                               true, reads);
        } catch (const DeviceMemoryExhausted&) { refused = true; }
        require(refused, "an automatic budget short of one call's experts is refused");
    }
    if (const std::uint64_t granule = vmm::granularity(device.rank(0).device)) {
        // The shared pool of ten slots takes a granule, which holds every other expert of both
        // layers, and gives it back: the experts in it leave, and later calls read them again.
        ExpertStream elastic(device, paths, stream_layers(),
                             std::vector<std::uint64_t>{10 * kShared + 4 * kOwn}, true, reads);
        elastic.make_elastic();
        require(elastic.elastic_bytes(0) == 0 && elastic.stats().slots == 14,
                "an elastic pool starts with its own slots");
        checked = &elastic;
        check(1, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, "layer 1 fills the fixed slots");
        require(elastic.expand(0, granule - 1) == 0 && elastic.expand(0, 3 * granule) == granule,
                "whole granules back, as many as the experts need");
        require(elastic.elastic_bytes(0) == granule && elastic.stats().slots == 2 * kExperts + 4 &&
                    elastic.pool_bytes(0) == granule + 10 * kShared + 4 * kOwn,
                "a slot for every expert of the pool's layers");
        for (int first = 0; first < kExperts; first += 10) {
            std::vector<std::int32_t> ids;
            for (int e = first; e < std::min(first + 10, kExperts); ++e) { ids.push_back(e); }
            check(0, ids, "layer 0 in the elastic slots");
            check(1, ids, "layer 1 in the elastic slots");
        }
        const auto hits = elastic.stats().hits;
        check(1, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, "the first residents again");
        require(elastic.stats().hits - hits == 10, "no expert left while the slots grew");
        device.synchronize();
        require(elastic.shrink(0, 1) == granule && elastic.stats().slots == 14,
                "a granule leaves whole");
        check(0, {4, 5, 6, 7, 8}, "layer 0 after the slots left");
        check(1, {20, 21, 22, 23, 24, 25, 26, 27, 28, 29}, "a full call after the slots left");
        check(2, {0, 1, 2, 3}, "layer 2's own slots stay");
        require(elastic.expand(0, granule) == granule, "the granule backs again");
        check(0, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, "layer 0 in the slots backed again");
        check(1, {20, 21, 22, 23, 24, 25, 26, 27, 28, 29}, "layer 1 beside it");
        checked = &stream;
        device.synchronize();

        // Lent slots lie before the region's. They go and come back while it keeps its experts, and
        // it goes and comes back while they keep theirs.
        ExpertStream both(device, paths, stream_layers(),
                          std::vector<std::uint64_t>{10 * kShared + 4 * kOwn}, true, reads);
        DeviceBuffer lent(2 * kShared);
        require(fill_and_wait(lent.p, 0x5a, lent.bytes) == cudaSuccess,
                "the lent block is writable");
        require(both.lend(0, lent.p, lent.bytes) == 2 * kShared && both.stats().slots == 16,
                "an elastic pool borrows before it expands");
        both.make_elastic();
        checked = &both;
        check(1, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, "layer 1 fills the fixed slots");
        check(0, {0, 1}, "layer 0 in the lent slots");
        require(both.expand(0, granule) == granule && both.stats().slots == 2 * kExperts + 6,
                "the region's slots join the fixed and the lent ones");
        check(0, {10, 11, 12, 13, 14, 15, 16, 17, 18, 19}, "layer 0 in the elastic slots");
        auto mark = both.stats().hits;
        check(1, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, "layer 1 beside both");
        check(0, {0, 1, 10, 11, 12, 13, 14, 15, 16, 17}, "layer 0 beside both");
        require(both.stats().hits - mark == 20, "every expert has a slot of its own");
        device.synchronize();
        both.reclaim(0);
        device.synchronize();
        require(fill_and_wait(lent.p, 0x5a, lent.bytes) == cudaSuccess,
                "the lent block is writable");
        mark = both.stats().hits;
        check(0, {10, 11, 12, 13, 14, 15, 16, 17, 18, 19}, "layer 0 without the lent slots");
        require(both.stats().hits - mark == 10, "the elastic slots keep their experts");
        for (int first = 0; first < kExperts; first += 10) {
            std::vector<std::int32_t> ids;
            for (int e = first; e < std::min(first + 10, kExperts); ++e) { ids.push_back(e); }
            check(0, ids, "layer 0 without the lent slots");
            check(1, ids, "layer 1 without the lent slots");
        }
        device.synchronize();
        require(both.shrink(0, granule) == granule && both.stats().slots == 16,
                "the region leaves while the lent slots are away");
        for (int round = 0; round < 6; ++round) {
            std::vector<std::int32_t> ids;
            for (int i = 0; i < 8; ++i) { ids.push_back(std::int32_t(random() % kExperts)); }
            check(round % 2, ids, "churn in the fixed slots " + std::to_string(round));
        }
        std::vector<std::uint8_t> kept(lent.bytes);
        lent.copy_to_host(kept.data(), kept.size());
        require(std::all_of(kept.begin(), kept.end(), [](std::uint8_t b) { return b == 0x5a; }),
                "nothing writes the lent slots while they are away");
        both.give_back(0);
        check(0, {0, 1}, "layer 0 in the lent slots again");
        require(both.expand(0, granule) == granule, "the region backs beside held lent slots");
        for (int round = 0; round < 12; ++round) {
            std::vector<std::int32_t> ids;
            for (int i = 0; i < 8; ++i) { ids.push_back(std::int32_t(random() % kExperts)); }
            check(round % 2, ids, "churn with both " + std::to_string(round));
        }
        device.synchronize();
        require(both.shrink(0, 1) == granule, "the region leaves beside held lent slots");
        for (int round = 0; round < 12; ++round) {
            std::vector<std::int32_t> ids;
            for (int i = 0; i < 8; ++i) { ids.push_back(std::int32_t(random() % kExperts)); }
            check(round % 2, ids, "churn with the lent slots alone " + std::to_string(round));
        }
        checked = &stream;
        device.synchronize();
    }
#ifndef _WIN32
    // Layer 1's downs past expert 20 live in the last file. Cut short, it fails a call to experts
    // whose gates and ups read fine; once whole again, the same call reads every byte as stored.
    std::filesystem::resize_file(paths[2], 0);
    bool failed = false;
    try {
        const std::vector<std::int32_t> past_cut{25, 26, 27};
        stream.prepare(1, past_cut, SpanCall::None);
    } catch (const FileReadError&) { failed = true; }
    require(failed, "a failed read raises FileReadError");
    {
        std::fstream out(paths[2], std::ios::binary | std::ios::in | std::ios::out);
        out.write(reinterpret_cast<const char*>(file_bytes.data() + cuts[1]),
                  static_cast<std::streamsize>(cuts[2] - cuts[1]));
    }
    check(1, {25, 26, 27}, "after a failed read");
    check(0, {3, 7, 12}, "layer 0 after a failed read");
#endif
    if (devices >= 2) {
        // Layer 0 on the first device, layers 1 and 2 (slots of its own) on the second, each on
        // its rank's stream and tables. Calls that alternate between the ranks close a staging
        // half behind one device's copies and fill it again for the other's.
        const std::array<int, 2> ids{0, 1};
        DeviceContext pair(ids);
        std::vector<DeviceBuffer> rank_tables;
        for (int i = 0; i < 9; ++i) {
            RankBinding bind(pair, i < 3 ? 0 : 1);
            rank_tables.emplace_back(kExperts * sizeof(void*));
        }
        std::vector<ExpertStreamLayer> layers;
        for (int layer = 0; layer < 3; ++layer) {
            const std::size_t rank = layer == 0 ? 0 : 1;
            layers.push_back(ExpertStreamLayer{
                .rank        = rank,
                .stream      = pair.rank(rank).stream,
                .experts     = {locations[layer * 3], locations[layer * 3 + 1],
                                locations[layer * 3 + 2]},
                .tables      = {rank_tables[layer * 3].p, rank_tables[layer * 3 + 1].p,
                                rank_tables[layer * 3 + 2].p},
                .widest_call = std::size_t(layer == 2 ? 4 : 10),
                .own_pool    = layer == 2});
        }
        // Ten slots of layer 0's widest projections on the first device; on the second, ten of
        // layer 1's (1280 + 2560 + 1280 bytes) and layer 2's four.
        constexpr std::uint64_t kLayer1 = 1280 + 2560 + 1280;
        ExpertStream across(pair, paths, std::move(layers),
                            std::vector<std::uint64_t>{10 * kShared, 10 * kLayer1 + 4 * kOwn},
                            false, reads);
        require(across.stats().slots == 24 && across.pool_bytes(0) == 10 * kShared &&
                    across.pool_bytes(1) == 10 * kLayer1 + 4 * kOwn,
                "each rank's pools take its own budget");
        for (int layer = 0; layer < 3; ++layer) {
            const auto at = reinterpret_cast<const void*>(across.storage(layer)[0].first);
            require(memory_device(at) == pair.rank(layer == 0 ? 0 : 1).device,
                    "a layer's slots lie on its rank's device");
        }
        const auto step = [&](int layer, const std::vector<std::int32_t>& experts,
                              const std::string& label) {
            across.prepare(layer, experts, SpanCall::None);
            for (std::size_t r = 0; r < 2; ++r) {
                RankBinding bind(pair, r);
                require(cudaDeviceSynchronize() == cudaSuccess, label + ": a device failed");
            }
            RankBinding bind(pair, layer == 0 ? 0 : 1);
            verify(rank_tables, layer, experts, label);
        };
        step(0, {3, 7, 12}, "the first rank");
        step(1, {20, 5}, "the second rank");
        step(0, {5, 1}, "the first rank again");
        step(2, {0, 1, 2, 3}, "the second rank's own slots");
        for (int round = 0; round < 12; ++round) {
            const int layer = round % 3;
            std::vector<std::int32_t> experts;
            for (int i = 0; i < (layer == 2 ? 4 : 6); ++i) {
                experts.push_back(std::int32_t(random() % kExperts));
            }
            step(layer, experts, "alternating " + std::to_string(round));
        }
        std::cout << "two ranks checked\n";
    } else {
        std::cout << "two ranks skipped: one CUDA device\n";
    }
    owner.reset();
    for (const auto& path : paths) { std::filesystem::remove(path); }
    if (mirror) { std::filesystem::remove_all(reads.mirror); }
    return 0;
}

// Row-scaled FP8 experts (fp8_e4m3fn_row_bf16): the stream reads each expert's codes and its BF16
// scale plane -- which the artifact stores apart from the codes -- into the slot, codes first and
// the plane immediately after, and the layer table holds the native kernel's Weight operands: qdata
// at the codes, scales at the plane, in RowScale/BF16 geometry. A resident expert is not read
// again, and a layer whose slots are its own evicts only its own.
int run_fp8() {
    DeviceContext device;
    std::mt19937 random(4177u);
    const std::string stem = "ninfer_expert_stream_fp8_" + std::to_string(std::random_device{}());
    ExpertDiskReads reads; // serialized file reads
    constexpr int kExperts = 16;
    // Two layers; layer 1's experts are wider, as an MTP block's can be. Each projection stores
    // row-scaled FP8 codes -- one byte per element -- and a BF16 scale plane, one scale per output
    // row. The codes come first and the planes after, far from them, so the stream must follow
    // scale_runs, not runs.
    const std::int64_t rows[2][3]      = {{32, 32, 16}, {64, 64, 32}};
    const std::int64_t row_bytes[2][3] = {{64, 64, 32}, {128, 128, 64}};
    std::vector<std::uint8_t> file_bytes;
    std::vector<std::vector<std::uint64_t>> code_off(6), scale_off(6);
    for (int l = 0; l < 2; ++l) {
        for (int k = 0; k < 3; ++k) {
            for (int e = 0; e < kExperts; ++e) {
                const std::int64_t bytes = rows[l][k] * row_bytes[l][k];
                code_off[l * 3 + k].push_back(file_bytes.size());
                file_bytes.resize(file_bytes.size() + std::size_t(bytes));
                for (std::int64_t i = 0; i < bytes; ++i) {
                    file_bytes[code_off[l * 3 + k][e] + std::size_t(i)] = std::uint8_t(random());
                }
            }
        }
    }
    for (int l = 0; l < 2; ++l) {
        for (int k = 0; k < 3; ++k) {
            for (int e = 0; e < kExperts; ++e) {
                const std::int64_t bytes = rows[l][k] * 2;
                scale_off[l * 3 + k].push_back(file_bytes.size());
                file_bytes.resize(file_bytes.size() + std::size_t(bytes));
                for (std::int64_t i = 0; i < bytes; ++i) {
                    file_bytes[scale_off[l * 3 + k][e] + std::size_t(i)] = std::uint8_t(random());
                }
            }
        }
    }
    const std::filesystem::path path = std::filesystem::temp_directory_path() / (stem + ".bin");
    {
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(file_bytes.data()),
                  static_cast<std::streamsize>(file_bytes.size()));
    }
    const std::vector<std::filesystem::path> paths = {path};
    PinnedHostBuffer pinned(file_bytes.size());
    std::memcpy(pinned.data(), file_bytes.data(), file_bytes.size());
    const auto* host = static_cast<const std::byte*>(pinned.data());
    std::vector<std::vector<ExpertLocation>> locations(6);
    for (int l = 0; l < 2; ++l) {
        for (int k = 0; k < 3; ++k) {
            for (int e = 0; e < kExperts; ++e) {
                const std::int64_t code  = rows[l][k] * row_bytes[l][k];
                const std::int64_t scale = rows[l][k] * 2;
                ExpertLocation loc;
                loc.runs.at(0)       = {0, code_off[l * 3 + k][e], std::uint64_t(code)};
                loc.scale_runs.at(0) = {0, scale_off[l * 3 + k][e], std::uint64_t(scale)};
                loc.bytes       = std::uint64_t(code);
                loc.scale_bytes = std::uint64_t(scale);
                loc.format      = QType::FP8_E4M3FN_ROW_BF16;
                loc.row_bytes   = row_bytes[l][k];
                loc.rows        = std::int32_t(rows[l][k]);
                // Mix a pinned expert with file reads in the same call. It has no
                // file runs, so a missing scale copy cannot pass through a reread.
                if (e == 3) {
                    loc.pinned = host + code_off[l * 3 + k][e];
                    loc.pinned_scales = host + scale_off[l * 3 + k][e];
                    loc.runs = {};
                    loc.scale_runs = {};
                }
                locations[l * 3 + k].push_back(loc);
            }
        }
    }
    // An FP8 layer's table holds the native kernel's Weight operands, not void* base pointers.
    std::vector<DeviceBuffer> tables;
    for (int i = 0; i < 6; ++i) { tables.emplace_back(kExperts * sizeof(Weight)); }
    const auto stream_layers = [&] {
        std::vector<ExpertStreamLayer> layers;
        for (int l = 0; l < 2; ++l) {
            layers.push_back(ExpertStreamLayer{
                .rank        = 0,
                .stream      = device.stream,
                .experts     = {locations[l * 3], locations[l * 3 + 1], locations[l * 3 + 2]},
                .tables      = {tables[l * 3].p, tables[l * 3 + 1].p, tables[l * 3 + 2].p},
                .widest_call = std::size_t(l == 0 ? 6 : 4),
                .own_pool    = l == 1});
        }
        return layers;
    };
    // Layer 1's own pool: four slots of 8448 + 8448 + 2560 bytes; the shared pool: six of
    // 2304 + 2304 + 1024 -- each projection's codes and scale plane, the down's tail reserved.
    const std::vector<std::uint64_t> budget = {4 * 19456 + 6 * 5632};
    auto owner =
        std::make_unique<ExpertStream>(device, paths, stream_layers(), budget, false, reads);
    ExpertStream& stream = *owner;
    require(stream.stats().slots == 10, "six shared slots and four of layer 1's own");
    require(stream.storage(0) != stream.storage(1), "layer 1 has slots of its own");

    // Every routed expert's table entry is a row-scaled FP8 Weight whose qdata and scales point
    // into its slot: the codes, then the scale plane, each exactly the file's bytes.
    const auto verify = [&](int layer, const std::vector<std::int32_t>& ids,
                            const std::string& label) {
        for (int k = 0; k < 3; ++k) {
            std::vector<Weight> entries(kExperts);
            tables[layer * 3 + k].copy_to_host(entries.data(), entries.size() * sizeof(Weight));
            for (const std::int32_t e : ids) {
                const auto&  loc = locations[layer * 3 + k][e];
                const Weight& w  = entries[e];
                require(w.qdata != nullptr, label + ": a routed expert has no slot");
                require(w.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
                            w.layout == QuantLayout::RowScale && w.scale_dtype == DType::BF16,
                        label + ": a slot is not a row-scaled FP8 Weight");
                require(reinterpret_cast<const std::byte*>(w.scales) ==
                                reinterpret_cast<const std::byte*>(w.qdata) + loc.bytes,
                        label + ": the scale plane does not follow the codes");
                std::vector<std::uint8_t> got(loc.bytes + loc.scale_bytes);
                require(cudaMemcpy(got.data(), w.qdata, got.size(), cudaMemcpyDeviceToHost) ==
                                cudaSuccess,
                        label + ": a slot is not readable");
                require(std::memcmp(got.data(), file_bytes.data() + code_off[layer * 3 + k][e],
                                    loc.bytes) == 0,
                        label + ": a slot's codes differ from the file's");
                require(std::memcmp(got.data() + loc.bytes,
                                    file_bytes.data() + scale_off[layer * 3 + k][e],
                                    loc.scale_bytes) == 0,
                        label + ": a slot's scale plane differs from the file's");
            }
        }
    };
    const auto check = [&](int layer, const std::vector<std::int32_t>& ids,
                           const std::string& label) {
        stream.prepare(layer, ids, SpanCall::None);
        device.synchronize();
        verify(layer, ids, label);
    };
    check(0, {3, 7, 12}, "first call");
    check(1, {2, 5, 9}, "layer 1's own slots");
    const auto after_first = stream.stats();
    require(after_first.routes == 6 && after_first.hits == 0, "six distinct experts read");
    check(0, {3, 7, 12}, "resident again");
    require(stream.stats().hits == 3 && stream.stats().read_bytes == after_first.read_bytes,
            "resident experts are not read again");
    // Layer 0 churns through its six shared slots.
    for (int round = 0; round < 12; ++round) {
        std::vector<std::int32_t> ids;
        for (int i = 0; i < 6; ++i) { ids.push_back(std::int32_t(random() % kExperts)); }
        check(0, ids, "churn " + std::to_string(round));
    }
    // Layer 1 (its own slots) evicts only its own: layer 0's residents stay.
    check(0, {0, 1, 2, 3, 4, 5}, "layer 0 fills the shared slots");
    for (int round = 0; round < 6; ++round) {
        std::vector<std::int32_t> ids;
        for (int i = 0; i < 4; ++i) { ids.push_back(std::int32_t(random() % kExperts)); }
        check(1, ids, "layer 1 churn " + std::to_string(round));
    }
    const auto before = stream.stats();
    check(0, {0, 1, 2, 3, 4, 5}, "layer 0 beside layer 1");
    require(stream.stats().hits - before.hits == 6, "layer 1 takes none of the shared slots");
    owner.reset();
    std::filesystem::remove(path);
    return 0;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        for (const bool direct : {false, true}) {
            for (const bool mirror : {false, true}) {
                run(devices, direct, mirror);
                std::cout << "checked" << (direct ? " direct" : "") << (mirror ? " mirror" : "")
                          << '\n';
            }
        }
        run_fp8();
        std::cout << "checked fp8\n";
        std::cout << "PASS qwen4_exp expert stream\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
