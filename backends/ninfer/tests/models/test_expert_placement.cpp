// Expert parallelism's placement of routed experts (models::place_experts): without a profile each
// rank holds a run of consecutive experts; with one, each layer's experts ranked by count (the
// lower id first on a tie) are dealt in rank order, every rank keeping its count. The expected
// owners and route shares are worked out by hand. The built-in profiles of Gemma 4, Flint and
// Inkling 2 serve their device-expert geometries (models::placement_profile), and the startup line
// names the shares of the profile's routes each rank holds.

#include "models/expert_parallel.h"
#include "models/expert_profile.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer::models;
using Held = std::vector<std::uint32_t>;
using Counts = std::vector<std::vector<std::uint64_t>>;

int failures = 0;

void check(bool condition, const std::string& label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << '\n';
    ++failures;
}

template <class Fn>
void check_throws(Fn&& fn, const std::string& label) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    std::cerr << "expected std::invalid_argument: " << label << '\n';
    ++failures;
}

void contiguous_cases() {
    const std::vector<std::uint64_t> ends{0, 2, 8};
    const ExpertOwners owners = place_experts(8, 3, ends, {});
    check(owners.size() == 3, "one row per layer");
    for (const auto& layer : owners) {
        check(layer == std::vector<Held>{{0, 1}, {2, 3, 4, 5, 6, 7}},
              "runs of consecutive experts");
    }
    check(describe_expert_owners(owners, {}) == "0-1, 2-7", "runs named by their ends");
}

void hot_cases() {
    const std::vector<std::uint64_t> ends{0, 2, 5, 8};
    // Layer 0: 6 and 1 most routed, then 3 = 7 = 4 (a tie: lower id first), then 0, 2, 5.
    // Layer 1: counts rising with the id.
    const Counts counts{{10, 90, 5, 40, 40, 1, 95, 40}, {1, 2, 3, 4, 5, 6, 7, 8}};
    const ExpertOwners owners = place_experts(8, 2, ends, counts);
    check(owners[0] == std::vector<Held>{{1, 6}, {3, 4, 7}, {0, 2, 5}},
          "the most routed on rank 0, ties by id, each rank ascending");
    check(owners[1] == std::vector<Held>{{6, 7}, {3, 4, 5}, {0, 1, 2}},
          "each layer by its own counts");
    for (const auto& layer : owners) {
        Held all;
        for (std::size_t r = 0; r < layer.size(); ++r) {
            check(layer[r].size() == ends[r + 1] - ends[r], "each rank keeps its count");
            all.insert(all.end(), layer[r].begin(), layer[r].end());
        }
        std::sort(all.begin(), all.end());
        Held every(8);
        std::iota(every.begin(), every.end(), 0U);
        check(all == every, "every expert held once");
    }
    // Of the 321 + 36 = 357 routes rank 0 holds 90 + 95 + 7 + 8 = 200, rank 1 40 + 40 + 40 + 4 +
    // 5 + 6 = 135 and rank 2 10 + 5 + 1 + 1 + 2 + 3 = 22.
    const std::string line = describe_expert_owners(owners, counts);
    check(line == "2 (56.0% of the profile's routes), 3 (37.8%), 3 (6.2%)",
          "counts and route shares: " + line);
    check_throws([&] { (void)place_experts(8, 3, ends, counts); }, "a profile of other layers");
    using Ends = std::vector<std::uint64_t>;
    check_throws([&] { (void)place_experts(9, 2, Ends{0, 2, 5, 9}, counts); },
                 "a profile of other widths");
    check_throws([&] { (void)place_experts(8, 2, Ends{0, 2, 7}, counts); },
                 "shares that leave experts");
    check_throws([&] { (void)place_experts(8, 2, Ends{0, 3, 3, 8}, counts); },
                 "a rank without experts");
}

// Shares of a layer's bytes. Layer 0's experts are equal, so its shares are those of the count.
// Layer 1 holds 4 + 6 x 1 + 2 = 12 bytes: half of them are experts 0 to 2.
void sized_cases() {
    const std::vector<std::uint64_t> ends{0, 4, 8};
    const Counts bytes{{3, 3, 3, 3, 3, 3, 3, 3}, {4, 1, 1, 1, 1, 1, 1, 2}};
    const ExpertOwners owners = place_experts(8, 2, ends, {}, bytes);
    check(owners[0] == std::vector<Held>{{0, 1, 2, 3}, {4, 5, 6, 7}}, "equal experts by count");
    check(owners[1] == std::vector<Held>{{0, 1, 2}, {3, 4, 5, 6, 7}}, "half of the bytes");
    check(describe_expert_owners(owners, {}) == "3 to 4, 4 to 5 a block",
          "counts without a profile: " + describe_expert_owners(owners, {}));
    // By routes layer 1's order is 0, 7, 6, ..., 1, and its two widest are half of the bytes.
    const Counts counts{{8, 7, 6, 5, 4, 3, 2, 1}, {9, 1, 2, 3, 4, 5, 6, 7}};
    const ExpertOwners hot = place_experts(8, 2, ends, counts, bytes);
    check(hot[0] == std::vector<Held>{{0, 1, 2, 3}, {4, 5, 6, 7}} &&
              hot[1] == std::vector<Held>{{0, 7}, {1, 2, 3, 4, 5, 6}},
          "the most routed up to half of the bytes");
    check_throws([&] { (void)place_experts(8, 3, ends, {}, bytes); }, "sizes of other layers");
}

void builtin_cases() {
    // Inkling 2: 24 layers of 128 experts; Gemma 4 26B-A4B: 30 blocks of 128; Flint: 47 MoE
    // blocks of 256. Rank 0 takes a fifth of them (--tensor-split 1,4).
    struct Family {
        std::string name;
        std::size_t layers;
        std::uint32_t experts;
    };
    const ninfer::artifact::ArtifactId artifact{};
    for (const Family& f : std::vector<Family>{{"inkling2", 24, 128}, {"gemma4", 30, 128},
                                               {"flint", 47, 256}}) {
        const std::vector<std::size_t> widths(f.layers, f.experts);
        const Counts counts = placement_profile({}, artifact, f.name, widths);
        check(counts.size() == f.layers, f.name + ": a built-in profile row per layer");
        const std::vector<std::uint64_t> ends{0, f.experts / 5, f.experts};
        const ExpertOwners owners = place_experts(f.experts, f.layers, ends, counts);
        for (std::size_t layer = 0; layer < f.layers; ++layer) {
            std::uint64_t least_held = ~0ULL, most_left = 0;
            for (const auto e : owners[layer][0]) {
                least_held = std::min(least_held, counts[layer][e]);
            }
            for (const auto e : owners[layer][1]) {
                most_left = std::max(most_left, counts[layer][e]);
            }
            check(least_held >= most_left, f.name + ": rank 0 holds the layer's most routed");
        }
    }
    check_throws(
        [&] {
            (void)placement_profile({}, artifact, "inkling2", std::vector<std::size_t>(5, 7));
        },
        "no built-in profile of that geometry");
}

// Rooms in units of 1 GiB: free memory less 3 GiB on the first rank (or what a start measured) and
// 1 GiB on the others, over the experts' bytes.
void capacity_cases() {
    constexpr std::uint64_t gib = 1ULL << 30;
    const std::vector<std::uint64_t> free{23 * gib, 23 * gib, 23 * gib};
    const auto near = [](double a, double b) { return a > b - 1e-9 && a < b + 1e-5; };

    const auto fixed = expert_capacities(free, 8 * gib, 40 * gib, {});
    check(near(fixed[0], 12.0 / 40) && near(fixed[1], 22.0 / 40) && near(fixed[2], 22.0 / 40),
          "the fixed reservation");
    const auto measured = expert_capacities(free, 8 * gib, 40 * gib, 10 * gib);
    check(near(measured[0], 5.0 / 40) && measured[1] == fixed[1], "a measured reservation");

    // The largest reserve leaves the first rank what the others cannot hold, or next to nothing,
    // and the rooms still add up to all experts.
    constexpr std::uint64_t all = std::numeric_limits<std::uint64_t>::max();
    const auto rest             = expert_capacities(free, 8 * gib, 50 * gib, all);
    check(near(rest[0], 6.0 / 50) && rest[0] + rest[1] + rest[2] > 1.0, "the peers' remainder");
    const auto least = expert_capacities(free, 8 * gib, 40 * gib, all);
    check(least[0] > 0.0 && near(least[0], 0.0), "a first rank with next to nothing");
    const auto full =
        expert_capacities(std::vector<std::uint64_t>{gib, 2 * gib}, 8 * gib, 4 * gib, {});
    check(full[0] > 0.0 && near(full[0], 0.0) && near(full[1], 0.25), "no room on the first rank");
}

} // namespace

int main() {
    capacity_cases();
    try {
        contiguous_cases();
        hot_cases();
        sized_cases();
        builtin_cases();
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "expert placement tests passed\n";
    return 0;
}
