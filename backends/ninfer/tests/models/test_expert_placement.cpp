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

} // namespace

int main() {
    try {
        contiguous_cases();
        hot_cases();
        builtin_cases();
    } catch (const std::exception& error) {
        std::cerr << "unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "expert placement tests passed\n";
    return 0;
}
