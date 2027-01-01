#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace ninfer {

// A call's missing experts, each with its pairs in the call. The CPU's share of the misses is the
// last ones of rank_expert_misses' order, so the GPU copies, and its cache admits, the first.
using ExpertOrder = std::vector<std::pair<int, std::int32_t>>;

// Orders the misses by their pairs, the most first: a copy serves all of an expert's pairs at
// once, the CPU's work grows with each. Among equals, as nearly all misses of a single-token call
// are, the expert of the highest `count(id)`, its routes so far by its miss's cost, comes first:
// the cache saves the most by its copy. Then the lower ID.
template <class Count>
void rank_expert_misses(ExpertOrder& order, const Count& count) {
    std::sort(order.begin(), order.end(), [&](const auto& a, const auto& b) {
        if (a.first != b.first) { return a.first > b.first; }
        const auto x = count(a.second), y = count(b.second);
        return x != y ? x > y : a.second < b.second;
    });
}

} // namespace ninfer
