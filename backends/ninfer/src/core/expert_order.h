#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace ninfer {

// Input lists contain one entry per miss, in ascending expert ID order. Keep that
// order on ties so the CPU split and cache admissions select the same experts.
// Single-token calls ordinarily have one use per expert and need no sort.
using ExpertOrder = std::vector<std::pair<int, std::int32_t>>;

inline void rank_expert_misses(ExpertOrder& order) {
    const auto before = [](auto a, auto b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    };
    if (!std::is_sorted(order.begin(), order.end(), before)) {
        std::sort(order.begin(), order.end(), before);
    }
}

} // namespace ninfer
