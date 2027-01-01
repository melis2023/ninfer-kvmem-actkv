#pragma once

#include "core/expert_order.h"

#include <array>
#include <cstdint>
#include <span>

namespace ninfer::models::qwen4_exp {

// The split kernel emits unique missing IDs in ascending order. Protect every routed expert
// from eviction, including resident experts and ranks omitted from the miss list.
inline constexpr int kMaxExperts = 512;
using RoutedExperts              = std::array<unsigned char, kMaxExperts>;

// `past`: each missing expert's routes in earlier calls by its miss's cost, by expert
// (rank_expert_misses).
inline ExpertOrder expert_demand(std::span<const std::int32_t> ids,
                                 std::span<const std::int32_t> missing,
                                 std::span<const float, kMaxExperts> past, RoutedExperts& in_use) {
    std::array<int, kMaxExperts> counts{};
    for (const auto id : ids) {
        if (id >= 0 && id < kMaxExperts) {
            ++counts[std::size_t(id)];
            in_use[std::size_t(id)] = 1;
        }
    }
    ExpertOrder order;
    order.reserve(missing.size());
    for (const auto id : missing) { order.emplace_back(counts[std::size_t(id)], id); }
    rank_expert_misses(order, [&](std::int32_t e) { return past[std::size_t(e)]; });
    return order;
}

} // namespace ninfer::models::qwen4_exp
