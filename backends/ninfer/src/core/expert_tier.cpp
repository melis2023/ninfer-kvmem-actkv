#include "core/expert_tier.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninfer {

namespace {

std::vector<std::vector<std::uint32_t>> layer_pools(const std::vector<std::uint32_t>& experts,
                                                    const std::vector<std::uint32_t>& pools) {
    if (experts.size() != pools.size()) {
        throw std::invalid_argument("expert tier: a pool for every layer");
    }
    std::vector<std::vector<std::uint32_t>> out;
    for (std::size_t l = 0; l < experts.size(); ++l) { out.emplace_back(experts[l], pools[l]); }
    return out;
}

} // namespace

ExpertTier::ExpertTier(const std::vector<std::uint32_t>& experts,
                       const std::vector<std::uint32_t>& pools, ExpertTierOptions options)
    : ExpertTier(layer_pools(experts, pools), options) {}

ExpertTier::ExpertTier(const std::vector<std::vector<std::uint32_t>>& pools,
                       ExpertTierOptions options)
    : options_(options) {
    if (pools.empty() || !std::isfinite(options_.decay) ||
        options_.decay < 0 || options_.decay > 1 || !std::isfinite(options_.min_count) ||
        options_.min_count < 0) {
        throw std::invalid_argument("expert tier: invalid layers, pools or options");
    }
    std::uint32_t pool_count = 0;
    for (std::size_t l = 0; l < pools.size(); ++l) {
        if (pools[l].empty()) { throw std::invalid_argument("expert tier: a layer has no experts"); }
        experts_.push_back(std::uint32_t(pools[l].size()));
        offset_.push_back(entries_.size());
        entries_.resize(entries_.size() + pools[l].size());
        layer_of_.resize(entries_.size(), std::uint32_t(l));
        costs_.resize(entries_.size(), 1.0F);
        pool_of_.insert(pool_of_.end(), pools[l].begin(), pools[l].end());
        pool_count = std::max(pool_count, *std::max_element(pools[l].begin(), pools[l].end()) + 1);
    }
    free_.assign(pool_count, 0);
    admits_.assign(pool_count, 0);
    cold_.resize(pool_count);
    cold_next_.assign(pool_count, 0);
    cold_ordered_.assign(pool_count, 0);
}

std::size_t ExpertTier::index(std::size_t layer, std::int32_t expert) const {
    if (layer >= experts_.size() || expert < 0 || std::uint32_t(expert) >= experts_[layer]) {
        throw std::out_of_range("expert tier: no such expert");
    }
    return offset_[layer] + std::size_t(expert);
}

void ExpertTier::route(std::size_t layer, std::span<const std::int32_t> ids) {
    if (layer >= experts_.size()) { throw std::out_of_range("expert tier: no such layer"); }
    for (const std::int32_t id : ids) {
        if (id >= 0 && std::uint32_t(id) < experts_[layer]) {
            Entry& entry = entries_[offset_[layer] + std::size_t(id)];
            entry.count += 1.0F;
            entry.last = pass_;
        }
    }
}

void ExpertTier::route(std::size_t layer, std::int32_t expert, float pairs) {
    Entry& entry = entries_[index(layer, expert)];
    entry.count += pairs;
    entry.last = pass_;
}

void ExpertTier::weigh(std::size_t layer, std::int32_t expert, float cost) {
    if (!std::isfinite(cost) || cost <= 0) {
        throw std::invalid_argument("expert tier: a miss costs more than nothing");
    }
    costs_[index(layer, expert)] = cost;
}

void ExpertTier::set(std::size_t layer, std::int32_t expert, State state) {
    entries_[index(layer, expert)].state = state;
}

ExpertTier::State ExpertTier::state(std::size_t layer, std::int32_t expert) const {
    return entries_[index(layer, expert)].state;
}

float ExpertTier::count(std::size_t layer, std::int32_t expert) const {
    return entries_[index(layer, expert)].count;
}

float ExpertTier::weight(std::size_t layer, std::int32_t expert) const {
    const std::size_t i = index(layer, expert);
    return entries_[i].count * costs_[i];
}

float ExpertTier::score(std::size_t layer, std::int32_t expert) const {
    return score_of(index(layer, expert));
}

void ExpertTier::set_free(std::uint32_t pool, std::uint32_t slots) { free_.at(pool) = slots; }

void ExpertTier::reset() {
    std::fill(entries_.begin(), entries_.end(), Entry{});
    std::fill(free_.begin(), free_.end(), 0);
    for (auto& list : cold_) { list.clear(); }
    std::fill(cold_next_.begin(), cold_next_.end(), 0);
    std::fill(cold_ordered_.begin(), cold_ordered_.end(), 0);
    std::fill(admits_.begin(), admits_.end(), 0);
    pass_ = admitted_ = 0;
}

float ExpertTier::steady(float per_pass) const noexcept {
    if (options_.every == 0 || options_.decay >= 1 || !(per_pass > 0)) { return 0; }
    return per_pass * float(options_.every) / (1.0F - options_.decay);
}

void ExpertTier::seed(std::size_t layer, std::span<const std::uint64_t> counts, float per_pass) {
    if (layer >= experts_.size() || counts.size() != experts_[layer]) {
        throw std::invalid_argument("expert tier: the seed describes another layer");
    }
    double total = 0;
    for (const std::uint64_t c : counts) { total += double(c); }
    const float sum = steady(per_pass);
    const double scale = sum > 0 && total > 0 ? double(sum) / total : 1.0;
    for (std::size_t e = 0; e < counts.size(); ++e) {
        Entry& entry = entries_[offset_[layer] + e];
        entry.count  = float(double(counts[e]) * scale);
        entry.last   = pass_;
    }
    refresh_cold();
}

// Orders the leading `count` pairs of `list` ((key, entry), ascending; entries are unique, so
// this is a stable sort's order by key) and leaves the rest after them in some order.
template <class Pair>
void order_prefix(std::vector<Pair>& list, std::size_t count) {
    count = std::min(count, list.size());
    if (count < list.size()) {
        std::nth_element(list.begin(), list.begin() + std::ptrdiff_t(count), list.end());
    }
    std::sort(list.begin(), list.begin() + std::ptrdiff_t(count));
}

void ExpertTier::refresh_cold() {
    for (auto& list : cold_) { list.clear(); }
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        if (entries_[i].state == State::Held) {
            cold_[pool_of_[i]].emplace_back(score_of(i), i);
        }
    }
    // Most passes admit a few misses: the coldest few hundred serve every scan of a pass.
    for (std::size_t pool = 0; pool < cold_.size(); ++pool) {
        order_prefix(cold_[pool], kColdOrdered);
        cold_ordered_[pool] = std::min(kColdOrdered, cold_[pool].size());
    }
    std::fill(cold_next_.begin(), cold_next_.end(), 0);
}

void ExpertTier::order_cold(std::uint32_t pool, std::size_t at) {
    auto& list = cold_[pool];
    if (at < cold_ordered_[pool] || at >= list.size()) { return; }
    std::sort(list.begin() + std::ptrdiff_t(cold_ordered_[pool]), list.end());
    cold_ordered_[pool] = list.size();
}

ExpertTier::Victim ExpertTier::admission_victim(std::size_t layer, std::int32_t expert,
                                                std::span<const unsigned char> busy) {
    const std::uint32_t pool = pool_of_[index(layer, expert)];
    const auto& list         = cold_[pool];
    std::size_t& first       = cold_next_[pool];
    while (first < list.size()) {
        order_cold(pool, first);
        if (entries_[list[first].second].state == State::Held) { break; }
        ++first;
    }
    Victim coldest;
    float least = 0;
    for (std::size_t at = first; at < list.size(); ++at) {
        order_cold(pool, at);
        const auto [listed, i] = list[at];
        if (coldest.expert >= 0 && listed >= least) { break; }
        const std::uint32_t l = layer_of_[i];
        const auto e          = std::int32_t(i - offset_[l]);
        if (entries_[i].state != State::Held) { continue; }
        if (l == layer && std::size_t(e) < busy.size() && busy[std::size_t(e)] != 0) { continue; }
        const float now = score_of(i);
        if (coldest.expert < 0 || now < least) {
            coldest = {l, e};
            least   = now;
        }
    }
    return coldest;
}

std::vector<ExpertTier::Swap> ExpertTier::round_swaps(std::size_t cap) const {
    std::vector<Swap> swaps;
    // Candidates hottest first, victims coldest first, each (key, entry) with the lower entry
    // first among equal scores. A pool's swaps come out best gain first and the round keeps at
    // most `cap`, so only its first free + cap candidates and cap victims need an order.
    std::vector<std::vector<std::pair<float, std::size_t>>> candidates(cold_.size()),
        victims(cold_.size());
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        const std::uint32_t pool = pool_of_[i];
        if (entries_[i].state == State::Held) {
            victims[pool].emplace_back(score_of(i), i);
        } else if (entries_[i].state == State::Out && entries_[i].count >= options_.min_count) {
            candidates[pool].emplace_back(-score_of(i), i);
        }
    }
    const auto split = [&](std::size_t i) {
        const std::uint32_t l = layer_of_[i];
        return std::pair{l, std::int32_t(i - offset_[l])};
    };
    for (std::size_t pool = 0; pool < cold_.size(); ++pool) {
        auto& in  = candidates[pool];
        auto& out = victims[pool];
        const std::size_t used = std::min(in.size(), std::size_t(free_[pool]) + cap);
        order_prefix(in, used);
        order_prefix(out, std::min(out.size(), cap));
        std::size_t next = 0;
        for (std::size_t c = 0; c < used; ++c) {
            const auto [layer, expert] = split(in[c].second);
            if (c < free_[pool]) {
                swaps.push_back({layer, expert, 0, -1, -in[c].first});
                continue;
            }
            if (next == std::min(out.size(), cap)) { break; }
            const float gain = -in[c].first - out[next].first;
            if (gain <= 0) { break; }
            const auto [victim_layer, victim] = split(out[next++].second);
            swaps.push_back({layer, expert, victim_layer, victim, gain});
        }
    }
    std::stable_sort(swaps.begin(), swaps.end(),
                     [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
    // What the admissions left: the evictions of the pools that misses enter, and, at least a
    // quarter of the cap, the whole round.
    std::size_t left = cap - std::min(cap, std::size_t(admitted_));
    cap              = std::max(left, (cap + 3) / 4);
    std::vector<Swap> kept;
    for (const Swap& swap : swaps) {
        if (kept.size() == cap) { break; }
        if (swap.out >= 0 && admits_[pool_of_[index(swap.layer, swap.in)]] != 0) {
            if (left == 0) { continue; }
            --left;
        }
        kept.push_back(swap);
    }
    return kept;
}

std::vector<ExpertTier::Swap> ExpertTier::end_pass() {
    std::vector<Swap> result;
    ++pass_;
    if (options_.every != 0 && pass_ % options_.every == 0) {
        result    = round_swaps(options_.swaps);
        admitted_ = 0;
        std::fill(admits_.begin(), admits_.end(), 0);
        for (auto& entry : entries_) { entry.count *= options_.decay; }
    }
    refresh_cold();
    return result;
}

} // namespace ninfer
