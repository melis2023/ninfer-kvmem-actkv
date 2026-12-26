// The host side of every MoE family's host and disk experts: the expert tier must score an expert
// by its count over the passes since its last route, give an admission the slot of the coldest held
// expert its call does not route, whatever the pass has routed since, fill free slots first in a
// round, pair the warmest candidates with the coldest victims of their own pool while they gain,
// order a round by gain over every pool, cap it at what the admissions left of its swaps, decay the
// counts, and seed a profile's and add a prompt's counts at the steady
// sum the decay settles to. The split must give the CPU more of the misses when copies turn out
// slow and fewer when its products do, and probe a side it left unused. The pinned pool must run
// every index of a job exactly once, run after run, rethrow a job's failure, run a side once on the
// calling thread, finish every job before a failing side's error and stamp its last job's end
// before it returns; row tasks must cover a phase's rows once in about three tasks per thread. A
// prompt span must take what an elastic cache can lend while it saves more copies than it costs,
// and a bounded share of the memory beside a cache that lends nothing.
#include "core/cpu_spin_pool.h"
#include "core/expert_split.h"
#include "core/expert_tier.h"
#include "core/prompt_span.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace ninfer;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

bool near(float a, float b) { return std::fabs(a - b) < 1e-4F; }

// The rule's arithmetic with plain constants (decay 0.7): the defaults are a measured policy,
// which these checks do not restate.
ExpertTierOptions plain(std::uint32_t every, std::uint32_t swaps = 96) {
    return {.every = every, .swaps = swaps, .decay = 0.7F, .min_count = 2.0F};
}

void tier_rounds() {
    using State = ExpertTier::State;
    // Two layers of eight experts, each with its own pool; a round every second pass.
    ExpertTier tier({8, 8}, {0, 1}, plain(2));
    tier.set_free(0, 2);
    for (std::int32_t e = 0; e < 4; ++e) { tier.set(1, e, State::Held); }
    tier.route(0, std::vector<std::int32_t>{1, 1, 1, 2, 2, 3, -1, 8});
    tier.route(1, std::vector<std::int32_t>{5, 5, 5, 5, 6, 6, 6, 0});
    require(near(tier.count(0, 1), 3) && near(tier.count(0, 3), 1), "routes count once per pair");
    require(near(tier.score(0, 1), 3), "a score is the count in the pass that routed it");
    require(tier.end_pass().empty(), "no round before `every` passes");
    require(near(tier.score(0, 1), 1.5F) && near(tier.count(0, 1), 3),
            "a pass without a route halves the score, not the count");
    const auto swaps = tier.end_pass();
    // Two passes later every score is a third of its count. Layer 0 fills its free slots with
    // experts 1 and 2 (3 is below min_count); layer 1 swaps 5 and 6 for its coldest held experts 1
    // and 2 (0 was routed once), best gain first.
    require(swaps.size() == 4, "a round's swaps: " + std::to_string(swaps.size()));
    require(swaps[0].layer == 1 && swaps[0].in == 5 && swaps[0].out_layer == 1 &&
                swaps[0].out == 1 && near(swaps[0].gain, 4.0F / 3),
            "the best gain comes first");
    require(swaps[1].layer == 0 && swaps[1].in == 1 && swaps[1].out == -1, "a free slot needs no victim");
    require(swaps[2].layer == 1 && swaps[2].in == 6 && swaps[2].out == 2, "the next coldest leaves next");
    require(swaps[3].layer == 0 && swaps[3].in == 2 && swaps[3].out == -1, "the second free slot");
    require(near(tier.count(1, 5), 4 * 0.7F), "a round decays every count");

    // An expert routed often long ago leaves for one routed less but now.
    ExpertTier aged({4}, {0}, plain(4));
    aged.set(0, 0, State::Held);
    aged.route(0, std::vector<std::int32_t>{0, 0, 0, 0, 0, 0});
    for (int pass = 0; pass < 3; ++pass) { require(aged.end_pass().empty(), "three passes"); }
    aged.route(0, std::vector<std::int32_t>{1, 1, 1});
    const auto recent = aged.end_pass();
    require(recent.size() == 1 && recent[0].in == 1 && recent[0].out == 0 &&
                near(recent[0].gain, 3.0F / 2 - 6.0F / 5),
            "recency outweighs an old count");

    // Equal scores swap nothing; the cap keeps the best, and admissions use it up.
    ExpertTier close({4}, {0}, plain(1));
    close.set(0, 0, State::Held);
    close.route(0, std::vector<std::int32_t>{0, 0, 1, 1});
    require(close.end_pass().empty(), "a candidate as warm as the victim does not swap");
    ExpertTier capped({4, 4}, {0, 1}, plain(1, 1));
    capped.set(0, 0, State::Held);
    capped.set(1, 0, State::Held);
    capped.route(0, 1, 30);
    capped.route(1, 1, 50);
    const auto best = capped.end_pass();
    require(best.size() == 1 && best[0].layer == 1 && best[0].in == 1, "the cap keeps the best swap");
    capped.admitted(1, 3);
    const auto rest = capped.end_pass();
    require(rest.size() == 1 && rest[0].layer == 0,
            "a round leaves the bus to the misses that entered themselves, except in a pool that "
            "none enters");
    capped.admitted(0, 1);
    capped.admitted(1, 1);
    require(capped.end_pass().empty(), "both pools have misses that enter themselves now");
    capped.admitted(0, 4);
    const auto stopped = capped.end_pass();
    require(stopped.size() == 1 && stopped[0].layer == 1,
            "a pool that no miss entered since the last round has the round again");
    require(capped.end_pass().size() == 1, "each round counts its own admissions");
    capped.admitted(0, 1);
    capped.set_free(1, 1);
    const auto filled = capped.end_pass();
    require(filled.size() == 1 && filled[0].layer == 1 && filled[0].out < 0,
            "admissions do not keep a round from a free slot");
    // Admissions shrink a round for every pool, to a quarter at least.
    ExpertTier shrinking({16, 16}, {0, 1}, plain(1, 8));
    for (std::int32_t e = 0; e < 8; ++e) { shrinking.set(1, e, State::Held); }
    const auto round_after = [&](std::uint32_t admissions) {
        for (std::int32_t e = 8; e < 16; ++e) { shrinking.route(1, e, 10); }
        if (admissions != 0) { shrinking.admitted(0, admissions); }
        return shrinking.end_pass().size();
    };
    require(round_after(0) == 8 && round_after(3) == 5 && round_after(7) == 2 &&
                round_after(100) == 2,
            "a round's size follows the admissions");
    // Pending experts are neither candidates nor victims.
    ExpertTier pending({4}, {0}, plain(1));
    pending.set(0, 0, State::Pending);
    pending.set(0, 1, State::Held);
    pending.route(0, std::vector<std::int32_t>{0, 0, 0, 0, 0});
    require(pending.end_pass().empty(), "a pending expert is no candidate");
}

void tier_admission() {
    using State = ExpertTier::State;
    ExpertTier tier({8}, {0}, plain(0));
    for (std::int32_t e = 0; e < 4; ++e) { tier.set(0, e, State::Held); }
    tier.route(0, std::vector<std::int32_t>{0, 0, 0, 1, 2, 2});
    std::vector<unsigned char> busy(8, 0);
    require(tier.admission_victim(0, 0, busy).expert < 0, "no order before the first pass ends");
    require(tier.end_pass().empty(), "every = 0 runs no rounds");
    // Coldest first: 3 (0 routes), 1 (1), 2 (2), 0 (3), all of one age.
    require(tier.admission_victim(0, 0, busy).expert == 3, "the coldest expert leaves");
    busy[3] = 1;
    require(tier.admission_victim(0, 0, busy).expert == 1,
            "the coldest expert the call does not route leaves");
    tier.set(0, 1, State::Out);
    require(tier.admission_victim(0, 0, busy).expert == 2, "an expert that left is not offered again");
    tier.set(0, 2, State::Out);
    busy[0] = 1;
    require(tier.admission_victim(0, 0, busy).expert < 0, "a call that holds every slot takes none");
    require(tier.end_pass().empty(), "a pass ends");
    std::fill(busy.begin(), busy.end(), 0);
    // Expert 0 scores 3 / 3 by now; expert 3, routed twice since the pass began, 2.
    require(tier.admission_victim(0, 0, busy).expert == 3, "an unrouted expert is the coldest");
    tier.route(0, std::vector<std::int32_t>{3, 3});
    require(tier.admission_victim(0, 0, busy).expert == 0, "a scan passes an expert routed since");
    tier.route(0, 0, 1);
    require(tier.admission_victim(0, 0, busy).expert == 3, "of experts routed since, the coldest");

    // A layer's experts in two pools: a miss takes a slot of its own pool.
    ExpertTier sized({{0, 1, 0, 1}, {1, 1, 0, 0}}, plain(1));
    for (std::int32_t e = 0; e < 2; ++e) {
        sized.set(0, e, State::Held);
        sized.set(1, e, State::Held);
    }
    sized.route(0, std::vector<std::int32_t>{0, 0, 0, 1, 1});
    sized.route(1, std::vector<std::int32_t>{0, 0, 0, 0, 0});
    require(sized.end_pass().empty(), "a pass ends");
    const std::vector<unsigned char> idle(4, 0);
    const auto narrow = sized.admission_victim(1, 2, idle), wide = sized.admission_victim(0, 3, idle);
    require(narrow.layer == 0 && narrow.expert == 0 && wide.layer == 1 && wide.expert == 1,
            "a miss takes the coldest slot of its own pool");
    sized.route(0, 2, 20);
    const auto swaps = sized.end_pass();
    require(swaps.size() == 1 && swaps[0].in == 2 && swaps[0].out_layer == 0 && swaps[0].out == 0,
            "a round swaps within a pool");

    // One pool for two layers: the victim may be another layer's.
    ExpertTier shared({4, 4}, {0, 0}, plain(0));
    shared.set(1, 2, State::Held);
    shared.set(0, 1, State::Held);
    shared.route(0, std::vector<std::int32_t>{1, 1, 1});
    require(shared.end_pass().empty(), "a pass ends");
    const auto other = shared.admission_victim(0, 0, std::vector<unsigned char>(4, 0));
    require(other.layer == 1 && other.expert == 2, "a shared pool's coldest expert may be another layer's");
}

// A layer's counts settle near every * routes / (1 - decay): a routing profile seeds them at that sum
// in its shares, a prompt's routes join them and scale down to it, and the coldest seeded expert is
// the one an admission takes first.
void tier_settle() {
    using State = ExpertTier::State;
    const auto close = [](float a, double b) { return std::fabs(double(a) - b) <= 1e-5 * (1 + std::fabs(b)); };
    ExpertTier tier({4}, {0}, {.every = 4, .decay = 0.75F});
    require(close(tier.steady(8), 128), "the steady sum is 4 passes of 8 routes over 1 - 0.75");
    ExpertTier none({4}, {0}, plain(0));
    require(none.steady(8) == 0, "without rounds no sum is steady");
    none.seed(0, std::vector<std::uint64_t>{5, 0, 0, 0}, 8);
    require(close(none.count(0, 0), 5), "without a steady sum a seed keeps its counts");

    tier.set(0, 0, State::Held);
    tier.set(0, 1, State::Held);
    tier.seed(0, std::vector<std::uint64_t>{300, 100, 0, 0}, 8);
    require(close(tier.count(0, 0), 96) && close(tier.count(0, 1), 32) && close(tier.count(0, 2), 0),
            "a seed takes the profile's shares of the steady sum");
    const std::vector<unsigned char> busy(4, 0);
    require(tier.admission_victim(0, 0, busy).expert == 1, "the coldest seeded expert leaves first");

    // A short prompt joins as is; a long one scales the layer down to the steady sum.
    tier.prompt(0, std::vector<std::uint32_t>{0, 0, 0, 0}, 8);
    require(close(tier.count(0, 0), 96), "an empty prompt changes nothing");
    tier.prompt(0, std::vector<std::uint32_t>{0, 0, 1000, 0}, 8);
    const double scale = 128.0 / 1128.0;
    require(close(tier.count(0, 0), 96 * scale) && close(tier.count(0, 1), 32 * scale) &&
                close(tier.count(0, 2), 1000 * scale),
            "a long prompt scales the layer down to the steady sum");
    require(tier.admission_victim(0, 0, busy).expert == 1, "a prompt keeps the cold order current");
    // A prompt's routes end the age of the experts it routed to, and of no other.
    require(tier.end_pass().empty(), "a pass ends");
    tier.prompt(0, std::vector<std::uint32_t>{0, 1, 0, 0}, 8);
    require(close(tier.score(0, 1), tier.count(0, 1)) &&
                close(tier.score(0, 0), tier.count(0, 0) / 2),
            "a prompt's routes are the pass's own");

    // A settle swaps every candidate of three times its victim's score, past the round's cap, and
    // decays nothing.
    ExpertTier near_miss({4}, {0}, plain(4));
    near_miss.set(0, 0, State::Held);
    near_miss.set(0, 1, State::Held);
    near_miss.prompt(0, std::vector<std::uint32_t>{4, 3, 11, 9}, 8);
    const auto worth = near_miss.settle();
    require(worth.size() == 1 && worth[0].in == 2 && worth[0].out == 1,
            "a settle leaves the swaps of a small gain");
    ExpertTier wide({8}, {0}, plain(4, 1));
    for (std::int32_t e = 0; e < 4; ++e) { wide.set(0, e, State::Held); }
    wide.prompt(0, std::vector<std::uint32_t>{0, 0, 0, 0, 9, 9, 9, 9}, 8);
    const auto settled = wide.settle();
    require(settled.size() == 4 && settled[0].in == 4 && settled[0].out == 0,
            "a settle takes every swap, warmest candidate for the coldest victim first");
    require(close(wide.count(0, 4), 9), "a settle decays nothing");

    // reset() forgets counts, states and passes.
    wide.reset();
    require(wide.count(0, 4) == 0 && wide.state(0, 0) == State::Out && wide.settle().empty(),
            "a reset tier holds nothing");

    bool refused = false;
    try {
        tier.prompt(0, std::vector<std::uint32_t>{1, 2, 3}, 8);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "a prompt of another layer's size is refused");
    refused = false;
    try {
        ExpertTier bad({4}, {0}, {.decay = 1.5F});
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "a decay above 1 is refused");
}

// The tier as a plain search states it: an admission's victim is the held expert of the lowest
// score now (as the pass ended first, then the lower entry, among equals) that held a slot when the
// pass ended; a round's candidates come warmest first, its victims coldest first, every pool's
// swaps until the first one that does not gain, the best of them over all pools.
struct PlainTier {
    std::vector<std::uint32_t> pool_of; // by entry
    std::vector<float> costs;           // of a miss, by entry
    std::vector<float> counts, listed;  // listed: the score as the pass ended, -1 for one not held
    std::vector<std::uint32_t> last;
    std::vector<ExpertTier::State> states;
    std::vector<std::uint32_t> free;
    ExpertTierOptions options;
    std::uint32_t pass = 0, admitted = 0;
    std::array<bool, 2> admits{}; // whether a miss entered the pool since the last round

    float score(std::size_t i) const { return counts[i] * costs[i] / float(pass - last[i] + 1); }

    void refresh() {
        for (std::size_t i = 0; i < counts.size(); ++i) {
            listed[i] = states[i] == ExpertTier::State::Held ? score(i) : -1;
        }
    }

    std::int64_t victim(std::uint32_t pool, const std::vector<unsigned char>& busy) const {
        std::int64_t best = -1;
        for (std::size_t i = 0; i < counts.size(); ++i) {
            if (pool_of[i] != pool || listed[i] < 0 || busy[i] != 0 ||
                states[i] != ExpertTier::State::Held) {
                continue;
            }
            if (best < 0 || std::tuple(score(i), listed[i], i) <
                                std::tuple(score(std::size_t(best)), listed[std::size_t(best)],
                                           std::size_t(best))) {
                best = std::int64_t(i);
            }
        }
        return best;
    }

    std::vector<std::tuple<std::size_t, std::int64_t, float>> end_pass() {
        std::vector<std::tuple<std::size_t, std::int64_t, float>> swaps;
        if (++pass % options.every == 0) {
            for (std::uint32_t pool = 0; pool < free.size(); ++pool) {
                std::vector<std::size_t> in, out;
                for (std::size_t i = 0; i < counts.size(); ++i) {
                    if (pool_of[i] != pool) { continue; }
                    if (states[i] == ExpertTier::State::Held) {
                        out.push_back(i);
                    } else if (states[i] == ExpertTier::State::Out &&
                               counts[i] >= options.min_count) {
                        in.push_back(i);
                    }
                }
                std::stable_sort(in.begin(), in.end(),
                                 [&](std::size_t a, std::size_t b) { return score(a) > score(b); });
                std::stable_sort(out.begin(), out.end(),
                                 [&](std::size_t a, std::size_t b) { return score(a) < score(b); });
                std::size_t n = 0;
                for (std::size_t c = 0; c < in.size(); ++c) {
                    if (c < free[pool]) {
                        swaps.emplace_back(in[c], -1, score(in[c]));
                        continue;
                    }
                    if (n == out.size()) { break; }
                    const float gain = score(in[c]) - score(out[n]);
                    if (gain <= 0) { break; }
                    swaps.emplace_back(in[c], std::int64_t(out[n++]), gain);
                }
            }
            std::stable_sort(swaps.begin(), swaps.end(), [](const auto& a, const auto& b) {
                return std::get<2>(a) > std::get<2>(b);
            });
            // The best `swaps` of them less the misses that entered on their own, at least a
            // quarter of `swaps`; where misses enter, those misses count against every eviction.
            const std::size_t paid  = options.swaps - std::min(options.swaps, admitted);
            const std::size_t whole = std::max(paid, std::size_t(options.swaps + 3) / 4);
            std::size_t evictions   = 0;
            decltype(swaps) kept;
            for (const auto& swap : swaps) {
                if (kept.size() == whole) { break; }
                if (std::get<1>(swap) >= 0 && admits[pool_of[std::get<0>(swap)]] &&
                    ++evictions > paid) {
                    continue;
                }
                kept.push_back(swap);
            }
            swaps    = std::move(kept);
            admitted = 0;
            admits   = {};
            for (auto& count : counts) { count *= options.decay; }
        }
        refresh();
        return swaps;
    }
};

// Thousands of held experts: a pass orders only the coldest few hundred, the scans of a pass may
// pass all of them, and a round pairs a few hundred candidates with victims. Every victim and
// every round must be those of the plain search, many passes in a row, with scores that tie.
void tier_matches_plain_search() {
    using State                     = ExpertTier::State;
    constexpr std::uint32_t kLayers = 3, kExperts = 700;
    // Layers 0 and 1 share pool 0 (1,400 entries), layer 2 owns pool 1.
    const ExpertTierOptions options{.every = 2, .swaps = 96, .decay = 0.7F};
    ExpertTier tier(std::vector<std::uint32_t>(kLayers, kExperts), {0, 0, 1}, options);
    PlainTier plain;
    plain.options = options;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        for (std::uint32_t e = 0; e < kExperts; ++e) {
            plain.pool_of.push_back(l < 2 ? 0 : 1);
            plain.costs.push_back(e % 5 == 0 ? kFileMissCost : e % 5 == 1 ? kStagedMissCost : 1.0F);
            tier.weigh(l, std::int32_t(e), plain.costs.back());
        }
    }
    const std::size_t entries = plain.pool_of.size();
    plain.counts.assign(entries, 0);
    plain.listed.assign(entries, -1);
    plain.last.assign(entries, 0);
    plain.states.assign(entries, State::Out);
    plain.free.assign(2, 0);
    const auto at = [](std::size_t i) {
        return std::pair{std::uint32_t(i / kExperts), std::int32_t(i % kExperts)};
    };
    const auto set = [&](std::size_t i, State state) {
        const auto [l, e] = at(i);
        tier.set(l, e, state);
        plain.states[i] = state;
    };
    std::uint64_t seed = 12345;
    const auto random  = [&](std::uint64_t n) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return (seed >> 33) % n;
    };
    for (std::size_t i = 0; i < entries; ++i) {
        if (random(10) < 8) { set(i, State::Held); }
    }
    std::size_t victims = 0, swapped = 0, routed_since = 0;
    for (int pass = 0; pass < 40; ++pass) {
        // Routes: small integer counts, so many experts tie.
        for (int r = 0; r < 3000; ++r) {
            const std::size_t i = random(4) == 0 ? random(60) : random(entries);
            const auto [l, e]   = at(i);
            const float pairs   = float(1 + random(3));
            tier.route(l, e, pairs);
            plain.counts[i] += pairs;
            plain.last[i] = plain.pass;
        }
        // Misses: admissions take victims; on some passes the 600 coldest of pool 0 leave first,
        // so its scans reach past the experts a pass orders.
        if (pass % 3 == 1) {
            std::vector<std::pair<float, std::size_t>> coldest;
            for (std::size_t i = 0; i < entries; ++i) {
                if (plain.pool_of[i] == 0 && plain.listed[i] >= 0) {
                    coldest.emplace_back(plain.listed[i], i);
                }
            }
            std::sort(coldest.begin(), coldest.end());
            for (std::size_t c = 0; c < coldest.size() && c < 600; ++c) {
                set(coldest[c].second, State::Out);
            }
        }
        const std::uint32_t entered = std::uint32_t(random(60));
        for (int m = 0; m < 40; ++m) {
            const std::size_t miss = random(entries);
            // An expert that left in this pass may be passed over once it is back.
            if (plain.states[miss] != State::Out || plain.listed[miss] >= 0) { continue; }
            const std::uint32_t l = at(miss).first;
            std::vector<unsigned char> busy(entries, 0), layer_busy(kExperts, 0);
            for (int b = 0; b < 6; ++b) {
                const std::size_t routed      = l * kExperts + random(kExperts);
                busy[routed]                  = 1;
                layer_busy[routed % kExperts] = 1;
            }
            const auto expected = plain.victim(plain.pool_of[miss], busy);
            const auto got      = tier.admission_victim(l, at(miss).second, layer_busy);
            const std::int64_t got_entry =
                got.expert < 0 ? -1 : std::int64_t(got.layer) * kExperts + got.expert;
            require(got_entry == expected, "pass " + std::to_string(pass) + ": admission victim " +
                                               std::to_string(got_entry) + " instead of " +
                                               std::to_string(expected));
            if (expected >= 0) {
                routed_since += plain.last[std::size_t(expected)] == plain.pass;
                set(std::size_t(expected), State::Out);
                set(miss, State::Held);
                ++victims;
            }
        }
        // Pool 1's misses enter themselves from the tenth pass on.
        const std::uint32_t entered_pool = pass < 10 ? 0 : std::uint32_t(random(2));
        if (entered != 0) {
            tier.admitted(entered_pool, entered);
            plain.admitted += entered;
            plain.admits[entered_pool] = true;
        }
        const std::uint32_t free0 = std::uint32_t(random(150)), free1 = std::uint32_t(random(3));
        tier.set_free(0, free0);
        tier.set_free(1, free1);
        plain.free          = {free0, free1};
        const auto swaps    = tier.end_pass();
        const auto expected = plain.end_pass();
        require(swaps.size() == expected.size(),
                "pass " + std::to_string(pass) + ": " + std::to_string(swaps.size()) +
                    " swaps instead of " + std::to_string(expected.size()));
        for (std::size_t s = 0; s < swaps.size(); ++s) {
            const auto& [in, out, gain] = expected[s];
            const bool same =
                std::size_t(swaps[s].layer) * kExperts + std::size_t(swaps[s].in) == in &&
                (out < 0 ? swaps[s].out < 0
                         : std::size_t(swaps[s].out_layer) * kExperts + std::size_t(swaps[s].out) ==
                               std::size_t(out)) &&
                swaps[s].gain == gain;
            require(same,
                    "pass " + std::to_string(pass) + ": swap " + std::to_string(s) + " differs");
        }
        for (const auto& [in, out, gain] : expected) {
            if (out >= 0) { set(std::size_t(out), State::Out); }
            set(in, State::Held);
            ++swapped;
        }
        require(std::fabs(tier.count(0, 0) - plain.counts[0]) <= 1e-6F * (1 + plain.counts[0]),
                "counts decay alike");
    }
    require(victims > 50 && swapped > 100 && routed_since > 0,
            "the scenario admits and swaps: " + std::to_string(victims) + " victims (" +
                std::to_string(routed_since) + " routed in their pass), " +
                std::to_string(swapped) + " swaps");
}

void split() {
    // Ten missing experts of 2 MB, one pair each.
    const std::vector<int> pairs(10, 1);
    ExpertSplit slow_copies;
    for (int i = 0; i < 400; ++i) {
        slow_copies.copied(10.0, 10000.0);    // 1 GB/s
        slow_copies.computed(10.0, 500.0);    // 20 GB/s of work
    }
    ExpertSplit slow_cpu;
    for (int i = 0; i < 400; ++i) {
        slow_cpu.copied(10.0, 400.0);         // 25 GB/s
        slow_cpu.computed(10.0, 20000.0);     // 0.5 GB/s of work
    }
    const auto fast_cpu_share = slow_copies.cpu_count(pairs, 2.0);
    const auto slow_cpu_share = slow_cpu.cpu_count(pairs, 2.0);
    require(fast_cpu_share > slow_cpu_share,
            "slow copies give the CPU more: " + std::to_string(fast_cpu_share) + " vs " +
                std::to_string(slow_cpu_share));
    require(fast_cpu_share >= 8 && slow_cpu_share == 0, "the faster side takes nearly all");
    // A side left out for eight calls takes one expert.
    std::size_t probes = 0;
    for (int call = 0; call < 9; ++call) { probes += slow_cpu.cpu_count(pairs, 2.0); }
    require(probes == 1, "the CPU is probed once in nine calls: " + std::to_string(probes));
    require(ExpertSplit::cpu_work(2.0, 5) > ExpertSplit::cpu_work(2.0, 1), "more pairs, more work");
    // A wide call's first experts (more pairs than the CPU takes) stay on the GPU whatever the
    // times; the CPU's share comes from the rest.
    for (const std::size_t least : {std::size_t(4), std::size_t(10), std::size_t(12)}) {
        const auto share = slow_copies.cpu_count(pairs, 2.0, least);
        require(share <= (least < pairs.size() ? pairs.size() - least : 0),
                "the first " + std::to_string(least) + " stay on the GPU: " +
                    std::to_string(share));
    }
    require(slow_copies.cpu_count(pairs, 2.0, 4) >= 5, "the faster CPU takes nearly all the rest");
}

void pool() {
    std::vector<CpuCore> hybrid{{1, 3, 0}};
    for (int i = 16; i < 32; ++i) { hybrid.push_back({0, 1ULL << i, 0}); }
    for (int i = 0; i < 16; i += 2) { hybrid.push_back({0, 3ULL << i, 1}); }
    const auto full = select_core_cpus(hybrid, 0, 0xffffffff);
    require(full.size() == 24 && full[0] == 0 && full[8] == 16, "performance cores first");
    require(select_core_cpus(hybrid, 0, 0xffff) == std::vector<int>{0, 2, 4, 6, 8, 10, 12, 14} &&
                select_core_cpus(hybrid, 0, 0xaaaa) == std::vector<int>{1, 3, 5, 7, 9, 11, 13, 15},
            "choose an allowed sibling on each core");
    require(select_core_cpus(hybrid, 1, 2) == std::vector<int>{65} &&
                select_core_cpus({}, 0, 0x40) == std::vector<int>{6} &&
                select_core_cpus(hybrid, 0, 0).empty(),
            "group and topology fallback");
    for (const bool pin : {false, true}) {
        CpuSpinPool workers(4, pin);
        unsigned expected = 4;
#ifdef _WIN32
        if (pin) { expected = std::clamp(unsigned(physical_core_cpus().size()), 1U, 4U); }
#endif
        require(workers.threads() == expected && !workers.pinned(), "caller has yet to pin");
        for (int run = 0; run < 200; ++run) {
            const std::size_t count = std::size_t(1 + run * 7 % 97);
            std::vector<std::atomic<int>> hits(count);
            if (run == 50) { workers.spin(true); }
            if (run == 150) { workers.spin(false); }
            workers.run(count, [&](std::size_t i) { hits[i].fetch_add(1); });
            for (std::size_t i = 0; i < count; ++i) {
                require(hits[i].load() == 1, "every index runs once");
            }
        }
        bool thrown = false;
        try {
            workers.run(16, [](std::size_t i) {
                if (i == 5) { throw std::runtime_error("job failure"); }
            });
        } catch (const std::runtime_error&) { thrown = true; }
        require(thrown, "a job's failure reaches the caller");
        std::atomic<int> after{0};
        workers.run(8, [&](std::size_t) { after.fetch_add(1); });
        require(after.load() == 8, "the pool runs after a failure");
        // A side runs once on the calling thread beside the jobs; a failing side still waits
        // for every job before its failure reaches the caller.
        std::vector<std::atomic<int>> hits(64);
        int sides         = 0;
        const auto caller = std::this_thread::get_id();
        workers.run(
            hits.size(), [&](std::size_t i) { hits[i].fetch_add(1); },
            [&] { sides += std::this_thread::get_id() == caller ? 1 : 100; });
        require(sides == 1, "the side runs once on the caller");
        for (const auto& hit : hits) {
            require(hit.load() == 1, "every index runs once beside a side");
        }
        require(workers.finished().time_since_epoch().count() > 0, "the last job's end is stamped");
        // finished() is the end of this run's last job once run() returns, never an earlier
        // run's: the CPU-time fits of the expert split read it.
        workers.spin(true);
        for (int run = 0; run < 20000; ++run) {
            std::atomic<std::chrono::steady_clock::rep> last{0};
            workers.run(std::size_t(1 + run % 6), [&](std::size_t) {
                const auto end = std::chrono::steady_clock::now().time_since_epoch().count();
                auto seen      = last.load();
                while (seen < end && !last.compare_exchange_weak(seen, end)) {}
            });
            require(workers.finished().time_since_epoch().count() >= last.load(),
                    "finished() is this run's last job's end");
        }
        workers.spin(false);
        std::atomic<int> late{0};
        thrown = false;
        try {
            workers.run(
                32,
                [&](std::size_t) {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                    late.fetch_add(1);
                },
                [] { throw std::runtime_error("side failure"); });
        } catch (const std::runtime_error&) { thrown = true; }
        require(thrown && late.load() == 32, "a failing side waits for every job");
    }
    require(pool_cpu_count() >= 1 && pool_cpu_count() <= std::max(1.0, usable_cpu_time() - 0.5),
            "the default pool leaves CPU time to the rest of the process");
    require(pool_cpu_count(16, 32, 32) == 16 && pool_cpu_count(6, 12, 12) == 6 &&
                pool_cpu_count(128, 256, 256) == 128,
            "cores with siblings get a thread each");
    require(pool_cpu_count(6, 6, 2.88) == 2 && pool_cpu_count(6, 12, 5.76) == 4 &&
                pool_cpu_count(16, 32, 10.24) == 8 && pool_cpu_count(64, 128, 30) == 24 &&
                pool_cpu_count(128, 256, 61.44) == 30,
            "a quota leaves an eighth and half a CPU, up to 24 threads or its share of the cores");
    require(pool_cpu_count(6, 12, 5.76, 2) == 2 && pool_cpu_count(64, 128, 30, 4) == 15 &&
                pool_cpu_count(16, 32, 32, 2) == 16,
            "pools of several devices keep to the quota's share of the cores");
    require(pool_cpu_count(24, 24, 24) == 21 && pool_cpu_count(24, 24, 23) == 19 &&
                pool_cpu_count(8, 8, 8) == 7 && pool_cpu_count(24, 32, 32) == 24,
            "cores without siblings leave one CPU in eight");
    require(pool_cpu_count(1, 1, 1) == 1 && pool_cpu_count(1, 2, 2) == 1 &&
                pool_cpu_count(2, 2, 2) == 1 && pool_cpu_count(8, 16, 1.5) == 1,
            "the smallest machines keep one thread");
    {
        using Split = std::vector<std::uint32_t>;
        const auto sum = [](const Split& v) { return std::accumulate(v.begin(), v.end(), 0U); };
        require(divide_pool_threads(2, 12) == Split{6, 6} &&
                    divide_pool_threads(4, 6) == Split{2, 2, 1, 1} &&
                    divide_pool_threads(4, 3) == Split{1, 1, 1, 0} &&
                    divide_pool_threads(1, 5) == Split{5},
                "pools divide their threads as evenly as they go, the first pools first");
        for (std::uint32_t pools = 2; pools <= 8; ++pools) {
            require(sum(shared_pool_threads(pools, 0)) == pool_cpu_count(pools) &&
                        shared_pool_threads(pools, 0).front() >= 1,
                    "devices' pools together take the default threads of their count");
#ifdef _WIN32
            const auto cores = std::uint32_t(physical_core_cpus().size());
            require(sum(shared_pool_threads(pools, 256)) == std::min(256U, cores),
                    "on Windows an explicit count keeps to the physical cores among all pools");
#else
            require(sum(shared_pool_threads(pools, 7)) == 7,
                    "an explicit count is the pools' total");
#endif
        }
    }
    require(!physical_core_cpus().empty(), "every machine has a core");
    {
        // Two dies of eight cores with two threads each.
        const auto cache = [](long package, int from, int cores) {
            CoreCache out{package, {}};
            for (const int at : {from, from + 32}) {
                for (int i = 0; i < cores; ++i) { out.cpus.push_back(at + i); }
            }
            return out;
        };
        const auto die = [&](int k, int cores) { return cache(0, k * cores, cores); };
        const auto of  = [](std::initializer_list<CoreCache> caches, int cores) {
            std::vector<CoreCache> out;
            for (const auto& one : caches) { out.insert(out.end(), std::size_t(cores), one); }
            return out;
        };
        const auto place = [](const std::vector<CoreCache>& caches, std::uint32_t threads,
                              std::uint32_t first) {
            const auto out = file_pool_place(caches, 14, threads, first);
            return std::pair{out.threads, out.readers};
        };
        using Place     = std::pair<std::uint32_t, std::vector<int>>;
        const auto dies = of({die(0, 8), die(1, 8)}, 8);
        require(place(dies, 0, 0) == Place{8, die(0, 8).cpus} &&
                    place(dies, 0, 8) == Place{8, die(1, 8).cpus},
                "by default the workers and the readers stay under one cache");
        require(place(dies, 6, 0) == Place{6, die(0, 8).cpus} &&
                    place(dies, 12, 0) == Place{12, {}} && place(dies, 8, 4) == Place{8, {}},
                "a given count stands, and workers under two caches leave the readers free");
        const auto fours = of({die(0, 4), die(1, 4), die(2, 4), die(3, 4)}, 4);
        require(place(fours, 0, 0) == Place{14, {}} && place(dies, 0, 3) == Place{14, {}} &&
                    place(fours, 4, 0) == Place{4, die(0, 4).cpus},
                "fewer cores than kCacheCores do not bound the default");
        // Without second hardware threads the spinning workers leave the readers no CPU there.
        const std::vector<int> low{0, 1, 2, 3, 4, 5, 6, 7}, high{8, 9, 10, 11, 12, 13, 14, 15};
        const auto single = of({CoreCache{0, low}, CoreCache{0, high}}, 8);
        require(place(single, 0, 0) == Place{8, {}} && place(single, 4, 0) == Place{4, low},
                "readers beside spinning workers");
        // One cache for each of two sockets, for all, unlike caches and none known.
        for (const auto& caches :
             {of({cache(0, 0, 8), cache(1, 8, 8)}, 8), of({die(0, 16)}, 16),
              of({die(0, 8), CoreCache{0, {8, 9}}}, 8), of({CoreCache{}}, 16)}) {
            require(place(caches, 0, 0) == Place{14, {}} && place(caches, 4, 0) == Place{4, {}},
                    "no cache to keep to");
        }
        const auto here = file_pool_place(0);
        require(here.threads >= 1 && here.threads <= pool_cpu_count(), "this machine's place");
    }
    require(parse_cpu_list("0-3,8,10-11") == std::vector<int>{0, 1, 2, 3, 8, 10, 11} &&
                parse_cpu_list("5") == std::vector<int>{5} && parse_cpu_list("").empty(),
            "a kernel CPU list names each of its CPUs");
}

// Row tasks cover every row of every part once, stay in their part, start at a multiple of the
// quantum and give a phase of one or two experts about three tasks per thread.
void rows() {
    for (const std::uint32_t threads : {1U, 4U, 15U, 29U}) {
        for (const int experts : {1, 2, 5, 12}) {
            std::vector<RowPart> parts;
            for (int e = 0; e < experts; ++e) {
                parts.push_back({640, 1.0 + 0.25 * double(e % 3)});
                parts.push_back({640, 1.0 + 0.25 * double(e % 3)});
            }
            parts.push_back({0, 1.0});
            parts.push_back({40, 1.0});
            const auto tasks = row_tasks(parts, threads, 16);
            std::vector<std::vector<int>> covered(parts.size());
            for (std::size_t p = 0; p < parts.size(); ++p) {
                covered[p].assign(std::size_t(parts[p].rows), 0);
            }
            for (const auto& task : tasks) {
                require(task.part < parts.size() && task.begin < task.end &&
                            task.end <= parts[task.part].rows && task.begin % 16 == 0,
                        "a task stays in its part on a quantum boundary");
                for (int r = task.begin; r < task.end; ++r) {
                    ++covered[task.part][std::size_t(r)];
                }
            }
            for (const auto& part : covered) {
                for (const int count : part) { require(count == 1, "every row once"); }
            }
            const double per_thread = double(tasks.size()) / double(threads);
            require(experts > 2 || threads == 1 || (per_thread >= 2.0 && per_thread <= 4.5),
                    "about three tasks per thread: " + std::to_string(tasks.size()) + " for " +
                        std::to_string(threads));
        }
    }
    require(row_tasks({}, 8, 16).empty(), "no rows, no tasks");
}

// Equal routes: the expert whose miss reads a file stays and enters first, also after a reset().
void miss_costs() {
    using State = ExpertTier::State;
    ExpertTier tier({6}, {0}, plain(4, 1));
    tier.weigh(0, 1, kFileMissCost);
    tier.weigh(0, 4, kFileMissCost);
    tier.weigh(0, 3, kStagedMissCost);
    for (int again = 0; again < 2; ++again) {
        tier.reset();
        for (const int e : {0, 1}) { tier.set(0, e, State::Held); }
        tier.seed(0, std::vector<std::uint64_t>{5, 5, 5, 5, 5, 5}, 0);
        require(tier.count(0, 1) == 5 && tier.weight(0, 1) == 5 * kFileMissCost &&
                    tier.score(0, 3) == 5 * kStagedMissCost,
                "a cost weighs the score and leaves the count");
        const auto victim = tier.admission_victim(0, 0, std::vector<unsigned char>(6, 0));
        require(victim.expert == 0, "the expert that pinned memory holds leaves first");
        std::vector<ExpertTier::Swap> round;
        for (int pass = 0; pass < 4; ++pass) { round = tier.end_pass(); }
        require(round.size() == 1 && round[0].in == 4 && round[0].out == 0,
                "the costliest candidate replaces the cheapest victim");
    }
    // A settle asks for three times the routes, whatever the misses cost: expert 1's file does not
    // bring it in for expert 0, and expert 5, behind it by score, comes.
    ExpertTier after({6}, {0}, plain(4, 1));
    after.weigh(0, 1, kFileMissCost);
    after.set(0, 0, State::Held);
    after.prompt(0, std::vector<std::uint32_t>{4, 11, 0, 0, 0, 13}, 8);
    const auto settled = after.settle();
    require(settled.size() == 1 && settled[0].in == 5 && settled[0].out == 0,
            "a settle counts the routes, not the cost of a miss");
    bool refused = false;
    try {
        tier.weigh(0, 0, 0.0F);
    } catch (const std::invalid_argument&) { refused = true; }
    require(refused, "a miss without a cost is refused");
}

void prompt_spans() {
    constexpr std::uint64_t MiB = 1ULL << 20, GiB = 1ULL << 30;
    // A 12 GB card whose cache holds 1% of 48 GiB of experts: the widest span that fits.
    const auto small = span_memory(true, std::nullopt, 500 * MiB, 48 * GiB);
    require(span_pays(small, 500 * MiB, 7) && !span_pays(small, 500 * MiB + 1, 7),
            "a small cache lends all of its memory and no more");
    // The buffers cost two copies of what they displace, every other chunk one of the 2 GiB that
    // the cache lacks.
    const auto large = span_memory(true, std::nullopt, 12 * GiB, 14 * GiB);
    require(span_pays(large, GiB - 1, 1) && !span_pays(large, GiB, 1) && span_pays(large, GiB, 3),
            "a span that saves fewer copies than it costs does not pay");
    require(!span_pays(span_memory(true, std::nullopt, 14 * GiB, 14 * GiB), 1, 7),
            "nothing to save beside a cache of every expert");
    const auto given = span_memory(false, 4 * GiB, 2 * GiB, 14 * GiB);
    require(span_pays(given, GiB, 1) && !span_pays(given, GiB + 1, 1),
            "half the memory beside a cache of a given size");
    require(!span_pays(span_memory(false, 14 * GiB, 2 * GiB, 14 * GiB), 1, 1),
            "nothing to save beside a given cache of every expert");
    const auto automatic = span_memory(false, std::nullopt, 8 * GiB, 14 * GiB);
    require(span_pays(automatic, GiB, 1) && !span_pays(automatic, GiB + 1, 1),
            "an eighth of an automatic cache that lends nothing");
    // Halves of a span the cache cannot lend to end at whole chunks, down to one chunk or less.
    require(half_span(16384, 2048) == 8192 && half_span(6000, 2048) == 4096 &&
                half_span(2049, 2048) == 2048,
            "a span's first half is whole chunks and leaves a rest");
    require(half_span(2048, 2048) == 0 && half_span(1, 256) == 0, "a chunk has no halves");
}

} // namespace

int main() {
    try {
        tier_rounds();
        tier_admission();
        tier_matches_plain_search();
        tier_settle();
        miss_costs();
        prompt_spans();
        split();
        pool();
        rows();
        std::cout << "PASS expert tier, split and pool\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
