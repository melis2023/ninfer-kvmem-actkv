// Adaptive MTP only chooses how many drafts a round verifies; greedy output is the same at every
// width. What these checks defend is the choice: the survival estimate, the measured cost model,
// that the controller widens under full acceptance and settles low under none, and that a packed
// round's plan spends its rows where drafts survive, that a masked drafter's round keeps the
// width whose drafts repay its measured cost, and that the speculation gates run whichever of rounds
// and plain steps commits tokens faster, for a lone request and for each count of requests.

#include "runtime/contract/mtp_adaptive.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using ninfer::runtime::BatchSpeculationGate;
using ninfer::runtime::BatchWidthPlanner;
using ninfer::runtime::DraftYield;
using ninfer::runtime::kSharedRoundTotals;
using ninfer::runtime::MaskedWidthController;
using ninfer::runtime::MaskedWidthSignal;
using ninfer::runtime::MtpAdaptiveBatchController;
using ninfer::runtime::MtpAdaptiveSignal;
using ninfer::runtime::MtpPackedPlanner;
using ninfer::runtime::MtpRoundCostModel;
using ninfer::runtime::SharedRoundCosts;
using ninfer::runtime::SharedRoundPlanner;
using ninfer::runtime::SpeculationGate;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

void survival_follows_acceptance() {
    MtpAdaptiveSignal fresh;
    const float prior = fresh.expected_tokens(3, 3);
    require(prior > 1.5F && prior < 2.5F, "a fresh signal expects the prior survival");
    require(fresh.expected_tokens(3, 0) == 1.0F, "no ready draft expects only the bonus token");

    MtpAdaptiveSignal accepting;
    for (int round = 0; round < 40; ++round) { accepting.observe(5, 5); }
    require(accepting.expected_tokens(5, 5) > 5.5F, "full acceptance expects every draft");
    require(accepting.confident_tail(5), "a long success streak is a confident tail");

    MtpAdaptiveSignal rejecting;
    for (int round = 0; round < 40; ++round) { rejecting.observe(5, 0); }
    require(rejecting.expected_tokens(5, 5) < 1.1F, "no acceptance expects only the bonus token");
}

void costs_are_measured_then_scaled() {
    MtpRoundCostModel costs;
    const float shape_one   = costs.cost(1, 1);
    const float shape_three = costs.cost(1, 3);
    require(shape_three > shape_one, "the relative shape grows with the width");
    for (int round = 0; round < 8; ++round) { costs.observe(1, 3, 0.030); }
    require(std::abs(costs.cost(1, 3) - 0.030F) < 1e-6F, "a measured width reports its seconds");
    require(std::abs(costs.cost(1, 1) - 0.030F * shape_one / shape_three) < 1e-6F,
            "an unmeasured width scales from the measured one");
    for (int round = 0; round < 8; ++round) { costs.observe(1, 5, round < 2 ? 0.150 : 0.040); }
    require(std::abs(costs.cost(1, 5) - 0.040F) < 1e-6F,
            "the rounds that prepare a width's graph entered its cost");
    costs.requests_changed(true);
    for (int round = 0; round < 4; ++round) { costs.observe(1, 3, 0.015); }
    require(std::abs(costs.cost(1, 5) - 0.020F) < 1e-6F,
            "a shorter context's rounds did not rescale the other widths");
    require(costs.cost(2, 3) == shape_three, "batch sizes are measured separately");
}

// Every request's first rounds take longer than its later ones, or sometimes a round is cut short:
// the widths that do not run keep their place beside the one that does, however many requests come.
void costs_do_not_drift_over_requests() {
    for (const double first : {1.3, 0.8}) {
        MtpRoundCostModel costs;
        const auto run = [&](std::uint32_t window, double seconds) {
            for (int round = 0; round < 40; ++round) {
                costs.observe(1, window, seconds * (round < 4 ? first : 1.0));
            }
        };
        run(3, 0.030);
        run(5, 0.040);
        for (int request = 0; request < 5'000; ++request) {
            costs.requests_changed(true);
            run(3, 0.030 * (request % 2 == 0 ? 1.0 : 4.0)); // short and long contexts
        }
        const float ratio = costs.cost(1, 5) / costs.cost(1, 3);
        require(std::abs(ratio - 4.0F / 3.0F) < 0.1F, "a width that did not run lost its price");
        // The widths no rounds have timed lie on the line through those that have.
        require(std::abs(costs.cost(1, 1) / costs.cost(1, 3) - 2.0F / 3.0F) < 0.1F &&
                    std::abs(costs.cost(1, 7) / costs.cost(1, 3) - 5.0F / 3.0F) < 0.1F,
                "an untimed width is not priced from the timed ones");
        // The shape follows the rounds again once both widths run.
        for (int request = 0; request < 40; ++request) {
            costs.requests_changed(true);
            run(3, 0.030);
            run(5, 0.030);
        }
        costs.requests_changed(true);
        run(3, 0.030);
        require(std::abs(costs.cost(1, 5) / costs.cost(1, 3) - 1.0F) < 0.05F,
                "the prices did not follow new round times");
    }
}

// A request's first round takes twice as long, whichever width it has: the widths keep their ratio.
void slow_first_rounds_price_no_width() {
    MtpRoundCostModel costs;
    const auto seconds = [](std::uint32_t window) { return 0.0077 + 0.0023 * window; };
    for (const std::uint32_t window : {1U, 3U}) { costs.seed(1, window, seconds(window)); }
    for (int request = 0; request < 50; ++request) {
        costs.requests_changed(true);
        const std::array<std::uint32_t, 2> order = {request % 5 == 0 ? 1U : 3U,
                                                    request % 5 == 0 ? 3U : 1U};
        for (std::size_t half = 0; half < order.size(); ++half) {
            for (int round = 0; round < 6; ++round) {
                costs.observe(1, order[half],
                              seconds(order[half]) * (half == 0 && round == 0 ? 2.0 : 1.0));
            }
        }
        const float ratio = costs.cost(1, 3) / costs.cost(1, 1);
        require(std::abs(ratio - seconds(3) / seconds(1)) < 0.01, "a first round moved the prices");
    }
}

// Without startup times one draft is compared with three inside the first requests, also where a
// long reply came first and every later one ends after two or three rounds: requests whose drafts
// survive then run three.
void short_replies_learn_what_a_draft_costs() {
    for (const bool long_first : {false, true}) {
        MtpAdaptiveBatchController controller;
        controller.reset(6);
        const std::array<std::uint32_t, 1> available{6};
        std::uint32_t rounds = 0;
        for (std::uint64_t request = 1; request <= 200; ++request) {
            MtpAdaptiveSignal signal;
            const std::array<const MtpAdaptiveSignal*, 1> signals{&signal};
            const double context = request % 2 == 0 ? 1.0 : 3.0;
            bool first           = true;
            for (std::uint32_t left = long_first && request == 1 ? 400U : 8U; left != 0;) {
                const std::array<std::uint32_t, 1> room{left};
                const std::uint32_t window = controller.select(signals, available, room, request);
                controller.observe_execution(1, window,
                                             context * (0.010 + 0.0005 * window) *
                                                 (std::exchange(first, false) ? 1.5 : 1.0));
                signal.observe(window, window);
                left -= std::min(left, window + 1U);
                rounds += request > 100 ? 1U : 0U;
            }
        }
        require(rounds == 200, "short replies stayed at one draft");
    }
}

struct Simulation {
    std::uint32_t final_window = 0;
    std::uint32_t widest       = 0;
};

// Rounds of one row that may have `maximum` drafts; `accept` gives the accepted drafts of a round
// at a width, `seconds` its cost.
template <typename Accept, typename Seconds>
Simulation simulate(std::uint32_t maximum, Accept accept, Seconds seconds,
                    std::uint32_t avoid_first = 1, std::uint32_t avoid_last = 0) {
    MtpAdaptiveBatchController controller;
    controller.avoid(avoid_first, avoid_last);
    controller.reset(maximum);
    MtpAdaptiveSignal signal;
    Simulation out;
    const std::array<const MtpAdaptiveSignal*, 1> signals{&signal};
    const std::array<std::uint32_t, 1> available{maximum};
    const std::array<std::uint32_t, 1> room{4096};
    for (int round = 0; round < 300; ++round) {
        const std::uint32_t window = controller.select(signals, available, room, 7);
        require(window >= 1 && window <= maximum, "the selected width is outside the range");
        require(window < avoid_first || window > avoid_last, "the controller chose an avoided width");
        controller.observe_execution(1, window, seconds(window));
        signal.observe(window, accept(window));
        out.widest       = std::max(out.widest, window);
        out.final_window = window;
    }
    return out;
}

void the_controller_widens_and_narrows() {
    const auto seconds         = [](std::uint32_t window) { return 0.020 + 0.001 * window; };
    const Simulation accepting = simulate(7, [](std::uint32_t window) { return window; }, seconds);
    require(accepting.final_window >= 5, "full acceptance did not widen the window");
    const Simulation rejecting = simulate(7, [](std::uint32_t) { return 0U; }, seconds);
    require(rejecting.final_window == 1, "no acceptance did not settle at one draft");
    const Simulation fixed_short =
        simulate(2, [](std::uint32_t window) { return window; }, seconds);
    require(fixed_short.widest <= 2, "the window exceeded its maximum");
    // Drafts that survive about two positions settle between the extremes when every step costs.
    const auto stepped = [](std::uint32_t window) { return 0.012 + 0.004 * window; };
    const Simulation partial = simulate(
        7, [](std::uint32_t window) { return window < 2 ? window : 2U; }, stepped);
    require(partial.final_window >= 2 && partial.final_window <= 3,
            "two surviving drafts did not settle at two or three");
    // Five to seven drafts cost more a round than eight (a GGUF text model's vector kernels before
    // Ada): the controller steps over them where drafts survive and stays below where they do not.
    const auto ridge = [](std::uint32_t window) {
        return window >= 8 ? 0.038 : 0.014 + 0.0045 * window;
    };
    const Simulation over = simulate(
        15, [](std::uint32_t window) { return window; }, ridge, 5, 7);
    require(over.final_window >= 12, "full acceptance did not cross the costly widths");
    const Simulation below = simulate(
        15, [](std::uint32_t window) { return std::min(window, 1U); }, ridge, 5, 7);
    require(below.final_window <= 2, "one surviving draft did not settle below the costly widths");
}

// Tokens per second of a request whose drafts survive with 95 % a position, after a request whose
// rounds took `slowdown` times as long (none for 0).
double rate_after(double slowdown) {
    MtpAdaptiveBatchController controller;
    controller.reset(15);
    controller.avoid(5, 7);
    std::uint32_t state = 20'261'223U;
    double tokens = 0.0, total = 0.0;
    const std::array<std::uint32_t, 1> available{15};
    const std::array<std::uint32_t, 1> room{4096};
    for (std::uint64_t request = slowdown > 0.0 ? 1 : 2; request <= 2; ++request) {
        MtpAdaptiveSignal signal;
        const std::array<const MtpAdaptiveSignal*, 1> signals{&signal};
        const double factor = request == 1 ? slowdown : 1.0;
        for (int round = 0; round < 400; ++round) {
            const std::uint32_t window = controller.select(signals, available, room, request);
            const double seconds =
                factor * (window >= 8 ? 0.034 + 0.0005 * window : 0.014 + 0.0045 * window);
            std::uint32_t accepted = 0;
            for (; accepted < window; ++accepted) {
                state = state * 1664525U + 1013904223U;
                if ((state >> 8U) % 100U >= 95U) { break; }
            }
            controller.observe_execution(1, window, seconds);
            signal.observe(window, accepted);
            if (request == 2) { tokens += accepted + 1.0; total += seconds; }
        }
    }
    return tokens / total;
}

// Four requests on a MoE, whose rounds route every column to experts of its own: one draft takes
// 12 ms, two 17 and three 23, far from the shape a dense model gives. 60 % of the first drafts
// survive and half of each next one. The times startup measured pick the width from the first round.
void startup_times_price_the_widths() {
    const auto seconds = [](std::uint32_t window) {
        return std::array<double, 3>{0.012, 0.017, 0.023}[window - 1U];
    };
    MtpAdaptiveBatchController controller;
    controller.reset(3);
    for (std::uint32_t window = 1; window <= 3; ++window) {
        controller.seed(4, window, seconds(window));
    }
    // Two drafts are the fastest here, unless the Engine captured no graph for them.
    const auto stepped = [](std::uint32_t window) {
        return std::array<double, 3>{0.015, 0.016, 0.020}[window - 1U];
    };
    MtpAdaptiveBatchController skipping;
    skipping.reset(3);
    skipping.avoid(2, 2);
    for (std::uint32_t window = 1; window <= 3; ++window) {
        skipping.seed(4, window, stepped(window));
    }
    std::array<MtpAdaptiveSignal, 4> signals;
    std::array<const MtpAdaptiveSignal*, 4> views{};
    for (std::size_t row = 0; row < views.size(); ++row) { views[row] = &signals[row]; }
    const std::array<std::uint32_t, 4> available{3, 3, 3, 3};
    const std::array<std::uint32_t, 4> room{4096, 4096, 4096, 4096};
    std::uint32_t state = 7, one = 0;
    for (int round = 0; round < 200; ++round) {
        const std::uint32_t window = controller.select(views, available, room, 7);
        require(round != 0 || window == 1, "the first round did not take the startup times");
        controller.observe_execution(4, window, seconds(window));
        const std::uint32_t skipped = skipping.select(views, available, room, 7);
        require(skipped != 2, "the controller started at an avoided width");
        skipping.observe_execution(4, skipped, stepped(skipped));
        for (MtpAdaptiveSignal& signal : signals) {
            std::uint32_t accepted = 0;
            for (; accepted < window; ++accepted) {
                state = state * 1664525U + 1013904223U;
                if ((state >> 8U) % 100U >= (accepted == 0 ? 60U : 50U)) { break; }
            }
            signal.observe(window, accepted);
        }
        one += window == 1 ? 1U : 0U;
    }
    std::printf("startup times: %u of 200 rounds with one draft\n", one);
    require(one >= 180, "wider rounds ran where they commit tokens slower");
}

// A round of three drafts costs over 1.43 rounds of one, and width two is never captured: its price,
// scaled from the others, must not keep the controller from three drafts once they survive.
void an_avoided_width_does_not_block_a_wider_one() {
    MtpAdaptiveBatchController controller;
    controller.reset(3);
    controller.avoid(2, 2);
    const auto seconds = [](std::uint32_t window) { return window == 1 ? 0.012 : 0.020; };
    controller.seed(1, 1, seconds(1));
    controller.seed(1, 3, seconds(3));
    MtpAdaptiveSignal signal;
    const std::array<const MtpAdaptiveSignal*, 1> signals{&signal};
    const std::array<std::uint32_t, 1> available{3};
    const std::array<std::uint32_t, 1> room{4096};
    std::uint32_t state = 11, window = 0;
    for (int round = 0; round < 400; ++round) {
        window = controller.select(signals, available, room, 7);
        controller.observe_execution(1, window, seconds(window));
        std::uint32_t accepted = 0;
        for (; accepted < window; ++accepted) {
            state = state * 1664525U + 1013904223U;
            if ((state >> 8U) % 100U >= (round < 100 ? 30U : 95U)) { break; }
        }
        signal.observe(window, accepted);
        require(round != 99 || window == 1, "drafts that rarely survive did not settle at one");
    }
    require(window == 3, "surviving drafts did not reach the width past an avoided one");
}

// Rounds of requests that decode together, at one and three drafts and at the 15 of a copy.
void copies_widen_a_round_only_where_they_repay_it() {
    MtpAdaptiveBatchController controller;
    controller.reset(3);
    controller.avoid(2, 2);
    const auto seconds = [](std::size_t batch, std::uint32_t window) {
        return 0.010 + 0.0002 * double(batch) * double(window + 1U);
    };
    for (const std::size_t batch : {2U, 8U}) {
        for (const std::uint32_t window : {1U, 3U, 15U}) {
            controller.seed(batch, window, seconds(batch, window));
        }
    }
    std::array<MtpAdaptiveSignal, 8> signals;
    std::array<const MtpAdaptiveSignal*, 8> views{};
    for (std::size_t row = 0; row < views.size(); ++row) {
        views[row] = &signals[row];
        for (int round = 0; round < 40; ++round) { signals[row].observe(3, round % 2 == 0 ? 3 : 1); }
    }
    const std::array<std::uint32_t, 8> available{3, 3, 3, 3, 3, 3, 3, 3};
    using Copy = MtpAdaptiveBatchController::Copy;
    const auto choose = [&](std::size_t batch, std::size_t copying, float survival) {
        std::array<Copy, 8> copies{};
        for (std::size_t row = 0; row < copying; ++row) { copies[row] = {15, survival}; }
        return controller.select_with_copies(
            std::span<const MtpAdaptiveSignal* const>(views.data(), batch),
            std::span<const std::uint32_t>(available.data(), batch),
            std::span<const Copy>(copies.data(), batch), 15);
    };
    require(choose(2, 1, 0.9F) == 15, "a surviving copy beside one request ran cut short");
    require(choose(8, 8, 0.9F) == 15, "a round of copies ran cut short");
    require(choose(8, 1, 0.9F) == 3, "one copy widened the round of seven other requests");
    require(choose(2, 1, 0.1F) == 3, "a copy that rarely survives widened the round");

    DraftYield yield;
    require(std::abs(yield.lookup_survival() - 0.5F) < 1e-6F, "a first copy is worth half");
    for (int round = 0; round < 100; ++round) { yield.observe_lookup(15, 15); }
    require(yield.lookup_survival() > 0.95F, "copies that survive did not raise their share");
    for (int round = 0; round < 100; ++round) { yield.observe_lookup(15, 0); }
    require(yield.lookup_survival() < 0.2F, "copies that fail did not lower their share");
}

void costs_follow_the_context() {
    const double fresh = rate_after(0.0);
    for (const double slowdown : {0.5, 0.8, 1.1, 1.2, 1.5, 3.0, 8.0}) {
        const double after = rate_after(slowdown);
        std::printf("after rounds of %.1fx: %.0f tok/s, fresh %.0f\n", slowdown, after, fresh);
        require(after > 0.85 * fresh, "costs of another request's context held the width down");
    }
}

// Rounds of `rows` rows under the masked drafters' controller (widths 15 and 7). `draw` gives the
// drafts a row's wide round would accept (a narrow round keeps at most seven of them), `seconds`
// the round's cost at a width and round index. Returns the width of the last round;
// `narrow_rounds` counts the rounds at seven.
template <typename Draw, typename Seconds>
std::uint32_t simulate_masked(std::size_t rows, Draw draw, Seconds seconds,
                              std::uint32_t& narrow_rounds) {
    MaskedWidthController controller;
    controller.reset(15, 7);
    std::array<MaskedWidthSignal, 8> signals;
    std::array<const MaskedWidthSignal*, 8> views{};
    std::array<std::uint32_t, 8> room{};
    for (std::size_t row = 0; row < rows; ++row) {
        signals[row] = controller.pooled();
        views[row]   = &signals[row];
        room[row]    = 4096;
    }
    std::uint32_t state  = 12345;
    std::uint32_t window = 0;
    narrow_rounds        = 0;
    for (int round = 0; round < 400; ++round) {
        window = controller.select(std::span<const MaskedWidthSignal* const>(views.data(), rows),
                                   std::span<const std::uint32_t>(room.data(), rows));
        require(window == 7 || window == 15, "the masked width is neither width");
        controller.observe_execution(static_cast<std::uint32_t>(rows), window,
                                     seconds(window, round));
        for (std::size_t row = 0; row < rows; ++row) {
            state = state * 1664525U + 1013904223U;
            const std::uint32_t accepted = std::min(draw(state >> 8U), window);
            controller.observe_round(signals[row], window, accepted);
        }
        if (window == 7) { ++narrow_rounds; }
    }
    return window;
}

void the_masked_width_follows_survival_and_cost() {
    // One Qwen3.8-27B request with DSpine on an RTX 5090: 17.2 ms a round of 15 drafts, 14.2 ms
    // of 7. Code: half the rounds keep all 15 drafts, the rest stop anywhere (12.0 tokens a wide
    // round against 7.1 a narrow one).
    const auto single = [](std::uint32_t window, int) { return window == 15 ? 0.0172 : 0.0142; };
    const auto code   = [](std::uint32_t random) {
        return random % 2U == 0 ? 15U : (random >> 1U) % 15U;
    };
    std::uint32_t narrow = 0;
    require(simulate_masked(1, code, single, narrow) == 15 && narrow <= 40,
            "long survival did not keep the wide round");
    require(narrow >= 4, "the narrow width was never measured");
    // Prose: at most three drafts survive, so the narrow round commits as much for less.
    const auto prose = [](std::uint32_t random) { return random % 4U; };
    require(simulate_masked(1, prose, single, narrow) == 7 && narrow >= 360,
            "short survival did not settle on the narrow round");
    // Eight requests: 59.4 ms against 47.0 ms. Each draft survives with probability of about 0.8
    // (4.78 tokens a wide round against 4.17 a narrow one), which does not repay the wide round.
    const auto batched = [](std::uint32_t window, int) { return window == 15 ? 0.0594 : 0.0470; };
    const auto geometric = [](std::uint32_t random) {
        std::uint32_t kept = 0;
        while (kept < 15 && (random % 5U) != 0) {
            random /= 5U;
            random += 7919U * (kept + 1U);
            ++kept;
        }
        return kept;
    };
    require(simulate_masked(8, geometric, batched, narrow) == 7 && narrow >= 340,
            "eight rows of short survival kept the wide round");
    // Rounds that grow 40% slower as contexts lengthen: the wide width, last run in its probe, is
    // priced from the narrow round's current time, not from its own early time.
    const auto growing = [](std::uint32_t window, int round) {
        return (window == 15 ? 0.0594 : 0.0470) * (1.0 + 0.001 * round);
    };
    require(simulate_masked(8, geometric, growing, narrow) == 7 && narrow >= 365,
            "growing round times drew the batch to the wide round");
    // Every draft surviving still pays for the wide round in a batch.
    const auto all = [](std::uint32_t) { return 15U; };
    require(simulate_masked(8, all, batched, narrow) == 15 && narrow <= 16,
            "eight rows of full survival left the wide round");
}

// A planner whose rounds of 1..most rows each measured as long as that many whole rounds.
MtpPackedPlanner dear_rows(std::uint32_t most) {
    MtpPackedPlanner dear;
    for (int sample = 0; sample < 4; ++sample) {
        for (std::uint32_t rows = 1; rows <= most; ++rows) { dear.observe(rows, 0.01 * rows); }
    }
    return dear;
}

void the_packed_plan_spends_rows_on_survival() {
    MtpAdaptiveSignal accepting;
    MtpAdaptiveSignal rejecting;
    for (int round = 0; round < 40; ++round) {
        accepting.observe(6, 6);
        rejecting.observe(6, 0);
    }
    const std::array<std::uint32_t, 3> limits{6, 6, 4};
    std::array<std::uint32_t, 3> extents{};

    // Nearly free rows: the accepting row verifies all its drafts, the rejecting one none, and a
    // lookup's proposal keeps its length.
    MtpPackedPlanner cheap;
    const std::array<const MtpAdaptiveSignal*, 3> signals{&accepting, &rejecting, nullptr};
    cheap.plan(signals, limits, extents);
    require(extents[0] == 6, "an accepting row did not verify its drafts");
    require(extents[1] == 0, "a rejecting row verified drafts that never survive");
    require(extents[2] == 4, "a lookup's proposal lost drafts");

    // Rows measured as dear as a whole round each, every total the plan can take (3 to 19 rows)
    // within its last 64 rounds: no draft repays its row.
    MtpPackedPlanner dear;
    for (int sample = 0; sample < 4; ++sample) {
        for (std::uint32_t rows = 1; rows <= 19; ++rows) { dear.observe(rows, 0.01 * rows); }
    }
    const std::array<const MtpAdaptiveSignal*, 3> models{&accepting, &rejecting, &rejecting};
    dear.plan(models, limits, extents);
    require(extents[0] == 0 && extents[1] == 0 && extents[2] == 0,
            "rows that cost a round each still carried drafts");

    // An unmeasured total is priced between its measured neighbours.
    MtpPackedPlanner partial;
    for (int sample = 0; sample < 4; ++sample) {
        partial.observe(2, 0.010);
        partial.observe(6, 0.014);
    }
    require(std::abs(partial.cost(4) - 0.012F) < 1e-6F, "an unmeasured total was not interpolated");

    // Seven rows first measured while the expert cache was cold, ten times a lone row's cost: the
    // plan leaves them, and once other totals have run 64 rounds it prices them from the totals
    // that ran and takes them again.
    MtpPackedPlanner aged;
    for (int sample = 0; sample < 4; ++sample) {
        aged.observe(1, 0.010);
        aged.observe(7, 0.100);
    }
    const std::array<const MtpAdaptiveSignal*, 1> lone{&accepting};
    const std::array<std::uint32_t, 1> six{6};
    std::array<std::uint32_t, 1> extent{};
    aged.plan(lone, six, extent);
    require(extent[0] < 6, "seven rows at ten times the cost of one were planned");
    for (int round = 0; round < 70; ++round) { aged.observe(1, 0.010); }
    aged.plan(lone, six, extent);
    require(extent[0] == 6, "a cost measured cold kept the plan off its total");
}

// A lone row cut to no drafts verifies none, so its first draft's survival would never move again:
// a new request and one whose first draft went unverified for eight rounds verify one draft.
void a_cut_row_probes_its_first_draft() {
    MtpPackedPlanner dear = dear_rows(4);
    const std::array<std::uint32_t, 1> limits{3};
    std::array<std::uint32_t, 1> extents{};

    MtpAdaptiveSignal fresh;
    dear.plan(std::array<const MtpAdaptiveSignal*, 1>{&fresh}, limits, extents);
    require(extents[0] == 1, "a new request's first draft went unverified");
    for (int round = 0; round < 3; ++round) { fresh.observe(1, 0); }
    dear.plan(std::array<const MtpAdaptiveSignal*, 1>{&fresh}, limits, extents);
    require(extents[0] == 1, "a request stopped probing before four observations");

    MtpAdaptiveSignal cut;
    for (int round = 0; round < 40; ++round) { cut.observe(3, 0); }
    for (int round = 0; round < 8; ++round) {
        dear.plan(std::array<const MtpAdaptiveSignal*, 1>{&cut}, limits, extents);
        require(extents[0] == 0, "a rejecting row verified drafts before its probe was due");
        cut.observe(extents[0], 0);
    }
    dear.plan(std::array<const MtpAdaptiveSignal*, 1>{&cut}, limits, extents);
    require(extents[0] == 1, "a row cut for eight rounds did not probe its first draft");
    cut.observe(1, 0);
    dear.plan(std::array<const MtpAdaptiveSignal*, 1>{&cut}, limits, extents);
    require(extents[0] == 0, "a probe that failed kept the row verifying");

    // Survival the probe finds again wins the row back on cheap rows.
    MtpPackedPlanner cheap;
    for (int round = 0; round < 12; ++round) { cut.observe(1, 1); }
    cheap.plan(std::array<const MtpAdaptiveSignal*, 1>{&cut}, limits, extents);
    require(extents[0] >= 1, "a first draft that survives again stayed cut");
}

// Rounds of `requests` requests that verify 1 to `most` rows for each, four of every size, each as
// long as `verify` says for its rows after a drafter's pass as long as `draft` says for the drafts it
// was asked for.
template <typename Verify, typename Draft>
SharedRoundPlanner measured_rounds(std::size_t requests, std::uint32_t most, Verify&& verify,
                                   Draft&& draft) {
    SharedRoundPlanner planner;
    for (int sample = 0; sample < 4; ++sample) {
        for (auto rows = static_cast<std::uint32_t>(requests); rows <= requests * most; ++rows) {
            const std::uint32_t asked = 1U + rows % (most - 1U);
            planner.observe(requests, requests, asked, draft(asked), rows, verify(rows));
        }
    }
    return planner;
}

// A round of several requests gives its rows to the drafts most likely to survive, as many as the
// measured round times repay.
void a_shared_round_takes_the_likeliest_drafts() {
    const std::array<float, 4> sure{0.95F, 0.95F, 0.95F, 0.95F};
    const std::array<float, 4> doubtful{0.02F, 0.9F, 0.9F, 0.9F};
    const std::array<float, 4> even{0.4F, 0.4F, 0.4F, 0.4F};
    // The third request's drafts survive a quarter as often as its drafter says.
    const std::array<SharedRoundPlanner::Row, 3> rows{{{sure}, {doubtful}, {even, 0.25F}}};
    std::array<std::uint32_t, 3> extents{};
    const auto drafter = [](std::uint32_t) { return 0.001; };
    auto cheap =
        measured_rounds(3, 5, [](std::uint32_t r) { return 0.010 * (1.0 + 0.03 * r); }, drafter);
    cheap.plan(rows, 4, extents);
    require(extents[0] == 4, "a request sure of its drafts did not verify them all");
    require(extents[1] == 0, "drafts after an unlikely first one were verified");
    require(extents[2] == 0, "a request whose drafts fail verified them");

    // Rounds that step up past eight rows, as a kernel's tile does, end at the tile: the drafts
    // past it would not repay a round half as long again.
    auto stepped =
        measured_rounds(4, 5, [](std::uint32_t r) { return r <= 8 ? 0.010 : 0.015; }, drafter);
    const std::array<SharedRoundPlanner::Row, 4> four{{{even}, {even}, {even}, {even}}};
    std::array<std::uint32_t, 4> packed{};
    const auto drafts = [&] { return std::accumulate(packed.begin(), packed.end(), 0U); };
    stepped.plan(four, 4, packed);
    require(drafts() == 4, "a plan passed the tile's rows");

    // A context lookup's drafts share the tile with the drafter's: whole where the request's
    // lookups hold, none where they keep failing.
    const auto with_lookup = [&](float yield) {
        const std::array<SharedRoundPlanner::Row, 4> mixed{
            {{even}, {even}, {even}, {.yield = yield, .copied = 4}}};
        stepped.plan(mixed, 4, packed);
        require(drafts() == 4, "a lookup passed the tile's rows");
        return packed[3];
    };
    require(with_lookup(2.0F) == 4, "a lookup that holds did not take its rows");
    require(with_lookup(0.25F) == 0, "a lookup that keeps failing took rows from likelier drafts");

    // An executor that verifies eight rows at most: a plan ends there, also where more would pay,
    // and its rows go to the likeliest drafts.
    auto narrow =
        measured_rounds(3, 5, [](std::uint32_t r) { return 0.010 * (1.0 + 0.001 * r); }, drafter);
    narrow.limit(8);
    const std::array<SharedRoundPlanner::Row, 3> three{{{sure}, {even}, {even}}};
    narrow.plan(three, 4, extents);
    require(std::accumulate(extents.begin(), extents.end(), 0U) == 5, "a plan passed the limit");
    require(extents[0] >= 3, "a limited plan did not take the likeliest drafts");

    // Rows as dear as a round each: no draft repays its own.
    auto dear = measured_rounds(3, 5, [](std::uint32_t r) { return 0.01 * r; }, drafter);
    dear.plan(rows, 4, extents);
    require(extents == std::array<std::uint32_t, 3>{}, "dear rows still carried drafts");
}

// Until a total of rows has run, its time follows the ones measured at startup: the plan ends at a
// tile it has never passed, also once the requests' contexts make every round longer. It takes only
// totals that the executor keeps a graph of.
// A request whose drafts fail loses its rows, and gets them back after a while without them.
void a_request_without_drafts_tries_them_again() {
    SharedRoundPlanner planner;
    for (const std::uint32_t rows : {2U, 4U, 8U, 16U}) { planner.seed(rows, 0.010 + 0.0008 * rows); }
    for (int i = 0; i < 3; ++i) { planner.observe(4, 4, 1, 0.002, 8, 0.0164); }
    const std::array<float, 1> likely{0.6F};
    DraftYield failing;
    const auto drafts = [&] {
        const std::array<SharedRoundPlanner::Row, 4> rows{
            {{.probabilities = likely, .yield = failing.ratio()}, {likely}, {likely}, {likely}}};
        std::array<std::uint32_t, 4> extents{};
        planner.plan(rows, 1, extents);
        return extents;
    };
    require(drafts()[0] == 1, "a new request took no drafts");
    int kept = 0;
    while (drafts()[0] != 0 && ++kept < 100) { failing.observe(likely[0], 0); }
    require(kept < 100, "a request whose drafts fail kept its rows");
    int out = 0;
    while (drafts()[0] == 0 && ++out < 100) { failing.skip(); }
    require(out > 0 && out < 32, "a request that lost its drafts did not try them again");
    DraftYield good;
    for (int i = 0; i < 100; ++i) { good.observe(1.0F, 2); }
    const float before = good.ratio();
    good.skip();
    require(good.ratio() == before, "a round without drafts lowered a good yield");
}

// Where a copy whose half survives pays no row, its request's next copies are tried as certain
// ones.
void copies_left_out_are_tried_again() {
    SharedRoundPlanner planner;
    planner.limit(8);
    // Of four requests, a row that adds 12.5% to the tokens adds 16% to the time.
    for (const std::uint32_t rows : {4U, 5U, 6U, 7U, 8U}) {
        planner.seed(rows, 0.010 + 0.0016 * (rows - 4));
    }
    DraftYield yield;
    const auto taken = [&] {
        const std::array<SharedRoundPlanner::Row, 4> rows{
            {{.yield = yield.copy_yield(), .copied = 1}, {}, {}, {}}};
        std::array<std::uint32_t, 4> extents{};
        planner.plan(rows, 0, extents);
        if (extents[0] == 0) { yield.leave_out(); }
        return extents[0] != 0;
    };
    require(!yield.rests() && !taken(), "a copy took a row it does not pay");
    require(yield.rests(), "the drafter did not get the rows of a request whose copy pays none");
    int out = 1;
    while (yield.rests() && ++out < 100) { yield.rest(); }
    require(out > 2 && out < 32, "a request whose copies were left out did not try them again");
    require(taken(), "a copy tried again took no row");
    yield.observe_copy(1.0F, 0);
    require(!yield.rests() && !taken(), "a copy that failed was tried as a certain one again");

    // Without a drafter every match asks the plan.
    out = 0;
    while (!taken() && ++out < 100) {}
    require(out < 32, "a request without a drafter did not try its copies again");
    for (int i = 0; i < 100; ++i) {
        yield.observe_copy(0.5F, 1);
        require(taken(), "copies that survive lost their rows");
    }
    require(yield.ratio() > 1.8F, "copies that survive did not raise their yield");
}

void a_shared_round_starts_from_the_startup_times() {
    const std::array<float, 7> drafts{0.6F, 0.6F, 0.6F, 0.6F, 0.6F, 0.6F, 0.6F};
    const auto total = [&](SharedRoundPlanner& planner, std::size_t requests, std::uint32_t asked) {
        const std::vector<SharedRoundPlanner::Row> rows(
            requests, SharedRoundPlanner::Row{std::span<const float>(drafts).first(asked)});
        std::vector<std::uint32_t> extents(requests);
        planner.plan(rows, asked, extents);
        return static_cast<std::uint32_t>(requests) +
               std::accumulate(extents.begin(), extents.end(), 0U);
    };
    SharedRoundPlanner planner;
    for (const std::uint32_t rows : kSharedRoundTotals) {
        planner.seed(rows, rows <= 16 ? 0.010 : 0.016);
    }
    require(total(planner, 8, 3) == 16, "a first round passed the tile measured at startup");
    for (int round = 0; round < 4; ++round) { planner.observe(8, 8, 3, 0.001, 16, 0.020); }
    require(total(planner, 8, 3) == 16, "longer rounds moved the plan off the tile");
    for (std::size_t requests = 2; requests <= SharedRoundPlanner::kMaximumRequests; ++requests) {
        for (std::uint32_t asked = 1; asked <= 7; ++asked) {
            SharedRoundPlanner cheap;
            const std::uint32_t rows = total(cheap, requests, asked);
            require(std::find(kSharedRoundTotals.begin(), kSharedRoundTotals.end(), rows) !=
                        kSharedRoundTotals.end(),
                    "a plan took a total of rows that no round keeps");
        }
    }
}

// The first rounds of a total load its kernels and capture its graph: neither keeps a plan off it.
void a_total_is_priced_by_its_replays() {
    SharedRoundCosts costs;
    for (const double seconds : {0.120, 0.090, 0.012}) { costs.observe(12, seconds); }
    require(costs.seconds(12) == 0.012F, "a graph's capture stayed in its total's time");
    costs.observe(12, 1.0);
    require(costs.seconds(12) < 0.014F, "one delayed round doubled a total's time");
    require(costs.seconds(13) == 0.0F, "a total without a graph had a time");
}

// The drafter is asked for as many drafts as repay its pass: more while the last one does, fewer once
// the drafts stop surviving, and no deeper where every draft makes its pass much longer.
void a_shared_round_asks_for_drafts_that_repay_the_pass() {
    const auto verify = [](std::uint32_t r) { return 0.010 * (1.0 + 0.03 * r); };
    const auto run = [&](SharedRoundPlanner& planner, float survival, int rounds, auto&& draft) {
        std::array<float, 7> drafts{};
        drafts.fill(survival);
        std::array<std::uint32_t, 2> extents{};
        for (int round = 0; round < rounds; ++round) {
            const std::uint32_t asked = planner.ask(2, 2, 7);
            require(asked >= 1 && asked <= 7, "the drafts asked for pass their bound");
            const std::array<SharedRoundPlanner::Row, 2> rows{
                {{std::span<const float>(drafts).first(asked)},
                 {std::span<const float>(drafts).first(asked)}}};
            planner.plan(rows, asked, extents);
            const std::uint32_t total = 2 + extents[0] + extents[1];
            planner.observe(2, 2, asked, draft(asked), total, verify(total));
        }
        return planner.ask(2, 2, 7);
    };
    const auto cheap = [](std::uint32_t asked) { return 0.001 + 0.00002 * asked; };
    SharedRoundPlanner planner;
    require(planner.ask(2, 2, 7) < 7 && planner.ask(2, 2, 2) == 2 && planner.ask(2, 2, 0) == 0,
            "a first round asked for every draft or passed a cap");
    require(run(planner, 0.95F, 200, cheap) == 7, "drafts that survive did not deepen the pass");
    require(run(planner, 0.05F, 400, cheap) <= 2, "drafts that fail kept the pass deep");
    require(planner.ask(3, 3, 7) == SharedRoundPlanner{}.ask(3, 3, 7),
            "rounds of two requests decided for three");
    SharedRoundPlanner dear;
    require(run(dear, 0.95F, 400, [](std::uint32_t asked) { return 0.030 * asked; }) <= 2,
            "a pass far longer than its drafts repay was asked for");

    // A pass that steps up after its first draft, where a kernel takes another route: past the step
    // each draft repays its own rows, but one draft before it commits tokens faster than any of them.
    const auto stepped = [](std::uint32_t asked) { return asked == 1 ? 0.002 : 0.008; };
    SharedRoundPlanner planned;
    require(run(planned, 0.6F, 200, stepped) <= 2, "a plan stayed past the step of the pass");
    std::array<std::uint32_t, 8> asked{};
    for (int round = 0; round < 80; ++round) {
        run(planned, 0.6F, 1, stepped);
        ++asked[planned.ask(2, 2, 7)];
    }
    require(asked[1] >= 60, "a plan asked for the drafts past a step that they do not repay");
    require(run(planned, 0.97F, 200, stepped) > 2, "drafts that survive did not pass the step");

    // Requests whose lookups propose beside one that drafts: its pass is timed as well.
    SharedRoundPlanner mixed;
    const std::array<float, 7> sure{0.95F, 0.95F, 0.95F, 0.95F, 0.95F, 0.95F, 0.95F};
    std::uint32_t deepest = 0;
    for (int round = 0; round < 200; ++round) {
        const std::uint32_t drafts = mixed.ask(2, 1, 7);
        deepest                    = std::max(deepest, drafts);
        const std::array<SharedRoundPlanner::Row, 2> rows{
            {{.copied = 4}, {std::span<const float>(sure).first(drafts)}}};
        std::array<std::uint32_t, 2> extents{};
        mixed.plan(rows, drafts, extents);
        const std::uint32_t total = 2 + extents[0] + extents[1];
        mixed.observe(2, 1, drafts, cheap(drafts), total, verify(total));
    }
    require(deepest == 7, "a request that drafts beside a lookup was kept at the first drafts");
}

// Steps of a lone request under the gate: a round commits `round_tokens` in `round_seconds`, a plain
// step one token in `plain_seconds`. Returns the tokens per second of the steps run.
double gated_rate(SpeculationGate& gate, int steps, double round_tokens, double round_seconds,
                  double plain_seconds, int* plain_steps = nullptr) {
    double tokens = 0.0, seconds = 0.0;
    for (int step = 0; step < steps; ++step) {
        if (gate.speculates()) {
            // Rounds commit whole tokens: alternate around the mean.
            const auto whole = static_cast<std::uint32_t>(round_tokens + (step % 2 == 0 ? 0.5 : -0.5) + 0.5);
            gate.observe(whole, round_seconds);
            tokens += whole;
            seconds += round_seconds;
        } else {
            gate.observe(1, plain_seconds);
            tokens += 1.0;
            seconds += plain_seconds;
            if (plain_steps != nullptr) { ++*plain_steps; }
        }
    }
    return tokens / seconds;
}

void the_gate_runs_the_faster_mode() {
    // Inkling 2 on an RTX 3090 after 32K tokens: a round 21.1 ms for 2.5 tokens, a step 11.07 ms.
    SpeculationGate winning;
    int plain = 0;
    const double won = gated_rate(winning, 2000, 2.5, 0.0211, 0.01107, &plain);
    require(winning.switches() == 0, "rounds that commit faster were given up");
    // Rounds that lead the measured plain rate by more than a tenth are not probed again.
    require(plain == 5, "rounds far ahead of plain decoding were probed again");
    require(won > 0.995 * 2.5 / 0.0211, "the probes cost more than 0.5% of the rounds' rate");

    // Rounds just ahead of plain steps (5%) keep being probed, and keep running.
    SpeculationGate close;
    int close_plain = 0;
    (void)gated_rate(close, 2000, 1.5, 0.0143, 0.0100, &close_plain);
    require(close.switches() == 0, "rounds 5% ahead were given up");
    require(close_plain > 5 && close_plain < 2000 / 10, "close rounds were probed once or too often");

    // After 120K tokens: a round 27.3 ms for 1.6 tokens (58.6 tok/s), a step 14.9 ms (67.1 tok/s).
    SpeculationGate losing;
    const double lost = gated_rate(losing, 2000, 1.6, 0.0273, 0.0149);
    require(losing.switches() == 1 && !losing.speculates(), "slower rounds kept running");
    require(lost > 0.95 / 0.0149, "the gate's rate stayed below plain decoding's");

    // Rounds that become faster again win back within a run and a probe.
    const double regained = gated_rate(losing, 2000, 3.0, 0.0200, 0.0149);
    require(losing.switches() == 2 && losing.speculates(), "faster rounds were not taken back");
    require(regained > 0.9 * 3.0 / 0.0200, "the gate took too long to speculate again");

    // A new request starts speculating.
    losing.reset();
    require(losing.speculates() && losing.switches() == 0, "a reset gate did not speculate");
}

void fresh_rounds_answer_a_plain_probe() {
    // Mistral 5 Nano on an RTX 3090, host experts, a reply after a prompt of a few dozen tokens: the
    // first run of rounds commits 79.8 tok/s while the experts it routes to reach the device cache
    // and its drafts widen, a plain step 82.6 tok/s, the rounds after them 113 to 172 tok/s (here
    // three tokens in 20 ms).
    SpeculationGate gate;
    int plain = 0, step = 0;
    double tokens = 0.0, seconds = 0.0;
    for (; step < 400; ++step) {
        if (gate.speculates()) {
            const double round = step < 17 ? 3.0 / 79.8 : 0.020;
            gate.observe(3, round);
            tokens += 3.0;
            seconds += round;
        } else {
            gate.observe(1, 1.0 / 82.6);
            tokens += 1.0;
            seconds += 1.0 / 82.6;
            ++plain;
        }
    }
    require(gate.switches() == 0 && gate.speculates(), "cold first rounds gave way to plain steps");
    require(plain == 5, "rounds far ahead of plain decoding were probed again");
    require(tokens / seconds > 0.95 * 150.0, "the plain probe cost more than 5% of the rounds' rate");

    // Rounds that stay behind plain steps (63.6 tok/s against 67.1) give way nine rounds after the
    // probe.
    SpeculationGate behind;
    int behind_plain = 0;
    (void)gated_rate(behind, 90, 1.5, 0.0236, 0.0149, &behind_plain);
    require(behind.switches() == 1 && !behind.speculates() && behind_plain == 90 - 16 - 9,
            "rounds behind plain steps were not given up after the fresh rounds");
}

// Steps of `rows` requests under the batch gate: a round commits `round_tokens` (whole tokens
// around that mean) in `round_seconds`, a plain step a token a request in `plain_seconds`.
double batch_rate(BatchSpeculationGate& gate, std::size_t rows, int steps, double round_tokens,
                  double round_seconds, double plain_seconds) {
    double tokens = 0.0, seconds = 0.0;
    for (int step = 0; step < steps; ++step) {
        if (gate.speculates(rows)) {
            const auto whole = static_cast<std::uint32_t>(
                std::floor(round_tokens + (step % 2 == 0 ? 0.5 : 0.0)));
            gate.observe(rows, whole, round_seconds);
            tokens += whole;
            seconds += round_seconds;
        } else {
            gate.observe(rows, static_cast<std::uint32_t>(rows), plain_seconds);
            tokens += static_cast<double>(rows);
            seconds += plain_seconds;
        }
    }
    return tokens / seconds;
}

void the_batch_gate_keeps_a_mode_per_request_count() {
    // Qwen4-35B-A3B over two RTX 5060 Ti, tok/s with MTP drafts and without: one request 173 and
    // 159, four 245 and 392, eight 315 and 523. A round commits 2.5 tokens a request.
    BatchSpeculationGate gate;
    const double one   = batch_rate(gate, 1, 4000, 2.5, 2.5 / 173.0, 1.0 / 159.0);
    const double four  = batch_rate(gate, 4, 4000, 10.0, 10.0 / 245.0, 4.0 / 392.0);
    const double eight = batch_rate(gate, 8, 4000, 20.0, 20.0 / 315.0, 8.0 / 523.0);
    require(gate.speculates(1) && gate.switches(1) == 0, "a lone request gave up faster rounds");
    require(!gate.speculates(4) && !gate.speculates(8), "slower rounds of four or eight kept running");
    require(gate.switches(2) == 0 && gate.speculates(2), "an unmeasured count left its rounds");
    require(one > 0.99 * 173.0, "probes cost a lone request more than 1%");
    // The first run of rounds and the probes while their run doubles: within 5% of plain steps over
    // the first 4,000 steps, within 1.5% over the next 4,000.
    require(four > 0.95 * 392.0 && eight > 0.95 * 523.0, "the gate stayed below plain steps");
    // Rounds far behind (245 tok/s against 392) quadruple the runs between their probes.
    require(batch_rate(gate, 4, 4000, 10.0, 10.0 / 245.0, 4.0 / 392.0) > 0.995 * 392.0,
            "probes of slower rounds cost more than 0.5%");
    require(gate.speculates(0) && gate.speculates(BatchSpeculationGate::kMaximumRows + 1U),
            "counts the gates do not hold lost their drafts");
    require(!gate.speculates(BatchSpeculationGate::kMaximumRows),
            "a count past plain counts started in rounds");
    // A count no step has reached starts in plain steps past a count that runs them (six requests
    // after four), else in the mode of the nearest count that has run (three requests: four's).
    // Six requests then pay no first run of rounds, only the probes (rounds 290 tok/s, plain
    // steps 470).
    require(!gate.speculates(6) && !gate.speculates(3), "a new count ignored the other counts' modes");
    const double six = batch_rate(gate, 6, 4000, 15.0, 15.0 / 290.0, 6.0 / 470.0);
    require(!gate.speculates(6) && gate.switches(6) == 0 && six > 0.97 * 470.0,
            "a count past plain counts paid a first run of rounds");

    // Rounds that win at four requests (copied text: 20 tokens a round) win at two as well.
    BatchSpeculationGate copying;
    (void)batch_rate(copying, 4, 400, 20.0, 0.030, 0.010);
    require(copying.speculates(4) && copying.speculates(2) && copying.speculates(6),
            "a new count ignored rounds that win at another count");

    // Qwen4-35B-A3B on an RTX 3090, eight requests first: a round 38.5 ms for 13.6 tokens, a plain
    // step 15.52 ms. The first run of rounds and the probes cost under 2% of the first 1,650 steps
    // and under 0.5% of the next 4,000; seven requests then start in plain steps.
    BatchSpeculationGate fresh;
    require(batch_rate(fresh, 8, 1650, 13.6, 0.0385, 0.01552) > 0.98 * 8.0 / 0.01552,
            "the first count's rounds cost more than 2%");
    require(!fresh.speculates(7), "seven requests ignored eight requests' plain steps");
    require(batch_rate(fresh, 8, 4000, 13.6, 0.0385, 0.01552) > 0.995 * 8.0 / 0.01552,
            "the probes of eight requests' rounds cost more than 0.5%");
}

// Steps of one request under the batch gate, which learns before each step which request it runs.
double lone_rate(BatchSpeculationGate& gate, std::uint64_t request, int steps, double round_tokens,
                 double round_seconds, double plain_seconds) {
    double tokens = 0.0, seconds = 0.0;
    for (int step = 0; step < steps; ++step) {
        gate.lone(request);
        if (gate.speculates(1)) {
            const auto whole = static_cast<std::uint32_t>(
                std::floor(round_tokens + (step % 2 == 0 ? 0.5 : 0.0)));
            gate.observe(1, whole, round_seconds);
            tokens += whole;
            seconds += round_seconds;
        } else {
            gate.observe(1, 1, plain_seconds);
            tokens += 1.0;
            seconds += plain_seconds;
        }
    }
    return tokens / seconds;
}

void another_lone_request_starts_in_rounds() {
    // Qwen4-35B-A3B on an RTX PRO 6000, one request: code commits 166.9 tok/s in rounds of 2.0
    // tokens and 173 in plain steps, prose 245 in rounds of 3.0 tokens and 172 in plain steps.
    BatchSpeculationGate gate;
    // 2,100 steps end early in a run of 1,024 plain steps.
    (void)lone_rate(gate, 1, 2100, 2.0, 2.0 / 166.9, 1.0 / 173.0);
    require(!gate.speculates(1), "slower rounds of code kept running");
    // The prose that follows starts in rounds, not in the run of up to 1,024 plain steps the code
    // earned.
    gate.lone(2);
    require(gate.speculates(1), "another lone request did not start in rounds");
    const double prose = lone_rate(gate, 2, 600, 3.0, 3.0 / 245.0, 1.0 / 172.0);
    require(gate.speculates(1) && prose > 0.95 * 245.0, "another request kept the code's plain steps");
    // One request named again and again keeps its run: rounds far ahead skip the plain probes.
    require(lone_rate(gate, 2, 4000, 3.0, 3.0 / 245.0, 1.0 / 172.0) > 0.995 * 245.0,
            "the same request probed plain steps again");
    // Code again: plain steps after a first run of rounds and one plain probe.
    const double code = lone_rate(gate, 3, 600, 2.0, 2.0 / 166.9, 1.0 / 173.0);
    require(!gate.speculates(1) && code > 0.98 * 173.0, "code kept the prose's rounds");
    // Counts of several requests keep their runs whatever request runs alone.
    BatchSpeculationGate shared;
    (void)batch_rate(shared, 4, 3000, 10.0, 10.0 / 245.0, 4.0 / 392.0);
    shared.lone(7);
    require(!shared.speculates(4), "a lone request renewed the gate of four requests");
}

void the_batch_width_follows_drafts_and_cost() {
    BatchWidthPlanner planner;
    const std::array<std::uint32_t, 3> widths{2, 4, 7};
    // Two requests on an RTX 4090.
    planner.seed(2, 2, 0.0085);
    planner.seed(2, 4, 0.0109);
    planner.seed(2, 7, 0.0160);
    const std::array<std::uint32_t, 2> limits{6, 6}, last{0, 0};
    const std::array<float, 2> ratios{1.0F, 1.0F}, poor{0.25F, 0.25F};
    std::array<float, 12> sure{}, unsure{};
    sure.fill(0.97F);
    unsure.fill(0.35F);
    require(planner.select(widths, sure, limits, ratios) == 7, "sure drafts took a narrow round");
    require(planner.select(widths, unsure, limits, ratios) == 2, "unsure drafts took a wide round");
    require(planner.select(widths, sure, last, ratios) == 2, "requests at their end took drafts");
    require(planner.select(widths, sure, limits, poor) == 4,
            "drafts that fail took the widest round");
    for (int i = 0; i < 200; ++i) { planner.observe(2, 7, 0.0400); }
    require(planner.select(widths, sure, limits, ratios) == 4, "a slower width was kept");

    DraftYield yield;
    require(yield.ratio() == 1.0F, "a new request's drafts were not taken at their probabilities");
    for (int i = 0; i < 200; ++i) { yield.observe(3.0F, 1); }
    require(yield.ratio() > 0.3F && yield.ratio() < 0.36F, "the yield missed the kept drafts");
}

} // namespace

int main() {
    try {
        survival_follows_acceptance();
        costs_are_measured_then_scaled();
        costs_do_not_drift_over_requests();
        slow_first_rounds_price_no_width();
        short_replies_learn_what_a_draft_costs();
        the_controller_widens_and_narrows();
        startup_times_price_the_widths();
        an_avoided_width_does_not_block_a_wider_one();
        copies_widen_a_round_only_where_they_repay_it();
        costs_follow_the_context();
        the_masked_width_follows_survival_and_cost();
        the_packed_plan_spends_rows_on_survival();
        a_cut_row_probes_its_first_draft();
        a_shared_round_takes_the_likeliest_drafts();
        a_request_without_drafts_tries_them_again();
        copies_left_out_are_tried_again();
        a_shared_round_starts_from_the_startup_times();
        a_total_is_priced_by_its_replays();
        a_shared_round_asks_for_drafts_that_repay_the_pass();
        the_gate_runs_the_faster_mode();
        fresh_rounds_answer_a_plain_probe();
        the_batch_gate_keeps_a_mode_per_request_count();
        another_lone_request_starts_in_rounds();
        the_batch_width_follows_drafts_and_cost();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::puts("adaptive MTP: survival, costs, width selection, masked widths, packed plans, the "
              "speculation gates and batch widths ok");
    return 0;
}
