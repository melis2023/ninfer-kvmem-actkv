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
#include <span>
#include <stdexcept>

namespace {

using ninfer::runtime::BatchSpeculationGate;
using ninfer::runtime::BatchWidthPlanner;
using ninfer::runtime::DraftYield;
using ninfer::runtime::MaskedWidthController;
using ninfer::runtime::MaskedWidthSignal;
using ninfer::runtime::MtpAdaptiveBatchController;
using ninfer::runtime::MtpAdaptiveSignal;
using ninfer::runtime::MtpPackedPlanner;
using ninfer::runtime::MtpRoundCostModel;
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
    costs.requests_changed();
    for (int round = 0; round < 3; ++round) { costs.observe(1, 3, 0.015); }
    require(std::abs(costs.cost(1, 5) - 0.020F) < 1e-6F,
            "a shorter context's rounds did not rescale the other widths");
    require(costs.cost(2, 3) == shape_three, "batch sizes are measured separately");
}

struct Simulation {
    std::uint32_t final_window = 0;
    std::uint32_t widest       = 0;
};

// Rounds of one row with `maximum` drafts always ready; `accept` gives the accepted drafts of a
// round at a width, `seconds` its cost.
template <typename Accept, typename Seconds>
Simulation simulate(std::uint32_t maximum, Accept accept, Seconds seconds,
                    std::uint32_t floor = 3, std::uint32_t avoid_first = 1,
                    std::uint32_t avoid_last = 0) {
    MtpAdaptiveBatchController controller;
    controller.avoid(avoid_first, avoid_last);
    controller.reset(maximum, floor);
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
    require(rejecting.final_window == 3, "no acceptance did not settle at the narrowest width");
    const Simulation fixed_short =
        simulate(2, [](std::uint32_t window) { return window; }, seconds);
    require(fixed_short.widest <= 2, "the window exceeded its maximum");
    // With a floor of one (each draft a step of its own, as in Qwen3.8-Flash-Next) rejected drafts
    // settle at a single draft, and drafts that keep surviving still widen the window.
    const Simulation rejecting_floor_one =
        simulate(7, [](std::uint32_t) { return 0U; }, seconds, 1);
    require(rejecting_floor_one.final_window == 1, "a floor of one did not settle at one draft");
    const Simulation accepting_floor_one =
        simulate(7, [](std::uint32_t window) { return window; }, seconds, 1);
    require(accepting_floor_one.final_window >= 5, "a floor of one did not widen under acceptance");
    // Drafts that survive about two positions settle between the extremes when every step costs.
    const auto stepped = [](std::uint32_t window) { return 0.012 + 0.004 * window; };
    const Simulation partial = simulate(
        7, [](std::uint32_t window) { return window < 2 ? window : 2U; }, stepped, 1);
    require(partial.final_window >= 2 && partial.final_window <= 3,
            "two surviving drafts did not settle at two or three");
    // Five to seven drafts cost more a round than eight (a GGUF text model's vector kernels before
    // Ada): the controller steps over them where drafts survive and stays below where they do not.
    const auto ridge = [](std::uint32_t window) {
        return window >= 8 ? 0.038 : 0.014 + 0.0045 * window;
    };
    const Simulation over = simulate(
        15, [](std::uint32_t window) { return window; }, ridge, 1, 5, 7);
    require(over.final_window >= 12, "full acceptance did not cross the costly widths");
    const Simulation below = simulate(
        15, [](std::uint32_t window) { return std::min(window, 1U); }, ridge, 1, 5, 7);
    require(below.final_window <= 2, "one surviving draft did not settle below the costly widths");
}

// Tokens per second of a request whose drafts survive with 95 % a position, after a request whose
// rounds took `slowdown` times as long (none for 0).
double rate_after(double slowdown) {
    MtpAdaptiveBatchController controller;
    controller.reset(15, 1);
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
        the_controller_widens_and_narrows();
        costs_follow_the_context();
        the_masked_width_follows_survival_and_cost();
        the_packed_plan_spends_rows_on_survival();
        a_cut_row_probes_its_first_draft();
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
