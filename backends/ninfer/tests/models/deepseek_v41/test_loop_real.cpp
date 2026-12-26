// DeepSeek-V4.1 with a loop adapter on a real artifact (skipped without one), its experts in the
// artifact's files (or pinned with NINFER_DEEPSEEK_EXPERTS=host):
//   NINFER_DEEPSEEK_ARTIFACT       a .ninfer of the family
//   NINFER_DEEPSEEK_LOOP_ADAPTER   a loop adapter overlay of it (tools/convert, recipe loop_adapter)
//   NINFER_DEEPSEEK_ENGRAM_TABLE   the Engram table artifact, unless the model stores its rows
//   NINFER_DEEPSEEK_LOOP_ZERO      optional: the overlay with zero entry gates and up matrices
// One pass is the base model bit for bit, and so are two and three passes of the zero adapter
// (each pass its own window latents, the anchor's pre mix at every entry); the passes run the same
// with and without CUDA Graphs; a restored snapshot resumes every pass's window latents; the exact
// prefill tail gives the full prompt's state with the visits' reach; a verification's rows are its
// decode steps; a sequence with LoopCD off runs as the adapter without it, beside one with it on;
// and through the public Engine a prompt with thinking off runs without LoopCD, alone and after a
// state that ran with it in the context cache. An adapter with a halting head also runs three
// passes at several thresholds: every token halted as early as the head allows gives the base model
// (a head from the first pass on) or, where the entries are the same at both depths, two passes
// (from the second on) bit for bit, none halted the run without the head. With the early exit those
// two ends hold bit for bit too, the first with every step leaving at the head's first pass.
// With rows of one pass (--loop-scope thinking), with and without the halting head: steps whose
// every row takes one pass, steps of both kinds and verifications across the change give the same
// rows, a later token of every pass included; where the head halts every token after the first pass
// a row of one pass is a halted one; and through the Engine a request's tokens do not depend on
// whether the one beside it reasons.
#include "artifact/reader.h"
#include "core/device.h"
#include "core/device_launch.h"
#include "models/deepseek_v41/engram.h"
#include "models/deepseek_v41/executor.h"
#include "models/deepseek_v41/model.h"
#include "ninfer/engine.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
namespace ds = models::deepseek_v41;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::cout << (ok ? "ok   " : "FAIL ") << what << '\n';
    if (!ok) { ++failures; }
}

const char* env(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && *value != '\0' ? value : nullptr;
}

// Deterministic ordinary token ids.
std::vector<std::int32_t> tokens(std::size_t n, std::uint32_t seed) {
    std::vector<std::int32_t> out(n);
    std::uint32_t state = seed;
    for (auto& token : out) {
        state = state * 1664525u + 1013904223u;
        token = std::int32_t(1000 + (state >> 8) % 60000);
    }
    return out;
}

using Logits = std::vector<std::uint16_t>; // one row's BF16 words

struct Loaded {
    std::unique_ptr<artifact::Reader> reader;
    std::unique_ptr<ds::Model> model;
};

// The model, with the overlay `adapter` run as `loop` asks.
Loaded load(DeviceContext& device, const char* artifact, const char* adapter,
            LoopDepthOptions loop = {}) {
    std::vector<std::filesystem::path> overlays;
    if (adapter != nullptr) { overlays.emplace_back(adapter); }
    Loaded out;
    out.reader = std::make_unique<artifact::Reader>(artifact, overlays);
    const char* residency = env("NINFER_DEEPSEEK_EXPERTS");
    loop.adapter.clear();
    out.model = ds::load_model(
        *out.reader,
        {.artifact   = artifact,
         .experts    = residency != nullptr && std::string(residency) == "host" ? ExpertResidency::Host
                                                                                 : ExpertResidency::Disk,
         .loop_depth = loop},
        device);
    return out;
}

ds::ExecutorOptions executor_options(const Loaded& m, const char* artifact) {
    ds::ExecutorOptions o;
    o.max_context   = 8192;
    o.prefill_chunk = 1024;
    o.sequences     = 2;
    o.draft_tokens  = 3;
    o.prefill_tail  = PrefillTail::Full;
    const char* table = env("NINFER_DEEPSEEK_ENGRAM_TABLE");
    o.engram_table    = ds::engram_table_source(*m.reader, artifact, m.model->config(),
                                                table != nullptr ? std::filesystem::path(table)
                                                                 : std::filesystem::path())
                         .layout;
    return o;
}

std::vector<Logits> read(ds::Executor& executor, std::uint32_t rows) {
    const Tensor logits = executor.logits(rows);
    const std::size_t vocab = std::size_t(logits.ne[0]);
    std::vector<std::uint16_t> host(vocab * rows);
    CUDA_CHECK(cudaStreamSynchronize(executor.head_stream()));
    CUDA_CHECK(cudaMemcpy(host.data(), logits.data, host.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<Logits> out;
    for (std::uint32_t r = 0; r < rows; ++r) {
        out.emplace_back(host.begin() + std::ptrdiff_t(r * vocab),
                         host.begin() + std::ptrdiff_t((r + 1) * vocab));
    }
    return out;
}

std::int32_t argmax(const Logits& row, std::int32_t domain) {
    std::int32_t best = 0;
    float top         = -1e30F;
    for (std::int32_t v = 0; v < domain; ++v) {
        const std::uint32_t bits = std::uint32_t(row[std::size_t(v)]) << 16;
        float value              = 0;
        std::memcpy(&value, &bits, 4);
        if (value > top) {
            top  = value;
            best = v;
        }
    }
    return best;
}

// A prompt in chunks of the executor's prefill chunk, then `steps` greedy decode steps: the
// prompt's last row and every step's logits.
std::vector<Logits> generate(ds::Executor& executor, std::uint32_t sequence,
                             const std::vector<std::int32_t>& prompt, int steps,
                             std::int32_t domain) {
    executor.reset(sequence);
    const std::uint32_t chunk = executor.prompt_step();
    std::vector<Logits> out;
    for (std::size_t at = 0; at < prompt.size(); at += chunk) {
        const std::size_t n = std::min<std::size_t>(chunk, prompt.size() - at);
        const bool last     = at + n == prompt.size();
        executor.forward(sequence, std::span(prompt).subspan(at, n), last ? 1 : 0, {},
                         std::uint32_t(prompt.size()));
    }
    out.push_back(read(executor, 1)[0]);
    for (int i = 0; i < steps; ++i) {
        const std::uint32_t s = sequence;
        const std::int32_t t  = argmax(out.back(), domain);
        executor.decode({&s, 1}, {&t, 1});
        out.push_back(read(executor, 1)[0]);
    }
    return out;
}

// The decode steps after a halting run's prompt.
constexpr int kSteps = 6;

// The first 360 bytes of WikiText's test split after <bos>, where a halting head halts some tokens.
const std::vector<std::int32_t> kText{
    0, 201, 438, 10498, 102771, 402, 438, 1004, 10498, 102771, 402, 344, 411, 3947, 5485,
    1537, 15758, 305, 31085, 22491, 1204, 1166, 936, 260, 20521, 2390, 15, 34, 71132, 3615,
    377, 270, 15758, 4923, 455, 10987, 295, 223, 792, 18, 1204, 1162, 515, 7128, 513, 260,
    71132, 3615, 295, 270, 1946, 5334, 1054, 4866, 513, 20923, 89127, 1537, 778, 515, 7451,
    295, 223, 792, 19, 509, 270, 15301, 6605, 30650, 1204, 1166, 936, 260, 20521, 3615, 295,
    270, 15758, 4923, 25750, 223};

// Three passes with LoopCD and the halting head at `threshold` over kText and its decode steps.
struct Halted {
    std::vector<Logits> logits;
    double left = 0; // the share of the decode steps that left the core early
    // With `verify`: the rows of the first four steps as a verification, and as steps of two
    // sequences with the same prompt.
    std::vector<Logits> verified, paired;
    bool mirrored = true; // the skipped passes hold the last run pass's window rows
};

Halted halted_run(DeviceContext& device, const char* artifact, const char* adapter,
                  std::int32_t domain, float threshold, bool graphs = true, bool exit = false,
                  bool verify = false) {
    const Loaded m = load(device, artifact, adapter,
                          {.passes         = 3,
                           .cd_omega       = 0.3F,
                           .halt_threshold = threshold,
                           .early_exit     = exit});
    auto options            = executor_options(m, artifact);
    options.cuda_graphs     = graphs;
    options.loop_early_exit = exit;
    ds::Executor executor(*m.model, device, options);
    executor.warm_up();
    Halted out;
    out.logits               = generate(executor, 0, kText, kSteps, domain);
    const auto [steps, left] = executor.loop_exits();
    out.left                 = double(left) / double(std::max<std::uint64_t>(steps, 1));
    const auto& loop         = *m.model->config().loop;
    if (exit && left == steps) {
        // Every step left at the head's first pass.
        for (std::uint32_t layer = loop.core_begin; layer < loop.core_end; ++layer) {
            for (std::uint32_t at = 0; at < std::uint32_t(kSteps); ++at) {
                const auto position = std::uint32_t(kText.size()) + at;
                const auto run = executor.window_row(0, layer, loop.halt_min_depth - 1, position);
                for (std::uint32_t pass = loop.halt_min_depth; pass < loop.passes; ++pass) {
                    out.mirrored = out.mirrored && executor.window_row(0, layer, pass, position) == run;
                }
                // A prompt runs every pass, each with latents of its own.
                out.mirrored = out.mirrored &&
                               executor.window_row(0, layer, loop.passes - 1, position - kSteps) !=
                                   executor.window_row(0, layer, loop.halt_min_depth - 1,
                                                       position - kSteps);
            }
        }
    }
    if (verify) {
        (void)generate(executor, 0, kText, 0, domain);
        std::vector<std::int32_t> next;
        for (int i = 0; i < 4; ++i) { next.push_back(argmax(out.logits[std::size_t(i)], domain)); }
        const std::uint32_t s = 0;
        executor.verify({&s, 1}, next);
        out.verified = read(executor, std::uint32_t(next.size()));
        const std::uint32_t pair[2] = {0, 1};
        for (const std::uint32_t sequence : pair) { (void)generate(executor, sequence, kText, 0, domain); }
        for (const std::int32_t token : next) {
            const std::int32_t both[2] = {token, token};
            executor.decode(pair, both);
            for (auto& row : read(executor, 2)) { out.paired.push_back(std::move(row)); }
        }
    }
    return out;
}

void halting_checks(DeviceContext& device, const char* artifact, const char* adapter,
                    const ds::LoopConfig& loop, std::int32_t domain) {
    const auto run = [&](float threshold, bool graphs = true, bool exit = false, bool verify = false) {
        return halted_run(device, artifact, adapter, domain, threshold, graphs, exit, verify);
    };
    const auto rows = [](const Halted& h) {
        bool same = h.verified.size() == 4 && h.paired.size() == 8 &&
                    std::equal(h.verified.begin(), h.verified.end(), h.logits.begin() + 1);
        for (std::size_t i = 0; same && i < h.paired.size(); ++i) {
            same = h.paired[i] == h.logits[1 + i / 2];
        }
        return same;
    };
    const auto early = run(1e-30F);
    if (loop.halt_min_depth == 1 || !loop.horizon) {
        const Loaded m = load(device, artifact, adapter,
                              {.passes = loop.halt_min_depth,
                               .cd_omega = loop.halt_min_depth > 1 ? 0.3F : 0.0F});
        ds::Executor executor(*m.model, device, executor_options(m, artifact));
        executor.warm_up();
        check(early.logits == generate(executor, 0, kText, kSteps, domain),
              "every token halted at pass " + std::to_string(loop.halt_min_depth) +
                  " is a run of as many passes");
    }
    const auto every = run(0.0F);
    check(run(0.9999999F).logits == every.logits, "no token halted is three passes without the head");
    float some = 0;
    Halted half;
    for (const float threshold : {0.5F, 0.4F, 0.6F, 0.3F, 0.7F, 0.9F, 0.1F}) {
        half = run(threshold, true, false, true);
        if (half.logits != every.logits && half.logits != early.logits) {
            some = threshold;
            break;
        }
    }
    std::cout << "     some tokens halt at a threshold of " << some << '\n';
    check(some > 0, "the head halts some tokens");
    if (some <= 0) { return; }
    check(rows(half), "a verification's rows and steps of two sequences halt as steps of one do");
    check(run(some, false).logits == half.logits, "the head halts the same tokens without CUDA Graphs");
    const auto left = run(1e-30F, true, true, true);
    check(left.logits == early.logits && left.left == 1.0,
          "with the early exit every step leaves at the head's first pass and keeps its logits");
    check(left.mirrored, "the skipped passes take the last run pass's window rows");
    check(rows(left), "a verification and steps of two sequences leave as steps of one do");
    const auto stay = run(0.9999999F, true, true);
    check(stay.logits == every.logits && stay.left == 0.0,
          "with the early exit no step leaves while no token halts");
    const auto part = run(some, true, true);
    std::cout << "     at " << some << " a share of " << part.left << " of the steps leaves early\n";
    check(part.logits[0] == half.logits[0], "the early exit leaves the prompt as it is");
    check(run(some, false, true).logits == part.logits, "the early exit is the same without CUDA Graphs");
}

// Rows of one pass, at a halting threshold (0: without the head): the tokens `next` after kText.
// Whether one pass changes the rows it is asked for: not where the head halts each of them after
// the first pass anyway.
bool single_row_checks(DeviceContext& device, const char* artifact, const char* adapter,
                       std::int32_t domain, float threshold, const std::vector<std::int32_t>& next) {
    const Loaded m   = load(device, artifact, adapter,
                            {.passes         = 3,
                             .cd_omega       = 0.3F,
                             .halt_threshold = threshold,
                             .scope          = LoopScope::Thinking});
    const auto label = " at a threshold of " + std::to_string(threshold);
    const auto& loop = *m.model->config().loop;
    using Flags      = std::vector<std::uint8_t>;
    // A reasoning that closes, and opens again; one that goes on; an answer.
    const Flags closes{0, 0, 1, 1, 1, 0}, open(next.size(), 0), answer(next.size(), 1);
    // The steps of a sequence alone: each takes every pass or one.
    std::vector<std::vector<Logits>> alone;
    bool changes = false;
    for (const bool graphs : {true, false}) {
        auto options             = executor_options(m, artifact);
        options.loop_single_rows = true;
        options.cuda_graphs      = graphs;
        ds::Executor executor(*m.model, device, options);
        executor.warm_up();
        const auto steps = [&](const Flags& flags) {
            (void)generate(executor, 0, kText, 0, domain);
            std::vector<Logits> out;
            for (std::size_t i = 0; i < next.size(); ++i) {
                const std::uint32_t s = 0;
                executor.decode({&s, 1}, {&next[i], 1}, {&flags[i], 1});
                out.push_back(read(executor, 1)[0]);
            }
            return out;
        };
        const std::vector<std::vector<Logits>> rows{steps(closes), steps(open), steps(answer)};
        check(executor.loop_single_steps() == 3 + next.size(), "steps of one pass alone" + label);
        bool mirrored = true;
        for (std::uint32_t layer = loop.core_begin; layer < loop.core_end; ++layer) {
            for (std::uint32_t at = 0; at < std::uint32_t(next.size()); ++at) {
                const auto position = std::uint32_t(kText.size()) + at;
                for (std::uint32_t pass = 1; pass < loop.passes; ++pass) {
                    mirrored = mirrored && executor.window_row(0, layer, pass, position) ==
                                               executor.window_row(0, layer, 0, position);
                }
            }
        }
        check(mirrored, "the later passes keep the first one's window rows" + label);
        if (!graphs) {
            check(rows == alone, "rows of one pass are the same without CUDA Graphs" + label);
            continue;
        }
        alone = rows;
        check(rows[0][0] == rows[1][0] && rows[0][1] == rows[1][1],
              "the rows before </think> stay as they are" + label);
        changes = rows[0][2] != rows[1][2] && rows[2] != rows[1];
        // Two sequences a step: beside one that keeps reasoning, and beside an answer.
        for (const std::size_t beside : {std::size_t{1}, std::size_t{2}}) {
            const std::uint32_t pair[2] = {0, 1};
            for (const std::uint32_t s : pair) { (void)generate(executor, s, kText, 0, domain); }
            bool same = true;
            for (std::size_t i = 0; i < next.size(); ++i) {
                const std::int32_t both[2] = {next[i], next[i]};
                const Flags flags{closes[i], beside == 1 ? open[i] : answer[i]};
                executor.decode(pair, both, flags);
                const auto got = read(executor, 2);
                same = same && got[0] == alone[0][i] && got[1] == alone[beside][i];
            }
            check(same, std::string("a step of both kinds beside ") +
                            (beside == 1 ? "a reasoning" : "an answer") +
                            " gives each row its own" + label);
        }
        // A verification across the close, then a token of every pass; the answer's in two.
        const std::uint32_t s = 0;
        const auto verified   = [&](std::size_t from, std::uint32_t n, const Flags& flags,
                                  const std::vector<Logits>& want) {
            executor.verify({&s, 1}, std::span(next).subspan(from, n), {},
                            std::span(flags).subspan(from, n));
            const auto got = read(executor, n);
            executor.commit({&s, 1}, {&n, 1});
            return std::equal(got.begin(), got.end(), want.begin() + std::ptrdiff_t(from));
        };
        (void)generate(executor, 0, kText, 0, domain);
        const bool crossed = verified(0, 4, closes, alone[0]) && verified(4, 1, closes, alone[0]) &&
                             verified(5, 1, closes, alone[0]);
        check(crossed, "a verification across </think> gives its steps' rows" + label);
        (void)generate(executor, 0, kText, 0, domain);
        check(verified(0, 3, answer, alone[2]) && verified(3, 3, answer, alone[2]),
              "a verification of an answer gives its steps' rows" + label);
    }
    return changes;
}

void scope_checks(DeviceContext& device, const char* artifact, const char* adapter,
                  const ds::LoopConfig& loop, std::int32_t domain) {
    std::vector<std::int32_t> next;
    {
        const Loaded m = load(device, artifact, adapter, {.passes = 3, .cd_omega = 0.3F});
        ds::Executor executor(*m.model, device, executor_options(m, artifact));
        executor.warm_up();
        const auto rows = generate(executor, 0, kText, kSteps, domain);
        for (int i = 0; i < kSteps; ++i) { next.push_back(argmax(rows[std::size_t(i)], domain)); }
    }
    check(single_row_checks(device, artifact, adapter, domain, 0.0F, next),
          "one pass changes the rows it is asked for");
    if (!loop.halting) { return; }
    // A threshold at which the head lets tokens go on.
    const std::vector<float> thresholds{0.5F, 0.9F, 0.99F};
    check(std::any_of(thresholds.begin(), thresholds.end(),
                      [&](float threshold) {
                          return single_row_checks(device, artifact, adapter, domain, threshold, next);
                      }),
          "one pass changes rows beside the halting head");
    if (loop.halt_min_depth != 1) { return; }
    // Every token halted after the first pass: a row of one pass is a halted one, alone and in a
    // step of both kinds that leaves the core early.
    const Loaded m = load(device, artifact, adapter,
                          {.passes         = 3,
                           .cd_omega       = 0.3F,
                           .halt_threshold = 1e-30F,
                           .early_exit     = true,
                           .scope          = LoopScope::Thinking});
    auto options             = executor_options(m, artifact);
    options.loop_early_exit  = true;
    options.loop_single_rows = true;
    ds::Executor executor(*m.model, device, options);
    executor.warm_up();
    std::vector<std::vector<Logits>> runs;
    for (const std::uint8_t flag : {std::uint8_t{0}, std::uint8_t{1}}) {
        (void)generate(executor, 0, kText, 0, domain);
        auto& out = runs.emplace_back();
        for (const std::int32_t token : next) {
            const std::uint32_t s = 0;
            executor.decode({&s, 1}, {&token, 1}, {&flag, 1});
            out.push_back(read(executor, 1)[0]);
        }
    }
    check(runs[0] == runs[1], "a row of one pass is a row the head halts after the first");
    const std::uint32_t pair[2] = {0, 1};
    const std::uint8_t flags[2] = {1, 0};
    for (const std::uint32_t s : pair) { (void)generate(executor, s, kText, 0, domain); }
    bool same       = true;
    const auto left = executor.loop_exits().second;
    for (std::size_t i = 0; i < next.size(); ++i) {
        const std::int32_t both[2] = {next[i], next[i]};
        executor.decode(pair, both, flags);
        const auto got = read(executor, 2);
        same           = same && got[0] == runs[0][i] && got[1] == runs[0][i];
    }
    check(same && executor.loop_exits().second - left == next.size(),
          "a step of both kinds leaves early with the rows of its steps alone");
}

void executor_checks(DeviceContext& device, const char* artifact, const char* adapter) {
    const auto prompt = tokens(700, 11);
    std::vector<Logits> base;
    std::int32_t domain = 0;
    ds::LoopConfig loop;
    {
        const Loaded m = load(device, artifact, nullptr);
        domain         = std::int32_t(m.model->resources().public_token_count);
        ds::Executor executor(*m.model, device, executor_options(m, artifact));
        executor.warm_up();
        base = generate(executor, 0, prompt, 6, domain);
    }
    {
        const Loaded m = load(device, artifact, adapter, {.passes = 1});
        loop           = *m.model->config().loop;
        ds::Executor executor(*m.model, device, executor_options(m, artifact));
        executor.warm_up();
        check(generate(executor, 0, prompt, 6, domain) == base, "one pass is the base model");
    }
    if (loop.halting) { halting_checks(device, artifact, adapter, loop, domain); }
    scope_checks(device, artifact, adapter, loop, domain);
    if (const char* zero = env("NINFER_DEEPSEEK_LOOP_ZERO")) {
        for (const std::uint32_t passes : {2U, 3U}) {
            const Loaded m = load(device, artifact, zero, {.passes = passes, .cd_omega = 0.3F});
            ds::Executor executor(*m.model, device, executor_options(m, artifact));
            executor.warm_up();
            check(generate(executor, 0, prompt, 6, domain) == base,
                  "a zero adapter at " + std::to_string(passes) + " passes is the base model");
        }
    }
    // One model and one executor at a time: an executor's expert cache takes the memory left.
    std::vector<Logits> graphs;
    std::vector<Logits> off;
    {
        const Loaded looped = load(device, artifact, adapter, {.passes = 2, .cd_omega = 0.3F});
        auto options        = executor_options(looped, artifact);
        {
            ds::Executor executor(*looped.model, device, options);
            executor.warm_up();
            graphs = generate(executor, 0, prompt, 6, domain);
            check(graphs != base, "two passes change the logits");
            // A snapshot after the prompt resumes every pass's window latents.
            executor.reset(0);
            (void)generate(executor, 0, prompt, 0, domain);
            ds::SequenceSnapshot snapshot;
            executor.snapshot(0, snapshot);
            std::vector<std::int32_t> next;
            std::vector<Logits> first;
            Logits row = read(executor, 1)[0];
            for (int i = 0; i < 4; ++i) {
                const std::uint32_t s = 0;
                next.push_back(argmax(row, domain));
                executor.decode({&s, 1}, {&next.back(), 1});
                row = read(executor, 1)[0];
                first.push_back(row);
            }
            // A sequence beside it writes other rings in between.
            (void)generate(executor, 1, tokens(300, 5), 2, domain);
            executor.restore(0, snapshot);
            std::vector<Logits> again;
            for (const std::int32_t t : next) {
                const std::uint32_t s = 0;
                executor.decode({&s, 1}, {&t, 1});
                again.push_back(read(executor, 1)[0]);
            }
            check(again == first, "a restored snapshot resumes every pass");
            // A verification of the same tokens: its rows are the decode steps'.
            executor.restore(0, snapshot);
            const std::uint32_t s = 0;
            executor.verify({&s, 1}, next);
            const auto rows = read(executor, std::uint32_t(next.size()));
            check(rows == first, "a verification's rows are its decode steps'");
            const std::uint32_t kept = std::uint32_t(next.size());
            executor.commit({&s, 1}, {&kept, 1});
            // LoopCD off for this sequence, compared below with the adapter without it.
            executor.set_loop_cd(0, false);
            check(executor.loop_cd_off(0), "the sequence records LoopCD off");
            off = generate(executor, 0, prompt, 6, domain);
            check(off != graphs, "LoopCD changes the logits");
        }
        {
            options.cuda_graphs = false;
            ds::Executor executor(*looped.model, device, options);
            executor.warm_up();
            check(generate(executor, 0, prompt, 6, domain) == graphs,
                  "the passes run the same without CUDA Graphs");
        }
        // A prompt longer than the decoder visits reach: the exact tail runs only their rows.
        const auto longer = tokens(5200, 23);
        std::vector<Logits> want;
        {
            ds::Executor full(*looped.model, device, executor_options(looped, artifact));
            full.warm_up();
            want = generate(full, 0, longer, 3, domain);
        }
        auto tail         = executor_options(looped, artifact);
        tail.prefill_tail = PrefillTail::Exact;
        ds::Executor exact(*looped.model, device, tail);
        exact.warm_up();
        std::cout << "exact tail rows " << exact.exact_tail_rows() << " of " << longer.size()
                  << '\n';
        check(exact.exact_tail_rows() < longer.size(), "the prompt is longer than the tail");
        check(generate(exact, 0, longer, 3, domain) == want,
              "the exact prefill tail gives the full prompt's state");
    }
    const Loaded plain = load(device, artifact, adapter, {.passes = 2, .cd_omega = 0.0F});
    ds::Executor without(*plain.model, device, executor_options(plain, artifact));
    without.warm_up();
    check(off == generate(without, 0, prompt, 6, domain),
          "a sequence with LoopCD off runs as the adapter without it");
}

// The public Engine: a prompt with thinking off runs without LoopCD, alone and after a state that
// ran with it in the context cache; with thinking on it takes LoopCD.
EngineOptions engine_options(const char* artifact, const char* adapter, std::uint32_t passes,
                             float omega) {
    EngineOptions o;
    o.artifact_path = artifact;
    o.max_context   = 8192;
    const char* residency = env("NINFER_DEEPSEEK_EXPERTS");
    o.expert_residency    = residency != nullptr && std::string(residency) == "host"
                                ? ExpertResidency::Host
                                : ExpertResidency::Disk;
    if (const char* table = env("NINFER_DEEPSEEK_ENGRAM_TABLE")) { o.ngram_table.path = table; }
    o.loop_depth.adapter  = adapter;
    o.loop_depth.passes   = passes;
    o.loop_depth.cd_omega = omega;
    return o;
}

bool same_logprobs(const GenerationResult& a, const GenerationResult& b) {
    if (a.generated_token_ids != b.generated_token_ids ||
        a.content_logprobs.size() != b.content_logprobs.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.content_logprobs.size(); ++i) {
        const auto &x = a.content_logprobs[i], &y = b.content_logprobs[i];
        if (x.id != y.id || x.logprob != y.logprob || x.top_ids != y.top_ids ||
            x.top_values != y.top_values) {
            return false;
        }
    }
    return true;
}

PromptInput chat(bool thinking) {
    PromptInput input;
    input.messages.push_back(ChatMessage{
        .role  = ChatRole::User,
        .parts = {MessagePart{.kind = MessagePartKind::Text,
                              .text = "Name three prime numbers above 50, and say why each is prime."}}});
    input.options.enable_thinking = thinking;
    return input;
}

void engine_checks(const char* artifact, const char* adapter) {
    RequestOptions r;
    r.execution.requested_output_tokens = 24;
    r.execution.sampling.temperature    = 0.0F;
    r.execution.allow_prefix_reuse      = false;
    r.execution.logprobs                = true;
    r.stop.include_model_defaults       = false;
    const auto run = [&](const EngineOptions& o, bool thinking) {
        Engine engine(o);
        return engine.generate(engine.prepare(chat(thinking)), r);
    };
    const auto contrasted   = engine_options(artifact, adapter, 2, 0.3F);
    const auto uncontrasted = engine_options(artifact, adapter, 2, 0.0F);
    check(same_logprobs(run(contrasted, false), run(uncontrasted, false)),
          "a prompt with thinking off runs without LoopCD");
    // The content's logprobs leave the reasoning out, so the prompt's own tell the runs apart.
    const auto scored = [&](EngineOptions o) {
        o.prompt_logprobs                 = true;
        auto scoring                      = r;
        scoring.execution.prompt_logprobs = true;
        Engine engine(o);
        std::vector<GenerationResult> out;
        for (const bool thinking : {false, true}) {
            out.push_back(engine.generate(engine.prepare(chat(thinking)), scoring));
        }
        return out;
    };
    const auto same_prompt = [](const GenerationResult& a, const GenerationResult& b) {
        const auto &x = a.prompt_logprobs, &y = b.prompt_logprobs;
        // The first token's record has no logprob (NaN).
        return x.size() > 1 && x.size() == y.size() &&
               std::equal(x.begin() + 1, x.end(), y.begin() + 1,
                          [](const TokenLogprob& p, const TokenLogprob& q) {
                              return p.id == q.id && p.logprob == q.logprob;
                          });
    };
    const auto with = scored(contrasted), without = scored(uncontrasted);
    check(same_prompt(with[0], without[0]), "a scored prompt with thinking off runs without LoopCD");
    check(!same_prompt(with[1], without[1]), "a prompt with thinking on takes LoopCD");
    // Thinking off answers in one pass a token, beside a request that reasons as alone.
    std::vector<std::vector<GenerationResult>> scopes;
    for (const LoopScope scope : {LoopScope::All, LoopScope::Thinking}) {
        auto scoped             = contrasted;
        scoped.loop_depth.scope = scope;
        scoped.max_concurrency  = 2;
        Engine engine(scoped);
        auto& alone = scopes.emplace_back();
        std::vector<GenerationResult> together(2);
        for (const bool thinking : {false, true}) {
            alone.push_back(engine.generate(engine.prepare(chat(thinking)), r));
        }
        // The answer joins once the reasoning decodes: prompts of one pass round otherwise.
        const auto rounds = engine.runtime_stats().decode_rounds;
        std::thread reasoning(
            [&] { together[1] = engine.generate(engine.prepare(chat(true)), r); });
        while (engine.runtime_stats().decode_rounds == rounds) { std::this_thread::yield(); }
        together[0] = engine.generate(engine.prepare(chat(false)), r);
        reasoning.join();
        const std::string name = scope == LoopScope::All ? "all" : "thinking";
        for (const std::size_t i : {0, 1}) {
            check(same_logprobs(together[i], alone[i]),
                  std::string(i == 0 ? "an answer beside a reasoning" : "a reasoning beside an answer") +
                      " runs as alone with --loop-scope " + name);
        }
    }
    check(same_logprobs(scopes[0][1], scopes[1][1]),
          "a reasoning takes every pass with --loop-scope thinking");
    check(!same_logprobs(scopes[0][0], scopes[1][0]),
          "an answer takes one pass with --loop-scope thinking");
    auto cached                        = contrasted;
    cached.context_cache.enabled       = true;
    cached.max_concurrency             = 1;
    auto reuse                         = r;
    reuse.execution.allow_prefix_reuse = true;
    GenerationResult alone;
    {
        Engine engine(cached);
        alone = engine.generate(engine.prepare(chat(false)), reuse);
    }
    Engine engine(cached);
    (void)engine.generate(engine.prepare(chat(true)), reuse);
    const auto after = engine.generate(engine.prepare(chat(false)), reuse);
    check(after.reused_prompt_tokens == 0, "a LoopCD state serves no prompt with thinking off");
    check(same_logprobs(after, alone), "the prompt with thinking off runs as alone");
    const auto again = engine.generate(engine.prepare(chat(false)), reuse);
    check(again.reused_prompt_tokens > 0,
          "a prompt with thinking off resumes from one with thinking off");
}

} // namespace

int main() {
    std::cout << std::unitbuf;
    const char* artifact = env("NINFER_DEEPSEEK_ARTIFACT");
    const char* adapter  = env("NINFER_DEEPSEEK_LOOP_ADAPTER");
    if (artifact == nullptr || adapter == nullptr) {
        std::cout << "SKIP DeepSeek loop adapter: NINFER_DEEPSEEK_ARTIFACT or "
                     "NINFER_DEEPSEEK_LOOP_ADAPTER unset\n";
        return 77;
    }
    {
        DeviceContext device(0);
        device.bind_to_current_thread();
        executor_checks(device, artifact, adapter);
    }
    engine_checks(artifact, adapter);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " DeepSeek loop adapter\n";
    return failures == 0 ? 0 : 1;
}
