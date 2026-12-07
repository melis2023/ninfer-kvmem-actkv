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
// state that ran with it in the context cache.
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

void executor_checks(DeviceContext& device, const char* artifact, const char* adapter) {
    const auto prompt = tokens(700, 11);
    std::vector<Logits> base;
    std::int32_t domain = 0;
    {
        const Loaded m = load(device, artifact, nullptr);
        domain         = std::int32_t(m.model->resources().public_token_count);
        ds::Executor executor(*m.model, device, executor_options(m, artifact));
        executor.warm_up();
        base = generate(executor, 0, prompt, 6, domain);
    }
    {
        const Loaded m = load(device, artifact, adapter, {.passes = 1});
        ds::Executor executor(*m.model, device, executor_options(m, artifact));
        executor.warm_up();
        check(generate(executor, 0, prompt, 6, domain) == base, "one pass is the base model");
    }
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
    check(!same_logprobs(run(contrasted, true), run(uncontrasted, true)),
          "a prompt with thinking on takes LoopCD");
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
