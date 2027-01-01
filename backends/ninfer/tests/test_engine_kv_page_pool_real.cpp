#include "guarded_main.h"
#include "ninfer/engine.h"
#include "product/tensor_split_options.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <numeric>
#include <optional>
#include <regex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// The shared KV page pool (--kv-page-budget) on a real model of a family with an Engine core of its
// own, through the public Engine:
//   1. startup refuses a budget below one whole sequence and names the MiB one needs;
//   2. four greedy requests submitted together give the same tokens with separate caches and with a
//      pool that holds every sequence's whole context: the same batches read the same values;
//   3. with a pool of one whole sequence, each request alone gives the tokens it gives alone with
//      separate caches, also the first again after the others took its pages back. The requests
//      alone have prompts of their own: a prompt the group left in a sequence would resume from
//      the group's shared pass, which rounds its own way in some families (DeepSeek-V4.1);
//   4. with that pool, eight requests at once all finish: they wait for pages in the queue, as long
//      as they need. How many tokens agree with the requests alone is printed (no criterion: the
//      batches differ).
//   NINFER_KV_POOL_ARTIFACT     the artifact (skipped without one)
//   NINFER_KV_POOL_CONTEXT      --max-context, 8192 by default
//   NINFER_KV_POOL_TOKENS       each reply's output limit, 96 by default
//   NINFER_KV_POOL_KV           a --kv-dtype name (the family's default without one)
//   NINFER_KV_POOL_FILL         sentences before each question, none by default: long prompts, as
//                               the sealed formats need (sk4v4, sk4v2, sk2v2)
//   NINFER_KV_POOL_SPEC         mtp | dflash2 | dspark: the artifact's drafter, none by default
//   NINFER_KV_POOL_DRAFTS       its drafts a round, 4 by default
//   NINFER_KV_POOL_BATCH_DRAFTS  the most of them in a round of several requests
//                               (--batch-draft-tokens). Muse Glimmer needs 0: it divides such a round
//                               by measured times, so the replies of a group differ between two runs
//                               with separate caches too. The requests alone draft as before.
//   NINFER_KV_POOL_EXPERTS      host | disk: where the routed experts stay
//   NINFER_KV_POOL_TENSOR_SPLIT  --tensor-split weights for visible devices starting at zero
//   NINFER_KV_POOL_NGRAM_TABLE  a table artifact, or off: without the table
namespace {

int g_failures = 0;

void check(bool condition, std::string_view what) {
    if (condition) { return; }
    std::cerr << "FAIL: " << what << '\n';
    ++g_failures;
}

std::string_view variable(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? std::string_view(value) : std::string_view{};
}

std::uint32_t number(const char* name, std::uint32_t fallback) {
    const auto text = variable(name);
    return text.empty() ? fallback : static_cast<std::uint32_t>(std::stoul(std::string(text)));
}

ninfer::KvCacheStorage kv_named(std::string_view name) {
    static const std::pair<const char*, ninfer::KvCacheStorage> kNames[] = {
        {"bf16", ninfer::KvCacheStorage::BFloat16},
        {"fp16", ninfer::KvCacheStorage::Float16},
        {"int8", ninfer::KvCacheStorage::Int8Group64},
        {"fp8", ninfer::KvCacheStorage::Fp8E4M3Row256},
        {"mxfp8", ninfer::KvCacheStorage::Mxfp8},
        {"rk8v4", ninfer::KvCacheStorage::RotatedInt8KeyInt4ValueGroup64},
        {"k8v4", ninfer::KvCacheStorage::Fp8KeyNvfp4Value},
        {"nvfp4", ninfer::KvCacheStorage::Nvfp4Group16},
        {"rk4v4", ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value},
        {"rk4v4-e8", ninfer::KvCacheStorage::RotatedInt4KeyInt4ValueE8},
        {"rk2v4-e8", ninfer::KvCacheStorage::RotatedE8RootKeyInt4Value},
        {"sk4v4", ninfer::KvCacheStorage::SealedK4V4},
        {"sk4v2", ninfer::KvCacheStorage::SealedK4V2},
        {"sk2v2", ninfer::KvCacheStorage::SealedK2V2},
    };
    for (const auto& [known, storage] : kNames) {
        if (name == known) { return storage; }
    }
    throw std::invalid_argument("NINFER_KV_POOL_KV: unknown --kv-dtype " + std::string(name));
}

ninfer::SpeculativeBackend drafter_named(std::string_view name) {
    if (name == "mtp") { return ninfer::SpeculativeBackend::Mtp; }
    if (name == "dflash2") { return ninfer::SpeculativeBackend::DFlash2; }
    if (name == "dspark") { return ninfer::SpeculativeBackend::DSpark; }
    throw std::invalid_argument("NINFER_KV_POOL_SPEC: unknown drafter " + std::string(name));
}

ninfer::EngineOptions engine_options(const char* artifact, std::uint32_t concurrency,
                                     std::uint32_t context, std::uint32_t budget_mib) {
    ninfer::EngineOptions options;
    options.artifact_path         = artifact;
    options.max_context           = context;
    options.max_concurrency       = concurrency;
    options.max_pending_requests  = 2 * concurrency;
    // A request waits for pages as long as the requests before it run (host or disk experts).
    options.pending_timeout_ms = 30 * 60 * 1000;
    options.context_cache.enabled = true;
    options.speculative.automatic = false;
    options.kv_page_budget_mib    = budget_mib;
    // The Engines compared run the same kernels: routes measured at startup can differ.
    options.device_profile = "off";
    if (const auto drafter = variable("NINFER_KV_POOL_SPEC"); !drafter.empty()) {
        options.speculative.backend      = drafter_named(drafter);
        options.speculative.draft_tokens = number("NINFER_KV_POOL_DRAFTS", 4);
        if (!variable("NINFER_KV_POOL_BATCH_DRAFTS").empty()) {
            options.speculative.batch_draft_tokens = {number("NINFER_KV_POOL_BATCH_DRAFTS", 0)};
        }
    }
    // Without NINFER_KV_POOL_KV the family's own default, as without --kv-dtype.
    options.kv_cache_automatic = true;
    if (const auto kv = variable("NINFER_KV_POOL_KV"); !kv.empty()) {
        options.kv_cache           = kv_named(kv);
        options.kv_cache_automatic = false;
    }
    if (const auto table = variable("NINFER_KV_POOL_NGRAM_TABLE"); table == "off") {
        options.ngram_table.disabled = true;
    } else if (!table.empty()) {
        options.ngram_table.path = std::string(table);
    }
    if (const auto experts = variable("NINFER_KV_POOL_EXPERTS"); !experts.empty()) {
        options.expert_residency =
            experts == "disk" ? ninfer::ExpertResidency::Disk : ninfer::ExpertResidency::Host;
    }
    if (const auto split = variable("NINFER_KV_POOL_TENSOR_SPLIT"); !split.empty()) {
        options.tensor_parallel = true;
        options.tensor_split    = ninfer::product::parse_tensor_split(split);
        options.devices.resize(options.tensor_split.size());
        std::iota(options.devices.begin(), options.devices.end(), 0);
    }
    return options;
}

ninfer::PromptInput conversation(const std::string& question) {
    // Numbers of each question's own: a prompt that began like another would resume from its pass.
    std::uint32_t keys = 2'166'136'261U;
    for (const char c : question) { keys = (keys ^ static_cast<unsigned char>(c)) * 16'777'619U; }
    std::string text;
    for (std::uint32_t i = 0; i < number("NINFER_KV_POOL_FILL", 0); ++i) {
        text += "Crate " + std::to_string(i) + " holds " +
                std::to_string((keys + i * 37U) % 9973U) +
                " brass keys and stands beside the north door. ";
    }
    text += question;
    ninfer::PromptInput input;
    input.messages.push_back(ninfer::ChatMessage{
        .role  = ninfer::ChatRole::User,
        .parts = {ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text,
                                      .text = std::move(text)}}});
    input.options.enable_thinking = false;
    return input;
}

// The group's prompts (step 2), and those of the requests alone (steps 3 and 4).
const std::vector<std::string> kGroupPrompts = {
    "Describe how a beekeeper moves a hive to a new field at night.",
    "Write a short story about a ferry pilot who finds a letter in a bottle.",
    "Explain how a rainbow forms to a ten-year-old, with a garden hose experiment.",
    "List the steps to brew tea in a clay pot, and say what goes wrong at each step.",
};

const std::vector<std::string> kPrompts = {
    "Describe how a lighthouse keeper repairs an old clock, step by step.",
    "Write a short story about a cartographer who maps a city that keeps changing.",
    "Explain why the sky is blue to a ten-year-old, with an experiment they can do.",
    "List the steps to bake sourdough bread, and say what goes wrong at each step.",
};

ninfer::RequestOptions request(std::uint32_t tokens) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = tokens;
    options.execution.sampling.temperature    = 0.0F;
    return options;
}

using Tokens = std::vector<ninfer::TokenId>;

std::vector<Tokens> together(ninfer::Engine& engine, const std::vector<std::string>& prompts,
                             std::uint32_t tokens) {
    std::vector<ninfer::GenerationSubmission> submissions;
    for (const std::string& prompt : prompts) {
        submissions.push_back(ninfer::GenerationSubmission{
            .prompt = engine.prepare(conversation(prompt)), .options = request(tokens)});
    }
    auto handles = engine.submit_group(std::move(submissions));
    std::vector<Tokens> out;
    for (auto& handle : handles) { out.push_back(handle.wait().generated_token_ids); }
    return out;
}

Tokens alone(ninfer::Engine& engine, const std::string& prompt, std::uint32_t tokens) {
    return engine.submit(engine.prepare(conversation(prompt)), request(tokens))
        .wait()
        .generated_token_ids;
}

std::size_t common_prefix(const Tokens& a, const Tokens& b) {
    std::size_t same = 0;
    while (same < a.size() && same < b.size() && a[same] == b[same]) { ++same; }
    return same;
}

// The MiB one whole sequence needs, from the refusal of a budget of one page.
std::optional<std::uint32_t> one_sequence_mib(const char* artifact, std::uint32_t context) {
    try {
        ninfer::Engine engine(engine_options(artifact, 4, context, 2));
        std::cerr << "FAIL: a budget of 2 MiB started\n";
        ++g_failures;
        return std::nullopt;
    } catch (const std::exception& error) {
        const std::string what = error.what();
        std::cout << "refusal at " << context << " positions: " << what << '\n';
        check(what.find("--kv-page-budget") != std::string::npos,
              "the refusal names --kv-page-budget");
        static const std::regex kNeeds(R"((?:needs|at least) (\d+) MiB)");
        std::smatch match;
        if (std::regex_search(what, match, kNeeds)) {
            return static_cast<std::uint32_t>(std::stoul(match[1].str()));
        }
        std::cerr << "FAIL: the refusal names no MiB\n";
        ++g_failures;
        return std::nullopt;
    }
}

void report(const ninfer::Engine& engine, std::string_view what) {
    const auto memory = engine.memory_summary();
    std::cout << what << ": KV capacity " << memory.kv_capacity << " positions, "
              << memory.kv_capacity_page_groups << " pages\n";
}

int run() {
    const char* artifact = std::getenv("NINFER_KV_POOL_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cerr << "SKIP: NINFER_KV_POOL_ARTIFACT is not set\n";
        return 77;
    }
    const std::uint32_t context = number("NINFER_KV_POOL_CONTEXT", 8192);
    const std::uint32_t tokens  = number("NINFER_KV_POOL_TOKENS", 96);

    // 1. The refusal, and the MiB of one whole sequence.
    const auto one = one_sequence_mib(artifact, context);
    if (!one) { return 1; }
    std::cout << "one sequence of " << context << " positions: " << *one << " MiB\n";

    // 2 and 3 with separate caches.
    std::vector<Tokens> group, single;
    Tokens again;
    {
        ninfer::Engine engine(engine_options(artifact, 4, context, 0));
        report(engine, "separate caches");
        group = together(engine, kGroupPrompts, tokens);
        for (const std::string& prompt : kPrompts) { single.push_back(alone(engine, prompt, tokens)); }
        again = alone(engine, kPrompts[0], tokens);
    }
    for (std::size_t i = 0; i < group.size(); ++i) {
        check(!group[i].empty(), "a reply with separate caches is empty");
    }

    // 2. A pool of every sequence's whole context.
    {
        ninfer::Engine engine(engine_options(artifact, 4, context, 4 * *one + 64));
        report(engine, "pool of four sequences");
        const auto pooled = together(engine, kGroupPrompts, tokens);
        for (std::size_t i = 0; i < pooled.size(); ++i) {
            const std::size_t same = common_prefix(pooled[i], group[i]);
            std::cout << "together " << i << ": " << same << " of " << group[i].size()
                      << " tokens as with separate caches\n";
            check(pooled[i] == group[i], "a pooled request together differs from separate caches");
        }
    }

    // 3 and 4. A pool of one whole sequence.
    {
        ninfer::Engine engine(engine_options(artifact, 4, context, *one));
        report(engine, "pool of one sequence");
        for (std::size_t i = 0; i < kPrompts.size(); ++i) {
            const Tokens tokens_alone = alone(engine, kPrompts[i], tokens);
            std::cout << "alone " << i << ": " << common_prefix(tokens_alone, single[i]) << " of "
                      << single[i].size() << " tokens as with separate caches\n";
            check(tokens_alone == single[i], "a request alone in the pool differs from separate caches");
        }
        const Tokens repeated = alone(engine, kPrompts[0], tokens);
        std::cout << "again 0: " << common_prefix(repeated, again) << " of " << again.size()
                  << " tokens as with separate caches\n";
        check(repeated == again, "the first request again differs from separate caches");

        std::vector<std::string> eight = kPrompts;
        eight.insert(eight.end(), kPrompts.begin(), kPrompts.end());
        const auto start = std::chrono::steady_clock::now();
        const auto burst = together(engine, eight, tokens);
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::size_t agree = 0, total = 0;
        for (std::size_t i = 0; i < burst.size(); ++i) {
            check(!burst[i].empty(), "a request of the burst is empty");
            agree += common_prefix(burst[i], single[i % single.size()]);
            total += single[i % single.size()].size();
        }
        std::cout << "eight at once: finished in " << seconds << " s, " << agree << " of " << total
                  << " tokens as alone\n";
    }

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "kv page pool: all passed\n";
    return 0;
}

} // namespace

NINFER_GUARDED_TEST_MAIN(run)
