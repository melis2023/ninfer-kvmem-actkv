#include "guarded_main.h"
#include "ninfer/engine.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Without --spec an Engine that serves one request drafts with what its artifact carries, on a real
// model through the public Engine: a Qwen3.5-core model with its DFlash2 drafter or MTP block,
// DeepSeek-V4.1 with its DSpark drafter. The drafts run, the configuration options() reports writes
// the same greedy tokens when a command line names it. An Engine of two to eight requests drafts with a
// Qwen3.5-core model's MTP block, and one of two with DeepSeek-V4.1's drafter and host or disk experts,
// whose drafted rounds write the tokens of decoding without drafts; others run without drafts. Where the
// drafts leave a window too little memory, the Engine loads again with a smaller drafter or without drafts.
//   NINFER_AUTO_SPEC_ARTIFACT     the artifact (skipped without one)
//   NINFER_AUTO_SPEC_NGRAM_TABLE  off: DeepSeek-V4.1 without its Engram table
//   NINFER_AUTO_SPEC_EXPERTS      host or disk: the routed experts' residency (device by default)
//   NINFER_AUTO_SPEC_EXPECT       none: this configuration runs without drafts
//   NINFER_AUTO_SPEC_FIT_CONTEXT  a --max-context window that fits the device without the drafts
//                                 but not beside them: that Engine starts without drafts
//   NINFER_AUTO_SPEC_MTP_CONTEXT  a window that fits beside the MTP block but not beside DFlash2:
//                                 that Engine drafts with the block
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

ninfer::EngineOptions engine_options(const char* artifact, std::uint32_t requests) {
    ninfer::EngineOptions options;
    options.artifact_path         = artifact;
    options.max_context           = 4096;
    options.max_concurrency       = requests;
    options.kv_capacity           = ninfer::KvCapacityPolicy::explicit_capacity(4096 * requests);
    options.context_cache.enabled = false;
    options.ngram_table.disabled  = variable("NINFER_AUTO_SPEC_NGRAM_TABLE") == "off";
    if (const std::string_view experts = variable("NINFER_AUTO_SPEC_EXPERTS"); experts == "host") {
        options.expert_residency = ninfer::ExpertResidency::Host;
    } else if (experts == "disk") {
        options.expert_residency = ninfer::ExpertResidency::Disk;
    }
    return options;
}

ninfer::RequestOptions greedy(std::uint32_t outputs) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.stop.include_model_defaults       = false;
    return options;
}

// A prompt whose answer copies part of it, so that drafts survive.
constexpr std::string_view kPrompt =
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n"
    "    return a\n\nRepeat the function above exactly, then add a docstring.\n";
constexpr std::string_view kSecondPrompt =
    "Write the numbers from one to sixty in words, one a line, then the same list backwards.\n";

// The answers of the two prompts admitted together, whose prompts then share their passes in every
// Engine alike.
std::vector<ninfer::GenerationResult> pair_of_answers(const ninfer::EngineOptions& options,
                                                      std::uint32_t outputs) {
    ninfer::Engine engine(options);
    std::vector<ninfer::GenerationSubmission> pair;
    for (const std::string_view prompt : {kPrompt, kSecondPrompt}) {
        pair.push_back({.prompt = engine.prepare_tokens(engine.tokenize_text(prompt)),
                        .options = greedy(outputs)});
    }
    std::vector<ninfer::GenerationResult> out;
    for (ninfer::GenerationHandle& handle : engine.submit_group(std::move(pair))) {
        out.push_back(handle.wait());
    }
    return out;
}

int run() {
    const char* artifact = std::getenv("NINFER_AUTO_SPEC_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cerr << "SKIP: NINFER_AUTO_SPEC_ARTIFACT is not set\n";
        return 77;
    }
    constexpr std::uint32_t kOutputs = 96;
    if (variable("NINFER_AUTO_SPEC_EXPECT") == "none") {
        auto options                  = engine_options(artifact, 1);
        options.speculative.automatic = true;
        ninfer::Engine engine(options);
        check(engine.options().speculative.backend == ninfer::SpeculativeBackend::None,
              "one request without --spec runs without drafts here");
        const auto result =
            engine.generate(engine.prepare_tokens(engine.tokenize_text(kPrompt)), greedy(16));
        check(result.generated_token_ids.size() == 16, "the Engine without drafts generates");
        std::cout << "AUTO_SPEC failures=" << g_failures << '\n';
        return g_failures == 0 ? 0 : 1;
    }
    ninfer::SpeculativeOptions chosen;
    std::vector<ninfer::TokenId> automatic_tokens;
    {
        auto options                  = engine_options(artifact, 1);
        options.speculative.automatic = true;
        ninfer::Engine engine(options);
        chosen = engine.options().speculative;
        check(chosen.backend != ninfer::SpeculativeBackend::None,
              "one request without --spec drafts with the artifact's drafter");
        const auto result =
            engine.generate(engine.prepare_tokens(engine.tokenize_text(kPrompt)), greedy(kOutputs));
        automatic_tokens = result.generated_token_ids;
        check(result.speculative.backend == chosen.backend && result.speculative.rounds != 0 &&
                  result.speculative.accepted_tokens != 0,
              "the chosen drafter's rounds run and keep drafts");
        std::cout << "automatic: backend " << static_cast<int>(chosen.backend) << ", "
                  << chosen.draft_tokens << " drafts, copies " << chosen.ngram_draft_tokens
                  << ", rounds " << result.speculative.rounds << ", accepted "
                  << result.speculative.accepted_tokens << '\n';
    }
    {
        // The same configuration named on the command line writes the same tokens.
        auto options                  = engine_options(artifact, 1);
        options.speculative           = chosen;
        options.speculative.automatic = false;
        ninfer::Engine engine(options);
        const auto result =
            engine.generate(engine.prepare_tokens(engine.tokenize_text(kPrompt)), greedy(kOutputs));
        check(result.generated_token_ids == automatic_tokens,
              "the reported configuration, named, writes the automatic Engine's greedy tokens");
    }
    const bool core = chosen.backend == ninfer::SpeculativeBackend::DFlash2 ||
                      chosen.backend == ninfer::SpeculativeBackend::Mtp;
    {
        auto options                  = engine_options(artifact, 2);
        options.speculative.automatic = true;
        const bool drafts = chosen.backend == ninfer::SpeculativeBackend::DSpark &&
                            options.expert_residency != ninfer::ExpertResidency::Device;
        {
            ninfer::Engine engine(options);
            const ninfer::SpeculativeOptions& several = engine.options().speculative;
            if (core) {
                check(several.backend == ninfer::SpeculativeBackend::Mtp &&
                          several.draft_tokens == ninfer::SpeculativeOptions::kAutomaticDraftTokens &&
                          several.mtp_policy == ninfer::MtpDraftPolicy::Adaptive,
                      "two requests without --spec draft with the MTP block, one to three tokens");
                const auto result = engine.generate(
                    engine.prepare_tokens(engine.tokenize_text(kPrompt)), greedy(kOutputs));
                check(result.speculative.rounds != 0 && result.speculative.accepted_tokens != 0,
                      "a lone request of a server with two slots keeps drafts");
            } else {
                check((several.backend != ninfer::SpeculativeBackend::None) == drafts,
                      "two requests without --spec draft with DeepSeek-V4.1's host or disk experts "
                      "alone");
            }
        }
        if (drafts) {
            const auto drafted            = pair_of_answers(options, kOutputs);
            options.speculative           = {};
            options.speculative.automatic = false;
            const auto plain              = pair_of_answers(options, kOutputs);
            for (std::size_t i = 0; i < drafted.size(); ++i) {
                check(drafted[i].speculative.rounds != 0 &&
                          drafted[i].speculative.accepted_tokens != 0,
                      "both of two requests keep drafts");
                check(drafted[i].generated_token_ids == plain[i].generated_token_ids,
                      "the rounds of two requests write the tokens of decoding without drafts");
            }
        }
    }
    {
        auto options                  = engine_options(artifact, 9);
        options.speculative.automatic = true;
        ninfer::Engine engine(options);
        check(engine.options().speculative.backend == ninfer::SpeculativeBackend::None,
              "nine requests without --spec run without drafts");
    }
    if (const std::string_view fit = variable("NINFER_AUTO_SPEC_MTP_CONTEXT"); !fit.empty()) {
        auto options                  = engine_options(artifact, 1);
        options.max_context           = static_cast<std::uint32_t>(std::stoul(std::string(fit)));
        options.kv_capacity           = ninfer::KvCapacityPolicy::automatic();
        options.speculative.automatic = true;
        ninfer::Engine engine(options);
        const ninfer::SpeculativeOptions& chosen = engine.options().speculative;
        check(chosen.backend == ninfer::SpeculativeBackend::Mtp &&
                  chosen.draft_tokens == ninfer::SpeculativeOptions::kAutomaticDraftTokens,
              "a DFlash2 drafter that leaves the window too little memory gives way to MTP");
        const auto result =
            engine.generate(engine.prepare_tokens(engine.tokenize_text(kPrompt)), greedy(16));
        check(result.generated_token_ids.size() == 16 && result.speculative.rounds > 0,
              "the Engine with the MTP block drafts");
    }
    if (const std::string_view fit = variable("NINFER_AUTO_SPEC_FIT_CONTEXT"); !fit.empty()) {
        auto options                  = engine_options(artifact, 1);
        options.max_context           = static_cast<std::uint32_t>(std::stoul(std::string(fit)));
        options.kv_capacity           = ninfer::KvCapacityPolicy::automatic();
        options.speculative.automatic = true;
        ninfer::Engine engine(options);
        check(engine.options().speculative.backend == ninfer::SpeculativeBackend::None,
              "drafts that leave the window too little memory give way");
        const auto result =
            engine.generate(engine.prepare_tokens(engine.tokenize_text(kPrompt)), greedy(16));
        check(result.generated_token_ids.size() == 16, "the Engine without drafts generates");
    }
    std::cout << "AUTO_SPEC failures=" << g_failures << '\n';
    return g_failures == 0 ? 0 : 1;
}

} // namespace

NINFER_GUARDED_TEST_MAIN(run)
