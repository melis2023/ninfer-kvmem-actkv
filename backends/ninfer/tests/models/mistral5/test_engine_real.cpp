// Mistral 5 Nano through the public Engine on a real artifact (skipped without one):
//   NINFER_MISTRAL5_ARTIFACT    a .ninfer of the family
//   NINFER_MISTRAL5_PLACEMENTS  the routed experts' places to compare, comma separated: device,
//                               host, disk (host,disk by default; device needs about 53 GiB)
//   NINFER_MISTRAL5_IMAGE       optional, an image file: the vision checks run with it
//   NINFER_MISTRAL5_LORA        optional, a LoRA adapter of the artifact (llama.cpp GGUF): the
//                               LoRA checks run with it
// Placements: greedy tokens of a 2,600-token prompt and of a group of four short prompts are the
// same bit for bit with every place of the experts, an automatic cache and none
// (--expert-cache-mib 0, which keeps the two whole-layer banks only); experts off the device
// deliver bytes, and a request group decodes several rows a round.
// Drafting: MTP rounds run, automatic drafting chooses MTP with a context lookup beside it, and
// Gumbel sampling (--gumbel-sampling) with MTP gives the same tokens for the same seed. With host
// experts among the placements, automatic drafting also chooses MTP for two requests at once,
// whose rounds run, and no drafts for four.
// Thinking budget: a reached budget closes the reasoning the model opened with the guidance and
// [/THINK], and the model answers after it.
// Vision: an image prompt gets a reply (reasoning or an answer), with the same greedy tokens with the
// tower resident and streamed from pinned memory, and again from the prepared-image cache.
// LoRA: at scale 0 and with `lora: []` a request gives the tokens and log probabilities of an
// Engine without the adapter, bit for bit, and at scale 1 others; one prompt at alternating scales
// resumes only from states computed at its own scale (none at a scale's first request, most of the
// prompt at a repeat); two requests at scales 1 and 0 decoded together each give their reply alone.

#include "ninfer/engine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace ninfer;

namespace {

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

// <s> and deterministic ordinary token ids (Tekken's first 1000 ids are its control tokens).
std::vector<TokenId> raw_prompt(std::size_t n, std::uint32_t seed) {
    std::vector<TokenId> out{1};
    std::uint32_t state = seed;
    while (out.size() < n) {
        state = state * 1664525u + 1013904223u;
        out.push_back(TokenId(1000 + (state >> 8) % 60000));
    }
    return out;
}

PromptInput chat(std::string text, bool thinking, const std::vector<std::uint8_t>* image = nullptr) {
    PromptInput input;
    ChatMessage user;
    user.role = ChatRole::User;
    if (image != nullptr) {
        MessagePart part;
        part.kind        = MessagePartKind::Media;
        part.media.kind  = MediaKind::Image;
        part.media.bytes = *image;
        user.parts.push_back(std::move(part));
    }
    MessagePart part;
    part.kind = MessagePartKind::Text;
    part.text = std::move(text);
    user.parts.push_back(std::move(part));
    input.messages.push_back(std::move(user));
    input.options.continuation    = PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = thinking;
    return input;
}

RequestOptions greedy(std::uint32_t tokens, bool raw) {
    RequestOptions request;
    request.execution.requested_output_tokens  = tokens;
    request.execution.sampling.temperature     = 0.0F;
    request.execution.allow_prefix_reuse       = false;
    request.stop.include_model_defaults        = !raw;
    request.output.raw                         = raw;
    return request;
}

EngineOptions base(const char* artifact, ExpertResidency place, std::uint32_t concurrency) {
    EngineOptions options;
    options.artifact_path         = artifact;
    options.max_context           = 8192;
    options.max_concurrency       = concurrency;
    options.expert_residency      = place;
    options.context_cache.enabled = false;
    options.speculative.automatic = false;
    return options;
}

std::string_view place_name(ExpertResidency place) {
    return place == ExpertResidency::Device ? "device" : place == ExpertResidency::Host ? "host" : "disk";
}

std::vector<ExpertResidency> placements() {
    const char* list = std::getenv("NINFER_MISTRAL5_PLACEMENTS");
    std::stringstream in(list ? list : "host,disk");
    std::vector<ExpertResidency> out;
    for (std::string name; std::getline(in, name, ',');) {
        if (name == "device") {
            out.push_back(ExpertResidency::Device);
        } else if (name == "host") {
            out.push_back(ExpertResidency::Host);
        } else if (name == "disk") {
            out.push_back(ExpertResidency::Disk);
        } else {
            throw std::invalid_argument("NINFER_MISTRAL5_PLACEMENTS: device, host or disk");
        }
    }
    return out;
}

std::string tokens_text(const std::vector<TokenId>& tokens) {
    std::string out;
    for (const TokenId token : tokens) { out += std::to_string(token) + ' '; }
    return out;
}

// One placement's greedy tokens: a long prompt alone, then a group of four short ones.
std::vector<std::vector<TokenId>> placement_run(const char* artifact, ExpertResidency place,
                                                std::optional<std::uint64_t> cache,
                                                const std::string& name) {
    EngineOptions options      = base(artifact, place, 4);
    options.expert_cache_bytes = cache;
    Engine engine(options);
    const RequestOptions request = greedy(16, true);
    std::vector<std::vector<TokenId>> out;
    const auto record = [&](GenerationResult result) {
        expect(result.generated_token_ids.size() == 16 &&
                   result.finish_reason == FinishReason::OutputLimit,
               name + ": a request completes its 16 tokens");
        out.push_back(std::move(result.generated_token_ids));
    };
    record(engine.generate(engine.prepare_tokens(raw_prompt(2600, 7), false), request));
    std::vector<GenerationSubmission> group;
    for (std::uint32_t row = 0; row < 4; ++row) {
        group.push_back({.prompt  = engine.prepare_tokens(raw_prompt(17 + row, 11 + row), false),
                         .options = request});
    }
    for (auto& handle : engine.submit_group(std::move(group))) { record(handle.wait()); }
    const auto stats  = engine.runtime_stats();
    const auto memory = engine.memory_summary();
    std::cout << nlohmann::json{{"kind", "placement"},
                                {"scenario", name},
                                {"transferred_bytes", stats.experts.transferred_bytes},
                                {"routes", stats.experts.routes},
                                {"hits", stats.experts.hits},
                                {"expert_cache_bytes", memory.expert_cache_bytes},
                                {"decode_rounds", stats.decode_rounds},
                                {"decode_row_rounds", stats.decode_row_rounds}}
                     .dump()
              << std::endl;
    expect(stats.decode_row_rounds > stats.decode_rounds,
           name + ": the group decodes several rows a round");
    expect(place == ExpertResidency::Device || stats.experts.transferred_bytes > 0,
           name + ": experts off the device deliver bytes");
    expect(cache != std::uint64_t{0} || memory.expert_cache_bytes == 0,
           name + ": --expert-cache-mib 0 keeps no expert cache");
    expect(!engine.has_failed(), name + ": the Engine has not failed");
    return out;
}

void check_placements(const char* artifact) {
    std::optional<std::vector<std::vector<TokenId>>> reference;
    std::string reference_name;
    for (const ExpertResidency place : placements()) {
        std::vector<std::optional<std::uint64_t>> caches{std::nullopt};
        if (place != ExpertResidency::Device) { caches.push_back(0); }
        for (const auto cache : caches) {
            const std::string name =
                std::string(place_name(place)) + (cache ? " without an expert cache" : "");
            const auto tokens = placement_run(artifact, place, cache, name);
            if (!reference) {
                reference      = tokens;
                reference_name = name;
                continue;
            }
            for (std::size_t i = 0; i < tokens.size() && i < reference->size(); ++i) {
                expect(tokens[i] == (*reference)[i],
                       name + ": request " + std::to_string(i) + " gives the tokens of " +
                           reference_name + ": " + tokens_text(tokens[i]) + "against " +
                           tokens_text((*reference)[i]));
            }
        }
    }
}

void check_drafting(const char* artifact, ExpertResidency place) {
    const PromptInput prompt =
        chat("Write a Python function that returns the n-th Fibonacci number, with a docstring.",
             false);
    std::vector<TokenId> plain;
    {
        Engine engine(base(artifact, place, 1));
        plain = engine.generate(engine.prepare(prompt), greedy(96, false)).generated_token_ids;
    }
    EngineOptions options            = base(artifact, place, 1);
    options.speculative.backend      = SpeculativeBackend::Mtp;
    options.speculative.draft_tokens = 2;
    {
        Engine engine(options);
        const auto result = engine.generate(engine.prepare(prompt), greedy(96, false));
        std::cout << nlohmann::json{{"kind", "mtp"},
                                    {"rounds", result.speculative.rounds},
                                    {"drafted", result.speculative.drafted_tokens},
                                    {"accepted", result.speculative.accepted_tokens},
                                    {"same_as_plain", result.generated_token_ids == plain}}
                         .dump()
                  << std::endl;
        expect(result.speculative.enabled && result.speculative.rounds > 0,
               "greedy MTP runs drafted rounds");
    }
    {
        EngineOptions automatic         = base(artifact, place, 1);
        automatic.speculative.automatic = true;
        Engine engine(automatic);
        const SpeculativeOptions& chosen = engine.options().speculative;
        expect(chosen.backend == SpeculativeBackend::Mtp &&
                   chosen.draft_tokens == SpeculativeOptions::kAutomaticNanoDraftTokens &&
                   chosen.lookup_ngram == SpeculativeOptions::kAutomaticLookupNgram,
               "automatic drafting chooses MTP with a context lookup beside it");
        const auto result = engine.generate(engine.prepare(prompt), greedy(96, false));
        std::cout << nlohmann::json{{"kind", "automatic"},
                                    {"lookup_ngram", chosen.lookup_ngram},
                                    {"rounds", result.speculative.rounds},
                                    {"drafted", result.speculative.drafted_tokens},
                                    {"accepted", result.speculative.accepted_tokens},
                                    {"same_as_plain", result.generated_token_ids == plain}}
                         .dump()
                  << std::endl;
        expect(result.speculative.enabled && result.speculative.rounds > 0,
               "automatic drafting runs drafted rounds");
    }
    options.gumbel_sampling = true;
    Engine engine(options);
    RequestOptions sampled                   = greedy(96, false);
    sampled.execution.sampling.temperature   = 0.8F;
    sampled.execution.sampling.seed          = 11;
    const auto first  = engine.generate(engine.prepare(prompt), sampled);
    const auto second = engine.generate(engine.prepare(prompt), sampled);
    std::cout << nlohmann::json{{"kind", "gumbel-mtp"},
                                {"rounds", first.speculative.rounds},
                                {"accepted", first.speculative.accepted_tokens},
                                {"tokens", first.generated_token_ids.size()},
                                {"same_for_the_seed",
                                 first.generated_token_ids == second.generated_token_ids}}
                     .dump()
              << std::endl;
    expect(first.speculative.rounds > 0 && !first.generated_token_ids.empty(),
           "Gumbel sampling with MTP runs drafted rounds");
    expect(first.generated_token_ids == second.generated_token_ids,
           "Gumbel sampling with MTP gives the same tokens for the same seed");
}

// Automatic drafting with host experts: two requests at once draft, four do not.
// Without --spec the Engine drafts up to a count of slots that depends on where the experts are.
void check_automatic_concurrency(const char* artifact, ExpertResidency place) {
    const PromptInput prompt =
        chat("Write a Python function that returns the n-th Fibonacci number, with a docstring.",
             false);
    const std::uint32_t most = place == ExpertResidency::Device
                                   ? SpeculativeOptions::kAutomaticNanoDraftConcurrency
                                   : SpeculativeOptions::kAutomaticHostDraftConcurrency;
    for (const std::uint32_t concurrency : {most, 2 * most}) {
        EngineOptions options         = base(artifact, place, concurrency);
        options.speculative.automatic = true;
        Engine engine(options);
        const SpeculativeOptions& chosen = engine.options().speculative;
        const bool drafts                = concurrency <= most;
        const std::string name = std::string(place == ExpertResidency::Device ? "device" : "host") +
                                 " experts at concurrency " + std::to_string(concurrency);
        expect((chosen.backend == SpeculativeBackend::Mtp) == drafts,
               name + (drafts ? " drafts with MTP" : " runs without drafts"));
        const auto result = engine.generate(engine.prepare(prompt), greedy(64, false));
        std::cout << nlohmann::json{{"kind", "automatic_concurrency"},
                                    {"concurrency", concurrency},
                                    {"rounds", result.speculative.rounds},
                                    {"accepted", result.speculative.accepted_tokens}}
                         .dump()
                  << std::endl;
        expect(!drafts || result.speculative.rounds > 0, name + " runs drafted rounds");
    }
}

void check_thinking_budget(const char* artifact, ExpertResidency place) {
    Engine engine(base(artifact, place, 1));
    RequestOptions request = greedy(400, false);
    request.execution.thinking.budget = 24;
    const auto result = engine.generate(
        engine.prepare(chat("How many prime numbers are there below 100? Check each decade.", true)),
        request);
    std::cout << nlohmann::json{{"kind", "thinking-budget"},
                                {"applied", result.thinking.applied},
                                {"model_thinking_tokens", result.thinking.model_thinking_tokens},
                                {"injected_tokens", result.thinking.injected_tokens},
                                {"reasoning_tail", result.reasoning.size() > 60
                                                       ? result.reasoning.substr(result.reasoning.size() - 60)
                                                       : result.reasoning},
                                {"content_head", result.content.substr(0, 80)}}
                     .dump()
              << std::endl;
    expect(result.thinking.applied && result.thinking.model_thinking_tokens <= 24 &&
               result.thinking.injected_tokens > 1,
           "a reached thinking budget applies the close control");
    expect(result.reasoning.find("directly now.") != std::string::npos,
           "the reasoning ends with the budget's guidance");
    expect(!result.content.empty(), "the model answers after the closed reasoning");
}

void check_vision(const char* artifact, ExpertResidency place, const char* image_path) {
    std::ifstream in(image_path, std::ios::binary);
    const std::vector<std::uint8_t> image{std::istreambuf_iterator<char>(in),
                                          std::istreambuf_iterator<char>()};
    expect(!image.empty(), "the image file reads");
    const PromptInput prompt = chat("Describe this image in one sentence.", false, &image);
    std::vector<std::vector<TokenId>> outputs;
    for (const VisionResidency tower : {VisionResidency::Resident, VisionResidency::Overlay}) {
        EngineOptions options    = base(artifact, place, 1);
        options.enable_vision    = true;
        options.vision_residency = tower;
        Engine engine(options);
        for (int repeat = 0; repeat < 2; ++repeat) {
            const auto result = engine.generate(engine.prepare(prompt), greedy(48, false));
            std::cout << nlohmann::json{{"kind", "vision"},
                                        {"tower", tower == VisionResidency::Resident ? "resident"
                                                                                      : "streamed"},
                                        {"repeat", repeat},
                                        {"text", result.content},
                                        {"reasoning", result.reasoning},
                                        {"tokens", result.generated_token_ids.size()}}
                             .dump()
                      << std::endl;
            // Nano reasons before it answers, also with thinking off: 48 tokens may hold reasoning only.
            expect(!result.content.empty() || !result.reasoning.empty(), "an image prompt gets a reply");
            outputs.push_back(result.generated_token_ids);
        }
    }
    for (std::size_t i = 1; i < outputs.size(); ++i) {
        expect(outputs[i] == outputs[0], "image run " + std::to_string(i) +
                                             " gives the first run's tokens (resident, streamed, "
                                             "and from the prepared-image cache)");
    }
}

// A greedy chat reply with log probabilities at the given `lora` (unset: the adapters' startup
// scales); `reuse` lets it resume from cached prefixes, with the boundary that serving's default
// automatic caching places after the prompt's last message.
GenerationResult lora_reply(Engine& engine, const std::string& text,
                            std::optional<std::vector<LoraScale>> lora, bool reuse) {
    PromptInput input  = chat(text, false);
    input.options.lora = std::move(lora);
    if (reuse) {
        input.context_cache.markers.push_back(
            {.after_message_count = 1, .evidence = SharedCandidateEvidence::DefaultAutomatic});
    }
    RequestOptions request               = greedy(48, false);
    request.execution.logprobs           = true;
    request.execution.allow_prefix_reuse = reuse;
    return engine.generate(engine.prepare(std::move(input)), request);
}

bool same_reply(const GenerationResult& a, const GenerationResult& b) {
    if (a.generated_token_ids != b.generated_token_ids ||
        a.content_logprobs.size() != b.content_logprobs.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.content_logprobs.size(); ++i) {
        if (a.content_logprobs[i].logprob != b.content_logprobs[i].logprob ||
            a.content_logprobs[i].top_values != b.content_logprobs[i].top_values) {
            return false;
        }
    }
    return true;
}

void check_lora(const char* artifact, ExpertResidency place, const char* adapter) {
    const std::string question = "Explain how a refrigerator keeps food cold.";
    const std::string other    = "Why is the sky blue?";
    std::string long_question;
    for (int i = 0; i < 220; ++i) {
        long_question += "Item " + std::to_string(i) + ": the " +
                         std::string(i % 2 ? "red" : "blue") + " crate holds " +
                         std::to_string(i * 7 % 13) + " parts. ";
    }
    long_question += "\n\nHow many crates are red? Answer with one number.";
    std::vector<GenerationResult> plain;
    {
        EngineOptions options                         = base(artifact, place, 1);
        options.context_cache.enabled                 = true;
        options.context_cache.host_cache_budget_bytes = 4ULL << 30;
        Engine engine(options);
        plain.push_back(lora_reply(engine, long_question, std::nullopt, true));
        plain.push_back(lora_reply(engine, question, std::nullopt, false));
    }
    const auto at = [](float scale) { return std::vector<LoraScale>{{.id = 0, .scale = scale}}; };
    EngineOptions options                         = base(artifact, place, 1);
    options.context_cache.enabled                 = true;
    options.context_cache.host_cache_budget_bytes = 4ULL << 30;
    options.lora_adapters.push_back({.path = adapter, .scale = 1.0F});

    // One prefix at alternating scales on one sequence and the host store. A prompt read whole
    // keeps no checkpoint, the next request at its scale keeps one where it departs (rounded down
    // to 256 tokens), and a later one resumes there (Prefix reuse). Each scale's first request
    // resumes from no state another scale computed; the third in a row, and a return to a scale
    // after the others, resume from that scale's own checkpoint.
    {
        const std::vector<std::pair<float, bool>> order = {
            {0.0F, false}, {0.0F, false}, {0.0F, true},  {1.0F, false}, {1.0F, false},
            {1.0F, true},  {0.5F, false}, {0.5F, false}, {0.5F, true},  {0.0F, true},
            {1.0F, true}};
        std::vector<float> seen;
        Engine cached(options);
        for (const auto& [scale, resumes] : order) {
            const GenerationResult result = lora_reply(cached, long_question, at(scale), true);
            const bool first        = std::find(seen.begin(), seen.end(), scale) == seen.end();
            const std::string label = "LoRA cache at scale " + std::to_string(scale) + ": ";
            std::cout << nlohmann::json{{"kind", "lora_cache"},
                                        {"scale", scale},
                                        {"prompt_tokens", result.prompt.prompt_tokens},
                                        {"reused_prompt_tokens", result.reused_prompt_tokens}}
                             .dump()
                      << std::endl;
            if (first) {
                expect(result.reused_prompt_tokens == 0,
                       label + "a scale's first request resumes from no other scale's state");
                if (seen.empty()) {
                    expect(same_reply(result, plain[0]),
                           label + "the reply of an Engine without the adapter, bit for bit");
                }
                seen.push_back(scale);
            }
            if (resumes) {
                expect(result.reused_prompt_tokens * 2 > result.prompt.prompt_tokens,
                       label + "resumes from its own scale's checkpoint");
            }
        }
        expect(!cached.has_failed(), "LoRA: the cached Engine has not failed");
    }

    options.max_concurrency = 2;
    Engine engine(options);

    expect(same_reply(lora_reply(engine, question, at(0.0F), false), plain[1]),
           "LoRA: scale 0 gives the reply of an Engine without the adapter, bit for bit");
    expect(same_reply(lora_reply(engine, question, std::vector<LoraScale>{}, false), plain[1]),
           "LoRA: lora [] gives the reply of an Engine without the adapter, bit for bit");
    const GenerationResult steered = lora_reply(engine, question, std::nullopt, false);
    expect(!same_reply(steered, plain[1]), "LoRA: the startup scale 1 changes the reply");
    expect(same_reply(lora_reply(engine, question, at(1.0F), false), steered),
           "LoRA: scale 1 named gives the startup scale's reply");

    // Two requests at different scales in one batch, each as alone.
    const GenerationResult alone_off = lora_reply(engine, other, at(0.0F), false);
    std::vector<GenerationSubmission> group;
    for (const auto& [text, scale] : {std::pair{question, 1.0F}, std::pair{other, 0.0F}}) {
        PromptInput input  = chat(text, false);
        input.options.lora = at(scale);
        RequestOptions request               = greedy(48, false);
        request.execution.logprobs           = true;
        request.execution.allow_prefix_reuse = false;
        group.push_back({.prompt = engine.prepare(std::move(input)), .options = request});
    }
    auto handles = engine.submit_group(std::move(group));
    expect(same_reply(handles[0].wait(), steered),
           "LoRA: scale 1 beside scale 0 gives its reply alone");
    expect(same_reply(handles[1].wait(), alone_off),
           "LoRA: scale 0 beside scale 1 gives its reply alone");
    expect(!engine.has_failed(), "LoRA: the Engine has not failed");
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_MISTRAL5_ARTIFACT");
    if (artifact == nullptr) {
        std::cout << "SKIP Mistral 5 Engine: NINFER_MISTRAL5_ARTIFACT unset\n";
        return 77;
    }
    try {
        const ExpertResidency first = placements().front();
        check_placements(artifact);
        check_drafting(artifact, first);
        for (const ExpertResidency place : placements()) {
            if (place != ExpertResidency::Disk) { check_automatic_concurrency(artifact, place); }
        }
        check_thinking_budget(artifact, first);
        if (const char* image = std::getenv("NINFER_MISTRAL5_IMAGE")) {
            check_vision(artifact, first, image);
        }
        if (const char* adapter = std::getenv("NINFER_MISTRAL5_LORA")) {
            check_lora(artifact, first, adapter);
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "PASS" : "FAILED") << " Mistral 5 Engine\n";
    return failures == 0 ? 0 : 1;
}
