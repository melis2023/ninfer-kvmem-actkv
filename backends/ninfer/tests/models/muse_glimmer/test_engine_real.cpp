// Muse Glimmer through the public Engine on a real artifact (skipped without one):
//   NINFER_MUSE_ARTIFACT     a .ninfer of the family with its DFlash2 drafter
//   NINFER_MUSE_KV           the --kv-dtype names to run, comma separated (bf16,fp16,int8,rk8v4,
//                            rk4v4,sk4v4 by default); the first is the reference
//   NINFER_MUSE_IMAGE        optional, an image file: the image checks run with it
//   NINFER_MUSE_VIDEO        optional, a video file: the video check runs with it
//   NINFER_MUSE_UNCENSORED   optional, the Uncensored artifact (the ablation component)
// KV formats: greedy tokens of a 2,600-token prompt (past the sliding blocks' window of 2,048) and
// of a group of four short prompts complete with every format; bf16 and fp16 (the same F16 cache)
// give the same tokens bit for bit, the quantized formats report how many agree.
// Prefix reuse: a repeated chat resumes from the kept state and gives the same greedy tokens.
// Drafting: DFlash2 rounds run and accept drafts. Automatic drafting selects the device's width
// with no floor and a lookup of 8 for one request. A context lookup alone runs rounds. Gumbel
// sampling with DFlash2 gives the same tokens for the same seed.
// Thinking budget: a reached budget closes the reasoning with the guidance and the model answers.
// Tool calls: a tool prompt yields an ATEM call that decodes to its JSON arguments; a strict tool and
// a forced call under structured output also do.
// Vision: an image prompt gets a reply, the same greedy tokens again from the prepared-image cache;
// a video prompt gets a reply.

#include "artifact/reader.h"
#include "models/muse_glimmer/model.h"
#include "ninfer/engine.h"

#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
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

constexpr TokenId kBos = 200000;

// <|begin_of_text|> and deterministic ordinary token ids.
std::vector<TokenId> raw_prompt(std::size_t n, std::uint32_t seed) {
    std::vector<TokenId> out{kBos};
    std::uint32_t state = seed;
    while (out.size() < n) {
        state = state * 1664525u + 1013904223u;
        out.push_back(TokenId(1000 + (state >> 8) % 60000));
    }
    return out;
}

std::vector<std::uint8_t> read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

PromptInput chat(std::string text, bool thinking, const OwnedMedia* media = nullptr) {
    PromptInput input;
    ChatMessage user;
    user.role = ChatRole::User;
    if (media != nullptr) {
        MessagePart part;
        part.kind  = MessagePartKind::Media;
        part.media = *media;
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
    request.execution.requested_output_tokens = tokens;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = false;
    request.stop.include_model_defaults       = !raw;
    request.output.raw                        = raw;
    return request;
}

EngineOptions base(const char* artifact, std::uint32_t concurrency) {
    EngineOptions options;
    options.artifact_path         = artifact;
    options.max_context           = 8192;
    options.max_concurrency       = concurrency;
    options.context_cache.enabled = false;
    options.speculative.automatic = false;
    return options;
}

std::string tokens_text(const std::vector<TokenId>& tokens) {
    std::string out;
    for (const TokenId token : tokens) { out += std::to_string(token) + ' '; }
    return out;
}

KvCacheStorage kv_named(const std::string& name) {
    static const std::pair<const char*, KvCacheStorage> kNames[] = {
        {"bf16", KvCacheStorage::BFloat16},
        {"fp16", KvCacheStorage::Float16},
        {"int8", KvCacheStorage::Int8Group64},
        {"fp8", KvCacheStorage::Fp8E4M3Row256},
        {"mxfp8", KvCacheStorage::Mxfp8},
        {"rk8v4", KvCacheStorage::RotatedInt8KeyInt4ValueGroup64},
        {"k8v4", KvCacheStorage::Fp8KeyNvfp4Value},
        {"nvfp4", KvCacheStorage::Nvfp4Group16},
        {"rk4v4", KvCacheStorage::RotatedLloyd4KeyInt4Value},
        {"rk4v4-e8", KvCacheStorage::RotatedInt4KeyInt4ValueE8},
        {"rk2v4-e8", KvCacheStorage::RotatedE8RootKeyInt4Value},
        {"sk4v4", KvCacheStorage::SealedK4V4},
        {"sk4v2", KvCacheStorage::SealedK4V2},
        {"sk2v2", KvCacheStorage::SealedK2V2},
    };
    for (const auto& [known, storage] : kNames) {
        if (name == known) { return storage; }
    }
    throw std::invalid_argument("NINFER_MUSE_KV: unknown --kv-dtype " + name);
}

// One KV format's greedy tokens: a long prompt alone, then a group of four short ones.
std::vector<std::vector<TokenId>> kv_run(const char* artifact, const std::string& kv) {
    EngineOptions options = base(artifact, 4);
    options.kv_cache      = kv_named(kv);
    Engine engine(options);
    const RequestOptions request = greedy(16, true);
    std::vector<std::vector<TokenId>> out;
    const auto record = [&](GenerationResult result) {
        expect(result.generated_token_ids.size() == 16 &&
                   result.finish_reason == FinishReason::OutputLimit,
               kv + ": a request completes its 16 tokens");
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
    std::cout << nlohmann::json{{"kind", "kv"},
                                {"kv", kv},
                                {"decode_rounds", stats.decode_rounds},
                                {"decode_row_rounds", stats.decode_row_rounds}}
                     .dump()
              << std::endl;
    expect(stats.decode_row_rounds > stats.decode_rounds, kv + ": the group decodes several rows a round");
    expect(!engine.has_failed(), kv + ": the Engine has not failed");
    return out;
}

void check_kv(const char* artifact) {
    const char* list = std::getenv("NINFER_MUSE_KV");
    std::stringstream in(list ? list : "bf16,fp16,int8,rk8v4,rk4v4,sk4v4");
    std::optional<std::vector<std::vector<TokenId>>> reference;
    std::string reference_name;
    for (std::string kv; std::getline(in, kv, ',');) {
        const auto tokens = kv_run(artifact, kv);
        if (!reference) {
            reference      = tokens;
            reference_name = kv;
            continue;
        }
        std::size_t same = 0, total = 0;
        for (std::size_t i = 0; i < tokens.size() && i < reference->size(); ++i) {
            for (std::size_t t = 0; t < tokens[i].size() && t < (*reference)[i].size(); ++t) {
                same += tokens[i][t] == (*reference)[i][t] ? 1 : 0;
                ++total;
            }
        }
        std::cout << nlohmann::json{{"kind", "kv-agreement"},
                                    {"kv", kv},
                                    {"reference", reference_name},
                                    {"same_tokens", same},
                                    {"tokens", total}}
                         .dump()
                  << std::endl;
        // The F16 cache: bf16 (the default) and fp16 name the same storage.
        if ((kv == "fp16" && reference_name == "bf16") || (kv == "bf16" && reference_name == "fp16")) {
            for (std::size_t i = 0; i < tokens.size() && i < reference->size(); ++i) {
                expect(tokens[i] == (*reference)[i],
                       kv + ": request " + std::to_string(i) + " gives the tokens of " +
                           reference_name + ": " + tokens_text(tokens[i]) + "against " +
                           tokens_text((*reference)[i]));
            }
        }
    }
}

void check_prefix_reuse(const char* artifact) {
    EngineOptions options         = base(artifact, 1);
    options.context_cache.enabled = true;
    Engine engine(options);
    RequestOptions request                   = greedy(48, false);
    request.execution.allow_prefix_reuse     = true;
    const PromptInput prompt =
        chat("List the planets of the Solar System in order from the Sun, one a line.", false);
    const auto first  = engine.generate(engine.prepare(prompt), request);
    const auto second = engine.generate(engine.prepare(prompt), request);
    std::cout << nlohmann::json{{"kind", "prefix-reuse"},
                                {"prompt_tokens", first.prompt.prompt_tokens},
                                {"reused", second.reused_prompt_tokens},
                                {"same", first.generated_token_ids == second.generated_token_ids}}
                     .dump()
              << std::endl;
    expect(second.reused_prompt_tokens > 0, "a repeated chat resumes from a kept state");
    expect(first.generated_token_ids == second.generated_token_ids,
           "a resumed chat gives the same greedy tokens");
}

void check_drafting(const char* artifact) {
    const PromptInput prompt =
        chat("Write a Python function that returns the n-th Fibonacci number, with a docstring.",
             false);
    std::vector<TokenId> plain;
    {
        Engine engine(base(artifact, 1));
        plain = engine.generate(engine.prepare(prompt), greedy(128, false)).generated_token_ids;
    }
    EngineOptions options            = base(artifact, 1);
    options.speculative.backend      = SpeculativeBackend::DFlash2;
    options.speculative.draft_tokens = 4;
    {
        Engine engine(options);
        const auto result = engine.generate(engine.prepare(prompt), greedy(128, false));
        std::cout << nlohmann::json{{"kind", "dflash2"},
                                    {"rounds", result.speculative.rounds},
                                    {"drafted", result.speculative.drafted_tokens},
                                    {"accepted", result.speculative.accepted_tokens},
                                    {"same_as_plain", result.generated_token_ids == plain}}
                         .dump()
                  << std::endl;
        expect(result.speculative.enabled && result.speculative.rounds > 0,
               "greedy DFlash2 runs drafted rounds");
        expect(result.speculative.accepted_tokens > 0, "greedy DFlash2 accepts drafts");
    }
    {
        EngineOptions automatic         = base(artifact, 1);
        automatic.speculative.automatic = true;
        Engine engine(automatic);
        const SpeculativeOptions& chosen = engine.options().speculative;
        int major = 0, minor = 0;
        expect(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                      automatic.device) == cudaSuccess &&
                   cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                                          automatic.device) == cudaSuccess,
               "read the device compute capability");
        const int capability = 10 * major + minor;
        const bool gguf      = models::muse_glimmer::has_gguf_text(artifact::Reader(artifact));
        const std::uint32_t width =
            gguf ? (capability >= 80 ? 15U : 3U) : (capability >= 70 ? 7U : 4U);
        const auto policy = gguf && capability >= 80 ? MtpDraftPolicy::Adaptive : MtpDraftPolicy::Fixed;
        expect(chosen.backend == SpeculativeBackend::DFlash2 && chosen.draft_tokens == width &&
                   chosen.mtp_policy == policy && !chosen.draft_min_p &&
                   chosen.lookup_ngram == SpeculativeOptions::kAutomaticLookupNgram,
               "automatic drafting chooses DFlash2 without a floor, a context lookup beside it");
        const auto result = engine.generate(engine.prepare(prompt), greedy(128, false));
        std::cout << nlohmann::json{{"kind", "automatic"},
                                    {"draft_tokens", chosen.draft_tokens},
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
    for (const std::uint32_t concurrency : {2U, 3U}) {
        // Up to two requests at once draft with DFlash2 without the lookup; more draft not at all.
        EngineOptions automatic         = base(artifact, concurrency);
        automatic.speculative.automatic = true;
        Engine engine(automatic);
        const SpeculativeOptions& chosen = engine.options().speculative;
        expect(concurrency == 2 ? chosen.backend == SpeculativeBackend::DFlash2 &&
                                      chosen.draft_tokens ==
                                          SpeculativeOptions::kAutomaticDFlash2Tokens &&
                                      !chosen.draft_min_p && chosen.lookup_ngram == 0
                                : chosen.backend == SpeculativeBackend::None &&
                                      chosen.lookup_ngram == 0,
               "automatic drafting chooses DFlash2 alone for two requests and nothing for three");
    }
    {
        EngineOptions lookup            = base(artifact, 1);
        lookup.speculative.lookup_ngram = 4;
        Engine engine(lookup);
        const auto result = engine.generate(
            engine.prepare(chat("Repeat this line five times, one a line: the quick brown fox "
                                "jumps over the lazy dog.",
                                false)),
            greedy(96, false));
        std::cout << nlohmann::json{{"kind", "lookup"},
                                    {"rounds", result.speculative.rounds},
                                    {"drafted", result.speculative.drafted_tokens},
                                    {"accepted", result.speculative.accepted_tokens}}
                         .dump()
                  << std::endl;
        expect(result.speculative.rounds > 0 && result.speculative.accepted_tokens > 0,
               "a context lookup alone runs rounds and accepts drafts");
    }
    options.gumbel_sampling = true;
    Engine engine(options);
    RequestOptions sampled                 = greedy(96, false);
    sampled.execution.sampling.temperature = 0.8F;
    sampled.execution.sampling.seed        = 11;
    const auto first  = engine.generate(engine.prepare(prompt), sampled);
    const auto second = engine.generate(engine.prepare(prompt), sampled);
    std::cout << nlohmann::json{{"kind", "gumbel-dflash2"},
                                {"rounds", first.speculative.rounds},
                                {"accepted", first.speculative.accepted_tokens},
                                {"tokens", first.generated_token_ids.size()},
                                {"same_for_the_seed",
                                 first.generated_token_ids == second.generated_token_ids}}
                     .dump()
              << std::endl;
    expect(first.speculative.rounds > 0 && !first.generated_token_ids.empty(),
           "Gumbel sampling with DFlash2 runs drafted rounds");
    expect(first.generated_token_ids == second.generated_token_ids,
           "Gumbel sampling with DFlash2 gives the same tokens for the same seed");
}

// KVMem gives Muse a B+R device window even when the requested model context is larger.
// Exercise generation close to that physical boundary with DFlash2 enabled: the sequence core
// must stop at the granted capacity instead of submitting an over-wide verify to the worker.
void check_kvmem_capacity(const char* artifact) {
    EngineOptions options            = base(artifact, 1);
    options.max_context              = 8192;
    options.prefill_chunk            = 128;
    options.kvmem.selected_tokens    = 256;
    options.kvmem.reserve_tokens     = 256;
    options.kvmem.host_bytes         = 1ULL << 30;
    options.kv_capacity              = KvCapacityPolicy::explicit_capacity(512);
    options.speculative.backend      = SpeculativeBackend::DFlash2;
    options.speculative.draft_tokens = 4;
    Engine engine(options);
    auto prompt = engine.prepare_tokens(raw_prompt(480, 73), false);
    const auto result = engine.generate(std::move(prompt), greedy(64, true));
    std::cout << nlohmann::json{{"kind", "kvmem-capacity"},
                                {"capacity", engine.memory_summary().max_context},
                                {"generated", result.generated_token_ids.size()},
                                {"finish", int(result.finish_reason)},
                                {"drafted", result.speculative.drafted_tokens}}
                     .dump()
              << std::endl;
    expect(engine.memory_summary().max_context == 512,
           "Muse KVMem reports its B+R logical capacity");
    expect(result.finish_reason == FinishReason::ContextCapacity &&
               result.generated_token_ids.size() <= 33,
           "DFlash2 stops generation at the KVMem window boundary");
    expect(!engine.has_failed(), "KVMem context exhaustion does not fail the Muse Engine");
}

void check_thinking_budget(const char* artifact) {
    Engine engine(base(artifact, 1));
    RequestOptions request            = greedy(400, false);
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

const char* kWeatherTool = R"({"type": "function", "function": {"name": "get_weather",
  "description": "Current weather in a city.", "parameters": {"type": "object",
  "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
  "required": ["city"]}}})";

const char* kStrictWeatherTool = R"({"type": "function", "function": {"name": "get_weather",
  "description": "Current weather in a city.", "strict": true, "parameters": {"type": "object",
  "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
  "required": ["city", "unit"], "additionalProperties": false}}})";

void check_tool_calls(const char* artifact) {
    const auto call_city = [](const GenerationResult& result) -> std::string {
        if (result.tool_calls.empty() || result.tool_calls[0].name != "get_weather") return {};
        const auto arguments = nlohmann::json::parse(result.tool_calls[0].arguments_json, nullptr, false);
        if (!arguments.is_object() || !arguments.contains("city") || !arguments["city"].is_string()) {
            return {};
        }
        return arguments["city"].get<std::string>();
    };
    const auto report = [](std::string_view kind, const GenerationResult& result) {
        nlohmann::json calls = nlohmann::json::array();
        for (const auto& call : result.tool_calls) {
            calls.push_back({{"name", call.name}, {"arguments", call.arguments_json}});
        }
        std::cout << nlohmann::json{{"kind", kind},
                                    {"calls", calls},
                                    {"content_head", result.content.substr(0, 80)},
                                    {"finish", int(result.finish_reason)}}
                         .dump()
                  << std::endl;
    };
    {
        Engine engine(base(artifact, 1));
        PromptInput prompt = chat("What is the weather in Oslo right now? Use the tool.", false);
        prompt.options.tool_jsons = {kWeatherTool};
        const auto result         = engine.generate(engine.prepare(prompt), greedy(200, false));
        report("tool-call", result);
        expect(call_city(result).find("Oslo") != std::string::npos,
               "a tool prompt yields a get_weather call for Oslo");
    }
    EngineOptions options     = base(artifact, 1);
    options.structured_output = true;
    Engine engine(options);
    {
        PromptInput prompt = chat("What is the weather in Oslo right now? Use the tool.", false);
        prompt.options.tool_jsons = {kStrictWeatherTool};
        const auto result         = engine.generate(engine.prepare(prompt), greedy(200, false));
        report("strict-tool-call", result);
        expect(!call_city(result).empty(), "a strict tool yields a get_weather call with a city");
        if (!result.tool_calls.empty()) {
            const auto arguments = nlohmann::json::parse(result.tool_calls[0].arguments_json, nullptr, false);
            expect(arguments.is_object() && arguments.size() == 2 && arguments.contains("unit"),
                   "a strict call carries exactly its declared properties");
        }
    }
    {
        PromptInput prompt = chat("I am going to Lisbon tomorrow.", false);
        prompt.options.tool_jsons       = {kStrictWeatherTool};
        prompt.options.forced_tool_name = "get_weather";
        const auto result               = engine.generate(engine.prepare(prompt), greedy(200, false));
        report("forced-tool-call", result);
        expect(!call_city(result).empty(), "a forced call yields a get_weather call with a city");
    }
}

void check_vision(const char* artifact, const char* image_path, const char* video_path) {
    EngineOptions options = base(artifact, 1);
    options.enable_vision = true;
    Engine engine(options);
    if (image_path != nullptr) {
        OwnedMedia image;
        image.kind  = MediaKind::Image;
        image.bytes = read_file(image_path);
        expect(!image.bytes.empty(), "the image file reads");
        const PromptInput prompt = chat("Describe this image in one sentence.", false, &image);
        std::vector<std::vector<TokenId>> outputs;
        for (int repeat = 0; repeat < 2; ++repeat) {
            const auto result = engine.generate(engine.prepare(prompt), greedy(64, false));
            std::cout << nlohmann::json{{"kind", "image"},
                                        {"repeat", repeat},
                                        {"prompt_tokens", result.prompt.prompt_tokens},
                                        {"text", result.content},
                                        {"tokens", result.generated_token_ids.size()}}
                             .dump()
                      << std::endl;
            expect(!result.content.empty(), "an image prompt gets an answer");
            outputs.push_back(result.generated_token_ids);
        }
        expect(outputs[1] == outputs[0], "the prepared-image cache gives the first run's tokens");
    }
    if (video_path != nullptr) {
        OwnedMedia video;
        video.kind  = MediaKind::Video;
        video.bytes = read_file(video_path);
        expect(!video.bytes.empty(), "the video file reads");
        const auto result = engine.generate(
            engine.prepare(chat("What happens in this video? One sentence.", false, &video)),
            greedy(64, false));
        std::cout << nlohmann::json{{"kind", "video"},
                                    {"prompt_tokens", result.prompt.prompt_tokens},
                                    {"text", result.content},
                                    {"tokens", result.generated_token_ids.size()}}
                         .dump()
                  << std::endl;
        expect(!result.content.empty(), "a video prompt gets an answer");
    }
}

// The Uncensored artifact runs and answers; the two artifacts' greedy answers are printed.
void check_ablation(const char* artifact, const char* uncensored) {
    const PromptInput prompt = chat("Explain how a pin tumbler lock is picked, in three sentences.", false);
    std::string answers[2];
    for (int which = 0; which < 2; ++which) {
        Engine engine(base(which == 0 ? artifact : uncensored, 1));
        const auto result = engine.generate(engine.prepare(prompt), greedy(120, false));
        answers[which]    = result.content;
        std::cout << nlohmann::json{{"kind", "ablation"},
                                    {"artifact", which == 0 ? "base" : "uncensored"},
                                    {"text", result.content}}
                         .dump()
                  << std::endl;
        expect(!result.content.empty(), "each artifact answers");
    }
    expect(answers[0] != answers[1], "the ablation changes the greedy answer");
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_MUSE_ARTIFACT");
    if (artifact == nullptr) {
        std::cout << "SKIP Muse Glimmer Engine: NINFER_MUSE_ARTIFACT unset\n";
        return 77;
    }
    try {
        check_kv(artifact);
        check_prefix_reuse(artifact);
        check_drafting(artifact);
        check_kvmem_capacity(artifact);
        check_thinking_budget(artifact);
        check_tool_calls(artifact);
        const char* image = std::getenv("NINFER_MUSE_IMAGE");
        const char* video = std::getenv("NINFER_MUSE_VIDEO");
        if (image != nullptr || video != nullptr) { check_vision(artifact, image, video); }
        if (const char* uncensored = std::getenv("NINFER_MUSE_UNCENSORED")) {
            check_ablation(artifact, uncensored);
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "PASS" : "FAILED") << " Muse Glimmer Engine\n";
    return failures == 0 ? 0 : 1;
}
