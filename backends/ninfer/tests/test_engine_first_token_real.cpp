#include "guarded_main.h"
#include "ninfer/engine.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

// Requests that end their prompts in the same prompt pass each take their own first token (#625),
// on a real model through the public Engine without structured output, as a server runs by
// default. Eight raw prompts, each one word on twelve lines, so that the first token a model
// writes after each is that word's and differs from the other seven (after a word repeated with
// spaces or commas Inkling 2 wrote one token first, the same for all eight): every prompt
// alone, then all eight released together (three rounds), then all eight released while a longer
// prompt prefills, so that they wait and enter one pass. No request may write the first token
// another writes alone, and the eight differ (#625 gave all eight one request's). Eight sequences
// in one pass round their sums otherwise than one alone, so a request may write another token of
// its own: Inkling 2 wrote "Vi" for "Violin" in two of four rounds of each of two runs.
//   NINFER_FIRST_TOKEN_ARTIFACT     the artifact (skipped without one)
//   NINFER_FIRST_TOKEN_NGRAM_TABLE  a Qwen3.8-Flash-Next table artifact, or off: without the table
//   NINFER_FIRST_TOKEN_EXPERTS      host | disk: where the routed experts stay (default: the device)
//   NINFER_FIRST_TOKEN_DEVICES      CUDA devices, as --devices takes them
//   NINFER_FIRST_TOKEN_STRUCTURED   1: with structured output on, the arm that always worked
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

constexpr std::uint32_t kPrompts = 8;

ninfer::EngineOptions engine_options(const char* artifact) {
    ninfer::EngineOptions options;
    options.artifact_path = artifact;
    options.max_context   = 4096;
    // A lane more than the prompts, for the longer prompt they wait behind.
    options.max_concurrency       = kPrompts + 1;
    options.max_pending_requests  = kPrompts + 1;
    options.kv_capacity           = ninfer::KvCapacityPolicy::explicit_capacity(4096);
    options.context_cache.enabled = false;
    options.structured_output     = variable("NINFER_FIRST_TOKEN_STRUCTURED") == "1";
    if (const auto table = variable("NINFER_FIRST_TOKEN_NGRAM_TABLE"); table == "off") {
        options.ngram_table.disabled = true;
    } else if (!table.empty()) {
        options.ngram_table.path = std::string(table);
    }
    if (const auto experts = variable("NINFER_FIRST_TOKEN_EXPERTS"); !experts.empty()) {
        options.expert_residency =
            experts == "disk" ? ninfer::ExpertResidency::Disk : ninfer::ExpertResidency::Host;
    }
    if (const auto devices = variable("NINFER_FIRST_TOKEN_DEVICES"); !devices.empty()) {
        const std::string list(devices);
        for (std::size_t begin = 0; begin < list.size();) {
            const auto end = list.find(',', begin);
            options.devices.push_back(std::stoi(list.substr(begin, end - begin)));
            if (end == std::string::npos) { break; }
            begin = end + 1;
        }
    }
    return options;
}

ninfer::RequestOptions request() {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = 2;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = false;
    return options;
}

std::string repeated(std::string_view word, std::uint32_t count) {
    std::string text;
    for (std::uint32_t i = 0; i < count; ++i) {
        text += word;
        text += '\n';
    }
    return text;
}

// The first token the Engine writes after `tokens`, or -1 when it wrote none.
ninfer::TokenId first_token(ninfer::Engine& engine, const std::vector<ninfer::TokenId>& tokens) {
    const auto result = engine.generate(engine.prepare_tokens(tokens, false), request());
    return result.generated_token_ids.empty() ? ninfer::TokenId(-1) : result.generated_token_ids[0];
}

int run() {
    const char* artifact = std::getenv("NINFER_FIRST_TOKEN_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cerr << "SKIP: NINFER_FIRST_TOKEN_ARTIFACT is not set\n";
        return 77;
    }
    ninfer::Engine engine(engine_options(artifact));
    const std::vector<std::string_view> words{"Banana", "Tiger",  "Window", "Copper",
                                              "Violin", "Desert", "Rocket", "Pencil"};
    std::vector<std::vector<ninfer::TokenId>> prompts;
    for (const auto word : words) { prompts.push_back(engine.tokenize_text(repeated(word, 12))); }
    // The longer prompt: other words, about 2,000 tokens.
    const auto blocker = engine.tokenize_text(repeated("Harbor lantern meadow", 500));

    std::vector<ninfer::TokenId> alone;
    for (const auto& prompt : prompts) { alone.push_back(first_token(engine, prompt)); }
    std::cout << "first token: alone";
    for (const auto token : alone) { std::cout << ' ' << token; }
    std::cout << '\n';
    check(std::set<ninfer::TokenId>(alone.begin(), alone.end()).size() == alone.size(),
          "the prompts' first tokens alone differ, so that a round can tell the requests apart");

    const auto together = [&](std::string_view what, bool behind_blocker) {
        std::vector<ninfer::TokenId> got(prompts.size(), -1);
        std::atomic<bool> go{false};
        std::vector<std::thread> threads;
        std::thread long_prompt;
        if (behind_blocker) {
            long_prompt = std::thread([&] { (void)first_token(engine, blocker); });
            // The longer prompt's first chunk is running when the eight arrive.
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
        }
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            threads.emplace_back([&, i] {
                while (!go.load(std::memory_order_acquire)) { std::this_thread::yield(); }
                got[i] = first_token(engine, prompts[i]);
            });
        }
        go.store(true, std::memory_order_release);
        for (auto& thread : threads) { thread.join(); }
        if (long_prompt.joinable()) { long_prompt.join(); }
        std::uint32_t differ = 0, others = 0;
        std::cout << "first token: " << what;
        for (std::size_t i = 0; i < got.size(); ++i) {
            std::cout << ' ' << got[i];
            differ += got[i] != alone[i] ? 1 : 0;
            for (std::size_t j = 0; j < alone.size(); ++j) {
                if (j != i && got[i] == alone[j]) {
                    ++others;
                    break;
                }
            }
        }
        std::cout << " (" << differ << " of " << got.size() << " differ from alone)\n";
        check(others == 0, std::string(what) +
                               ": no request writes the first token another request writes alone");
        check(std::set<ninfer::TokenId>(got.begin(), got.end()).size() == got.size(),
              std::string(what) + ": the requests' first tokens differ from one another");
    };
    for (int round = 1; round <= 3; ++round) {
        together("together, round " + std::to_string(round), false);
    }
    together("together behind a longer prompt", true);
    std::cout << "FIRST_TOKEN failures=" << g_failures << '\n';
    return g_failures == 0 ? 0 : 1;
}

} // namespace

NINFER_GUARDED_TEST_MAIN(run)
