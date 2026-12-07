#include "guarded_main.h"
#include "ninfer/engine.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

// A conversation whose requests each change it before their last message (#547), on a real model
// through the public Engine, for the families with an Engine core of their own: the second request
// departs from the first inside an earlier message, so it resumes before that departure and keeps
// the state there; the third departs from the second after it, too far back for a rewind, and
// resumes at that kept state instead of the system prompt.
//   NINFER_DEPARTURE_ARTIFACT     the artifact (skipped without one)
//   NINFER_DEPARTURE_NGRAM_TABLE  a Qwen3.8-Flash-Next table artifact, or off: without the table
//   NINFER_DEPARTURE_EXPERTS      host | disk: where the routed experts stay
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

ninfer::EngineOptions engine_options(const char* artifact) {
    ninfer::EngineOptions options;
    options.artifact_path         = artifact;
    options.max_context           = 24576;
    options.kv_capacity           = ninfer::KvCapacityPolicy::explicit_capacity(24576);
    options.max_concurrency       = 1;
    options.max_pending_requests  = 1;
    options.context_cache.enabled = true;
    if (const auto table = variable("NINFER_DEPARTURE_NGRAM_TABLE"); table == "off") {
        options.ngram_table.disabled = true;
    } else if (!table.empty()) {
        options.ngram_table.path = std::string(table);
    }
    if (const auto experts = variable("NINFER_DEPARTURE_EXPERTS"); !experts.empty()) {
        options.expert_residency =
            experts == "disk" ? ninfer::ExpertResidency::Disk : ninfer::ExpertResidency::Host;
    }
    return options;
}

// `count` numbered records from `first`: plain text of about a dozen tokens each.
std::string records(std::uint32_t first, std::uint32_t count, std::string_view topic) {
    std::string text;
    for (std::uint32_t i = first; i < first + count; ++i) {
        text += "Record " + std::to_string(i) + ": the keeper logged " + std::string(topic) +
                " " + std::to_string(i * 7 % 101) + " at mark " + std::to_string(i % 13) + ".\n";
    }
    return text;
}

ninfer::ChatMessage message(ninfer::ChatRole role, std::string text) {
    return ninfer::ChatMessage{
        .role  = role,
        .parts = {ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text,
                                      .text = std::move(text)}}};
}

ninfer::PromptInput conversation(std::vector<ninfer::ChatMessage> messages) {
    ninfer::PromptInput input;
    input.messages                = std::move(messages);
    input.options.enable_thinking = false;
    return input;
}

ninfer::RequestOptions request() {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = 4;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = true;
    return options;
}

std::uint32_t common(const std::vector<ninfer::TokenId>& a, const std::vector<ninfer::TokenId>& b) {
    return static_cast<std::uint32_t>(
        std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin());
}

int run() {
    const char* artifact = std::getenv("NINFER_DEPARTURE_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cerr << "SKIP: NINFER_DEPARTURE_ARTIFACT is not set\n";
        return 77;
    }
    ninfer::Engine engine(engine_options(artifact));
    const auto system = message(ninfer::ChatRole::System,
                                "You keep a lighthouse log. Reference records follow.\n" +
                                    records(0, 120, "tide"));
    const auto first  = message(ninfer::ChatRole::User, "Read these.\n" + records(200, 330, "wind"));
    const auto reply  = message(ninfer::ChatRole::Assistant, "Noted. Ask for any record.");
    const auto second = message(ninfer::ChatRole::User, "Now these.\n" + records(600, 330, "fog"));
    const auto edited =
        message(ninfer::ChatRole::User, "Now these, revised.\n" + records(601, 330, "fog"));
    const auto third = message(ninfer::ChatRole::User, "And these.\n" + records(1000, 330, "rain"));
    const auto other =
        message(ninfer::ChatRole::User, "And these, revised.\n" + records(1001, 330, "rain"));

    const std::vector<std::vector<ninfer::ChatMessage>> turns{
        {system, first, reply, second},
        {system, first, reply, edited, reply, third},
        {system, first, reply, edited, reply, other},
    };
    std::vector<std::vector<ninfer::TokenId>> prompts;
    std::vector<ninfer::GenerationResult> results;
    for (const auto& turn : turns) {
        auto prompt = engine.prepare(conversation(turn));
        prompts.emplace_back(prompt.token_ids().begin(), prompt.token_ids().end());
        results.push_back(engine.generate(std::move(prompt), request()));
    }
    const std::uint32_t departs = common(prompts[0], prompts[1]);
    const std::uint32_t again   = common(prompts[1], prompts[2]);
    for (std::size_t i = 0; i < results.size(); ++i) {
        std::cout << "departure: request " << i + 1 << " prompt=" << results[i].prompt.prompt_tokens
                  << " reused=" << results[i].reused_prompt_tokens << '\n';
    }
    std::cout << "departure: the second departs from the first at " << departs
              << ", the third from the second at " << again << '\n';
    check(again > departs + 2048, "the third request departs well after the second");
    check(results[1].reused_prompt_tokens < departs, "the second request resumes before it departs");
    // The kept state lies on a 256-token grain at or below the departure.
    check(results[2].reused_prompt_tokens >= departs / 256 * 256,
          "the third request resumes at the state the second kept before its departure");
    check(results[2].reused_prompt_tokens <= again, "the third request resumes before it departs");
    return g_failures == 0 ? 0 : 1;
}

} // namespace

NINFER_GUARDED_TEST_MAIN(run)
