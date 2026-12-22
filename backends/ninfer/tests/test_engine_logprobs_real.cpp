#include "guarded_main.h"
#include "ninfer/engine.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Token log probabilities on a real model through the public Engine, for any model family:
// NINFER_LOGPROBS_ARTIFACT names the artifact, NINFER_LOGPROBS_NGRAM_TABLE a Qwen3.8-Flash-Next
// table artifact, NINFER_LOGPROBS_SPECULATIVE=mtp|dflash2|dspine verifies the tokens in
// speculative rounds (NINFER_LOGPROBS_DRAFT_MODEL names the DSpine drafter), and
// NINFER_LOGPROBS_CONTEXT_CACHE=hybrid admits every request through the hybrid prefix cache, and
// NINFER_LOGPROBS_EXPERTS=host|disk keeps the routed experts there. NINFER_LOGPROBS_REASONING
// adds that many tokens to every request, for a model that may reason before it answers even
// without thinking (Mistral 5 Nano); the records cover the answer only. An Engine that scores
// prompts also reads its greedy reply back teacher-forced (ExecutionOptions::prompt_logprobs).
namespace {

int g_failures = 0;

void check(bool condition, std::string_view what) {
    if (condition) { return; }
    std::cerr << "FAIL: " << what << '\n';
    ++g_failures;
}

ninfer::EngineOptions engine_options(const char* artifact) {
    ninfer::EngineOptions options;
    options.artifact_path        = artifact;
    options.max_context          = 4096;
    options.kv_capacity          = ninfer::KvCapacityPolicy::explicit_capacity(4096);
    options.prefill_chunk        = 1024;
    options.max_concurrency      = 3;
    options.max_pending_requests = 3;
    options.structured_output    = true;
    // NINFER_LOGPROBS_PROMPT=0 starts the Engine without prompt scoring, which then refuses it.
    const char* scoring    = std::getenv("NINFER_LOGPROBS_PROMPT");
    options.prompt_logprobs = scoring == nullptr || std::string_view(scoring) != "0";
    if (const char* devices = std::getenv("NINFER_LOGPROBS_DEVICES"); devices && *devices) {
        const std::string list(devices);
        for (std::size_t begin = 0; begin < list.size();) {
            const auto end = list.find(',', begin);
            options.devices.push_back(std::stoi(list.substr(begin, end - begin)));
            if (end == std::string::npos) { break; }
            begin = end + 1;
        }
    }
    if (const char* experts = std::getenv("NINFER_LOGPROBS_EXPERTS"); experts && *experts) {
        options.expert_residency = std::string_view(experts) == "disk" ? ninfer::ExpertResidency::Disk
                                                                       : ninfer::ExpertResidency::Host;
    }
    if (const char* table = std::getenv("NINFER_LOGPROBS_NGRAM_TABLE"); table && *table) {
        options.ngram_table.path = table;
    }
    if (const char* cache = std::getenv("NINFER_LOGPROBS_CONTEXT_CACHE");
        cache != nullptr && std::string_view(cache) == "hybrid") {
        options.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(options.max_context *
                                                                          options.max_concurrency);
        options.context_cache.mode                    = ninfer::ContextCacheMode::Hybrid;
        options.context_cache.host_cache_budget_bytes = 1ULL << 30;
    }
    if (const char* spec = std::getenv("NINFER_LOGPROBS_SPECULATIVE"); spec && *spec) {
        using ninfer::SpeculativeBackend;
        const std::string_view backend(spec);
        options.speculative.backend      = backend == "mtp"      ? SpeculativeBackend::Mtp
                                           : backend == "dspine" ? SpeculativeBackend::DSpine
                                                                 : SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = backend == "mtp" ? 3 : 15;
        if (const char* drafter = std::getenv("NINFER_LOGPROBS_DRAFT_MODEL"); drafter && *drafter) {
            options.speculative.draft_model = drafter;
        }
    }
    return options;
}

ninfer::PromptInput prompt(std::string text) {
    ninfer::PromptInput input;
    input.messages.push_back(ninfer::ChatMessage{
        .role  = ninfer::ChatRole::User,
        .parts = {ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = std::move(text)}}});
    input.options.enable_thinking = false;
    return input;
}

ninfer::RequestOptions request(bool logprobs, std::uint32_t tokens) {
    ninfer::RequestOptions options;
    static const std::uint32_t reasoning = [] {
        const char* value = std::getenv("NINFER_LOGPROBS_REASONING");
        return value != nullptr && *value != '\0' ? static_cast<std::uint32_t>(std::stoul(value)) : 0U;
    }();
    options.execution.requested_output_tokens = tokens + reasoning;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = false;
    options.execution.logprobs                = logprobs;
    return options;
}

std::string joined(const std::vector<ninfer::TokenLogprob>& records) {
    std::string out;
    for (const ninfer::TokenLogprob& record : records) { out += record.bytes; }
    return out;
}

// What every record must satisfy: a finite log probability (the sampler keeps at most its 20 most
// likely tokens, so a drawn token always has one), alternatives in descending order with distinct
// ids, and, under greedy decoding, the token is its position's most likely one.
void check_records(const std::vector<ninfer::TokenLogprob>& records, bool greedy,
                   std::string_view label) {
    std::size_t bad = 0;
    for (const ninfer::TokenLogprob& record : records) {
        bool ok = std::isfinite(record.logprob) && record.logprob <= 0.0F &&
                  record.logprob != ninfer::kLogprobSentinel && !record.bytes.empty();
        std::set<ninfer::TokenId> ids;
        for (std::size_t k = 0; k < ninfer::kMaximumTokenLogprobs; ++k) {
            if (record.top_ids[k] < 0) { break; }
            ok = ok && ids.insert(record.top_ids[k]).second && std::isfinite(record.top_values[k]);
            if (k > 0) { ok = ok && record.top_values[k] <= record.top_values[k - 1]; }
        }
        if (greedy) {
            ok = ok && record.top_ids[0] == record.id && record.top_values[0] == record.logprob &&
                 record.top_bytes[0] == record.bytes;
        }
        bad += ok ? 0U : 1U;
    }
    check(bad == 0, std::string(label) + ": " + std::to_string(bad) + " of " +
                        std::to_string(records.size()) + " records break the invariants");
}

class Collector final : public ninfer::OutputSink {
public:
    void start(ninfer::GenerationStart) override {}
    void progress(ninfer::PromptProgress) override {}
    void timing(ninfer::GenerationTimingObservation) override {}
    void publish(ninfer::OutputDelta delta) override {
        if (delta.channel != ninfer::OutputChannel::Content) { return; }
        text += delta.text;
        records.insert(records.end(), delta.logprobs.begin(), delta.logprobs.end());
        // A record arrives with its token's first byte: what the records spell so far agrees with
        // the text so far and runs past it by less than one token.
        const std::string spelled = joined(records);
        const std::size_t common  = std::min(spelled.size(), text.size());
        ordered                   = ordered && spelled.compare(0, common, text, 0, common) == 0 &&
                  (records.empty() || spelled.size() < text.size() + records.back().bytes.size());
    }
    std::string text;
    std::vector<ninfer::TokenLogprob> records;
    bool ordered = true;
};

bool same_records(const std::vector<ninfer::TokenLogprob>& a,
                  const std::vector<ninfer::TokenLogprob>& b) {
    if (a.size() != b.size()) { return false; }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const bool both_nan = std::isnan(a[i].logprob) && std::isnan(b[i].logprob);
        if (a[i].id != b[i].id || (!both_nan && a[i].logprob != b[i].logprob) ||
            a[i].top_ids != b[i].top_ids || a[i].top_values != b[i].top_values) {
            return false;
        }
    }
    return true;
}

// A scored prompt has a record per token, the first without a log probability or alternatives.
// At the reply's positions the scoring pass's most likely token is the one the decode drew
// wherever it leads its runner-up clearly, and the reply's log probabilities stay near the
// decode's: the prompt route computes those positions in steps of up to 256 tokens, the decode
// one at a time. Scoring leaves nothing behind and reads the same records beside a request that
// decodes. An Engine that does not score prompts refuses the request.
void check_prompt_scoring(ninfer::Engine& engine, const std::string& question,
                          const ninfer::GenerationResult& greedy) {
    const ninfer::PreparedPrompt asked = engine.prepare(prompt(question));
    std::vector<ninfer::TokenId> ids(asked.token_ids().begin(), asked.token_ids().end());
    const std::size_t prompt_n = ids.size();
    ids.insert(ids.end(), greedy.generated_token_ids.begin(), greedy.generated_token_ids.end());
    ninfer::RequestOptions scoring            = request(false, 0);
    scoring.execution.requested_output_tokens = 0;
    scoring.execution.prompt_logprobs         = true;
    if (!engine.scores_prompts()) {
        bool refused = false;
        try {
            (void)engine.generate(engine.prepare_tokens(ids, false), scoring);
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "an Engine that does not score prompts refuses prompt_logprobs");
        return;
    }

    const ninfer::GenerationResult scored =
        engine.generate(engine.prepare_tokens(ids, false), scoring);
    const std::vector<ninfer::TokenLogprob>& records = scored.prompt_logprobs;
    check(records.size() == ids.size() && scored.generated_token_ids.empty() &&
              scored.finish_reason == ninfer::FinishReason::OutputLimit,
          "a scored prompt has a record per token and generates nothing");
    if (records.size() != ids.size()) { return; }
    check(std::isnan(records.front().logprob) && records.front().top_ids[0] < 0,
          "the first prompt token has no log probability");
    bool named = true;
    for (std::size_t i = 0; i < ids.size(); ++i) { named = named && records[i].id == ids[i]; }
    check(named, "the records name the prompt's tokens");

    // The content records follow a reasoning block when the reply has one.
    const std::vector<ninfer::TokenLogprob>& decoded = greedy.content_logprobs;
    const std::size_t generated                      = greedy.generated_token_ids.size();
    std::size_t offset                               = 0;
    for (; offset + decoded.size() <= generated; ++offset) {
        bool aligned = true;
        for (std::size_t i = 0; aligned && i < decoded.size(); ++i) {
            aligned = greedy.generated_token_ids[offset + i] == decoded[i].id;
        }
        if (aligned) { break; }
    }
    check(offset + decoded.size() <= generated, "the content records follow the reply's tokens");
    if (offset + decoded.size() > generated) { return; }
    const std::vector<ninfer::TokenLogprob> answer(records.begin() + std::ptrdiff_t(prompt_n),
                                                   records.end());
    const std::vector<ninfer::TokenLogprob> content(
        answer.begin() + std::ptrdiff_t(offset),
        answer.begin() + std::ptrdiff_t(offset + decoded.size()));
    check_records(content, false, "scored reply");
    std::size_t same_top = 0, clear = 0, clear_same = 0;
    double total = 0.0, most = 0.0;
    for (std::size_t i = 0; i < generated; ++i) {
        const ninfer::TokenLogprob& record = answer[i];
        const bool top                     = record.top_ids[0] == record.id;
        same_top += top ? 1U : 0U;
        if (record.top_ids[1] < 0 || record.top_values[0] - record.top_values[1] > 1.0F) {
            ++clear;
            clear_same += top ? 1U : 0U;
        }
        if (i >= offset && i < offset + decoded.size()) {
            const double gap = std::abs(double(record.logprob) - decoded[i - offset].logprob);
            total += gap;
            most = std::max(most, gap);
        }
    }
    const double mean = decoded.empty() ? 0.0 : total / double(decoded.size());
    std::cout << "scored: " << prompt_n << " prompt tokens and " << generated << " reply tokens, "
              << same_top << " with the decode's token on top (" << clear_same << " of " << clear
              << " clear), |logprob - decode's| mean " << mean << " max " << most << '\n';
    check(clear_same == clear, "a clear leader of the scoring pass is the decoded token");
    check(mean < 0.1, "the reply's scored log probabilities stay near the decode's");

    // Beside a request that decodes: the same records, and the other request's own tokens.
    auto again  = engine.submit(engine.prepare_tokens(ids, false), scoring);
    auto beside = engine.submit(engine.prepare(prompt(question)), request(false, 96));
    const ninfer::GenerationResult again_result  = again.wait();
    const ninfer::GenerationResult beside_result = beside.wait();
    check(same_records(again_result.prompt_logprobs, records),
          "a scored prompt beside a decoding request reads the same records");
    check(beside_result.generated_token_ids == greedy.generated_token_ids &&
              beside_result.prompt_logprobs.empty(),
          "a request beside a scored prompt decodes as alone");

    // One token to generate: the prompt's records, then the token its last position predicts.
    ninfer::RequestOptions next            = scoring;
    next.execution.requested_output_tokens = 1;
    std::vector<ninfer::TokenId> alone(ids.begin(), ids.begin() + std::ptrdiff_t(prompt_n));
    const ninfer::GenerationResult first =
        engine.generate(engine.prepare_tokens(std::move(alone), false), next);
    check(first.prompt_logprobs.size() == prompt_n && first.generated_token_ids.size() == 1,
          "a scored prompt with one output token generates it after the prompt's records");
}

int run() {
    const char* artifact = std::getenv("NINFER_LOGPROBS_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') { return 77; }
    ninfer::Engine engine(engine_options(artifact));
    const std::string question =
        "Write three sentences about the history of the printing press, plainly.";

    // Greedy: the records spell the content exactly and repeat run to run; gathering them changes
    // nothing that is generated.
    const ninfer::GenerationResult greedy = engine.generate(engine.prepare(prompt(question)),
                                                            request(true, 96));
    std::cout << "greedy: " << greedy.generated_token_ids.size() << " tokens, "
              << greedy.content_logprobs.size() << " records, speculative rounds "
              << greedy.speculative.rounds << '\n';
    check(!greedy.content_logprobs.empty(), "greedy request produced records");
    check(greedy.content_logprobs.size() <= greedy.generated_token_ids.size(),
          "no more records than generated tokens");
    check(joined(greedy.content_logprobs) == greedy.content,
          "the records' bytes spell the content");
    check_records(greedy.content_logprobs, true, "greedy");
    const ninfer::GenerationResult again = engine.generate(engine.prepare(prompt(question)),
                                                           request(true, 96));
    bool same = again.content_logprobs.size() == greedy.content_logprobs.size();
    for (std::size_t i = 0; same && i < greedy.content_logprobs.size(); ++i) {
        same = again.content_logprobs[i].id == greedy.content_logprobs[i].id &&
               std::abs(again.content_logprobs[i].logprob - greedy.content_logprobs[i].logprob) <
                   1e-4F;
    }
    check(same, "greedy records repeat run to run");
    const ninfer::GenerationResult plain = engine.generate(engine.prepare(prompt(question)),
                                                           request(false, 96));
    check(plain.content_logprobs.empty(), "a request without logprobs gathers none");
    check(plain.generated_token_ids == greedy.generated_token_ids,
          "gathering logprobs does not change the generated tokens");

    // Prompt scoring (ExecutionOptions::prompt_logprobs): the greedy reply read back after its
    // prompt, teacher-forced, and the prompt alone with one token to generate.
    check_prompt_scoring(engine, question, greedy);

    // Sampling with penalties: the drawn token is always among the reported alternatives.
    ninfer::RequestOptions sampled             = request(true, 96);
    sampled.execution.sampling.temperature      = 0.8F;
    sampled.execution.sampling.top_p            = 0.95F;
    sampled.execution.sampling.top_k            = 20;
    sampled.execution.sampling.presence_penalty = 1.0F;
    sampled.execution.sampling.seed             = 7;
    const ninfer::GenerationResult drawn =
        engine.generate(engine.prepare(prompt(question)), sampled);
    check_records(drawn.content_logprobs, false, "sampled");
    check(joined(drawn.content_logprobs) == drawn.content, "sampled records spell the content");

    // Streaming carries the same records, each no earlier than its text.
    Collector collector;
    auto handle = engine.submit(engine.prepare(prompt(question)), request(true, 96),
                                ninfer::OutputConsumerMode::Streaming);
    const ninfer::GenerationResult streamed = handle.wait(&collector);
    check(collector.ordered, "a streamed record arrived before its text");
    check(joined(collector.records) == joined(streamed.content_logprobs) &&
              collector.records.size() == streamed.content_logprobs.size(),
          "streamed records match the aggregate ones");

    // A stop string drops the records of the tokens it cuts.
    if (greedy.content.size() > 40) {
        ninfer::RequestOptions stopped = request(true, 96);
        stopped.stop.strings.push_back(ninfer::StopString{.text = greedy.content.substr(30, 4)});
        const ninfer::GenerationResult cut =
            engine.generate(engine.prepare(prompt(question)), stopped);
        const std::string spelled = joined(cut.content_logprobs);
        check(cut.finish_reason == ninfer::FinishReason::StopString, "the stop string matched");
        check(spelled.starts_with(cut.content) &&
                  (cut.content_logprobs.empty() ||
                   spelled.size() < cut.content.size() + cut.content_logprobs.back().bytes.size()),
              "only the token the cut runs through keeps its record past the cut");
    }

    // Requests decoded in one batch each read their own row: the records of two of them spell their
    // own content, and a third beside them that does not ask gathers none.
    auto left  = engine.submit(engine.prepare(prompt(question)), request(true, 64));
    auto right = engine.submit(engine.prepare(prompt("Count from one to twenty in words.")),
                               request(true, 64));
    auto quiet = engine.submit(engine.prepare(prompt("Name the planets of the solar system.")),
                               request(false, 64));
    const ninfer::GenerationResult left_result  = left.wait();
    const ninfer::GenerationResult right_result = right.wait();
    const ninfer::GenerationResult quiet_result = quiet.wait();
    check_records(left_result.content_logprobs, true, "batched left");
    check_records(right_result.content_logprobs, true, "batched right");
    check(!left_result.content_logprobs.empty() && !right_result.content_logprobs.empty() &&
              joined(left_result.content_logprobs) == left_result.content &&
              joined(right_result.content_logprobs) == right_result.content,
          "batched records spell their own request's content");
    check(quiet_result.content_logprobs.empty() && !quiet_result.content.empty(),
          "a batched request without logprobs gathers none");

    // Under a JSON grammar the mask removes tokens from the distribution: every alternative for the
    // first token opens the object, after optional whitespace.
    ninfer::RequestOptions json           = request(true, 48);
    json.execution.structured_output.kind = ninfer::StructuredOutputKind::JsonObject;
    const ninfer::GenerationResult object =
        engine.generate(engine.prepare(prompt("Name one color.")), json);
    std::cout << "json: " << object.content << '\n';
    check_records(object.content_logprobs, true, "json");
    bool opens = !object.content_logprobs.empty();
    for (std::size_t k = 0; opens && k < ninfer::kMaximumTokenLogprobs; ++k) {
        const ninfer::TokenLogprob& first = object.content_logprobs.front();
        if (first.top_ids[k] < 0) { break; }
        const std::string& bytes = first.top_bytes[k];
        const std::size_t text   = bytes.find_first_not_of(" \t\r\n");
        opens                    = text == std::string::npos || bytes[text] == '{';
    }
    check(opens, "the grammar's mask reached the gather");

    // Two constrained requests admitted together: on a Qwen3.5-core model under the hybrid cache
    // (the server's default) their prompts share one prefill pass, whose rows each sample under
    // their own lane's first mask. A drafter's prompt work keeps a drafting request's last chunk
    // out of a shared pass (only requests that draft nothing share one), and the legacy cache
    // splits a chat prompt at its turn closure, which no shared pass crosses.
    {
        const ninfer::RuntimeStats before = engine.runtime_stats();
        std::vector<ninfer::GenerationSubmission> group;
        for (const char* question : {"Name one color.", "Name one animal."}) {
            group.push_back(ninfer::GenerationSubmission{.prompt = engine.prepare(prompt(question)),
                                                         .options = json});
        }
        std::size_t index = 0;
        for (ninfer::GenerationHandle& handle : engine.submit_group(std::move(group))) {
            const ninfer::GenerationResult result = handle.wait();
            const std::string label               = "grouped json " + std::to_string(index++);
            std::cout << label << ": " << result.content << '\n';
            check_records(result.content_logprobs, true, label);
            bool masked = !result.content_logprobs.empty();
            for (std::size_t k = 0; masked && k < ninfer::kMaximumTokenLogprobs; ++k) {
                const ninfer::TokenLogprob& first = result.content_logprobs.front();
                if (first.top_ids[k] < 0) { break; }
                const std::string& bytes = first.top_bytes[k];
                const std::size_t text   = bytes.find_first_not_of(" \t\r\n");
                masked                   = text == std::string::npos || bytes[text] == '{';
            }
            check(masked, label + ": its own mask reached the shared pass");
        }
        const ninfer::RuntimeStats after = engine.runtime_stats();
        const std::uint64_t passes = after.shared_prefill_passes - before.shared_prefill_passes;
        const std::uint64_t requests =
            after.shared_prefill_requests - before.shared_prefill_requests;
        std::cout << "grouped json: " << passes << " shared passes of " << requests
                  << " requests\n";
        const char* cache         = std::getenv("NINFER_LOGPROBS_CONTEXT_CACHE");
        const char* spec          = std::getenv("NINFER_LOGPROBS_SPECULATIVE");
        const bool hybrid         = cache != nullptr && std::string_view(cache) == "hybrid";
        const bool drafting       = spec != nullptr && *spec != '\0';
        const std::uint32_t limit = engine.branch_token_limit();
        if (hybrid && !drafting && limit != 0 &&
            limit != std::numeric_limits<std::uint32_t>::max()) {
            check(passes == 1 && requests == 2, "the constrained requests shared one prefill pass");
        }
    }

    // Schemas whose root is not an object constrain the answer from its first token: every
    // alternative for it opens the root's value, and the answer is that value.
    const std::string notes_question =
        "List three short notes about running a local LLM on one GPU. JSON only.";
    const auto first_opens_with = [](const ninfer::GenerationResult& result, char open) {
        if (result.content_logprobs.empty()) { return false; }
        const ninfer::TokenLogprob& first = result.content_logprobs.front();
        for (std::size_t k = 0; k < ninfer::kMaximumTokenLogprobs; ++k) {
            if (first.top_ids[k] < 0) { break; }
            const std::string& bytes = first.top_bytes[k];
            const std::size_t text   = bytes.find_first_not_of(" \t\r\n");
            if (text != std::string::npos && bytes[text] != open) { return false; }
        }
        return true;
    };
    const auto trimmed = [](const std::string& text) {
        const std::size_t begin = text.find_first_not_of(" \t\r\n");
        const std::size_t end   = text.find_last_not_of(" \t\r\n");
        return begin == std::string::npos ? std::string() : text.substr(begin, end - begin + 1);
    };
    ninfer::RequestOptions list           = request(true, 160);
    list.execution.structured_output.kind = ninfer::StructuredOutputKind::JsonSchema;
    list.execution.structured_output.schema =
        R"({"type":"array","items":{"type":"string"},"minItems":3,"maxItems":3})";
    list.execution.structured_output.strict = true;
    const ninfer::GenerationResult notes =
        engine.generate(engine.prepare(prompt(notes_question)), list);
    std::cout << "array: " << notes.content << '\n';
    check(first_opens_with(notes, '['), "an array root's mask reached the first token");
    check(trimmed(notes.content).starts_with('[') &&
              (notes.finish_reason != ninfer::FinishReason::StopToken ||
               trimmed(notes.content).ends_with(']')),
          "an array root's answer is an array");

    ninfer::RequestOptions text             = request(true, 96);
    text.execution.structured_output.kind   = ninfer::StructuredOutputKind::JsonSchema;
    text.execution.structured_output.schema = R"({"type":"string","minLength":10,"maxLength":100})";
    const ninfer::GenerationResult note =
        engine.generate(engine.prepare(prompt(notes_question)), text);
    std::cout << "string: " << note.content << '\n';
    check(first_opens_with(note, '"'), "a string root's mask reached the first token");

    ninfer::RequestOptions count             = request(true, 16);
    count.execution.structured_output.kind   = ninfer::StructuredOutputKind::JsonSchema;
    count.execution.structured_output.schema = R"({"type":"integer","minimum":1,"maximum":5})";
    const ninfer::GenerationResult number    = engine.generate(
        engine.prepare(prompt("How many notes is a short list? JSON only.")), count);
    std::cout << "integer: " << number.content << '\n';
    const std::string digits = trimmed(number.content);
    check(number.finish_reason == ninfer::FinishReason::StopToken && digits.size() == 1 &&
              digits[0] >= '1' && digits[0] <= '5',
          "an integer root's answer is an integer within its bounds");

    // The structured requests leave nothing on their lanes: the plain request decodes as before.
    const ninfer::GenerationResult after =
        engine.generate(engine.prepare(prompt(question)), request(false, 96));
    check(after.generated_token_ids == greedy.generated_token_ids && after.content_logprobs.empty(),
          "a plain request after structured ones is unconstrained and gathers no records");
    return g_failures == 0 ? 0 : 1;
}

} // namespace

NINFER_GUARDED_TEST_MAIN(run)
