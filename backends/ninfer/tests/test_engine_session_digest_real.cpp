#include "guarded_main.h"
#include "ninfer/engine.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// The session a finished request reports is the one its context-cache cell keeps, on a real model
// through the public Engine, for any model family: a reply that an output limit ends, in a
// speculative round or not, names the prompt and every generated token but the last (which no
// step reads), slot_states() lists that session under the reply's slot, and a save guarded by the
// reply's digest takes it. A reply that a stop string ends names what its cell keeps as well.
// Output limits from NINFER_DIGEST_TOKENS to twelve tokens past it end in every position of a
// round.
//   NINFER_DIGEST_ARTIFACT        the artifact (skipped without one)
//   NINFER_DIGEST_NGRAM_TABLE     a Qwen3.8-Flash-Next table artifact, or off: without the table
//   NINFER_DIGEST_SPECULATIVE     mtp | dflash | dflash2 | dspark | lookup: speculative rounds of
//                                 NINFER_DIGEST_DRAFTS tokens (3 by default)
//   NINFER_DIGEST_DEVICES         device indices, comma separated
//   NINFER_DIGEST_TENSOR_PARALLEL 1: the devices share every layer (tensor parallelism)
//   NINFER_DIGEST_TOKENS          the first output limit, 24 by default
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

// FNV-1a 64 over the little-endian token id bytes, as SlotState::session_digest spells it.
std::string digest(std::span<const ninfer::TokenId> tokens) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const ninfer::TokenId token : tokens) {
        const auto value = static_cast<std::uint32_t>(token);
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= static_cast<std::uint8_t>(value >> shift);
            hash *= 1099511628211ULL;
        }
    }
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(hash));
    return text;
}

ninfer::EngineOptions engine_options(const char* artifact) {
    ninfer::EngineOptions options;
    options.artifact_path         = artifact;
    options.max_context           = 4096;
    options.kv_capacity           = ninfer::KvCapacityPolicy::explicit_capacity(4096);
    options.max_concurrency       = 1;
    options.max_pending_requests  = 1;
    options.context_cache.enabled = true;
    if (const auto devices = variable("NINFER_DIGEST_DEVICES"); !devices.empty()) {
        const std::string list(devices);
        for (std::size_t begin = 0; begin < list.size();) {
            const auto end = list.find(',', begin);
            options.devices.push_back(std::stoi(list.substr(begin, end - begin)));
            if (end == std::string::npos) { break; }
            begin = end + 1;
        }
    }
    if (variable("NINFER_DIGEST_TENSOR_PARALLEL") == "1") { options.tensor_parallel = true; }
    if (const auto table = variable("NINFER_DIGEST_NGRAM_TABLE"); table == "off") {
        options.ngram_table.disabled = true;
    } else if (!table.empty()) {
        options.ngram_table.path = std::string(table);
    }
    if (const auto backend = variable("NINFER_DIGEST_SPECULATIVE"); !backend.empty()) {
        const auto drafts = variable("NINFER_DIGEST_DRAFTS");
        const std::uint32_t count =
            drafts.empty() ? 3U : static_cast<std::uint32_t>(std::stoul(std::string(drafts)));
        if (backend == "lookup") {
            options.speculative.lookup_ngram        = 3;
            options.speculative.lookup_draft_tokens = count;
        } else {
            options.speculative.backend = backend == "mtp"       ? ninfer::SpeculativeBackend::Mtp
                                          : backend == "dflash"  ? ninfer::SpeculativeBackend::DFlash
                                          : backend == "dflash2" ? ninfer::SpeculativeBackend::DFlash2
                                                                 : ninfer::SpeculativeBackend::DSpark;
            options.speculative.draft_tokens = count;
        }
    }
    return options;
}

ninfer::PromptInput story() {
    ninfer::PromptInput input;
    input.messages.push_back(ninfer::ChatMessage{
        .role  = ninfer::ChatRole::User,
        .parts = {ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text,
            .text = "Tell a long story about a lighthouse keeper who repairs clocks. Use many short "
                    "sentences."}}});
    input.options.enable_thinking = false;
    return input;
}

ninfer::RequestOptions request(std::uint32_t count) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = count;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = true;
    options.stop.include_model_defaults       = false;
    return options;
}

// The reply's session as slot_states() lists it and as a save guarded by its digest writes it;
// `depth`, when given, is the session's expected length.
void check_retained(ninfer::Engine& engine, const ninfer::GenerationResult& reply,
                    const std::filesystem::path& file, std::uint32_t depth,
                    const std::string& label) {
    check(reply.slot >= 0 && reply.session_digest.size() == 16, label + " reports its slot");
    if (reply.slot < 0) { return; }
    const auto slot   = static_cast<std::uint32_t>(reply.slot);
    const auto states = engine.slot_states();
    check(slot < states.size() && states[slot].retained &&
              states[slot].session_digest == reply.session_digest,
          label + ": the slot lists the reply's session");
    if (slot < states.size() && depth != 0) {
        check(states[slot].prompt_tokens == depth, label + ": the slot keeps the expected depth");
    }
    try {
        const auto saved = engine.save_slot(slot, file.string(), reply.session_digest);
        check(saved.session_digest == reply.session_digest && (depth == 0 || saved.tokens == depth),
              label + ": the guarded save writes the reply's session");
    } catch (const ninfer::SlotSessionMismatch& error) {
        check(false, label + ": the guarded save refused the reply's digest: " + error.what());
    }
    std::filesystem::remove(file);
}

int run() {
    const char* artifact = std::getenv("NINFER_DIGEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cerr << "SKIP: NINFER_DIGEST_ARTIFACT is not set\n";
        return 77;
    }
    const auto first_limit = variable("NINFER_DIGEST_TOKENS");
    const std::uint32_t from =
        first_limit.empty() ? 24U : static_cast<std::uint32_t>(std::stoul(std::string(first_limit)));
    const auto file = std::filesystem::temp_directory_path() /
                      ("ninfer-digest-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                       ".slot");
    ninfer::Engine engine(engine_options(artifact));
    for (const auto& device : engine.memory_summary().devices) {
        std::cout << "device " << device.device << " workspace "
                  << device.workspace.capacity_bytes << " bytes\n";
    }
    std::uint32_t rounds = 0, mismatches = 0;
    std::string reply_text;
    for (std::uint32_t limit = from; limit < from + 12; ++limit) {
        auto prompt = engine.prepare(story());
        std::vector<ninfer::TokenId> ledger(prompt.token_ids().begin(), prompt.token_ids().end());
        const auto reply = engine.generate(std::move(prompt), request(limit));
        rounds += reply.speculative.rounds;
        const std::string label = "limit " + std::to_string(limit);
        check(reply.finish_reason == ninfer::FinishReason::OutputLimit &&
                  reply.generated_token_ids.size() == limit,
              label + " ends at its output limit");
        if (reply.generated_token_ids.empty()) { continue; }
        ledger.insert(ledger.end(), reply.generated_token_ids.begin(),
                      reply.generated_token_ids.end() - 1);
        const bool same = reply.session_digest == digest(ledger);
        mismatches += same ? 0U : 1U;
        std::cout << label << ": " << reply.speculative.rounds << " rounds, digest "
                  << reply.session_digest << (same ? " =" : " !=") << " ledger "
                  << digest(ledger) << " (" << ledger.size() << " tokens)\n";
        check(same, label + ": the reply's digest is that of its prompt and its tokens but the last");
        check_retained(engine, reply, file, static_cast<std::uint32_t>(ledger.size()), label);
        reply_text = reply.content;
    }
    // A stop string from the last reply, late in it: the turn ends where its match began, and
    // the session its cell keeps is the one the reply names.
    const std::size_t at = reply_text.size() * 3 / 4;
    if (reply_text.size() >= at + 6) {
        auto stopped = request(from + 12);
        stopped.stop.strings.push_back(ninfer::StopString{.text = reply_text.substr(at, 6)});
        const auto reply = engine.generate(engine.prepare(story()), stopped);
        rounds += reply.speculative.rounds;
        check(reply.finish_reason == ninfer::FinishReason::StopString,
              "the stop string ends the reply");
        check_retained(engine, reply, file, 0, "stop string");
    }
    if (!variable("NINFER_DIGEST_SPECULATIVE").empty()) {
        check(rounds > 0, "the replies decode in speculative rounds");
    }
    std::cout << "SESSION_DIGEST rounds=" << rounds << " mismatches=" << mismatches
              << " failures=" << g_failures << '\n';
    return g_failures == 0 ? 0 : 1;
}

} // namespace

NINFER_GUARDED_TEST_MAIN(run)
