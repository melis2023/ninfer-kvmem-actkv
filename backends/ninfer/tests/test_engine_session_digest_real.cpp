#include "guarded_main.h"
#include "ninfer/engine.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// The session a finished request reports is the one its context-cache cell keeps, on a real model
// through the public Engine, for any model family: a reply that an output limit ends, in a
// speculative round or not, names the prompt and every generated token (the Qwen3.5 core's
// sessions) or every one but the last, which no step reads (the other cores'), slot_states() lists
// that session under the reply's slot, and a save guarded by the reply's digest takes it. A reply
// that a stop string ends names what its cell keeps as well. Output limits from
// NINFER_DIGEST_TOKENS to twelve tokens past it end in every position of a round. Then a cleared
// context cache keeps no session, the same prompt is read whole and answered as its first whole
// read was, and a repeat of it resumes in the cache again. Whether a reply that resumed in the
// cache equals the whole read is only reported: a resumed prompt computes in other chunks.
//   NINFER_DIGEST_ARTIFACT        the artifact (skipped without one)
//   NINFER_DIGEST_NGRAM_TABLE     a Qwen3.8-Flash-Next table artifact, or off: without the table
//   NINFER_DIGEST_SPECULATIVE     mtp | dflash | dflash2 | dspark | lookup: speculative rounds of
//                                 NINFER_DIGEST_DRAFTS tokens (3 by default)
//   NINFER_DIGEST_DEVICES         device indices, comma separated
//   NINFER_DIGEST_TENSOR_PARALLEL 1: the devices share every layer (tensor parallelism)
//   NINFER_DIGEST_EXPERTS         host | disk: where the routed experts stay
//   NINFER_DIGEST_NOTES           a count of numbered notes that open the prompt, for a core that
//                                 keeps no prompt shorter than its stored minimum (1,024 tokens
//                                 for Flint's and Mistral 5 Nano's)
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
    if (const auto experts = variable("NINFER_DIGEST_EXPERTS"); !experts.empty()) {
        options.expert_residency =
            experts == "disk" ? ninfer::ExpertResidency::Disk : ninfer::ExpertResidency::Host;
    }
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
    std::string text;
    if (const auto notes = variable("NINFER_DIGEST_NOTES"); !notes.empty()) {
        const unsigned long count = std::stoul(std::string(notes));
        for (unsigned long i = 1; i <= count; ++i) {
            text += "Note " + std::to_string(i) + ": the keeper wound clock number " +
                    std::to_string(i) + " at dawn.\n";
        }
    }
    text += "Tell a long story about a lighthouse keeper who repairs clocks. Use many short "
            "sentences.";
    ninfer::PromptInput input;
    input.messages.push_back(ninfer::ChatMessage{
        .role  = ninfer::ChatRole::User,
        .parts = {ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = std::move(text)}}});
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
    const auto options = engine_options(artifact);
    ninfer::Engine engine(options);
    const auto memory = engine.memory_summary();
    const auto family = engine.load_summary().architecture;
    if (family == "MuseGlimmerForCausalLM" || family == "FlintForCausalLM") {
        check(memory.kv_cache == ninfer::KvCacheStorage::Float16,
              "the default cache reports its physical FP16 storage");
    }
    if (options.tensor_parallel && (family == "MuseGlimmerForCausalLM" ||
                                    family == "Mistral5ForCausalLM" || family == "FlintForCausalLM")) {
        check(memory.devices.size() == options.devices.size(), "memory covers all tensor ranks");
        std::uint64_t total = 0;
        for (std::size_t r = 0; r < memory.devices.size(); ++r) {
            const auto& rank = memory.devices[r];
            check(r < options.devices.size() && rank.device == options.devices[r],
                  "device order follows the requested split");
            check(rank.workspace.capacity_bytes > 0, "each rank has its own workspace");
            total += rank.sequence.capacity_bytes;
        }
        check(total == memory.kv_payload_bytes, "per-device state accounts for the whole cache");
    }
    for (const auto& device : memory.devices) {
        std::cout << "device " << device.device << " workspace "
                  << device.workspace.capacity_bytes << " bytes\n";
    }
    std::uint32_t rounds = 0, mismatches = 0;
    std::optional<bool> keeps_last;
    std::optional<std::vector<ninfer::TokenId>> first_read; // the first reply, of a prompt read whole
    std::string reply_text;
    for (std::uint32_t limit = from; limit < from + 12; ++limit) {
        auto prompt = engine.prepare(story());
        std::vector<ninfer::TokenId> ledger(prompt.token_ids().begin(), prompt.token_ids().end());
        const auto reply = engine.generate(std::move(prompt), request(limit));
        rounds += reply.speculative.rounds;
        const std::string label = "limit " + std::to_string(limit);
        if (limit == from) {
            check(reply.reused_prompt_tokens == 0, "the first request reads its prompt whole");
            first_read = reply.generated_token_ids;
        }
        check(reply.finish_reason == ninfer::FinishReason::OutputLimit &&
                  reply.generated_token_ids.size() == limit,
              label + " ends at its output limit");
        if (reply.generated_token_ids.empty()) { continue; }
        ledger.insert(ledger.end(), reply.generated_token_ids.begin(),
                      reply.generated_token_ids.end() - 1);
        // Every reply of one Engine keeps the same part: the first decides which.
        std::vector<ninfer::TokenId> whole = ledger;
        whole.push_back(reply.generated_token_ids.back());
        if (!keeps_last) { keeps_last = reply.session_digest == digest(whole); }
        if (*keeps_last) { ledger = std::move(whole); }
        const bool same = reply.session_digest == digest(ledger);
        mismatches += same ? 0U : 1U;
        std::cout << label << ": reused " << reply.reused_prompt_tokens << ", "
                  << reply.speculative.rounds << " rounds, digest "
                  << reply.session_digest << (same ? " =" : " !=") << " ledger "
                  << digest(ledger) << " (" << ledger.size() << " tokens)\n";
        check(same, label + ": the reply's digest is that of its prompt and its tokens");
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
    const auto warm = engine.generate(engine.prepare(story()), request(from));
    check(warm.reused_prompt_tokens > 0, "a repeated prompt resumes in the context cache");
    engine.clear_context_cache();
    for (const ninfer::SlotState& state : engine.slot_states()) {
        check(!state.retained, "a cleared context cache keeps no session");
    }
    const auto cold = engine.generate(engine.prepare(story()), request(from));
    check(cold.reused_prompt_tokens == 0, "a cleared context cache offers no prefix");
    check(first_read && cold.generated_token_ids == *first_read,
          "the reply after a clear is the one the first whole read gave");
    // With the routed experts off the GPU a sequence core keeps an image only where a prompt step
    // ends (MessageCheckpoint::on_steps), so a prompt read whole in one step keeps none; the next
    // request of it keeps one where it departs from the reply, and the one after that resumes
    // there, as before the clear.
    auto again           = engine.generate(engine.prepare(story()), request(from));
    std::uint32_t repeat = 1;
    if (again.reused_prompt_tokens == 0) {
        again  = engine.generate(engine.prepare(story()), request(from));
        repeat = 2;
    }
    check(again.reused_prompt_tokens > 0, "the cache fills again after a clear");
    std::cout << "clear: reused " << warm.reused_prompt_tokens << " before, "
              << cold.reused_prompt_tokens << " after, " << again.reused_prompt_tokens
              << " on repeat " << repeat << "; the reply that resumed at "
              << warm.reused_prompt_tokens << " tokens "
              << (warm.generated_token_ids == cold.generated_token_ids ? "equals" : "differs from")
              << " the whole read\n";
    std::cout << "SESSION_DIGEST rounds=" << rounds << " mismatches=" << mismatches
              << " failures=" << g_failures << '\n';
    return g_failures == 0 ? 0 : 1;
}

} // namespace

NINFER_GUARDED_TEST_MAIN(run)
