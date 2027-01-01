#include "artifact/reader.h"
#include "guarded_main.h"
#include "../real_test_env.h"
#include "ninfer/engine.h"
#include "runtime/engine/worker_fault.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <future>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

// Opt-in public Engine regression: text + MTP, with an embedded or named companion ngram table.
// The full model needs two 24 GiB cards; NINFER_FLASH_NEXT_DEVICES defaults to 0,1.
// NINFER_FLASH_NEXT_LOOP_ADAPTER runs every check with a loop adapter overlay
// (NINFER_FLASH_NEXT_LOOP_PASSES and NINFER_FLASH_NEXT_LOOP_CD_OMEGA set its run).
// NINFER_TEST_KV names the --kv-dtype (default int8).
namespace {
int failures = 0;
int target_differences = 0, batch_differences = 0;
void check(bool pass, const std::string& message) {
    if (!pass) { ++failures; std::cerr << "FAIL: " << message << '\n'; }
}

ninfer::EngineOptions options(const char* artifact, std::uint32_t drafts = 0) {
    ninfer::EngineOptions o;
    o.artifact_path = artifact;
    if (const char* table = std::getenv("NINFER_FLASH_NEXT_NGRAM_TABLE")) {
        o.ngram_table.path = table;
    }
    // A check that compares two runs of the same model needs no table: its experiment mode.
    if (const char* none = std::getenv("NINFER_FLASH_NEXT_NO_NGRAM_TABLE");
        none && std::string_view(none) == "1") {
        o.ngram_table.disabled = true;
    }
    // An FP8 artifact on sm_89 needs the A8-admitting load policy (production's
    // --ada-fp8): without it the stored A8 permissions demote to A16 and
    // moe_experts_native refuses the FP8 E4M3 experts outright.
    if (const char* ada = std::getenv("NINFER_FLASH_NEXT_ADA_FP8"); ada && *ada) {
        o.ada_fp8 = true;
    }
    if (const char* state = std::getenv("NINFER_FLASH_NEXT_GDN_FP16"); state && *state == '1') {
        o.gdn_state_fp16 = true;
    }
    const char* devices = std::getenv("NINFER_FLASH_NEXT_DEVICES");
    std::string list = devices ? devices : "0,1";
    for (std::size_t begin = 0; begin < list.size();) {
        const auto end = list.find(',', begin);
        o.devices.push_back(std::stoi(list.substr(begin, end - begin)));
        if (end == std::string::npos) { break; }
        begin = end + 1;
    }
    o.max_context = 4096;
    o.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(12288);
    o.kv_cache              = std::getenv("NINFER_TEST_KV") != nullptr ? ninfer::test::kv_from_env()
                                                                       : ninfer::KvCacheStorage::Int8Group64;
    o.max_concurrency = 3;
    o.max_pending_requests = 3;
    o.prefill_chunk = 512;
    o.structured_output = true;
    o.context_cache.enabled = false;
    o.startup_observer.callback = [](const ninfer::StartupEvent& event) {
        if (event.status == ninfer::StartupStatus::Complete) {
            std::cerr << "startup phase=" << static_cast<int>(event.phase)
                      << " seconds=" << double(event.elapsed_ns) / 1e9 << '\n';
        }
    };
    if (drafts) {
        o.speculative.backend = ninfer::SpeculativeBackend::Mtp;
        o.speculative.draft_tokens = drafts;
    }
    if (const char* adapter = std::getenv("NINFER_FLASH_NEXT_LOOP_ADAPTER"); adapter && *adapter) {
        o.loop_depth.adapter = adapter;
        if (const char* passes = std::getenv("NINFER_FLASH_NEXT_LOOP_PASSES")) {
            o.loop_depth.passes = static_cast<std::uint32_t>(std::stoul(passes));
        }
        if (const char* omega = std::getenv("NINFER_FLASH_NEXT_LOOP_CD_OMEGA")) {
            o.loop_depth.cd_omega = std::stof(omega);
        }
    }
    return o;
}

ninfer::PromptInput prompt(bool thinking = false) {
    ninfer::PromptInput input;
    input.messages.push_back(ninfer::ChatMessage{
        .role = ninfer::ChatRole::User,
        .parts = {ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text,
                  .text = "Write a Python function that merges two sorted lists. Include code only."}}});
    input.options.enable_thinking = thinking;
    return input;
}

ninfer::RequestOptions request(std::uint32_t count = 48) {
    ninfer::RequestOptions r;
    r.execution.requested_output_tokens = count;
    r.execution.sampling.temperature = 0.0F;
    r.execution.allow_prefix_reuse = false;
    r.stop.include_model_defaults = false;
    return r;
}

std::vector<ninfer::RequestOptions> cases() {
    std::vector<ninfer::RequestOptions> out;
    for (const auto count : {1U, 3U, 9U, 48U}) { out.push_back(request(count)); }
    auto penalties = request();
    penalties.execution.sampling.presence_penalty = 0.6F;
    penalties.execution.sampling.frequency_penalty = 0.2F;
    out.push_back(penalties);
    auto sampled = penalties;
    sampled.execution.sampling.temperature = 0.8F;
    sampled.execution.sampling.top_k = 20;
    sampled.execution.sampling.top_p = 0.95F;
    sampled.execution.sampling.seed = 7;
    out.push_back(sampled);
    auto json = request();
    json.execution.structured_output.kind = ninfer::StructuredOutputKind::JsonObject;
    json.stop.include_model_defaults = true;
    out.push_back(json);
    auto eos = request(256);
    eos.stop.include_model_defaults = true;
    out.push_back(eos);
    return out;
}

std::vector<ninfer::TokenId> tokens(std::size_t count, std::uint32_t seed) {
    std::vector<ninfer::TokenId> out;
    while (out.size() < count) {
        seed = seed * 1664525U + 1013904223U;
        out.push_back(static_cast<ninfer::TokenId>(1000U + (seed >> 8U) % 30000U));
    }
    return out;
}

class CancelAfterTokens final : public ninfer::OutputSink {
public:
    void start(ninfer::GenerationStart) override {}
    void progress(ninfer::PromptProgress) override {}
    void timing(ninfer::GenerationTimingObservation event) override {
        generated = event.generated_tokens;
    }
    void publish(ninfer::OutputDelta) override {}
    std::uint32_t generated = 0;
};

void sampling_test(const char* artifact) {
    for (bool graphs : {true, false}) {
        auto o = options(artifact, 1);
        o.cuda_graph_mode = graphs ? ninfer::CudaGraphMode::On : ninfer::CudaGraphMode::Off;
        ninfer::Engine engine(o);
        auto requests = cases();
        for (std::size_t c = 0; c < 5; ++c) {
            for (int repeat = 0; repeat < 2; ++repeat) {
                (void)engine.generate(engine.prepare(prompt()), requests[c]);
            }
        }
        requests[5].execution.logprobs = true;
        ninfer::GenerationResult reference;
        for (int repeat = 0; repeat < 24; ++repeat) {
            auto result = engine.generate(engine.prepare(prompt()), requests[5]);
            std::cout << "sampling graphs=" << graphs << " repeat=" << repeat << " tokens=";
            for (const auto id : result.generated_token_ids) { std::cout << id << ','; }
            std::cout << " content_bytes=" << result.content.size()
                      << " finish=" << static_cast<int>(result.finish_reason)
                      << " rounds=" << result.speculative.rounds
                      << " drafted=" << result.speculative.drafted_tokens
                      << " accepted=" << result.speculative.accepted_tokens << '\n';
            if (repeat == 0) { reference = result; continue; }
            const auto mismatch = std::mismatch(
                reference.generated_token_ids.begin(), reference.generated_token_ids.end(),
                result.generated_token_ids.begin(), result.generated_token_ids.end());
            const auto at = std::size_t(mismatch.first - reference.generated_token_ids.begin());
            if (at < reference.content_logprobs.size() && at < result.content_logprobs.size()) {
                for (std::size_t j = 0; j < ninfer::kMaximumTokenLogprobs; ++j) {
                    std::cout << "sampling difference at=" << at << " rank=" << j
                              << " first=" << reference.content_logprobs[at].top_ids[j] << ':'
                              << reference.content_logprobs[at].top_values[j]
                              << " repeated=" << result.content_logprobs[at].top_ids[j] << ':'
                              << result.content_logprobs[at].top_values[j] << '\n';
                }
            }
            check(result.generated_token_ids == reference.generated_token_ids &&
                      result.content == reference.content &&
                      result.finish_reason == reference.finish_reason,
                  "seeded sampling repeats, graphs=" + std::to_string(graphs));
        }
    }
}

void cache_test(const char* artifact) {
    const bool compare_only = std::getenv("NINFER_FLASH_NEXT_CACHE_COMPARE_ONLY") != nullptr;
    const auto directory = std::filesystem::temp_directory_path() /
        ("ninfer-flash-cache-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directory(directory);
    const auto first = tokens(700, 1);
    auto extended = first;
    const auto suffix = tokens(30, 2);
    extended.insert(extended.end(), suffix.begin(), suffix.end());
    const auto pressure = tokens(700, 3);
    auto r = request(8);
    r.execution.allow_prefix_reuse = true;
    std::vector<ninfer::TokenId> enabled_reference, disabled_reference, prefix_reference;
    for (bool disabled : {false, true}) {
        if (disabled && compare_only) { continue; }
        auto o = options(artifact, 4);
        o.max_concurrency = 1;
        o.ngram_table.disabled = disabled;
        if (disabled) { o.ngram_table.path.clear(); }
        ninfer::Engine engine(o);
        auto result = engine.generate(engine.prepare_tokens(extended), r);
        (disabled ? disabled_reference : enabled_reference) = result.generated_token_ids;
    }
    auto cached = options(artifact, 4);
    cached.max_concurrency = 1;
    cached.context_cache.enabled = true;
    // One ~130 MiB image fits, two do not: exercise real spill rather than disable all storage.
    cached.context_cache.host_cache_budget_bytes = 192ULL << 20;
    cached.context_cache.disk_kv_path = directory;
    cached.context_cache.disk_kv_restore = true;
    {
        ninfer::Engine engine(cached);
        // An uncached request must leave no live endpoint and no image when another
        // request takes its slot. Continue the exact tokens that the executor saw.
        for (bool evict : {false, true}) {
            auto raw = tokens(700, evict ? 27 : 26);
            const auto once = engine.generate(engine.prepare_tokens(raw, false), r);
            check(once.reused_prompt_tokens == 0 && once.slot == -1 && once.session_digest.empty(),
                  "an uncached request does not publish a session");
            if (evict) { (void)engine.generate(engine.prepare_tokens(tokens(131, 28)), r); }
            raw.insert(raw.end(), once.generated_token_ids.begin(), once.generated_token_ids.end());
            raw.insert(raw.end(), suffix.begin(), suffix.end());
            const auto next = engine.generate(engine.prepare_tokens(std::move(raw)), r);
            check(next.reused_prompt_tokens == 0, "an uncached endpoint cannot serve a continuation");
        }
        (void)engine.generate(engine.prepare_tokens(first), r);
        // Another prompt takes the sequence, which keeps the first prompt's state in the store: a
        // prompt that continues from the end of the sequence's last prompt resumes there in place
        // and stores no image of it.
        (void)engine.generate(engine.prepare_tokens(pressure), r);
        const auto live = engine.generate(engine.prepare_tokens(extended), r);
        check(live.reused_prompt_tokens == first.size(),
              "the first Engine resumes from the stored 700-token prefix");
        prefix_reference = live.generated_token_ids;
        std::cout << "CACHE_LIVE_EQUALS_COLD " << (prefix_reference == enabled_reference) << '\n';
    }
    std::size_t files = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(directory)) {
        files += entry.path().extension() == ".img" ? 1 : 0;
    }
    check(files > 0, "the host budget spills actual images to disk");
    {
        ninfer::Engine engine(cached);
        const auto restored = engine.generate(engine.prepare_tokens(extended), r);
        check(restored.reused_prompt_tokens == first.size(), "restart restores the same disk prefix");
        // Cold prefill uses 512+218 columns; prefix reuse uses 512+188, then 30.
        // Compare the same computation history across live and disk state. Record cold
        // differences separately under the numerical, fixed-mode repeatability contract.
        check(restored.generated_token_ids == prefix_reference,
              "disk-restored MTP continuation agrees with the live prefix state");
        std::cout << "CACHE_RESTORED_EQUALS_LIVE " << (restored.generated_token_ids == prefix_reference)
                  << " restored_tokens=";
        for (const auto token : restored.generated_token_ids) { std::cout << token << ','; }
        std::cout << " live_tokens=";
        for (const auto token : prefix_reference) { std::cout << token << ','; }
        std::cout << " cold_tokens=";
        for (const auto token : enabled_reference) { std::cout << token << ','; }
        std::cout << '\n';
    }
    if (compare_only) {
        std::filesystem::remove_all(directory);
        return;
    }
    {
        auto different_width = cached;
        different_width.speculative.draft_tokens = 1;
        ninfer::Engine engine(different_width);
        const auto isolated = engine.generate(engine.prepare_tokens(extended), r);
        check(isolated.reused_prompt_tokens == 0,
              "a different verify width cannot restore the old MTP image");
    }
    {
        cached.ngram_table.disabled = true;
        cached.ngram_table.path.clear();
        ninfer::Engine engine(cached);
        const auto isolated = engine.generate(engine.prepare_tokens(extended), r);
        check(isolated.reused_prompt_tokens == 0,
              "no-ngram run cannot restore table-enabled images");
        check(isolated.generated_token_ids == disabled_reference,
              "no-ngram continuation agrees with its own cold generation");
    }
    std::filesystem::remove_all(directory);
    std::cout << "disk cache: " << files << " images; failures=" << failures << '\n';
}

// A PPM image of a gradient that `seed` varies.
std::vector<std::uint8_t> gradient_ppm(int width, int height, int seed) {
    const std::string header =
        "P6\n" + std::to_string(width) + ' ' + std::to_string(height) + "\n255\n";
    std::vector<std::uint8_t> ppm(header.begin(), header.end());
    for (int index = 0; index < width * height; ++index) {
        ppm.push_back(static_cast<std::uint8_t>((index + seed) & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 3 + seed) & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 7) & 0xff));
    }
    return ppm;
}

// A conversation whose user turn i shows images[i] (nothing when it is empty) and asks the turn's
// question, with the answers so far.
ninfer::PromptInput media_conversation(const std::vector<std::vector<std::uint8_t>>& images,
                                       const std::vector<ninfer::GenerationResult>& answers) {
    static constexpr std::array<const char*, 3> kQuestions{
        "Describe the colours and the pattern of this image in two sentences.",
        "Give one more detail about the image.",
        "Compare the two images."};
    ninfer::PromptInput input;
    for (std::size_t turn = 0; turn < images.size(); ++turn) {
        ninfer::ChatMessage user;
        user.role = ninfer::ChatRole::User;
        if (!images[turn].empty()) {
            ninfer::MessagePart image;
            image.kind              = ninfer::MessagePartKind::Media;
            image.media.kind        = ninfer::MediaKind::Image;
            image.media.bytes       = images[turn];
            image.media.media_type  = "image/x-portable-pixmap";
            image.media.source_name = "turn" + std::to_string(turn) + ".ppm";
            user.parts.push_back(std::move(image));
        }
        user.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = kQuestions.at(turn), .media = {}});
        input.messages.push_back(std::move(user));
        if (turn < answers.size()) {
            ninfer::ChatMessage assistant;
            assistant.role              = ninfer::ChatRole::Assistant;
            assistant.reasoning_content = answers[turn].reasoning;
            assistant.parts.push_back(ninfer::MessagePart{
                .kind = ninfer::MessagePartKind::Text, .text = answers[turn].content, .media = {}});
            input.messages.push_back(std::move(assistant));
        }
    }
    input.options.enable_thinking = false;
    return input;
}

// Media prompts in the context cache: a follow-up turn resumes past the image without encoding it
// again, a new image is encoded alone after the reused prefix, a changed image is not reused, a
// restarted Engine restores a media prefix from disk as the live one ran, and media requests draft
// with MTP. NINFER_FLASH_NEXT_EXPERTS=host|disk places the experts and
// NINFER_FLASH_NEXT_VISION_RESIDENCY=overlay streams the tower.
void media_cache_test(const char* artifact) {
    const auto directory = std::filesystem::temp_directory_path() /
        ("ninfer-flash-media-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directory(directory);
    auto o = options(artifact, 4);
    o.enable_vision = true;
    o.max_concurrency = 1;
    o.context_cache.enabled = true;
    // One image fits the host budget, so older ones go to disk.
    o.context_cache.host_cache_budget_bytes = 192ULL << 20;
    o.context_cache.disk_kv_path = directory;
    o.context_cache.disk_kv_restore = true;
    if (const char* residency = std::getenv("NINFER_FLASH_NEXT_VISION_RESIDENCY");
        residency && std::string_view(residency) == "overlay") {
        o.vision_residency = ninfer::VisionResidency::Overlay;
    }
    if (const char* experts = std::getenv("NINFER_FLASH_NEXT_EXPERTS")) {
        const std::string_view place(experts);
        if (place == "host") { o.expert_residency = ninfer::ExpertResidency::Host; }
        if (place == "disk") { o.expert_residency = ninfer::ExpertResidency::Disk; }
    }
    auto r = request(24);
    r.execution.allow_prefix_reuse = true;
    const auto a = gradient_ppm(512, 384, 0), b = gradient_ppm(384, 256, 91);
    auto changed = a;
    changed[changed.size() - 2] ^= 0x33U;
    const auto report = [](const char* label, const ninfer::GenerationResult& result) {
        std::cout << "MEDIA " << label << " prompt=" << result.prompt.prompt_tokens
                  << " reused=" << result.reused_prompt_tokens
                  << " vision_s=" << result.timings.vision_seconds
                  << " prefill_s=" << result.timings.prefill_seconds
                  << " rounds=" << result.speculative.rounds
                  << " drafted=" << result.speculative.drafted_tokens
                  << " accepted=" << result.speculative.accepted_tokens << '\n';
    };
    ninfer::GenerationResult first, again;
    {
        ninfer::Engine engine(o);
        first = engine.generate(engine.prepare(media_conversation({a}, {})), r);
        report("first", first);
        check(first.prompt.has_media && first.generated_token_ids.size() == 24,
              "a media request completes");
        check(first.speculative.rounds > 0, "a media request drafts with MTP");
        const auto followup = media_conversation({a, {}}, {first});
        const auto second = engine.generate(engine.prepare(followup), r);
        report("second", second);
        check(second.reused_prompt_tokens > 0 && second.timings.vision_seconds == 0.0,
              "a follow-up turn resumes past its image without encoding it again");
        again = engine.generate(engine.prepare(followup), r);
        report("again", again);
        check(again.reused_prompt_tokens > 0 && again.timings.vision_seconds == 0.0,
              "the same turn resumes from its own closure");
        // Another prompt takes the sequence, which keeps the turn's closure in the store for the
        // restarted Engine below: a prompt that continues the sequence's last one resumes there in
        // place and stores no image of the closure it passes.
        (void)engine.generate(engine.prepare_tokens(tokens(64, 5)), r);
        const auto third =
            engine.generate(engine.prepare(media_conversation({a, {}, b}, {first, second})), r);
        report("third", third);
        check(third.reused_prompt_tokens > 0 && third.timings.vision_seconds > 0.0,
              "a new image is encoded after the reused prefix");
        const auto miss = engine.generate(
            engine.prepare(media_conversation({changed, {}, b}, {first, second})), r);
        report("miss", miss);
        check(miss.reused_prompt_tokens == 0 && miss.timings.vision_seconds > 0.0,
              "a changed image is not reused but encoded");
    }
    std::size_t files = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(directory)) {
        files += entry.path().extension() == ".img" ? 1 : 0;
    }
    check(files > 0, "media images spill to disk");
    {
        ninfer::Engine engine(o);
        const auto restored = engine.generate(
            engine.prepare(media_conversation({a, {}}, {first})), r);
        report("restored", restored);
        check(restored.reused_prompt_tokens == again.reused_prompt_tokens &&
                  restored.timings.vision_seconds == 0.0,
              "a restarted Engine restores the media prefix from disk");
        check(restored.generated_token_ids == again.generated_token_ids,
              "the disk-restored media prefix continues as the live one");
    }
    std::filesystem::remove_all(directory);
    std::cout << "MEDIA_CACHE files=" << files << " failures=" << failures << '\n';
}

// The prompt steps a streaming request reports: the prompt tokens processed after each.
class PromptSteps final : public ninfer::OutputSink {
public:
    void start(ninfer::GenerationStart) override {}
    void progress(ninfer::PromptProgress progress) override {
        processed.push_back(progress.processed_prompt_tokens);
    }
    void timing(ninfer::GenerationTimingObservation) override {}
    void publish(ninfer::OutputDelta) override {}
    std::vector<std::uint32_t> processed;
};

ninfer::EngineOptions shared_options(const char* artifact) {
    auto o = options(artifact, 4);
    o.context_cache.enabled = true;
    o.context_cache.host_cache_budget_bytes = 1ULL << 30;
    if (const char* experts = std::getenv("NINFER_FLASH_NEXT_EXPERTS")) {
        const std::string_view place(experts);
        if (place == "host") { o.expert_residency = ninfer::ExpertResidency::Host; }
        if (place == "disk") { o.expert_residency = ninfer::ExpertResidency::Disk; }
    }
    return o;
}

// The system prefix is warm, but the longer shared passage is new. All four requests
// enter together, before the first can publish the passage for the other three.
void warm_prefix_test(const char* artifact) {
    auto setup = shared_options(artifact);
    setup.max_concurrency = 4;
    setup.max_pending_requests = 4;
    if (std::getenv("NINFER_FLASH_NEXT_SHARED_STREAM")) {
        setup.max_context = 32768;
        setup.kv_resident_positions = 16384;
    }
    setup.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(setup.max_context * 4);
    auto r = request(8);
    r.execution.allow_prefix_reuse = true;
    std::string system, passage;
    for (int i = 0; i < 32; ++i) {
        system += "Record the weather at station " + std::to_string(i) + ".\n";
        passage += "Station " + std::to_string(i) + " recorded a north wind at " +
                   std::to_string(3 * i + 1) + " km/h, with light rain overnight.\n";
    }
    const auto prepare = [&](ninfer::Engine& engine, const std::string& report,
                             const char* question) {
        ninfer::PromptInput input;
        input.messages = {
            {.role = ninfer::ChatRole::System,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = system}}},
            {.role = ninfer::ChatRole::User,
             .parts = {{.kind = ninfer::MessagePartKind::Text, .text = report},
                       {.kind = ninfer::MessagePartKind::Text, .text = question}}}};
        input.context_cache.markers = {
            {.after_message_count = 1},
            {.after_message_count = 2,
             .location = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
             .after_message_part_count = 1}};
        input.options.enable_thinking = false;
        return engine.prepare(input);
    };
    const char* questions[] = {"Which wind?", "Which station had the highest speed?",
                               "How many stations had rain overnight?", "List the wind speeds."};
    std::string instructions = "AGENTS.md\nReview the following packages before editing.\n";
    for (int i = 0; i < 80; ++i) {
        instructions += "In package " + std::to_string(i) +
                        " use read_file, search and run_tests. Preserve the existing public API.\n";
    }
    const char* tasks[] = {"Fix parser errors.", "Review imports.", "Test file lookup.",
                           "Document the cache."};
    const auto agent = [&](ninfer::Engine& engine, const char* task, bool mark) {
        auto input = prompt();
        input.messages.front().parts = {
            {.kind = ninfer::MessagePartKind::Text, .text = instructions},
            {.kind = ninfer::MessagePartKind::Text, .text = task}};
        if (mark) {
            input.context_cache.markers = {
                {.after_message_count = 1,
                 .location = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
                 .after_message_part_count = 1}};
        }
        return engine.prepare(input);
    };
    // Keep the same prefill cuts in the reference. Disabling reuse on a request also
    // removes the cuts, changing the widths of floating-point products.
    std::vector<std::vector<ninfer::TokenId>> reference, task_reference;
    {
        auto o = setup;
        o.context_cache.host_cache_sharing = false;
        o.context_cache.host_cache_budget_bytes = 0;
        ninfer::Engine serial(o);
        for (const char* q : questions) {
            const auto cold = serial.generate(prepare(serial, passage, q), r);
            check(cold.reused_prompt_tokens == 0, "the serial reference has no cached prefix");
            reference.push_back(cold.generated_token_ids);
            if (cold.slot >= 0) { (void)serial.erase_slot(cold.slot, cold.session_digest); }
        }
        for (const char* task : tasks) {
            const auto cold = serial.generate(agent(serial, task, true), r);
            check(cold.reused_prompt_tokens == 0, "the serial agent starts cold");
            task_reference.push_back(cold.generated_token_ids);
            if (cold.slot >= 0) { (void)serial.erase_slot(cold.slot, cold.session_digest); }
        }
    }
    ninfer::Engine engine(setup);
    (void)engine.generate(prepare(engine, "No observations yet.\n", "What should I record?"), r);
    std::vector<ninfer::GenerationSubmission> group;
    for (const char* q : questions) {
        group.push_back({.prompt = prepare(engine, passage, q), .options = r});
    }
    std::vector<std::uint32_t> reused;
    std::vector<ninfer::GenerationResult> results;
    const auto before = engine.runtime_stats().reused_prompt_tokens;
    auto handles = engine.submit_group(std::move(group));
    for (auto& handle : handles) {
        const auto& result = results.emplace_back(handle.wait());
        check(result.generated_token_ids.size() == 8, "each shared passage request finishes");
        reused.push_back(result.reused_prompt_tokens);
    }
    check(reused.size() == 4, "the group returns all four results");
    if (reused.size() != 4) { return; }
    check(engine.runtime_stats().reused_prompt_tokens - before ==
              std::uint64_t(reused[0]) + reused[1] + reused[2] + reused[3],
          "the engine counts each reused token once");
    const auto stats = engine.runtime_stats();
    const auto common = *std::max_element(reused.begin(), reused.end());
    check(stats.shared_kv_tokens == 3 * ((common - 1) / 64) * 64,
          "three readers keep one physical copy of the complete target pages");
    std::cout << "KV_SHARED tokens=" << stats.shared_kv_tokens
              << " restored_bytes=" << stats.state_h2d_bytes << '\n';
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto fresh = engine.generate(prepare(engine, passage, questions[i]), request(8));
        check(fresh.reused_prompt_tokens == 0, "a request can opt out of prefix reuse");
        check(fresh.slot == -1 && fresh.session_digest.empty(),
              "a request that opts out leaves no cached session");
        // A state kept in FP16 is rounded once more where a prompt resumes a stored prefix, so
        // there its text may differ from a cold prompt's.
        const bool same = results[i].generated_token_ids == reference[i];
        if (setup.gdn_state_fp16) {
            std::cout << "FP16_RESUMED_EQUALS_COLD " << same << '\n';
        } else {
            check(same, "each answer matches serial generation from an empty cache");
        }
    }
    std::sort(reused.begin(), reused.end());
    std::cout << "WARM_PREFIX reused=";
    for (const auto n : reused) { std::cout << n << ','; }
    std::cout << '\n';
    check(reused.front() > 0 && reused[1] > reused.front() && reused[1] == reused.back(),
          "three requests advance from the system prefix to the newly stored passage");

    // Only the serial reference has a marker at the end of the repository instructions.
    std::vector<ninfer::GenerationSubmission> jobs;
    for (const char* task : tasks) {
        jobs.push_back({.prompt = agent(engine, task, false), .options = r});
    }
    auto batch = engine.submit_group(std::move(jobs));
    std::vector<std::uint32_t> hits;
    for (auto& job : batch) {
        const auto result = job.wait();
        check(result.generated_token_ids.size() == 8, "each agent task completes");
        check(result.generated_token_ids == task_reference.at(hits.size()),
              "each unmarked agent matches its independent serial answer");
        hits.push_back(result.reused_prompt_tokens);
    }
    std::sort(hits.begin(), hits.end());
    const auto shared = engine.runtime_stats().shared_kv_tokens;
    std::cout << "AGENT_PREFIX shared=" << shared;
    if (!setup.kv_resident_positions && setup.expert_residency == ninfer::ExpertResidency::Device) {
        const auto capacity = setup.max_context * setup.max_concurrency;
        std::cout << " shared_bytes=" << engine.memory_summary().kv_payload_bytes * shared / capacity;
    }
    std::cout << " reused=";
    for (auto n : hits) { std::cout << n << ','; }
    std::cout << '\n';
    check(hits.size() == 4 && hits[0] == 0 && hits[1] > 1024 && hits[1] == hits[3] &&
              shared == 3 * ((hits[1] - 1) / 64) * 64,
          "one agent computes the common passage and three reuse its complete pages");
}

// A system prompt's state in the context cache: two conversations share a system message of
// about 1,100 tokens, and the second resumes from the state the first kept at its end and decodes
// as it does on an Engine that never saw the first. With host or disk experts on one device the
// first request's step passes the frontier rather than ending there, since its question fills a
// chunk wider than the narrow ones (more than 64 tokens), so its prompt goes in one step up to its
// turn's closure; with host experts, whose CPU share takes prompt chunks of up to 64 tokens, the
// second's short question alone on a fresh Engine is a narrow step of its own after the frontier.
// NINFER_FLASH_NEXT_EXPERTS=host|disk places the experts.
void shared_prefix_test(const char* artifact) {
    auto o = shared_options(artifact);
    o.max_concurrency = 1;
    const bool spans = o.devices.size() == 1 &&
                       (o.expert_residency == ninfer::ExpertResidency::Host ||
                        o.expert_residency == ninfer::ExpertResidency::Disk);
    const bool host = spans && o.expert_residency == ninfer::ExpertResidency::Host;
    std::string system = "You keep the weather log of a mountain station.\n";
    for (int i = 0; i < 60; ++i) {
        system += "Day " + std::to_string(i + 1) + ": wind " + std::to_string((i * 7) % 31) +
                  " km/h from the " + (i % 3 == 0 ? "north" : i % 3 == 1 ? "west" : "south") +
                  ", " + std::to_string((i * 13) % 17) + " degrees.\n";
    }
    const auto conversation = [&](const char* question) {
        ninfer::PromptInput input;
        input.messages.push_back(ninfer::ChatMessage{
            .role  = ninfer::ChatRole::System,
            .parts = {ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = system}}});
        input.messages.push_back(ninfer::ChatMessage{
            .role  = ninfer::ChatRole::User,
            .parts = {
                ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = question}}});
        input.options.enable_thinking = false;
        return input;
    };
    const auto first = conversation(
        "Go through the log above one day at a time. For every day, compare its wind speed with "
        "the speeds of the day before it and the day after it, note where the wind came from, "
        "and keep the temperature in mind. When you have gone through all sixty days, tell me "
        "which single day had the strongest wind, how strong it was, from which direction it "
        "came, how warm it was on that day, and whether the day before or the day after was "
        "calmer. Answer in one plain sentence without a list, and do not repeat the log.");
    const auto second = conversation("On how many days did the wind come from the west?");
    auto r = request(24);
    r.execution.allow_prefix_reuse = true;
    ninfer::GenerationResult resumed, fresh;
    PromptSteps steps, fresh_steps;
    {
        ninfer::Engine engine(o);
        auto handle = engine.submit(engine.prepare(first), r, ninfer::OutputConsumerMode::Streaming,
                                    {.prompt_progress = true});
        const auto opened = handle.wait(&steps);
        check(opened.reused_prompt_tokens == 0 && opened.generated_token_ids.size() == 24,
              "the first conversation prefills from scratch");
        resumed = engine.generate(engine.prepare(second), r);
    }
    {
        ninfer::Engine engine(o);
        auto handle = engine.submit(engine.prepare(second), r,
                                    ninfer::OutputConsumerMode::Streaming,
                                    {.prompt_progress = true});
        fresh = handle.wait(&fresh_steps);
    }
    const std::uint32_t frontier = resumed.reused_prompt_tokens;
    check(frontier > 0 &&
              resumed.prefix_reuse_path == ninfer::PrefixReusePath::SharedStablePrefix,
          "the second conversation resumes from the system prompt's state");
    check(fresh.reused_prompt_tokens == 0 &&
              resumed.generated_token_ids == fresh.generated_token_ids,
          "the resumed conversation decodes as on a fresh Engine");
    const auto stops = [&](const PromptSteps& sink) {
        return std::find(sink.processed.begin(), sink.processed.end(), frontier) !=
               sink.processed.end();
    };
    if (spans) { check(!stops(steps), "the first prompt's step passes the frontier"); }
    if (host) {
        check(stops(fresh_steps), "a narrow question after the frontier is a step of its own");
    }
    std::cout << "SHARED_PREFIX frontier=" << frontier << " spans=" << spans << " steps=";
    for (const auto processed : steps.processed) { std::cout << processed << ','; }
    std::cout << " fresh_steps=";
    for (const auto processed : fresh_steps.processed) { std::cout << processed << ','; }
    std::cout << " failures=" << failures << '\n';
}

// The peer-prefill span cap (NINFER_FLASH_NEXT_SPANCAP_ONLY=1). Request host
// or disk experts on one device to exercise the full eight-chunk span. A long
// prompt prefilling beside a short one advances by at most two chunks a step while the
// short one is in flight with the cap at two chunks (its first token no longer waits out
// a whole span packed behind the long prompt's chunks), by a full span with the cap off,
// and by a full span alone either way.
// Overlap is read from the shared order the two sinks' events were reported in: the long
// prompt's deltas after the short one's first prompt step and up to its last published
// token. The span already running when the short one was admitted ends before that
// first step (one worker, sequential steps), so it is never counted. Without spans a
// step is one chunk and the cap cannot show; only the outputs are checked then.
// Outputs are checked by policy against the alone runs and by token equality between
// the capped and uncapped concurrent pairs: span grouping can move a greedy token by
// rounding, so equality with alone is reported, not asserted (the batch pattern in
// the MTP checks below). The short request's submitted/admitted/prefill/first-token
// decomposition is printed from its result timings (phase_timings).
struct SpancapOrder {
    std::mutex mutex;
    std::uint64_t next = 0;
};

class SpancapSteps final : public ninfer::OutputSink {
public:
    explicit SpancapSteps(std::shared_ptr<SpancapOrder> order) : order_(std::move(order)) {}
    void start(ninfer::GenerationStart) override {}
    void progress(ninfer::PromptProgress progress) override {
        std::lock_guard lock(order_->mutex);
        events.emplace_back(order_->next++, progress.processed_prompt_tokens);
        progress_count.fetch_add(1);
    }
    void timing(ninfer::GenerationTimingObservation) override {}
    void publish(ninfer::OutputDelta) override {
        std::lock_guard lock(order_->mutex);
        last_publish = order_->next++;
    }

    // (shared order, processed prompt tokens) per prompt step, and the shared order of
    // the last published token; read only after the handle has waited, progress_count
    // (atomic) while it runs.
    std::vector<std::pair<std::uint64_t, std::uint32_t>> events;
    std::uint64_t last_publish = 0;
    std::atomic<std::size_t> progress_count{0};

private:
    std::shared_ptr<SpancapOrder> order_;
};

void spancap_test(const char* artifact) {
    std::atomic<bool> guard_fired{false};
    std::atomic<int> cap_engaged{0};
    auto o = options(artifact, 4);
    o.max_concurrency = 2;
    o.max_context     = 32768;
    o.kv_capacity     = ninfer::KvCapacityPolicy::explicit_capacity(32768);
    o.diagnostic_observer.callback = [&](const ninfer::Diagnostic& diagnostic) {
        if (diagnostic.message.find("guard fired") != std::string::npos) { guard_fired = true; }
        if (diagnostic.message.find("span cap engaged") != std::string::npos) {
            cap_engaged.fetch_add(1);
        }
    };
    bool spans = false;
    if (const char* experts = std::getenv("NINFER_FLASH_NEXT_EXPERTS")) {
        const std::string_view place(experts);
        if (place == "host") { o.expert_residency = ninfer::ExpertResidency::Host; }
        if (place == "disk") { o.expert_residency = ninfer::ExpertResidency::Disk; }
        if ((place == "host" || place == "disk") && !o.devices.empty()) {
            o.devices = {o.devices.front()};
        }
        spans = (place == "host" || place == "disk") && o.devices.size() == 1;
    }
    constexpr std::uint32_t chunk = 512; // options()' prefill chunk; a span is eight
    std::string long_text;
    for (int i = 0; i < 800; ++i) {
        long_text += "The mountain station log records steady wind, clear skies, and cold "
                     "nights each day.\n";
    }
    const auto make_input = [](const std::string& text) {
        ninfer::PromptInput input;
        input.messages.push_back(ninfer::ChatMessage{
            .role  = ninfer::ChatRole::User,
            .parts = {ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = text}}});
        input.options.enable_thinking = false;
        return input;
    };
    const auto long_input  = make_input(long_text);
    const auto short_input = make_input("What is 2+2? Answer briefly.");
    const auto r           = request(24);
    const auto deltas_of   = [](const SpancapSteps& sink) {
        std::vector<std::uint32_t> deltas;
        std::uint32_t previous = 0;
        for (const auto& event : sink.events) {
            deltas.push_back(event.second - previous);
            previous = event.second;
        }
        return deltas;
    };
    const auto overlap_deltas = [](const SpancapSteps& long_steps,
                                   const SpancapSteps& short_steps) {
        std::vector<std::uint32_t> deltas;
        if (short_steps.events.empty()) { return deltas; }
        const std::uint64_t lo = short_steps.events.front().first;
        const std::uint64_t hi = short_steps.last_publish != 0 ? short_steps.last_publish : lo;
        std::uint32_t previous = 0;
        for (const auto& event : long_steps.events) {
            const std::uint32_t delta = event.second - previous;
            previous                = event.second;
            if (event.first > lo && event.first <= hi) { deltas.push_back(delta); }
        }
        return deltas;
    };
    const auto run_pair = [&](std::uint32_t cap, ninfer::GenerationResult& long_out,
                              ninfer::GenerationResult& short_out, SpancapSteps& long_steps,
                              SpancapSteps& short_steps) {
        auto pair_options                          = o;
        pair_options.peer_prefill_span_chunks      = cap;
        ninfer::Engine engine(pair_options);
        auto long_handle = engine.submit(engine.prepare(long_input), r,
                                         ninfer::OutputConsumerMode::Streaming,
                                         {.phase_timings = true, .prompt_progress = true});
        // Drain the stream while waiting for progress. Only wait() calls the sink.
        auto long_result = std::async(std::launch::async, [&] {
            return long_handle.wait(&long_steps);
        });
        while (long_steps.progress_count.load() == 0 &&
               long_result.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready) {}
        check(long_steps.progress_count.load() != 0 &&
                  long_result.wait_for(std::chrono::seconds(0)) != std::future_status::ready,
              "the long prompt is still running after reporting progress");
        auto short_handle = engine.submit(engine.prepare(short_input), r,
                                          ninfer::OutputConsumerMode::Streaming,
                                          {.phase_timings = true, .prompt_progress = true});
        short_out = short_handle.wait(&short_steps);
        long_out  = long_result.get();
    };

    const auto policy_ok = [](const ninfer::GenerationResult& result) {
        return result.generated_token_ids.size() == 24 &&
               result.finish_reason == ninfer::FinishReason::OutputLimit;
    };
    const auto differing = [](const std::vector<ninfer::TokenId>& a,
                              const std::vector<ninfer::TokenId>& b) {
        std::size_t count = 0;
        for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
            if (a[i] != b[i]) { ++count; }
        }
        return count + (a.size() > b.size() ? a.size() - b.size() : b.size() - a.size());
    };
    const auto print_timing = [](const char* label, const ninfer::GenerationResult& result) {
        const auto& t = result.timings;
        const double queue = (t.first_token_seconds - t.prepare_seconds) - t.prompt_wall_seconds;
        std::cout << "SPANCAP timing " << label << " submitted_to_admitted=" << queue
                  << " admitted_to_first=" << t.prompt_wall_seconds
                  << " prefill=" << t.prefill_seconds << " first_token=" << t.first_token_seconds
                  << '\n';
    };

    ninfer::GenerationResult ref_long, ref_short;
    SpancapSteps alone_long_steps(std::make_shared<SpancapOrder>()),
        alone_short_steps(std::make_shared<SpancapOrder>());
    {
        auto alone_options                      = o;
        alone_options.peer_prefill_span_chunks  = 2;
        ninfer::Engine engine(alone_options);
        auto long_handle = engine.submit(engine.prepare(long_input), r,
                                         ninfer::OutputConsumerMode::Streaming,
                                         {.prompt_progress = true});
        ref_long = long_handle.wait(&alone_long_steps);
        auto short_handle = engine.submit(engine.prepare(short_input), r,
                                          ninfer::OutputConsumerMode::Streaming,
                                          {.prompt_progress = true});
        ref_short = short_handle.wait(&alone_short_steps);
    }
    check(policy_ok(ref_long) && policy_ok(ref_short), "the alone runs meet their output policy");
    check(ref_long.prompt.prompt_tokens > 8 * chunk, "the long prompt spans more than one span");
    if (spans) {
        const auto alone_deltas = deltas_of(alone_long_steps);
        check(std::any_of(alone_deltas.begin(), alone_deltas.end(),
                          [](std::uint32_t delta) { return delta == 8 * chunk; }),
              "a lone long prompt runs full spans with the cap on");
    }

    ninfer::GenerationResult capped_long_out, capped_short_out;
    {
        const auto order = std::make_shared<SpancapOrder>();
        SpancapSteps long_steps(order), short_steps(order);
        run_pair(2, capped_long_out, capped_short_out, long_steps, short_steps);
        check(policy_ok(capped_long_out) && policy_ok(capped_short_out),
              "the capped pair meets its output policy beside each other");
        print_timing("cap=2 short", capped_short_out);
        check(short_steps.events.size() == 1, "the short prompt prefills in one step");
        if (spans) {
            const auto overlap = overlap_deltas(long_steps, short_steps);
            check(!overlap.empty(), "some long step overlaps the short request (cap on)");
            check(std::all_of(overlap.begin(), overlap.end(),
                              [](std::uint32_t delta) { return delta <= 2 * chunk; }),
                  "while a short peer prefills, the long prompt advances at most two chunks "
                  "a step (cap on)");
            std::cout << "SPANCAP cap=2 overlap=";
            for (const auto delta : overlap) { std::cout << delta << ','; }
            std::cout << '\n';
        }
    }

    ninfer::GenerationResult control_long_out, control_short_out;
    {
        const auto order = std::make_shared<SpancapOrder>();
        SpancapSteps long_steps(order), short_steps(order);
        run_pair(0, control_long_out, control_short_out, long_steps, short_steps);
        check(policy_ok(control_long_out) && policy_ok(control_short_out),
              "the uncapped pair meets its output policy beside each other");
        print_timing("cap=0 short", control_short_out);
        if (spans) {
            const auto overlap = overlap_deltas(long_steps, short_steps);
            check(!overlap.empty(), "some long step overlaps the short request (cap off)");
            check(!overlap.empty() && overlap.front() > 2 * chunk,
                  "with the cap off, the long prompt fills a whole span behind the short "
                  "one");
            std::cout << "SPANCAP cap=0 overlap=";
            for (const auto delta : overlap) { std::cout << delta << ','; }
            std::cout << '\n';
        }
    }
    check(capped_long_out.generated_token_ids == control_long_out.generated_token_ids &&
              capped_short_out.generated_token_ids == control_short_out.generated_token_ids,
          "the capped and uncapped concurrent pairs decode identically");
    std::cout << "SPANCAP differing_vs_alone capped_long="
              << differing(capped_long_out.generated_token_ids, ref_long.generated_token_ids)
              << " control_long="
              << differing(control_long_out.generated_token_ids, ref_long.generated_token_ids)
              << " capped_short="
              << differing(capped_short_out.generated_token_ids, ref_short.generated_token_ids)
              << " control_short="
              << differing(control_short_out.generated_token_ids, ref_short.generated_token_ids)
              << '\n';
    check(!guard_fired.load(), "the packed budget guard never fired");
    if (spans) { check(cap_engaged.load() >= 1, "the cap engaged and logged at least once"); }
    std::cout << "SPANCAP spans=" << spans << " failures=" << failures << '\n';
}

// A prompt whose media pass --vision-max-merged is encoded in rounds: three images of 192 merged
// tokens under a limit of 256 go one a round, the prompt steps stop where each next round starts,
// and the answer is the one the Engine gives when it encodes all three at once; a single image
// larger than 256 merged tokens is downscaled at preprocessing. The images are plain colours to
// name in order, which the model answers with one clear token after another: the rounds' prompt
// steps have other widths and round differently, and an open question's first token then moves by
// as much as it does when a few pixels change by one. NINFER_FLASH_NEXT_EXPERTS=host|disk places
// the experts.
void media_rounds_test(const char* artifact) {
    auto o            = options(artifact, 4);
    o.enable_vision   = true;
    o.max_concurrency = 1;
    if (const char* experts = std::getenv("NINFER_FLASH_NEXT_EXPERTS")) {
        const std::string_view place(experts);
        if (place == "host") { o.expert_residency = ninfer::ExpertResidency::Host; }
        if (place == "disk") { o.expert_residency = ninfer::ExpertResidency::Disk; }
    }
    using Colour         = std::array<std::uint8_t, 3>;
    const auto plain_ppm = [](int width, int height, const Colour& colour) {
        const std::string header =
            "P6\n" + std::to_string(width) + ' ' + std::to_string(height) + "\n255\n";
        std::vector<std::uint8_t> ppm(header.begin(), header.end());
        for (int pixel = 0; pixel < width * height; ++pixel) {
            ppm.insert(ppm.end(), colour.begin(), colour.end());
        }
        return ppm;
    };
    const auto make_input = [&](int width, int height, std::initializer_list<Colour> colours,
                                const char* question) {
        ninfer::ChatMessage user;
        user.role = ninfer::ChatRole::User;
        int i     = 0;
        for (const Colour& colour : colours) {
            ninfer::MessagePart image;
            image.kind              = ninfer::MessagePartKind::Media;
            image.media.kind        = ninfer::MediaKind::Image;
            image.media.bytes       = plain_ppm(width, height, colour);
            image.media.media_type  = "image/x-portable-pixmap";
            image.media.source_name = "round" + std::to_string(i++) + ".ppm";
            user.parts.push_back(std::move(image));
        }
        user.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = question, .media = {}});
        ninfer::PromptInput prompt_input;
        prompt_input.messages.push_back(std::move(user));
        prompt_input.options.enable_thinking = false;
        return prompt_input;
    };
    const auto input =
        make_input(512, 384, {{220, 20, 20}, {20, 160, 40}, {20, 40, 220}},
                   "Name the color of each image in order, one word each, separated by commas.");
    const auto oversized =
        make_input(1024, 1024, {{220, 20, 20}}, "Describe this image in one sentence.");
    const auto r                        = request(32);
    auto colours                        = r;
    colours.stop.include_model_defaults = true;

    struct RunResult {
        ninfer::GenerationResult multi;
        ninfer::GenerationResult oversized;
    };

    const auto run = [&](std::uint32_t merged_limit, PromptSteps& steps) {
        auto limited                     = o;
        limited.vision_max_merged_tokens = merged_limit;
        ninfer::Engine engine(limited);
        auto handle =
            engine.submit(engine.prepare(input), colours, ninfer::OutputConsumerMode::Streaming,
                          {.prompt_progress = true});
        auto multi  = handle.wait(&steps);
        auto single = engine.generate(engine.prepare(oversized), r);
        return RunResult{std::move(multi), std::move(single)};
    };
    PromptSteps whole_steps, round_steps;
    const auto whole_run = run(16384, whole_steps);
    const auto round_run = run(256, round_steps);
    const auto& whole    = whole_run.multi;
    const auto& rounds   = round_run.multi;
    const auto named     = [](const ninfer::GenerationResult& result) {
        std::string text = result.content;
        std::transform(text.begin(), text.end(), text.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        const auto red = text.find("red"), green = text.find("green"), blue = text.find("blue");
        return red < green && green < blue && blue != std::string::npos;
    };
    check(whole.prompt.has_media && named(whole) && named(rounds),
          "media prompts name the images in order with and without rounds");
    check(rounds.prompt.prompt_tokens == whole.prompt.prompt_tokens,
          "the merged-token limit leaves the 192-token images whole");
    check(round_steps.processed.size() > whole_steps.processed.size(),
          "the prompt steps stop where each next media round starts");
    check(whole.generated_token_ids == rounds.generated_token_ids,
          "a prompt encoded in media rounds answers as one encoded at once");
    check(whole_run.oversized.prompt.has_media &&
              whole_run.oversized.generated_token_ids.size() == 32 &&
              round_run.oversized.prompt.has_media &&
              round_run.oversized.generated_token_ids.size() == 32,
          "oversized image completes under both --vision-max-merged limits");
    check(round_run.oversized.prompt.prompt_tokens < whole_run.oversized.prompt.prompt_tokens,
          "oversized image is downscaled under --vision-max-merged");
    std::cout << "MEDIA_ROUNDS prompt=" << rounds.prompt.prompt_tokens
              << " oversized_whole=" << whole_run.oversized.prompt.prompt_tokens
              << " oversized_capped=" << round_run.oversized.prompt.prompt_tokens
              << " whole_steps=";
    for (const auto processed : whole_steps.processed) { std::cout << processed << ','; }
    std::cout << " round_steps=";
    for (const auto processed : round_steps.processed) { std::cout << processed << ','; }
    std::cout << " drafted=" << rounds.speculative.drafted_tokens
              << " accepted=" << rounds.speculative.accepted_tokens << " failures=" << failures
              << '\n';
}

void ngram_cache_test(const char* artifact) {
    const auto input = tokens(700, 19); // two prefill chunks; identical shape in every mode
    for (const auto drafts : {0U, 4U}) {
        ninfer::GenerationResult reference;
        for (int mode = 0; mode < 3; ++mode) {
            auto o = options(artifact, drafts);
            o.max_concurrency = 1;
            o.ngram_table.ram_budget_bytes = mode == 0 ? 0 : (std::uint64_t{4} << 30U);
            o.ngram_table.io = mode == 2 ? ninfer::NgramIo::Direct : ninfer::NgramIo::Buffered;
            ninfer::Engine engine(o);
            for (int repeat = 0; repeat < 2; ++repeat) {
                const auto before = engine.runtime_stats().ngram_table;
                const auto start = std::chrono::steady_clock::now();
                const auto result = engine.generate(engine.prepare_tokens(input), request(24));
                const auto elapsed = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - start).count();
                const auto after = engine.runtime_stats().ngram_table;
                if (mode == 0 && repeat == 0) { reference = result; }
                check(result.generated_token_ids == reference.generated_token_ids &&
                          result.content == reference.content &&
                          result.finish_reason == reference.finish_reason,
                      "disk n-gram cache/I/O/lookahead preserve fixed-width output");
                const auto hits = after.resident_rows - before.resident_rows;
                if (mode == 0) { check(hits == 0, "zero disk budget serves no cached rows"); }
                if (mode != 0 && repeat == 1) {
                    check(hits == after.rows - before.rows,
                          "repeated request reuses every n-gram row without file reads");
                }
                std::cout << "NGRAM_CACHE K=" << drafts << " mode=" << mode << " repeat=" << repeat
                          << " seconds=" << elapsed << " rows=" << after.rows - before.rows
                          << " hits=" << hits << " read_seconds=" << after.read_seconds - before.read_seconds
                          << " stall_seconds=" << after.stall_seconds - before.stall_seconds << '\n';
            }
        }
    }
    std::cout << "NGRAM_CACHE_DONE failures=" << failures << '\n';
}

void layer_slice_test(const char* artifact) {
    auto o = options(artifact);
    o.devices = {0};
    o.max_concurrency = 1;
    const bool with_ple = !o.ngram_table.path.empty();
    {
        ninfer::Engine engine(o);
        for (const auto count : {32U, 700U}) {
            const auto input = tokens(count, 23);
            const auto first = engine.generate(engine.prepare_tokens(input), request(16));
            const auto repeat = engine.generate(engine.prepare_tokens(input), request(16));
            check(first.generated_token_ids.size() == 16, "slice reaches the output budget");
            check(first.generated_token_ids == repeat.generated_token_ids &&
                      first.content == repeat.content && first.finish_reason == repeat.finish_reason,
                  "slice repeats with fixed execution settings");
        }
        const auto rows = engine.runtime_stats().ngram_table.rows;
        check(with_ple ? rows > 0 : rows == 0, "slice reads n-gram rows exactly when it contains PLE");
    }
    o.ngram_table.path = with_ple ? "" : "unused-table.ninfer";
    bool refused = false;
    try {
        ninfer::Engine invalid(o);
    } catch (const std::exception& error) {
        refused = std::string_view(error.what()).find(with_ple ? "--ngram-table" : "without PLE layers") !=
                  std::string_view::npos;
    }
    check(refused, with_ple ? "PLE slice requires its companion table" :
                             "slice without PLE refuses unused table options");
    std::cout << "LAYER_SLICE_DONE failures=" << failures << '\n';
}

// Host and disk caches can borrow context pages under either limit. Compare short,
// long and short again, then both at once. The single-request host case also
// compares shared slots on partially pinned A3B with its capped per-layer cache.
void elastic_test(const char* artifact) {
    const auto run = [&](ninfer::ExpertResidency experts, bool automatic, std::uint32_t concurrency,
                         bool shared) {
        auto o            = options(artifact, 4);
        o.devices         = {0};
        o.max_context     = 49152;
        o.max_concurrency = concurrency;
        o.kv_capacity =
            shared ? ninfer::KvCapacityPolicy::explicit_capacity(65536)
                   : ninfer::KvCapacityPolicy::explicit_capacity(o.max_context * concurrency);
        o.context_cache.enabled = true;
        o.expert_residency      = experts;
        if (experts == ninfer::ExpertResidency::Host && concurrency == 1) {
            o.hybrid_experts.host_bytes = std::uint64_t{1} << 30;
            o.hybrid_experts.dma_share  = 1.0F;
        }
        if (!automatic) { o.expert_cache_bytes = std::uint64_t{2} << 30; }
        o.diagnostic_observer.callback = [](const ninfer::Diagnostic& event) {
            std::cerr << event.message << '\n';
        };
        ninfer::Engine engine(o);
        if (!automatic) {
            check(engine.memory_summary().expert_cache_bytes <= *o.expert_cache_bytes,
                  "elastic cache including loans stays within its limit");
        }
        const bool disk = experts == ninfer::ExpertResidency::Disk;
        std::cout << "ELASTIC experts=" << (disk ? "disk" : "host") << " automatic=" << automatic
                  << " concurrency=" << concurrency << " shared=" << shared
                  << " cache_mib=" << (engine.memory_summary().expert_cache_bytes >> 20)
                  << std::endl;
        std::vector<std::vector<ninfer::TokenId>> out;
        auto kept                         = request(24);
        kept.execution.allow_prefix_reuse = true;
        for (const std::size_t length : {std::size_t{200}, std::size_t{40000}, std::size_t{300}}) {
            const auto result = engine.generate(engine.prepare_tokens(tokens(length, 61)), kept);
            out.push_back(result.generated_token_ids);
        }
        if (concurrency > 1) {
            std::vector<ninfer::GenerationHandle> handles;
            for (const std::size_t length : {std::size_t{150}, std::size_t{30000}}) {
                handles.push_back(engine.submit(engine.prepare_tokens(tokens(length, 67)),
                                                request(length < 1000 ? 96 : 24)));
            }
            for (auto& handle : handles) { out.push_back(handle.wait().generated_token_ids); }
            // The long prompt's prefix comes back from the store or a slot.
            const auto again = engine.generate(engine.prepare_tokens(tokens(40000, 61)), kept);
            check(again.generated_token_ids == out[1], "elastic context: a kept prefix repeats");
        }
        return out;
    };
    for (const auto experts : {ninfer::ExpertResidency::Host, ninfer::ExpertResidency::Disk}) {
        for (const auto& [concurrency, shared] :
             {std::pair{1U, false}, std::pair{2U, false}, std::pair{2U, true}}) {
            const auto fixed   = run(experts, false, concurrency, shared);
            const auto elastic = run(experts, true, concurrency, shared);
            for (std::size_t i = 0; i < fixed.size(); ++i) {
                check(fixed[i] == elastic[i] && !fixed[i].empty(),
                      "elastic context: concurrency " + std::to_string(concurrency) + " shared " +
                          std::to_string(shared) + " request " + std::to_string(i) +
                          " matches the capped cache");
            }
        }
    }
    std::cout << "ELASTIC_DONE failures=" << failures << '\n';
}

void hybrid_test(const char* artifact) {
    const auto input = tokens(128, 47);
    const char* direct_option = std::getenv("NINFER_FLASH_NEXT_HYBRID_DIRECT");
    const bool direct = direct_option && std::string_view(direct_option) == "1";
    for (const auto drafts : {0U, 4U}) {
        auto o = options(artifact, drafts);
        if (direct) { o.ngram_table.io = ninfer::NgramIo::Direct; }
        o.devices = {0};
        o.max_concurrency = 1;
        o.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(4096);
        o.expert_residency = ninfer::ExpertResidency::Host;
        o.expert_cache_bytes = std::uint64_t{4} << 30;
        o.hybrid_experts.dma_share = 0.5F;
        o.hybrid_experts.cpu_threads = 8;
        const char* job = std::getenv("NINFER_JOB_DIR");
        o.hybrid_experts.record_profile = (job ? std::filesystem::path(job) :
            std::filesystem::current_path()) / ("hybrid-routing-k" + std::to_string(drafts) + ".json");
        ninfer::Engine engine(o);
        std::vector<ninfer::TokenId> expected;
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto start = std::chrono::steady_clock::now();
            const auto result = engine.generate(engine.prepare_tokens(input), request(16));
            const double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count();
            if (repeat == 0) { expected = result.generated_token_ids; }
            check(result.generated_token_ids == expected && expected.size() == 16 &&
                      result.finish_reason == ninfer::FinishReason::OutputLimit,
                  "hybrid fixed split repeats through the public Engine");
            if (drafts) { check(result.speculative.rounds > 0, "hybrid actually ran MTP"); }
            std::cout << "HYBRID_ENGINE K=" << drafts << " repeat=" << repeat
                      << " ngram_io=" << (direct ? "direct" : "buffered")
                      << " prompt=" << input.size() << " generated=" << result.generated_token_ids.size()
                      << " seconds=" << elapsed << '\n';
        }
        CancelAfterTokens observer;
        auto handle = engine.submit(engine.prepare_tokens(input), request(64),
            ninfer::OutputConsumerMode::Streaming, {.live_timings = true});
        const auto cancelled = handle.wait(&observer,
            ninfer::CancellationView([&] { return observer.generated >= 3; }));
        check(cancelled.finish_reason == ninfer::FinishReason::Cancelled && observer.generated >= 3,
              "hybrid active generation cancels through the public Engine");
        check(engine.generate(engine.prepare_tokens(input), request(16)).generated_token_ids == expected,
              "hybrid Engine recovers after cancellation");
        check(std::filesystem::is_regular_file(o.hybrid_experts.record_profile) &&
                  std::filesystem::file_size(o.hybrid_experts.record_profile) > 0,
              "hybrid Engine records its routing profile");
        check(engine.runtime_stats().ngram_table.rows > 0, "hybrid Engine reads its n-gram table");
    }
    std::cout << "HYBRID_ENGINE_DONE failures=" << failures << '\n';
}

// At floor one, a wider draft chain must stop after, and verify exactly, the same first draft as
// K=1. Repeated requests exercise the per-step graphs' capture and replay, width-specific
// verification graphs, logprob strides and recovery. Without --spec, host experts draft with the
// DFlash2 drafter of an artifact that carries one (Qwen4-35B-A3B keeps its MTP block),
// kAutomaticDFlash2Tokens a round with the floor kAutomaticDFlash2MinP, else with the MTP block,
// kAutomaticDraftTokens a round with the floor kAutomaticDraftMinP (Qwen4-35B-A3B:
// kAutomaticLongDraftTokens and kAutomaticLongDraftMinP); --draft-min-p sets another floor (zero:
// the whole window). DFlash2 drafts at most seven tokens a round.
void draft_confidence_test(const char* artifact) {
    const auto input = tokens(128, 47);
    std::vector<ninfer::TokenId> one_draft;
    const ninfer::artifact::Reader reader(artifact);
    const auto& text = reader.directory().components.at("text").config;
    const bool a3b   = text.contains("num_experts") && !text.contains("latent_moe") &&
                     text.value("hidden_size", std::int64_t{0}) == 2048;
    struct Case {
        unsigned drafts;
        std::optional<float> floor;
        bool automatic;
    };
    for (const Case c : std::vector<Case>{
             {1, 0.0F, false}, {4, 1.0F, false}, {0, std::nullopt, true}, {0, 0.0F, true}}) {
        auto o = options(artifact, c.drafts);
        o.devices = {0};
        o.max_concurrency = 1;
        o.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(4096);
        o.expert_residency = ninfer::ExpertResidency::Host;
        o.expert_cache_bytes = std::uint64_t{4} << 30;
        o.speculative.draft_min_p = c.floor;
        o.speculative.automatic   = c.automatic;
        ninfer::Engine engine(o);
        const auto& resolved = engine.options().speculative;
        const unsigned drafts = resolved.draft_tokens;
        const float floor     = resolved.draft_min_p.value_or(0.0F);
        if (c.automatic) {
            using ninfer::SpeculativeOptions;
            const bool dflash2 = resolved.backend == ninfer::SpeculativeBackend::DFlash2;
            check((dflash2 || resolved.backend == ninfer::SpeculativeBackend::Mtp) &&
                      drafts == (dflash2 ? SpeculativeOptions::kAutomaticDFlash2Tokens
                                 : a3b   ? SpeculativeOptions::kAutomaticLongDraftTokens
                                         : SpeculativeOptions::kAutomaticDraftTokens) &&
                      floor == c.floor.value_or(dflash2 ? SpeculativeOptions::kAutomaticDFlash2MinP
                                                : a3b ? SpeculativeOptions::kAutomaticLongDraftMinP
                                                      : SpeculativeOptions::kAutomaticDraftMinP),
                  "host experts draft with the automatic drafter's width, and its floor unless "
                  "one is set");
        }
        auto r = request(64);
        r.execution.logprobs = true;
        std::vector<ninfer::TokenId> expected;
        for (unsigned repeat = 0; repeat < 3; ++repeat) {
            const auto begin = std::chrono::steady_clock::now();
            const auto result = engine.generate(engine.prepare_tokens(input), r);
            const double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - begin).count();
            if (repeat == 0) { expected = result.generated_token_ids; }
            check(result.generated_token_ids == expected && expected.size() == 64 &&
                      result.finish_reason == ninfer::FinishReason::OutputLimit,
                  "draft confidence repeats with width-specific graphs");
            check(result.speculative.rounds > 0, "confidence check actually drafted");
            if (floor == 1) {
                check(result.generated_token_ids == one_draft,
                      "floor one agrees with K=1 including committed recurrent/MTP state");
                check(result.speculative.accepted_per_position[1] == 0,
                      "floor one accepted a draft past its confidence prefix");
                check(result.speculative.drafted_tokens == result.speculative.rounds,
                      "floor one ends every draft chain after its first step");
            }
            std::cout << "DRAFT_CONFIDENCE K=" << drafts << " floor=" << floor
                      << " repeat=" << repeat << " seconds=" << elapsed
                      << " rounds=" << result.speculative.rounds
                      << " drafted=" << result.speculative.drafted_tokens
                      << " accepted=" << result.speculative.accepted_tokens << '\n';
        }
        if (drafts == 1) { one_draft = expected; }
        if (c.automatic) {
            CancelAfterTokens observer;
            auto handle = engine.submit(engine.prepare_tokens(input), request(64),
                ninfer::OutputConsumerMode::Streaming, {.live_timings = true});
            const auto cancelled = handle.wait(&observer,
                ninfer::CancellationView([&] { return observer.generated >= 3; }));
            check(cancelled.finish_reason == ninfer::FinishReason::Cancelled,
                  "variable-width generation cancels");
            check(engine.generate(engine.prepare_tokens(input), r).generated_token_ids == expected,
                  "variable-width generation recovers after cancellation");
        }
    }
    // Qwen4-35B-A3B's device experts draft as many without --spec.
    if (a3b) {
        using ninfer::SpeculativeOptions;
        auto o                  = options(artifact);
        o.devices               = {0};
        o.max_concurrency       = 1;
        o.kv_capacity           = ninfer::KvCapacityPolicy::explicit_capacity(4096);
        o.expert_residency      = ninfer::ExpertResidency::Device;
        o.speculative.automatic = true;
        ninfer::Engine engine(o);
        const auto& resolved = engine.options().speculative;
        check(resolved.backend == ninfer::SpeculativeBackend::Mtp &&
                  resolved.draft_tokens == SpeculativeOptions::kAutomaticLongDraftTokens &&
                  resolved.draft_min_p == SpeculativeOptions::kAutomaticLongDraftMinP,
              "A3B's device experts draft with the long chain's width and floor");
        const auto result = engine.generate(engine.prepare_tokens(input), request(64));
        check(result.generated_token_ids.size() == 64 && result.speculative.rounds > 0,
              "A3B's device experts draft at their floor");
    }
    if (ninfer::artifact::Reader(artifact).directory().components.contains("dflash2")) {
        auto o                = options(artifact, 8);
        o.devices             = {0};
        o.expert_residency    = ninfer::ExpertResidency::Host;
        o.speculative.backend = ninfer::SpeculativeBackend::DFlash2;
        bool refused          = false;
        try {
            ninfer::Engine invalid(o);
        } catch (const std::exception& error) {
            refused = std::string_view(error.what()).find("1 to 7") != std::string_view::npos;
        }
        check(refused, "--spec dflash2 refuses eight drafts a round");

        o.speculative.draft_tokens        = 7;
        o.speculative.lookup_ngram        = 4;
        o.speculative.lookup_draft_tokens = 15;
        o.max_concurrency                 = 5;
        o.max_context                     = 256;
        o.kv_capacity =
            ninfer::KvCapacityPolicy::explicit_capacity(o.max_context * o.max_concurrency);
        o.prefill_chunk                   = 64;
        ninfer::Engine wide_lookup(o);
        const auto generated = wide_lookup.generate(wide_lookup.prepare_tokens(input), request(32));
        check(generated.generated_token_ids.size() == 32 && generated.speculative.rounds > 0,
              "seven DFlash2 drafts and fifteen lookup drafts generate together");
    }
    // Different confidence prefixes and output budgets verify their rows packed at their own
    // widths, down to the anchor alone; a request that gathers logprobs keeps every row at the
    // round's width. Both layouts run on the configured devices (one with host experts, as the
    // automatic drafting runs, or the resident two-device path) and are compared with plain
    // batched decoding of the same prompts.
    const char* batched = std::getenv("NINFER_FLASH_NEXT_CONFIDENCE_BATCHED");
    if (batched && std::string_view(batched) == "1") {
        const auto batched_options = [&](std::uint32_t drafts) {
            auto o = options(artifact, drafts);
            if (o.devices.size() == 1) {
                o.expert_residency   = ninfer::ExpertResidency::Host;
                o.expert_cache_bytes = std::uint64_t{4} << 30;
            }
            return o;
        };
        const auto run = [](ninfer::Engine& engine, const ninfer::RequestOptions& r) {
            std::vector<ninfer::GenerationHandle> pending;
            for (unsigned j = 0; j < 3; ++j) {
                pending.push_back(
                    engine.submit(engine.prepare_tokens(tokens(64 + 16 * j, 47 + j)), r));
            }
            std::array<ninfer::GenerationResult, 3> results;
            for (unsigned j = 0; j < 3; ++j) { results[j] = pending[j].wait(); }
            return results;
        };
        auto with_logprobs = request(32);
        with_logprobs.execution.logprobs = true;
        std::array<ninfer::GenerationResult, 3> plain;
        {
            ninfer::Engine engine(batched_options(0));
            plain = run(engine, with_logprobs);
        }
        for (const float floor : {1.0F, 0.3F}) {
            auto o = batched_options(4);
            o.speculative.draft_min_p = floor;
            ninfer::Engine engine(o);
            for (const bool logprobs : {false, true}) {
                auto r = request(32);
                r.execution.logprobs = logprobs;
                std::array<std::vector<ninfer::TokenId>, 3> expected;
                for (unsigned repeat = 0; repeat < 2; ++repeat) {
                    const auto results = run(engine, r);
                    for (unsigned j = 0; j < 3; ++j) {
                        const auto& result = results[j];
                        if (repeat == 0) { expected[j] = result.generated_token_ids; }
                        check(result.generated_token_ids == expected[j] && expected[j].size() == 32,
                              "batched confidence prefixes preserve sequence state and repeat");
                        check(result.speculative.rounds > 0, "batched confidence check ran MTP");
                        if (floor == 1) {
                            check(result.speculative.accepted_per_position[1] == 0,
                                  "batched floor one accepted past its confidence prefix");
                        }
                        std::cout << "DRAFT_CONFIDENCE_BATCHED floor=" << floor
                                  << " rows=" << (logprobs ? "uniform" : "packed")
                                  << " repeat=" << repeat << " sequence=" << j
                                  << " rounds=" << result.speculative.rounds
                                  << " drafted=" << result.speculative.drafted_tokens
                                  << " accepted=" << result.speculative.accepted_tokens << '\n';
                    }
                }
                // With host experts a verification of more than eight columns in all runs the
                // general expert products, whose rounding differs from the decode products of
                // plain decoding, so a near tie may resolve otherwise. A difference names its
                // first token and, for a content token, both candidates' log probabilities under
                // plain decoding.
                for (unsigned j = 0; j < 3; ++j) {
                    const auto& reference = plain[j].generated_token_ids;
                    std::cout << (expected[j] == reference ? "SAME" : "DIFF")
                              << " plain versus " << (logprobs ? "uniform" : "packed")
                              << " rows, floor=" << floor << " sequence=" << j;
                    const auto at = static_cast<std::size_t>(
                        std::mismatch(reference.begin(), reference.end(), expected[j].begin(),
                                      expected[j].end()).first - reference.begin());
                    // Content records skip the tokens outside the content.
                    const ninfer::TokenLogprob* found = nullptr;
                    for (std::size_t i = 0, next = 0;
                         i <= at && i < reference.size() && next < plain[j].content_logprobs.size();
                         ++i) {
                        const bool content = plain[j].content_logprobs[next].id == reference[i];
                        if (i == at && content) { found = &plain[j].content_logprobs[next]; }
                        next += content ? 1 : 0;
                    }
                    if (at < reference.size()) {
                        std::cout << ", from token " << at << ": plain " << reference[at];
                    }
                    if (found != nullptr && at < expected[j].size()) {
                        const auto& record = *found;
                        std::cout << " at " << record.logprob << ", speculative " << expected[j][at]
                                  << " at ";
                        const auto top = std::find(record.top_ids.begin(), record.top_ids.end(),
                                                    expected[j][at]);
                        if (top == record.top_ids.end()) {
                            std::cout << "none of the top " << record.top_ids.size();
                        } else {
                            const auto at = std::size_t(top - record.top_ids.begin());
                            std::cout << record.top_values[at];
                        }
                    }
                    std::cout << '\n';
                }
            }
        }
        // --adaptive-mtp picks a lone request's width; a round of several requests drafts as the
        // automatic drafting does, at most kAutomaticDraftTokens steps (of the four configured).
        // The controller's widths depend on what ran before, so the outputs are compared with
        // plain decoding only for the record.
        {
            auto o                   = batched_options(4);
            o.speculative.mtp_policy = ninfer::MtpDraftPolicy::Adaptive;
            ninfer::Engine engine(o);
            const auto results = run(engine, request(32));
            for (unsigned j = 0; j < 3; ++j) {
                const auto& result = results[j];
                check(result.generated_token_ids.size() == 32 && result.speculative.rounds > 0,
                      "adaptive batched requests draft and finish");
                std::cout << (result.generated_token_ids == plain[j].generated_token_ids ? "SAME"
                                                                                         : "DIFF")
                          << " plain versus adaptive, sequence=" << j
                          << " rounds=" << result.speculative.rounds << " by width";
                for (const auto rounds : result.speculative.rounds_per_window) {
                    std::cout << ' ' << rounds;
                }
                std::cout << " drafted=" << result.speculative.drafted_tokens
                          << " accepted=" << result.speculative.accepted_tokens << '\n';
            }
        }
        // The automatic cache with eight requests at once: host experts drafting as the Engine
        // chooses, disk experts without drafts as it chooses for them and with three a round
        // under --spec mtp. What the core and the requests allocate after startup stays within
        // the margin the cache leaves free (kGrowthMargin, 384 MiB).
        if (batched_options(0).devices.size() == 1) {
            constexpr double kGrowthMarginMiB = 384;
            struct Run {
                ninfer::ExpertResidency residency;
                std::uint32_t drafts; // 0: as the Engine chooses
            };
            for (const Run run : {Run{ninfer::ExpertResidency::Host, 0},
                                  Run{ninfer::ExpertResidency::Disk, 0},
                                  Run{ninfer::ExpertResidency::Disk, 3}}) {
                const bool disk        = run.residency == ninfer::ExpertResidency::Disk;
                auto o                 = options(artifact, run.drafts);
                o.expert_residency     = run.residency;
                o.speculative.automatic = run.drafts == 0;
                o.max_concurrency      = 8;
                o.max_pending_requests = 8;
                o.kv_capacity          = ninfer::KvCapacityPolicy::explicit_capacity(8 * 4096);
                o.context_cache.enabled = true;
                ninfer::Engine engine(o);
                const bool drafting =
                    engine.options().speculative.backend != ninfer::SpeculativeBackend::None;
                check(drafting == (!disk || run.drafts > 0),
                      "the Engine drafts for host experts, for disk experts only under --spec");
                const auto startup = engine.memory_summary();
                auto r = request(48);
                r.execution.allow_prefix_reuse = true;
                std::vector<ninfer::GenerationHandle> pending;
                for (unsigned j = 0; j < 8; ++j) {
                    pending.push_back(engine.submit(
                        engine.prepare_tokens(tokens(j % 2 ? 1500 : 200, 61 + j)), r));
                }
                bool finished = true;
                std::uint64_t rounds = 0;
                for (auto& handle : pending) {
                    const auto result = handle.wait();
                    finished = finished && result.generated_token_ids.size() == 48;
                    rounds += result.speculative.rounds;
                }
                std::size_t free = 0, total = 0;
                check(cudaMemGetInfo(&free, &total) == cudaSuccess, "device memory is readable");
                const double grown =
                    (double(startup.available_after_startup_bytes) - double(free)) / 1048576.0;
                const auto drafts = drafting ? engine.options().speculative.draft_tokens : 0;
                std::cout << "AUTO_CACHE residency=" << (disk ? "disk" : "host")
                          << " drafts=" << drafts
                          << " cache_mib=" << startup.expert_cache_bytes / 1048576
                          << " grown_after_startup_mib=" << grown << " rounds=" << rounds << '\n';
                check(finished && (rounds > 0) == drafting,
                      "eight requests finish with the automatic cache, drafting as configured");
                check(grown <= kGrowthMarginMiB,
                      "the core and the requests allocate within the automatic cache's margin");
            }
        }
    }
    std::cout << "DRAFT_CONFIDENCE_DONE failures=" << failures << '\n';
}

// A prompt of three chunks with tensor parallelism over the listed devices (device experts): it
// prefills a chunk at a time on every device, and its first greedy token is that of the same
// devices as pipeline stages (one device's arithmetic) wherever theirs leads by more than 0.1.
// Native experts refuse tensor parallelism; the refusal is reported, not failed.
void tensor_parallel_test(const char* artifact) {
    auto staged = options(artifact);
    if (staged.devices.size() < 2) { return; }
    staged.max_concurrency = 1;
    auto divided            = staged;
    divided.tensor_parallel = true;
    const auto long_prompt  = tokens(1100, 4);
    auto r                  = request(8);
    r.execution.logprobs    = true;
    ninfer::GenerationResult parallel;
    try {
        ninfer::Engine engine(divided);
        parallel = engine.generate(engine.prepare_tokens(long_prompt), r);
    } catch (const std::invalid_argument& error) {
        std::cout << "TENSOR_PARALLEL_REFUSED " << error.what() << '\n';
        return;
    }
    check(parallel.generated_token_ids.size() == 8 &&
              parallel.finish_reason == ninfer::FinishReason::OutputLimit,
          "tensor parallelism prefills a prompt of three chunks");
    ninfer::Engine engine(staged);
    const auto stages = engine.generate(engine.prepare_tokens(long_prompt), r);
    if (stages.content_logprobs.empty() || parallel.generated_token_ids.empty()) { return; }
    const auto& top  = stages.content_logprobs.front();
    const float lead = top.top_values[0] - top.top_values[1];
    std::cout << "TENSOR_PARALLEL first=" << parallel.generated_token_ids.front()
              << " stages=" << stages.generated_token_ids.front() << " lead=" << lead << '\n';
    if (lead > 0.1F) {
        check(parallel.generated_token_ids.front() == stages.generated_token_ids.front(),
              "tensor parallelism's first token is the stages'");
    }
}

// Both results' tokens, log probabilities and top alternatives are the same.
bool same_logprobs(const ninfer::GenerationResult& a, const ninfer::GenerationResult& b) {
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

// Two sequences that share one context store over several devices (--kv-page-budget), divided by KV
// heads or by layers, give the tokens and log probabilities of a context each: two prompts at once,
// of which the store holds both, and two that wait for each other's pages.
void shared_context_devices_test(const char* artifact) {
    auto base = options(artifact);
    if (base.devices.size() < 2) { return; }
    base.max_context     = 4096;
    base.max_concurrency = 2;
    base.kv_capacity     = ninfer::KvCapacityPolicy::explicit_capacity(2 * 4096);
    base.kv_cache        = ninfer::KvCacheStorage::Int8Group64;
    auto r               = request(24);
    r.execution.logprobs = true;
    for (const bool divided : {true, false}) {
        base.tensor_parallel = divided;
        std::vector<ninfer::GenerationResult> own;
        // One context of INT8 rows takes 45 to 55 MiB.
        for (const std::uint32_t budget : {0U, 64U}) {
            auto o               = base;
            o.kv_page_budget_mib = budget;
            std::vector<ninfer::GenerationResult> results;
            try {
                ninfer::Engine engine(o);
                check(budget == 0 || engine.memory_summary().kv_capacity < 2 * 4096,
                      "the budget holds fewer positions than two contexts");
                for (const std::size_t length : {std::size_t(1500), std::size_t(3000)}) {
                    auto first  = engine.submit(engine.prepare_tokens(tokens(length, 31)), r);
                    auto second = engine.submit(engine.prepare_tokens(tokens(length + 200, 32)), r);
                    results.push_back(first.wait());
                    results.push_back(second.wait());
                }
            } catch (const std::invalid_argument& error) {
                check(divided && budget == 0,
                      std::string("a shared context over several devices: ") + error.what());
                break;
            }
            if (budget == 0) {
                own = std::move(results);
                continue;
            }
            for (std::size_t i = 0; i < own.size(); ++i) {
                check(same_logprobs(results[i], own[i]),
                      std::string(divided ? "tensor-parallel" : "staged") +
                          " sequences that share a context answer as with their own, prompt " +
                          std::to_string(i));
            }
        }
        if (own.empty()) { continue; }
        // A store far smaller than the sequences' warm-up would take together.
        auto many               = base;
        many.max_concurrency    = 16;
        many.kv_capacity        = ninfer::KvCapacityPolicy::explicit_capacity(16 * 4096);
        many.kv_page_budget_mib = 64;
        try {
            ninfer::Engine engine(many);
            const auto result = engine.generate(engine.prepare_tokens(tokens(1500, 31)), r);
            check(same_logprobs(result, own.front()),
                  "sixteen sequences start over a store of one context");
        } catch (const std::invalid_argument& error) {
            check(false, std::string("sixteen sequences over a store of one context: ") +
                             error.what());
        }
    }
}

// Pipeline stages run prompt chunks overlapped: the first stage takes the next chunk while the
// later stages still run the ones before it, with or without the MTP block's catch-up, whose token
// embeddings cross from the first device to the last. Over two stages and over every listed device
// a prompt of eight chunks, two such prompts at once and a prompt whose progress is observed give
// the tokens and log probabilities of one device.
void overlapped_stages_test(const char* artifact) {
    auto o = options(artifact);
    if (o.devices.size() < 2) {
        check(false, "overlapped stages need two devices in NINFER_FLASH_NEXT_DEVICES");
        return;
    }
    const std::vector<int> devices = o.devices;
    o.max_context                  = 4608;
    o.max_concurrency              = 2;
    o.kv_capacity                  = ninfer::KvCapacityPolicy::explicit_capacity(2 * 4608);
    auto r                         = request(24);
    r.execution.logprobs           = true;
    const bool drafts              = std::getenv("NINFER_FLASH_NEXT_STAGES_PLAIN") == nullptr;
    for (const std::uint32_t k : {0U, 3U}) {
        if (k != 0 && !drafts) { break; }
        if (k != 0) {
            o.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
            o.speculative.draft_tokens = k;
        }
        std::vector<ninfer::GenerationResult> alone;
        std::vector<std::size_t> widths{1, 2};
        if (devices.size() > 2) { widths.push_back(devices.size()); }
        for (const std::size_t stages : widths) {
            o.devices.assign(devices.begin(), devices.begin() + std::ptrdiff_t(stages));
            ninfer::Engine engine(o);
            std::vector<ninfer::GenerationResult> results;
            results.push_back(engine.generate(engine.prepare_tokens(tokens(4000, 21)), r));
            PromptSteps seen;
            results.push_back(engine
                                  .submit(engine.prepare_tokens(tokens(3900, 22)), r,
                                          ninfer::OutputConsumerMode::Streaming,
                                          {.prompt_progress = true})
                                  .wait(&seen));
            check(!seen.processed.empty() && seen.processed.back() == 3900 &&
                      std::is_sorted(seen.processed.begin(), seen.processed.end()),
                  "a prompt over " + std::to_string(stages) + " stages reports its progress");
            auto first  = engine.submit(engine.prepare_tokens(tokens(3000, 23)), request(1));
            auto second = engine.submit(engine.prepare_tokens(tokens(2600, 24)), request(1));
            results.push_back(first.wait());
            results.push_back(second.wait());
            if (stages == 1) {
                alone = std::move(results);
                continue;
            }
            for (std::size_t i = 0; i < results.size(); ++i) {
                check(same_logprobs(results[i], alone[i]),
                      "prompt " + std::to_string(i) + " over " + std::to_string(stages) +
                          " stages with " + std::to_string(k) + " drafts is one device's");
            }
        }
    }
    std::cout << "OVERLAPPED_STAGES failures=" << failures << '\n';
}

// The peers fork inside a chunk. A marker at the fork, a cached shorter prompt and a
// concurrent reader must all leave the same products as a serial pass without reuse.
void stable_prefill_test(const char* artifact) {
    auto o = options(artifact);
    o.tensor_parallel = o.devices.size() > 1;
    o.context_cache.enabled = true;
    o.context_cache.stable_prefill = true;
    o.context_cache.host_cache_budget_bytes = 1ULL << 30;
    o.max_concurrency = o.max_pending_requests = 4;
    o.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(4 * o.max_context);
    ninfer::Engine engine(o);
    auto cold = request(8);
    cold.execution.logprobs = true;
    auto cached = cold;
    cached.execution.allow_prefix_reuse = true;
    const char* tasks[] = {"Fix parser errors.", "Review imports.", "Test file lookup.",
                           "Document the cache."};
    for (int lines : {0, 80, 48, 96, 132}) {
        std::string prefix = "AGENTS.md\nReview the following packages before editing.\n";
        for (int i = 0; i < lines; ++i) {
            prefix += "In package " + std::to_string(i) +
                      " use read_file, search and run_tests. Preserve the existing public API.\n";
        }
        const auto prepare = [&](const char* task, bool mark) {
            auto input = prompt();
            input.messages.front().parts = {
                {.kind = ninfer::MessagePartKind::Text, .text = prefix},
                {.kind = ninfer::MessagePartKind::Text, .text = task}};
            if (mark) {
                input.context_cache.markers = {
                    {.after_message_count = 1,
                     .location = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
                     .after_message_part_count = 1}};
            }
            return engine.prepare(input);
        };
        std::vector<ninfer::GenerationResult> reference;
        for (auto task : tasks) {
            auto& result = reference.emplace_back(engine.generate(prepare(task, false), cold));
            check(!result.content_logprobs.empty() && result.generated_token_ids.size() == 8,
                  "the serial reference has tokens and logprobs");
        }
        for (bool mark : {false, true}) {
            std::vector<ninfer::GenerationSubmission> group;
            for (auto task : tasks) {
                group.push_back({.prompt = prepare(task, mark), .options = cached});
            }
            auto handles = engine.submit_group(std::move(group));
            std::size_t hits = 0;
            for (std::size_t i = 0; i < handles.size(); ++i) {
                const auto result = handles[i].wait();
                check(same_logprobs(result, reference.at(i)),
                      "a stable prefill matches uncached serial tokens and logprobs");
                check(result.reused_prompt_tokens % o.prefill_chunk == 0,
                      "only complete chunks serve a stable prefill");
                if (result.reused_prompt_tokens) { ++hits; }
            }
            check(handles.size() == 4 && (lines == 0 ? hits == 0 : hits >= 3),
                  "stable prefill shares full chunks and computes short prompts from scratch");
        }
    }

    // A continuation includes tokens from the previous decode. Its live endpoint is
    // longer than the last complete prefill chunk, but only that chunk is reusable.
    auto raw = tokens(700, 27);
    const auto first = engine.generate(engine.prepare_tokens(raw), cached);
    raw.insert(raw.end(), first.generated_token_ids.begin(), first.generated_token_ids.end());
    raw.push_back(101);
    const auto continued = engine.generate(engine.prepare_tokens(raw), cached);
    const auto fresh = engine.generate(engine.prepare_tokens(raw), cold);
    check(continued.reused_prompt_tokens == o.prefill_chunk && same_logprobs(continued, fresh),
          "a continuation recomputes the tail and the previous decode as prompt tokens");
}

// The loop adapter (NINFER_FLASH_NEXT_LOOP_ADAPTER, NINFER_FLASH_NEXT_LOOP_ONLY=1): one pass is the
// base model bit for bit; the passes run the same with and without CUDA Graphs; with LoopCD a
// prompt with thinking off runs without it -- alone, beside a prompt that runs with it in one
// batch, and after such a prompt's state in the context cache -- while a prompt with thinking on
// takes it. Log probabilities cover content tokens only, so a prompt with thinking on closes its
// reasoning after a budget of four tokens and answers.
void loop_test(const char* artifact) {
    auto r          = request(32);
    r.execution.logprobs = true;
    auto thought                       = r;
    thought.execution.thinking.budget  = 4;
    const auto for_prompt = [&](bool thinking) -> const ninfer::RequestOptions& {
        return thinking ? thought : r;
    };
    const auto run = [&](ninfer::EngineOptions o, bool thinking) {
        ninfer::Engine engine(o);
        return engine.generate(engine.prepare(prompt(thinking)), for_prompt(thinking));
    };
    auto base = options(artifact);
    base.loop_depth = {};
    auto one = options(artifact);
    one.loop_depth.passes = 1;
    one.loop_depth.cd_omega.reset();
    const auto plain = run(base, false);
    check(same_logprobs(plain, run(one, false)), "one pass is the base model");

    auto looped = options(artifact);
    looped.cuda_graph_mode = ninfer::CudaGraphMode::On;
    const auto graphs = run(looped, false);
    looped.cuda_graph_mode = ninfer::CudaGraphMode::Off;
    check(same_logprobs(graphs, run(looped, false)), "the passes run the same without graphs");
    std::cout << "loop adapter's passes differ_from_base=" << !same_logprobs(plain, graphs) << '\n';

    // LoopCD: three passes, omega 0.15 against omega 0.
    auto contrasted = options(artifact);
    contrasted.loop_depth.passes   = 3;
    contrasted.loop_depth.cd_omega = 0.15F;
    auto uncontrasted = contrasted;
    uncontrasted.loop_depth.cd_omega = 0.0F;
    const auto off_alone = run(uncontrasted, false);
    check(same_logprobs(off_alone, run(contrasted, false)),
          "a prompt with thinking off runs without LoopCD");
    const auto on_without = run(uncontrasted, true);
    const auto on_with    = run(contrasted, true);
    std::cout << "loopcd thinking=on changes_tokens="
              << (on_with.generated_token_ids != on_without.generated_token_ids)
              << " changes_logprobs=" << !same_logprobs(on_with, on_without)
              << " content_tokens=" << on_with.content_logprobs.size() << '\n';
    check(!on_with.content_logprobs.empty(), "the prompt with thinking on answers within its budget");
    check(!same_logprobs(on_with, on_without), "a prompt with thinking on takes LoopCD");
    {
        // One batch: the prompt with thinking off beside one with it on, against the same batch
        // without LoopCD; its column reads its own lane's weight.
        const auto batch = [&](const ninfer::EngineOptions& o) {
            ninfer::Engine engine(o);
            auto on  = engine.submit(engine.prepare(prompt(true)), thought);
            auto off = engine.submit(engine.prepare(prompt(false)), r);
            const auto a = on.wait();
            return std::pair{a, off.wait()};
        };
        const auto [on_a, off_a] = batch(contrasted);
        const auto [on_b, off_b] = batch(uncontrasted);
        check(same_logprobs(off_a, off_b), "a batch's prompt with thinking off runs without LoopCD");
        check(!same_logprobs(on_a, on_b), "the prompt with thinking on beside it takes LoopCD");
    }
    {
        // The context cache: the prompt with thinking off shares all but the last tokens with the
        // one before it, whose states ran with LoopCD, and resumes from none of them.
        auto cached = contrasted;
        cached.context_cache.enabled = true;
        cached.max_concurrency        = 1;
        auto reuse                    = r;
        reuse.execution.allow_prefix_reuse = true;
        // The cache cuts a prompt's chunks at its anchors: the comparison runs with it on.
        ninfer::GenerationResult alone;
        {
            ninfer::Engine engine(cached);
            alone = engine.generate(engine.prepare(prompt(false)), reuse);
        }
        auto reuse_thought                         = thought;
        reuse_thought.execution.allow_prefix_reuse = true;
        ninfer::Engine engine(cached);
        (void)engine.generate(engine.prepare(prompt(true)), reuse_thought);
        const auto after = engine.generate(engine.prepare(prompt(false)), reuse);
        check(after.reused_prompt_tokens == 0, "a LoopCD state serves no prompt with thinking off");
        check(same_logprobs(after, alone), "the prompt with thinking off runs as alone");
        const auto again = engine.generate(engine.prepare(prompt(false)), reuse);
        check(again.reused_prompt_tokens > 0,
              "a prompt with thinking off resumes from one with thinking off");
        std::cout << "loopcd cache reused=" << again.reused_prompt_tokens
                  << " equals_cold=" << same_logprobs(again, alone) << '\n';
    }
}

// A user turn that shows `images` and then asks `question`.
ninfer::PromptInput images_prompt(const std::vector<std::vector<std::uint8_t>>& images,
                                  const char* question) {
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    for (std::size_t i = 0; i < images.size(); ++i) {
        ninfer::MessagePart image;
        image.kind              = ninfer::MessagePartKind::Media;
        image.media.kind        = ninfer::MediaKind::Image;
        image.media.bytes       = images[i];
        image.media.media_type  = "image/x-portable-pixmap";
        image.media.source_name = "image" + std::to_string(i) + ".ppm";
        user.parts.push_back(std::move(image));
    }
    user.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = question, .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(user));
    input.options.enable_thinking = false;
    return input;
}

// The streamed Vision tower (--vision-residency overlay) against the resident one: each item's
// blocks pass through a window of the first device's workspace, so the merged embeddings, and
// every greedy token and logprob after them, are the resident tower's. One image, then three
// whose merged tokens exceed NINFER_FLASH_NEXT_VISION_MAX_MERGED (default 640) together, so the
// prompt prefills between rounds of media; MTP follows both. NINFER_FLASH_NEXT_EXPERTS=host|disk
// places the experts, NINFER_FLASH_NEXT_VISION_TENSOR_PARALLEL=1 divides the model over the
// listed devices, which otherwise run as pipeline stages.
void vision_residency_test(const char* artifact) {
    auto o = options(artifact, 4);
    o.enable_vision   = true;
    o.max_concurrency = 1;
    o.vision_max_merged_tokens = 640;
    if (const char* merged = std::getenv("NINFER_FLASH_NEXT_VISION_MAX_MERGED")) {
        o.vision_max_merged_tokens = static_cast<std::uint32_t>(std::stoul(merged));
    }
    if (const char* experts = std::getenv("NINFER_FLASH_NEXT_EXPERTS")) {
        const std::string_view place(experts);
        if (place == "host") { o.expert_residency = ninfer::ExpertResidency::Host; }
        if (place == "disk") { o.expert_residency = ninfer::ExpertResidency::Disk; }
    }
    if (const char* divided = std::getenv("NINFER_FLASH_NEXT_VISION_TENSOR_PARALLEL");
        divided && std::string_view(divided) == "1") {
        o.tensor_parallel = true;
    }
    std::uint32_t count = 24;
    if (const char* tokens = std::getenv("NINFER_FLASH_NEXT_VISION_TOKENS")) {
        count = static_cast<std::uint32_t>(std::stoul(tokens));
    }
    auto r = request(count);
    r.execution.logprobs = true;
    const std::vector<ninfer::PromptInput> prompts{
        images_prompt({gradient_ppm(512, 384, 0)},
                      "Describe the colours and the pattern of this image in two sentences."),
        images_prompt({gradient_ppm(640, 480, 17), gradient_ppm(384, 256, 91),
                       gradient_ppm(576, 448, 45)},
                      "Compare the three images."),
        // One new image, then the first prompt's image at a different scatter position.
        images_prompt({gradient_ppm(256, 256, 31), gradient_ppm(512, 384, 0)},
                      "How do the two images differ?"),
    };
    std::array<std::vector<ninfer::GenerationResult>, 2> results;
    for (const auto residency :
         {ninfer::VisionResidency::Resident, ninfer::VisionResidency::Overlay}) {
        auto placed             = o;
        placed.vision_residency = residency;
        const bool streamed     = residency == ninfer::VisionResidency::Overlay;
        // The second prompt crosses the media limit. Its tower reuses the storage
        // of a KV stage that text filled in the preceding round.
        if (const char* kv = std::getenv("NINFER_FLASH_NEXT_VISION_STREAM_KV");
            kv && std::string_view(kv) == "1") {
            placed.max_context = 32768;
            placed.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(32768);
            placed.kv_resident_positions = 16384;
        }
        // The resident tower is the uncached reference. Prefix reuse is off.
        placed.vision_embedding_cache = streamed;
        ninfer::Engine engine(placed);
        for (const auto& input : prompts) {
            const auto start  = std::chrono::steady_clock::now();
            auto result       = engine.generate(engine.prepare(input), r);
            const double wall = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - start).count();
            std::cout << "VISION " << (streamed ? "overlay" : "resident")
                      << " prompt=" << result.prompt.prompt_tokens
                      << " vision_s=" << result.timings.vision_seconds
                      << " prefill_s=" << result.timings.prefill_seconds
                      << " decode_s=" << result.timings.decode_seconds << " wall_s=" << wall
                      << " windows=" << result.timings.overlay_windows << " staged_mib="
                      << double(result.timings.overlay_staged_bytes) / 1048576.0
                      << " accepted=" << result.speculative.accepted_tokens << '/'
                      << result.speculative.drafted_tokens << '\n';
            check(result.prompt.has_media && result.generated_token_ids.size() == count,
                  "a media request completes");
            check((result.timings.overlay_windows > 0) == streamed,
                  "a request reports the items the streamed tower encoded");
            if (streamed && results[1].size() == 2) {
                check(result.timings.overlay_windows == 1,
                      "only the uncached image stages the tower in a mixed prompt");
                auto again = engine.generate(engine.prepare(input), r);
                check(again.timings.overlay_windows == 0 &&
                          again.timings.overlay_staged_bytes == 0 &&
                          again.timings.overlay_window_seconds == 0.0,
                      "a warm prompt stages no Vision weights");
                check(same_logprobs(result, again),
                      "cached embeddings preserve the mixed prompt's tokens and logprobs");
            }
            results[streamed ? 1 : 0].push_back(std::move(result));
        }
    }
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        check(same_logprobs(results[0][i], results[1][i]),
              "the streamed tower's tokens and logprobs are the resident tower's (prompt " +
                  std::to_string(i) + ")");
    }
    // A text prompt of four chunks and the three images admitted together: the items stream while
    // the other prompt's chunks take turns with them on the device. The images' answer starts as
    // it does alone wherever its lead there exceeds 0.1.
    {
        auto together                 = o;
        together.vision_residency     = ninfer::VisionResidency::Overlay;
        together.max_concurrency      = 2;
        together.max_pending_requests = 2;
        ninfer::Engine engine(together);
        auto text         = engine.submit(engine.prepare_tokens(tokens(2000, 11)), request(8));
        auto images       = engine.submit(engine.prepare(prompts[1]), r);
        const auto first  = text.wait();
        const auto second = images.wait();
        check(first.generated_token_ids.size() == 8 && second.generated_token_ids.size() == count,
              "a text prompt and a streamed media prompt complete together");
        const auto& alone = results[1][1];
        if (!alone.content_logprobs.empty() && !second.generated_token_ids.empty()) {
            const auto& top  = alone.content_logprobs.front();
            const float lead = top.top_values[0] - top.top_values[1];
            std::cout << "VISION_TOGETHER first=" << second.generated_token_ids.front()
                      << " alone=" << alone.generated_token_ids.front() << " lead=" << lead
                      << " windows=" << second.timings.overlay_windows << '\n';
            if (lead > 0.1F) {
                check(second.generated_token_ids.front() == alone.generated_token_ids.front(),
                      "the streamed images beside a text prompt start as they do alone");
            }
        }
    }
    std::cout << "VISION_RESIDENCY failures=" << failures << '\n';
}

// Use a real clip with several temporal groups. Select one verification mode to
// compare the gathered embeddings with the serial tower before text consumes them.
void video_recovery_test(const char* artifact, const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open the test video"); }
    ninfer::MessagePart clip;
    clip.kind = ninfer::MessagePartKind::Media;
    clip.media.kind = ninfer::MediaKind::Video;
    clip.media.media_type = "video/mp4";
    clip.media.source_name = "clip.mp4";
    clip.media.bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    auto input = prompt();
    auto& parts = input.messages.front().parts;
    parts.front().text = "Describe what happens in the video in chronological order.";
    parts.insert(parts.begin(), std::move(clip));

    auto o = options(artifact);
    o.tensor_parallel = true;
    o.max_concurrency = 1;
    o.max_context = 16384;
    o.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(o.max_context);
    o.enable_vision = true;
    o.vision_residency = ninfer::VisionResidency::Overlay;
    o.vision_max_merged_tokens = 1024;
    o.vision_adaptive_video = true;
    // Leave enough text workspace on the second rank for its share of the tower.
    o.prefill_chunk = 2048;
    auto r = request(16);
    r.execution.logprobs = true;
    // The first request that fills the embedding cache encodes its items one after another.
    // Without the cache, matching GPUs encode several items at once.
    o.vision_embedding_cache = true;
    const auto serial = [&] {
        ninfer::Engine engine(o);
        return engine.generate(engine.prepare(input), r);
    }();
    o.vision_embedding_cache = false;
    ninfer::Engine engine(o);
    const auto run = [&] { return engine.generate(engine.prepare(input), r); };
    const auto reference = run();
    check(reference.timings.overlay_windows >= 2U && !reference.content_logprobs.empty(),
          "the video must stream the requested windows and produce text with log probabilities");
    check(same_logprobs(serial, reference), "parallel video items keep the serial encoder's result");

    PromptSteps progress;
    auto handle = engine.submit(engine.prepare(input), r, ninfer::OutputConsumerMode::Streaming,
                                {.prompt_progress = true});
    const auto cancelled = handle.wait(&progress, ninfer::CancellationView([&] {
        return !progress.processed.empty() && progress.processed.back() > 0;
    }));
    check(cancelled.finish_reason == ninfer::FinishReason::Cancelled,
          "cancel after the first video prompt step");
    check(same_logprobs(reference, run()), "the next video survives a cancelled prompt");

    // Exercise the request-local failure path after the tower has used the rank arenas.
    ninfer::runtime::arm_prefill_numerical_faults(1);
    bool failed = false;
    try {
        (void)run();
    } catch (const ninfer::RequestError& error) {
        if (error.kind() != ninfer::RequestErrorKind::NumericalFailure) { throw; }
        failed = true;
    }
    ninfer::runtime::arm_prefill_numerical_faults(0);
    check(failed, "the video request reports the injected prefill failure");
    check(same_logprobs(reference, run()), "the next video survives a failed prefill");
    std::cout << "VIDEO_RECOVERY windows=" << reference.timings.overlay_windows
              << " failures=" << failures << '\n';
}

// A request that fails at its admission, before it holds a slot, ends like the running ones: its
// caller gets the Engine's error, and the Engine refuses the next request.
void admission_failure_test(const char* artifact) {
    auto o = options(artifact);
    ninfer::Engine engine(o);
    CancelAfterTokens observer;
    std::atomic<bool> running{false};
    const auto ends_with_error = [](std::future<ninfer::GenerationResult>& result) {
        if (result.wait_for(std::chrono::seconds(60)) != std::future_status::ready) {
            // The handle waits for a terminal that never comes, so nothing here could unwind.
            std::cerr << "FAIL: a request never ended after a failed admission\n";
            std::_Exit(1);
        }
        try {
            (void)result.get();
        } catch (const std::exception&) { return true; }
        return false;
    };
    auto long_request = request(2048);
    auto peer_handle  = engine.submit(engine.prepare(prompt()), long_request,
                                      ninfer::OutputConsumerMode::Streaming, {.live_timings = true});
    auto peer = std::async(std::launch::async, [&] {
        return peer_handle.wait(&observer, ninfer::CancellationView([&] {
            running = observer.generated >= 3;
            return false;
        }));
    });
    while (!running && peer.wait_for(std::chrono::milliseconds(1)) != std::future_status::ready) {}
    check(running, "the first request decodes before the second arrives");
    ninfer::runtime::arm_worker_failures(1);
    auto incoming_handle = engine.submit(engine.prepare(prompt()), request());
    auto incoming = std::async(std::launch::async, [&] { return incoming_handle.wait(); });
    check(ends_with_error(incoming), "the request that failed its admission ends with an error");
    check(ends_with_error(peer), "the running request ends with the Engine's error");
    ninfer::runtime::arm_worker_failures(0);
    check(!engine.is_available(), "the Engine stops serving after a worker failure");
}

int run_test() {
    std::cout << std::unitbuf;
    const char* artifact = std::getenv("NINFER_FLASH_NEXT_ARTIFACT");
    if (!artifact || !*artifact) { return 77; }
    if (const char* video = std::getenv("NINFER_FLASH_NEXT_VIDEO"); video && *video) {
        video_recovery_test(artifact, video);
        return failures ? 1 : 0;
    }
    if (const char* plain = std::getenv("NINFER_FLASH_NEXT_PLAIN_BATCH");
        plain && std::string_view(plain) == "1") {
        auto o = options(artifact);
        o.devices = {0};
        o.max_concurrency = o.max_pending_requests = 16;
        o.max_context = 2048;
        o.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(16 * o.max_context);
        ninfer::Engine engine(o);
        std::vector<std::vector<ninfer::TokenId>> reference;
        std::vector<ninfer::GenerationHandle> pending;
        for (int j = 0; j < 16; ++j) {
            reference.push_back(engine.generate(engine.prepare_tokens(tokens(60, j + 1), false),
                                                request(80)).generated_token_ids);
        }
        for (int j = 0; j < 16; ++j) {
            pending.push_back(engine.submit(engine.prepare_tokens(tokens(60, j + 1), false),
                                            request(80)));
        }
        for (std::size_t j = 0; j < pending.size(); ++j) {
            const auto result = pending[j].wait();
            check(result.generated_token_ids.size() == 80 &&
                      result.generated_token_ids == reference[j],
                  "plain A3B batch matches solo row " + std::to_string(j));
        }
        return failures ? 1 : 0;
    }
    if (const char* draft = std::getenv("NINFER_FLASH_NEXT_DMTP"); draft && *draft) {
        // Both long inputs cross the sliding window. Compare against the same target
        // without a drafter, including the switch to one row as the shorter request ends.
        auto o = options(artifact);
        o.devices = {0};
        o.max_concurrency = 2;
        o.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(2 * o.max_context);
        const auto run = [](ninfer::Engine& engine) {
            std::vector<ninfer::GenerationHandle> pending;
            for (int j = 0; j < 2; ++j) {
                std::vector<ninfer::TokenId> input(2050);
                for (int i = 0; i < 2050; ++i) { input[i] = 100 + (i + j * 37) % 211; }
                pending.push_back(engine.submit(engine.prepare_tokens(input), request(j ? 96 : 72)));
            }
            return std::array{pending[0].wait(), pending[1].wait()};
        };
        const auto reference = [&] {
            ninfer::Engine plain(o);
            return run(plain);
        }();
        o.speculative.backend = ninfer::SpeculativeBackend::DMtp;
        o.speculative.draft_model = draft;
        o.speculative.draft_tokens = 7;
        ninfer::Engine engine(o);
        const auto actual = run(engine);
        for (std::size_t j = 0; j < actual.size(); ++j) {
            check(actual[j].generated_token_ids.size() == (j ? 96 : 72) &&
                      actual[j].generated_token_ids == reference[j].generated_token_ids,
                  "DMTP preserves the target's greedy tokens");
            check(actual[j].speculative.backend == ninfer::SpeculativeBackend::DMtp &&
                      actual[j].speculative.rounds > 0,
                  "the request verified DMTP drafts");
        }
        return failures ? 1 : 0;
    }
    if (const char* confidence = std::getenv("NINFER_FLASH_NEXT_CONFIDENCE_ONLY");
        confidence && std::string_view(confidence) == "1") {
        draft_confidence_test(artifact);
        return failures ? 1 : 0;
    }
    if (const char* hybrid_only = std::getenv("NINFER_FLASH_NEXT_HYBRID_ONLY");
        hybrid_only && std::string_view(hybrid_only) == "1") {
        hybrid_test(artifact);
        return failures ? 1 : 0;
    }
    if (const char* elastic_only = std::getenv("NINFER_FLASH_NEXT_ELASTIC_ONLY");
        elastic_only && std::string_view(elastic_only) == "1") {
        elastic_test(artifact);
        return failures ? 1 : 0;
    }
    if (const char* slice_only = std::getenv("NINFER_FLASH_NEXT_SLICE_ONLY");
        slice_only && std::string_view(slice_only) == "1") {
        layer_slice_test(artifact);
        return failures ? 1 : 0;
    }
    if (const char* ngram_only = std::getenv("NINFER_FLASH_NEXT_NGRAM_ONLY");
        ngram_only && std::string_view(ngram_only) == "1") {
        ngram_cache_test(artifact);
        return failures ? 1 : 0;
    }
    if (const char* sampling_only = std::getenv("NINFER_FLASH_NEXT_SAMPLING_ONLY");
        sampling_only && std::string_view(sampling_only) == "1") {
        sampling_test(artifact);
        return failures ? 1 : 0;
    }
    if (const char* cache_only = std::getenv("NINFER_FLASH_NEXT_CACHE_ONLY");
        cache_only && std::string_view(cache_only) == "1") {
        cache_test(artifact);
        return failures ? 1 : 0;
    }
    if (const char* media_only = std::getenv("NINFER_FLASH_NEXT_MEDIA_ONLY");
        media_only && std::string_view(media_only) == "1") {
        media_cache_test(artifact);
        media_rounds_test(artifact);
        return failures ? 1 : 0;
    }
    if (const char* vision_only = std::getenv("NINFER_FLASH_NEXT_VISION_ONLY");
        vision_only && std::string_view(vision_only) == "1") {
        vision_residency_test(artifact);
        return failures ? 1 : 0;
    }
    if (const char* stages = std::getenv("NINFER_FLASH_NEXT_STAGES_ONLY");
        stages && std::string_view(stages) == "1") {
        overlapped_stages_test(artifact);
        return failures ? 1 : 0;
    }
    if (const char* stable = std::getenv("NINFER_FLASH_NEXT_STABLE_ONLY");
        stable && std::string_view(stable) == "1") {
        stable_prefill_test(artifact);
        return failures ? 1 : 0;
    }
    if (const char* shared_only = std::getenv("NINFER_FLASH_NEXT_SHARED_ONLY");
        shared_only && std::string_view(shared_only) == "1") {
        warm_prefix_test(artifact);
        shared_prefix_test(artifact);
        return failures ? 1 : 0;
    }
    if (const char* spancap_only = std::getenv("NINFER_FLASH_NEXT_SPANCAP_ONLY");
        spancap_only && std::string_view(spancap_only) == "1") {
        spancap_test(artifact);
        return failures ? 1 : 0;
    }
    if (const char* loop_only = std::getenv("NINFER_FLASH_NEXT_LOOP_ONLY");
        loop_only && std::string_view(loop_only) == "1") {
        const char* adapter = std::getenv("NINFER_FLASH_NEXT_LOOP_ADAPTER");
        if (!adapter || !*adapter) { return 77; }
        loop_test(artifact);
        return failures ? 1 : 0;
    }
    if (const char* parallel_only = std::getenv("NINFER_FLASH_NEXT_TENSOR_PARALLEL_ONLY");
        parallel_only && std::string_view(parallel_only) == "1") {
        tensor_parallel_test(artifact);
        shared_context_devices_test(artifact);
        return failures ? 1 : 0;
    }
    if (const char* admission_only = std::getenv("NINFER_FLASH_NEXT_ADMISSION_ONLY");
        admission_only && std::string_view(admission_only) == "1") {
        admission_failure_test(artifact);
        return failures ? 1 : 0;
    }
    auto requests = cases();
    std::vector<ninfer::GenerationResult> reference;
    {
        ninfer::Engine plain(options(artifact));
        for (const auto& r : requests) {
            reference.push_back(plain.generate(plain.prepare(prompt()), r));
        }
        // Stop at a token drawn by the target, including a stop inside a verification round.
        auto stop = request();
        check(reference[3].generated_token_ids.size() > 5, "reference has a stop target");
        if (reference[3].generated_token_ids.size() > 5) {
            stop.stop.token_ids.push_back(reference[3].generated_token_ids[5]);
            requests.push_back(stop);
            reference.push_back(plain.generate(plain.prepare(prompt()), stop));
        }
    }
    check(reference[7].finish_reason == ninfer::FinishReason::StopToken,
          "the default EOS token actually terminates the reference");
    for (const auto k : {1U, 4U, 8U, 15U}) {
        ninfer::Engine engine(options(artifact, k));
        std::uint64_t rounds = 0;
        std::vector<ninfer::TokenId> sampled_reference;
        for (std::size_t c = 0; c < requests.size(); ++c) {
            std::cout << "run K=" << k << " case=" << c << '\n';
            const auto result = engine.generate(engine.prepare(prompt()), requests[c]);
            const auto label = "K=" + std::to_string(k) + " case=" + std::to_string(c);
            if (c == 5) {
                // Sampling and speculative rejection use different RNG purposes by contract.
                // The distribution oracle lives in the Op tests; exact seeded repetition here
                // compares the same backend, while greedy requests compare to the target.
                const auto repeated = engine.generate(engine.prepare(prompt()), requests[c]);
                sampled_reference = result.generated_token_ids;
                if (result.generated_token_ids != repeated.generated_token_ids ||
                    result.content != repeated.content || result.finish_reason != repeated.finish_reason) {
                    const auto mismatch = std::mismatch(
                        result.generated_token_ids.begin(), result.generated_token_ids.end(),
                        repeated.generated_token_ids.begin(), repeated.generated_token_ids.end());
                    std::cerr << "REPEAT_DIFFERENCE " << label << " at="
                              << (mismatch.first - result.generated_token_ids.begin())
                              << " content_bytes=" << result.content.size() << ',' << repeated.content.size()
                              << " finish=" << static_cast<int>(result.finish_reason) << ','
                              << static_cast<int>(repeated.finish_reason) << '\n';
                }
                check(repeated.generated_token_ids == result.generated_token_ids &&
                          repeated.content == result.content &&
                          repeated.finish_reason == result.finish_reason,
                      label + " repeats with the same seed and backend");
                check(result.generated_token_ids.size() == requests[c].execution.requested_output_tokens &&
                          result.finish_reason == ninfer::FinishReason::OutputLimit,
                      label + " respects the sampling output budget");
            } else {
                if (result.generated_token_ids != reference[c].generated_token_ids) {
                    ++target_differences;
                    const auto mismatch = std::mismatch(
                        result.generated_token_ids.begin(), result.generated_token_ids.end(),
                        reference[c].generated_token_ids.begin(), reference[c].generated_token_ids.end());
                    std::cerr << "TARGET_DIFFERENCE " << label << " at="
                              << (mismatch.first - result.generated_token_ids.begin())
                              << " plain_tokens=" << reference[c].generated_token_ids.size()
                              << " mtp_tokens=" << result.generated_token_ids.size() << '\n';
                }
                // The independent Op oracles qualify changed execution widths numerically;
                // exact repetition here holds the backend, width and request fixed.
                check(result.finish_reason == reference[c].finish_reason &&
                          result.generated_token_ids.size() <=
                              requests[c].execution.requested_output_tokens,
                      label + " respects the output policy");
                if (result.finish_reason == ninfer::FinishReason::OutputLimit) {
                    check(result.generated_token_ids.size() ==
                              requests[c].execution.requested_output_tokens,
                          label + " consumes exactly its output budget");
                }
                // A structured request decodes a step without drafts while its grammar masks take
                // longer than a verification hides (runtime::kSpeculativeMaskSeconds, wall-clock
                // time), so its widths, and its tokens at a near tie, repeat only on a host whose
                // CPUs other work does not hold.
                const auto repeated = engine.generate(engine.prepare(prompt()), requests[c]);
                check(repeated.generated_token_ids == result.generated_token_ids &&
                          repeated.content == result.content &&
                          repeated.finish_reason == result.finish_reason,
                      label + " repeats in the same backend");
            }
            rounds += result.speculative.rounds;
        }
        check(rounds > 0, "K=" + std::to_string(k) + " actually verifies drafts");
        // Report changed batch widths; enforce each row's own output policy.
        auto a = engine.submit(engine.prepare(prompt()), requests[3]);
        auto b = engine.submit(engine.prepare(prompt()), requests[4]);
        auto c = engine.submit(engine.prepare(prompt()), requests[5]);
        const std::array batch_results{a.wait(), b.wait(), c.wait()};
        const std::array serial_tokens{reference[3].generated_token_ids,
                                      reference[4].generated_token_ids, sampled_reference};
        for (std::size_t row = 0; row < batch_results.size(); ++row) {
            const auto& result = batch_results[row];
            if (result.generated_token_ids != serial_tokens[row]) {
                ++batch_differences;
                std::cout << "BATCH_DIFFERENCE K=" << k << " row=" << row << '\n';
            }
            check(result.generated_token_ids.size() == 48 &&
                      result.finish_reason == ninfer::FinishReason::OutputLimit,
                  "batch row=" + std::to_string(row) + " respects its output budget");
        }
        const auto cancelled = engine.generate(engine.prepare(prompt()), request(), nullptr,
                                 ninfer::CancellationView([] { return true; }));
        check(cancelled.finish_reason == ninfer::FinishReason::Cancelled,
              "cancellation reaches a terminal result");
        CancelAfterTokens observer;
        auto active = request(256);
        auto handle = engine.submit(engine.prepare(prompt()), active,
            ninfer::OutputConsumerMode::Streaming, {.live_timings = true});
        const auto stopped = handle.wait(&observer,
            ninfer::CancellationView([&] { return observer.generated >= 3; }));
        check(stopped.finish_reason == ninfer::FinishReason::Cancelled && observer.generated >= 3,
              "an active decoding request cancels");
        check(engine.generate(engine.prepare(prompt()), requests[1]).generated_token_ids ==
                  reference[1].generated_token_ids, "Engine serves after cancellation");
        for (auto thinking_budget : {1U, 3U, 9U}) {
            auto limited = request(96);
            limited.execution.thinking.budget = thinking_budget;
            if (thinking_budget == 3) {
                limited.execution.post_thinking_sampling = ninfer::SamplingOverrides{
                    .temperature = 0.0F, .seed = 7};
            }
            const auto result = engine.generate(engine.prepare(prompt(true)), limited);
            check(result.thinking.effective_budget == thinking_budget &&
                      result.thinking.model_thinking_tokens <= thinking_budget &&
                      result.thinking.applied && result.thinking.injected_tokens > 0,
                  "K=" + std::to_string(k) + " thinking budget=" +
                      std::to_string(thinking_budget) + " applies its control suffix");
            check(result.generated_token_ids.size() == 96 &&
                      result.finish_reason == ninfer::FinishReason::OutputLimit,
                  "thinking control respects the total output budget");
            if (thinking_budget == 3) {
                check(result.thinking.post_thinking_sampling,
                      "sampling switches after the thinking control suffix");
            }
        }
        std::cout << "MTP K=" << k << " rounds=" << rounds << " failures=" << failures << '\n';
    }
    cache_test(artifact);
    stable_prefill_test(artifact);
    warm_prefix_test(artifact);
    shared_prefix_test(artifact);
    tensor_parallel_test(artifact);
    shared_context_devices_test(artifact);
    admission_failure_test(artifact);
    std::cout << "ENGINE_QUALIFICATION target_differences=" << target_differences
              << " batch_differences=" << batch_differences << " failures=" << failures << '\n';
    return failures ? 1 : 0;
}
} // namespace

NINFER_GUARDED_TEST_MAIN(run_test)
