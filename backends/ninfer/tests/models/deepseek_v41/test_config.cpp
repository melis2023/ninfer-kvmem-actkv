// apply_loop on the loop configs the converter writes for DeepSeek-V4.1-Flash's loop adapters: the
// 1017 release's (sliderforthewin/Looped-DeepSeek-V4.1-Flash, its v41-000060, and r5a-000300 with
// updates in the whole coda) and the 1214 release's two (0xMagnus's and sliderforthewin's
// Looped-DeepSeek-V4.1-Flash-1214). Their visits in run order, the horizon rows and passes they run,
// the run options and the refusals.
#include "models/deepseek_v41/config.h"

#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer::models::deepseek_v41;
using ninfer::LoopDepthOptions;
using ninfer::artifact::Json;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// What apply_loop reads of the release's text config: 40 blocks, compressed caches written by
// blocks 2 to 20, candidate blocks chosen by block 20, index selections from eight blocks.
TextConfig release() {
    TextConfig text;
    text.num_hidden_layers = 40;
    text.o_groups          = 8;
    text.candidate_source  = 20;
    text.kv_source.assign(40, false);
    text.index_source.assign(40, false);
    for (const std::size_t i : {2, 8, 14, 20}) { text.kv_source[i] = true; }
    for (const std::size_t i : {2, 8, 14, 20, 24, 28, 32, 36}) { text.index_source[i] = true; }
    return text;
}

Json targets(bool grouped_output) {
    Json out = {"moe/shared_gate", "moe/shared_down",  "moe/shared_up",    "attention/kv",
                "attention/output_b", "attention/query_a", "attention/query_b"};
    if (grouped_output) { out.push_back("attention/output_a"); }
    return out;
}

Json adapter(int rank, bool grouped_output, int passes, double omega) {
    return {{"architectures", {"DeepseekV41LoopAdapter"}},
            {"core_layers", {24, 36}},
            {"coda_lora_layers", 4},
            {"lora_rank", rank},
            {"lora_alpha", 2.0 * rank},
            {"lora_targets", targets(grouped_output)},
            {"entry_rank", 128},
            {"trained_passes", 3},
            {"max_passes", 8},
            {"passes", passes},
            {"loop_cd", {{"omega", omega}, {"reference", "previous"}}}};
}

Json r5a_1017() { return adapter(16, true, 2, 0.0); }

Json v41_1017() {
    Json out                = r5a_1017();
    out["coda_lora_layers"] = 2;
    return out;
}

Json magnus_1214() {
    Json out       = adapter(24, false, 3, 0.3);
    out["horizon"] = true;
    out["halting"] = {{"min_depth", 1}, {"threshold", 0.5}};
    return out;
}

Json slider_1214() {
    Json out       = adapter(24, false, 2, 0.3);
    out["halting"] = {{"min_depth", 2}, {"threshold", 0.5}};
    return out;
}

LoopConfig looped(const Json& config, const LoopDepthOptions& options = {}) {
    TextConfig text = release();
    apply_loop(text, config, options);
    require(text.loop.has_value(), "the adapter applies");
    return *text.loop;
}

void refuses(Json config, const LoopDepthOptions& options, const std::string& label) {
    bool refused = false;
    try {
        (void)looped(config, options);
    } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
    require(refused, "not refused: " + label);
}

LoopDepthOptions with_passes(std::uint32_t passes) {
    LoopDepthOptions out;
    out.passes = passes;
    return out;
}

LoopDepthOptions with_threshold(float threshold, std::uint32_t passes = 0) {
    LoopDepthOptions out = with_passes(passes);
    out.halt_threshold   = threshold;
    return out;
}

void check_first_version() {
    const LoopConfig loop = looped(r5a_1017());
    require(loop.passes == 2 && loop.cd_omega == 0 && loop.scale() == 2.0F && !loop.horizon &&
                !loop.halting && !loop.halts(),
            "1017: two passes, no LoopCD, horizon or halting head");
    require(loop.visits.size() == 52, "40 blocks and the 12 core blocks again");
    for (std::uint32_t v = 0; v < 52; ++v) {
        const bool again = v >= 36 && v < 48;
        require(loop.visits[v].layer == (v < 36 ? v : v - 12) && loop.visits[v].pass == (again ? 1U : 0U),
                "the core repeats before the coda");
    }
    require(looped(r5a_1017(), with_passes(1)).visits.size() == 40, "one pass runs each block once");
    require(loop.coda(39) && !loop.coda(35), "r5a: updates in blocks 36 to 39");
    const LoopConfig partial = looped(v41_1017(), with_passes(3));
    require(partial.visits.size() == 64 && partial.visits[63].layer == 39 && partial.coda(36) &&
                partial.coda(37) && !partial.coda(38) && !partial.coda(39),
            "v41: the coda runs whole, its last two blocks without updates");
    refuses(r5a_1017(), with_threshold(0.5F), "a threshold without a halting head");
    (void)looped(r5a_1017(), with_threshold(0.0F));
}

void check_second_version() {
    // Rank 24 fits a product: neither adapter updates the grouped output projection.
    const LoopConfig magnus = looped(magnus_1214());
    require(magnus.passes == 3 && magnus.cd_omega == 0.3F && !magnus.cd_reference_first &&
                magnus.visits.size() == 64 && magnus.scale() == 2.0F,
            "0xMagnus's 1214: three passes and LoopCD 0.3 against the pass before");
    require(magnus.horizon && magnus.horizon_rows(0) == 2 && magnus.horizon_rows(1) == 1,
            "horizon rows (1, none left), (1, one left), (2, none left)");
    require(magnus.horizon_row(1) == 1 && magnus.horizon_row(2) == 0, "three passes' rows");
    require(looped(magnus_1214(), with_passes(2)).horizon_row(1) == 0,
            "with two passes entry 1 has none left");
    const LoopConfig deep = looped(magnus_1214(), with_passes(8));
    require(deep.entry_slot(7) == 1 && deep.horizon_row(1) == 1 && deep.horizon_row(2) == 0 &&
                deep.horizon_row(7) == 0,
            "past the trained passes: the last entry, the rows it trained with");
    require(magnus.halting && magnus.halt_min_depth == 1 && magnus.halt_threshold == 0.5F &&
                magnus.halts() && looped(magnus_1214(), with_passes(2)).halts() &&
                !looped(magnus_1214(), with_passes(1)).halts(),
            "its head settles tokens from the first pass on");
    require(!looped(magnus_1214(), with_threshold(0.0F)).halts() &&
                looped(magnus_1214(), with_threshold(0.75F)).halt_threshold == 0.75F,
            "--loop-halt-threshold");

    const LoopConfig slider = looped(slider_1214());
    require(slider.passes == 2 && slider.cd_omega == 0.3F && !slider.horizon && slider.halting &&
                !slider.halts() && looped(slider_1214(), with_passes(3)).halts(),
            "sliderforthewin's 1214: its head settles from the second pass on, which three passes "
            "reach");

    refuses(magnus_1214(), with_passes(9), "more passes than the adapter's eight");
    refuses(magnus_1214(), with_threshold(1.0F), "a threshold of one");
    refuses(magnus_1214(), with_threshold(-0.5F), "a negative threshold");
    LoopDepthOptions leaving;
    leaving.early_exit = true;
    require(looped(magnus_1214(), leaving).halts(), "an early exit beside the head");
    refuses(slider_1214(), leaving, "an early exit with no pass after the head's first");
    refuses(r5a_1017(), leaving, "an early exit without a halting head");
    leaving.halt_threshold = 0.0F;
    refuses(magnus_1214(), leaving, "an early exit with the head off");
    LoopDepthOptions scoped;
    scoped.scope = ninfer::LoopScope::Thinking;
    require(looped(magnus_1214(), scoped).passes > 1, "passes inside the reasoning alone");
    scoped.passes = 1;
    refuses(magnus_1214(), scoped, "a scope for the passes of an adapter that runs one");
    refuses(adapter(24, true, 2, 0.0), {}, "eight grouped updates of rank 24 past 128 rows");
    refuses(adapter(68, false, 2, 0.0), {}, "a query and key/value update past 128 rows");
    refuses(adapter(18, false, 2, 0.0), {}, "a rank off four-row steps");
    const auto edited = [](const std::function<void(Json&)>& edit) {
        Json out = magnus_1214();
        edit(out);
        return out;
    };
    refuses(edited([](Json& c) { c["halting"].erase("min_depth"); }), {},
            "a head without its first pass");
    refuses(edited([](Json& c) { c["halting"]["threshold"] = "0.5"; }), {}, "a threshold in text");
    refuses(edited([](Json& c) { c["horizon"] = 1; }), {}, "a horizon that is no boolean");
    refuses(edited([](Json& c) { c["core_layers"] = {20, 36}; }), {},
            "a core with a block that writes a compressed cache");
    refuses(edited([](Json& c) { c["core_layers"] = {25, 36}; }), {},
            "a core that starts off an index source");
    refuses(edited([](Json& c) { c["unknown"] = 1; }), {}, "an unknown field");
}

} // namespace

int main() {
    try {
        check_first_version();
        check_second_version();
        std::cout << "PASS deepseek_v41 config\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
