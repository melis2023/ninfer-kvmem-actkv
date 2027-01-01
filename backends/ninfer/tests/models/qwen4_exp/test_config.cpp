// parse_text_config on the text config the converter writes for the Qwen3.8-Flash-Next
// checkpoint (tests/fixtures/qwen4_exp/text_config.json, which tests/convert/test_qwen4_exp.py
// holds to tools/convert/qwen4_exp.py), for Qwen4-35B-A3B (that config at its geometry), for a
// Qwen4 MoE without PLE and for dense Qwen4 (tests/fixtures/qwen4, at the 27B's inferred
// geometry), apply_loop on the loop configs the converter writes for
// sliderforthewin/Looped-Qwen3.8-Flash-Next's ckpt_final
// (tests/fixtures/qwen4_exp/loop_config.json) and sliderforthewin/Looped-Qwen4-35B-A3B's ckpt_best
// (loop_config_a3b.json), parse_mtp_config on the MTP blocks', parse_dflash2_config on
// Qwen4-35B-A3B's drafter, and their refusals.
#include "models/qwen4_exp/config.h"

#include <fstream>
#include <functional>
#include <iostream>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer::models::qwen4_exp;
using ninfer::artifact::Json;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

Json fixture(const char* family = "qwen4_exp", const char* name = "text_config.json") {
    std::ifstream file(std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/" + family + "/" + name);
    require(file.good(), "fixture missing");
    return Json::parse(file);
}

// The text config with the loop config `loop` run as `options`.
TextConfig looped(const Json& loop, const ninfer::LoopDepthOptions& options = {}) {
    TextConfig text = parse_text_config(fixture());
    apply_loop(text, loop, options);
    return text;
}

void expect_loop_refusal(const std::function<void(Json&, ninfer::LoopDepthOptions&)>& edit,
                         const std::string& label) {
    Json loop = fixture("qwen4_exp", "loop_config.json");
    ninfer::LoopDepthOptions options;
    edit(loop, options);
    bool refused = false;
    try {
        (void)looped(loop, options);
    } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
    require(refused, "not refused: " + label);
}

// The loop adapter: its two passes' visits in run order, the stored layer each visit leaves in
// the stack, the gate rows a pass reads, the run options and the adapters it refuses.
void check_loop() {
    const Json adapter = fixture("qwen4_exp", "loop_config.json");
    const TextConfig text = looped(adapter);
    require(text.loop.has_value(), "the adapter applies");
    const LoopConfig& loop = *text.loop;
    require(loop.core_begin == 16 && loop.core_end == 32 && loop.coda_end == 40, "core and coda");
    require(loop.passes == 2 && loop.cd_omega == 0 && !loop.cd_reference_first &&
                !loop.entry_rms_match && !loop.delta_rms_match && loop.mixer_layers.size() == 16,
            "the adapter's run: two passes, no LoopCD, reference-RMS entry, raw deltas, 16 mixers");
    require(text.visits() == 64 && loop.visits.size() == 64, "48 layers and 16 core visits again");
    for (std::uint32_t v = 0; v < 32; ++v) {
        require(loop.visits[v].layer == v && loop.visits[v].pass == 0, "pass 0 runs layers 0-31");
    }
    for (std::uint32_t v = 32; v < 48; ++v) {
        require(loop.visits[v].layer == v - 16 && loop.visits[v].pass == 1, "pass 1 repeats 16-31");
    }
    for (std::uint32_t v = 48; v < 64; ++v) {
        require(loop.visits[v].layer == v - 16 && loop.visits[v].pass == 0, "then layers 32-47");
    }
    require(text.last_visit(15) == 15 && text.last_visit(16) == 32 && text.last_visit(31) == 47 &&
                text.last_visit(32) == 48 && text.last_visit(47) == 63,
            "a stored layer's output leaves the stack at its last visit");
    require(loop.first_visit_of(31) == 31 && loop.first_visit_of(40) == 56, "first visits");
    require(loop.splits_core(17) && !loop.splits_core(16) && !loop.splits_core(32),
            "a stage may begin at the core's edges only");
    require(loop.pass_slot(1) == 0 && loop.remaining_slot(1) == 0 && loop.scale(16) == 2.0F,
            "pass 1 of 2 reads gate row 0 twice; alpha / rank = 2");

    ninfer::LoopDepthOptions options;
    options.passes = 8;
    const TextConfig deep = looped(adapter, options);
    require(deep.visits() == 48 + 7 * 16 && deep.loop->pass_slot(7) == 6 &&
                deep.loop->remaining_slot(1) == 6 && deep.loop->cd_omega == 0,
            "eight passes: the last gate row past seven, the artifact's LoopCD weight");
    options.passes   = 3;
    options.cd_omega = 0.25F;
    options.cd_reference = ninfer::LoopCdReference::First;
    const TextConfig contrasted = looped(adapter, options);
    require(contrasted.loop->cd_omega == 0.25F && contrasted.loop->cd_reference_first,
            "--loop-cd-omega and --loop-cd-ref");
    options          = {};
    options.passes   = 1;
    const TextConfig base = looped(adapter, options);
    require(base.visits() == 48 && !base.loop->looping(), "one pass runs each layer once");

    expect_loop_refusal([](Json&, ninfer::LoopDepthOptions& o) { o.passes = 9; },
                        "more passes than the adapter's gate rows");
    expect_loop_refusal(
        [](Json&, ninfer::LoopDepthOptions& o) {
            o.passes   = 1;
            o.cd_omega = 0.1F;
        },
        "LoopCD with one pass");
    expect_loop_refusal(
        [](Json&, ninfer::LoopDepthOptions& o) { o.cd_mode = ninfer::LoopCdMode::Logits; },
        "LoopCD-Logits");
    expect_loop_refusal([](Json& l, ninfer::LoopDepthOptions&) { l["mixer_source"] = "layer_tap"; },
                        "layer-tap mixers");
    expect_loop_refusal([](Json& l, ninfer::LoopDepthOptions&) { l["lora_rank"] = 48; },
                        "four GDN updates past one product's 128 rows");
    expect_loop_refusal([](Json& l, ninfer::LoopDepthOptions&) { l["entry_rank"] = 130; },
                        "a rank off four-row steps");
    expect_loop_refusal(
        [](Json& l, ninfer::LoopDepthOptions&) { l["core_layers"] = Json::array({16, 48}); },
        "a coda past the text model");
    expect_loop_refusal(
        [](Json& l, ninfer::LoopDepthOptions&) { l["mixer_layers"] = Json::array({17, 16}); },
        "mixers out of order");
    expect_loop_refusal([](Json& l, ninfer::LoopDepthOptions&) { l["gate_slots"] = 6; },
                        "gate rows other than max_passes - 1");
    expect_loop_refusal(
        [](Json& l, ninfer::LoopDepthOptions&) {
            l["architectures"] = Json::array({"LoopedQwen3_5Adapter"});
        },
        "another adapter architecture");
    expect_loop_refusal([](Json& l, ninfer::LoopDepthOptions&) { l["unknown"] = 1; },
                        "an unknown loop field");
    expect_loop_refusal([](Json& l, ninfer::LoopDepthOptions&) { l["delta_scale"] = "tanh"; },
                        "an unknown delta scale");
    Json raw           = adapter;
    raw["delta_scale"] = "raw";
    require(!looped(raw).loop->delta_rms_match, "a named raw delta scale");
    // Edge0's latent experts take none.
    Json latent          = fixture();
    latent["latent_moe"] = {{"width", 1792}, {"groups", 8}, {"expert_scales", true},
                            {"column_scale", false}};
    TextConfig edge0 = parse_text_config(latent);
    bool refused     = false;
    try {
        apply_loop(edge0, adapter, {});
    } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
    require(refused, "not refused: a loop adapter on latent experts");
    // Dense Qwen4 has no router or shared expert for the adapter's updates.
    TextConfig dense = parse_text_config(fixture("qwen4"));
    refused          = false;
    try {
        apply_loop(dense, adapter, {});
    } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
    require(refused, "not refused: a loop adapter on dense Qwen4");
}

void expect_refusal(const std::function<void(Json&)>& edit, const std::string& label,
                    const char* family = "qwen4_exp") {
    Json config = fixture(family);
    edit(config);
    bool refused = false;
    try {
        (void)parse_text_config(config);
    } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
    require(refused, "not refused: " + label);
}

// The PLE and n-gram fields of the Flash-Next fixture, which come together.
constexpr const char* kPleFields[] = {"ple_embed_dim",         "ple_conv_kernel_size",
                                      "ngram_size",            "heads_per_ngram",
                                      "ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by",
                                      "ngram_seed"};

// Dense Qwen4: a SwiGLU MLP in every block, hidden 2560 or 5120 with its hyper-connection rank
// hidden / 8, two or four KV heads, no PLE (transformers' Qwen4 has none), and the MTP block's
// MLP.
int dense() {
    const TextConfig config = parse_text_config(fixture("qwen4"));
    require(config.dense() && config.ffn == FfnKind::Dense, "dense Qwen4");
    require(config.hidden_size == 5120 && config.hc_lowrank == 640 &&
                config.num_key_value_heads == 4 && config.intermediate_size == 14336,
            "the dense geometry");
    require(config.num_hidden_layers == 64 && config.num_experts == 0, "64 blocks, no experts");
    require(config.ple_layers.empty() && config.ngram_heads() == 0, "no PLE");
    require(!config.gdn_gate_silu, "the fixture's Gated DeltaNet gate is a sigmoid");
    Json narrow = fixture("qwen4");
    narrow["hidden_size"] = 2560;
    narrow["hc_lowrank"] = 320;
    narrow["num_key_value_heads"] = 2;
    require(parse_text_config(narrow).hidden_size == 2560, "the dense model at hidden 2560");

    // No PLE block or field.
    const Json moe = fixture();
    expect_refusal(
        [&](Json& c) {
            for (const char* field : kPleFields) { c[field] = moe.at(field); }
        },
        "PLE fields on dense Qwen4", "qwen4");
    expect_refusal([](Json& c) { c["ple_layers"] = Json::array({1}); },
                   "a PLE block on dense Qwen4", "qwen4");
    Json silu             = fixture("qwen4");
    silu["gdn_gate_silu"] = true;
    require(parse_text_config(silu).gdn_gate_silu, "a SiLU Gated DeltaNet gate");
    expect_refusal([](Json& c) { c["gdn_gate_silu"] = 1; }, "gdn_gate_silu must be boolean",
                   "qwen4");

    expect_refusal([](Json& c) { c["intermediate_size"] = 14337; },
                   "an MLP off 256-value blocks", "qwen4");
    expect_refusal([](Json& c) { c.erase("intermediate_size"); }, "a missing MLP width", "qwen4");
    expect_refusal([](Json& c) { c["hidden_size"] = 4096; c["hc_lowrank"] = 512; },
                   "another hidden width", "qwen4");
    expect_refusal([](Json& c) { c["hc_lowrank"] = 320; }, "another hyper-connection rank", "qwen4");
    expect_refusal([](Json& c) { c["num_key_value_heads"] = 3; }, "three KV heads", "qwen4");
    expect_refusal([](Json& c) { c["num_experts"] = 512; }, "an MoE field", "qwen4");
    expect_refusal([](Json& c) { c["expert_output_scales"] = false; }, "an expert flag", "qwen4");
    expect_refusal([](Json& c) { c["model_type"] = "qwen4_exp_text"; },
                   "the MoE model type", "qwen4");

    const Json mtp = {{"architectures", Json::array({"Qwen4MTP"})},
                      {"rope_theta", 10000000.0},
                      {"intermediate_size", 14336}};
    require(parse_mtp_config(mtp, config).intermediate_size == 14336, "the dense MTP block");
    for (const auto& [edit, label] :
         std::vector<std::pair<std::function<void(Json&)>, std::string>>{
             {[](Json& c) { c["num_experts"] = 512; }, "an MTP MoE"},
             {[](Json& c) { c["intermediate_size"] = 100; }, "an MTP MLP off 256-value blocks"},
             {[](Json& c) { c["architectures"] = Json::array({"Qwen4ExpMTP"}); },
              "the MoE MTP architecture"},
         }) {
        Json c = mtp;
        edit(c);
        bool refused = false;
        try {
            (void)parse_mtp_config(c, config);
        } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
        require(refused, "not refused: " + label);
    }
    return 0;
}

// Qwen4-35B-A3B's text config (the fields its checkpoint's config.json gives, docs/qwen4-35b-a3b.md):
// hidden 2048, 16 query heads, 32 Gated DeltaNet value heads, 256 experts of 512, eight a token, a
// PLE embedding of 2048 (16 n-gram heads of 128) and a native context of 1,048,576 positions.
Json a3b_fixture() {
    Json c = fixture();
    c["hidden_size"] = 2048;
    c["hc_lowrank"] = 256;
    c["num_attention_heads"] = 16;
    c["linear_num_value_heads"] = 32;
    c["num_experts"] = 256;
    c["num_experts_per_tok"] = 8;
    c["moe_intermediate_size"] = 512;
    c["shared_expert_intermediate_size"] = 512;
    c["ple_embed_dim"] = 2048;
    c["max_position_embeddings"] = 1048576;
    return c;
}

// RadixArk's Qwen4-35B-A3B drafter as the converter writes its config (five causal sliding-window
// layers of 16 query and 2 KV heads, five taps), with the feature it reads at its taps.
Json a3b_drafter() {
    return {
        {"architectures", Json::array({"DFlash2DraftModel"})},
        {"model_type", "qwen3"},
        {"intermediate_size", 6144},
        {"num_attention_heads", 16},
        {"num_key_value_heads", 2},
        {"head_dim", 128},
        {"num_hidden_layers", 5},
        {"max_position_embeddings", 1048576},
        {"rms_norm_eps", 1e-6},
        {"rope_parameters", {{"rope_theta", 10000000.0}}},
        {"layer_types", Json::array({"sliding_attention", "sliding_attention", "sliding_attention",
                                     "sliding_attention", "sliding_attention"})},
        {"sliding_window", 2048},
        {"dflash_config",
         {{"target_layer_ids", Json::array({19, 23, 27, 31, 35})},
          {"mask_token_id", 248077},
          {"causal", true},
          {"target_feature", "attention_read"},
          {"conv_kernel_size", 2},
          {"conv_group_size", 16},
          {"selector_rank", 256},
          {"selector_top_k", 16}}}};
}

void check_drafter(const TextConfig& text) {
    using Feature = ninfer::models::qwen3_5::DFlash2Config::Feature;
    Json drafter  = a3b_drafter();
    require(parse_dflash2_config(drafter, text).dflash2->feature == Feature::AttentionRead,
            "the drafter reads the next layer's attention input");
    drafter["dflash_config"].erase("target_feature");
    require(parse_dflash2_config(drafter, text).dflash2->feature == Feature::StreamMean,
            "a drafter without a feature reads the mean of the streams");
    for (const Json& feature : {Json("final"), Json(1), Json(true)}) {
        drafter["dflash_config"]["target_feature"] = feature;
        bool refused                               = false;
        try {
            (void)parse_dflash2_config(drafter, text);
        } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
        require(refused, "not refused: the drafter feature " + feature.dump());
    }
}

// Looped Qwen4-35B-A3B's adapter over the model's 40 layers: three passes over layers 12-27 with
// four mixers, matched deltas, LoopCD per stream against the first pass (off by default), and no
// low-rank updates (the release's are zero and the converter stores none).
void check_a3b_loop() {
    Json text                 = a3b_fixture();
    text["num_hidden_layers"] = 40;
    text["layer_types"].erase(text["layer_types"].begin() + 40, text["layer_types"].end());
    const Json adapter = fixture("qwen4_exp", "loop_config_a3b.json");
    const auto run     = [&](const ninfer::LoopDepthOptions& options) {
        TextConfig config = parse_text_config(text);
        apply_loop(config, adapter, options);
        return config;
    };
    const TextConfig config = run({});
    const LoopConfig& loop  = *config.loop;
    require(loop.core_begin == 12 && loop.core_end == 28 && loop.coda_end == 36 &&
                loop.passes == 3 && config.visits() == 40 + 2 * 16,
            "the A3B adapter's core, coda and three passes");
    require(loop.delta_rms_match && loop.entry_rms_match && loop.cd_per_stream &&
                loop.cd_reference_first && loop.cd_rms_match && loop.cd_omega == 0,
            "matched deltas, an RMS-matched entry, LoopCD per stream against the first pass, off");
    require(loop.mixer_layers == std::vector<std::uint32_t>{15, 19, 23, 27} &&
                loop.mixer_rank == 128 && loop.entry_rank == 128,
            "four mixers of rank 128");
    require(loop.lora_rank == 0 && loop.coda_lora_rank == 0 && loop.router_rank == 0 &&
                loop.coda_router_rank == 0,
            "no low-rank updates");
    // Trained for three passes: the gate rows clamp at row 1.
    require(loop.pass_slot(1) == 0 && loop.pass_slot(2) == 1 && loop.remaining_slot(1) == 1 &&
                loop.remaining_slot(2) == 0,
            "three passes' gate rows");
    ninfer::LoopDepthOptions options;
    options.passes   = 2;
    options.cd_omega = 0.15F;
    const TextConfig two = run(options);
    require(two.visits() == 40 + 16 && two.loop->cd_omega == 0.15F &&
                two.loop->remaining_slot(1) == 0,
            "two passes with --loop-cd-omega");
}

int a3b() {
    const TextConfig config = parse_text_config(a3b_fixture());
    check_drafter(config);
    check_a3b_loop();
    require(config.hidden_size == 2048 && config.num_experts == 256 &&
                config.num_experts_per_tok == 8 && config.ngram_heads() == 16 &&
                config.ngram_width() == 128 && config.max_position_embeddings == 1048576,
            "the Qwen4-35B-A3B geometry");
    for (const auto& [edit, label] :
         std::vector<std::pair<std::function<void(Json&)>, std::string>>{
             {[](Json& c) { c["ple_embed_dim"] = 2560; }, "Flash-Next's PLE width at hidden 2048"},
             {[](Json& c) { c["hc_lowrank"] = 320; }, "Flash-Next's hyper-connection rank"},
             {[](Json& c) { c["num_experts_per_tok"] = 10; }, "ten experts a token"},
             {[](Json& c) { c["moe_intermediate_size"] = 640; }, "Flash-Next's expert width"},
         }) {
        Json c = a3b_fixture();
        edit(c);
        bool refused = false;
        try {
            (void)parse_text_config(c);
        } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
        require(refused, "not refused: " + label);
    }
    return 0;
}

int run() {
    const TextConfig config = parse_text_config(fixture());
    require(config.num_hidden_layers == 48 && config.layer_types.size() == 48, "48 blocks");
    std::size_t attention = 0;
    for (std::size_t i = 0; i < config.layer_types.size(); ++i) {
        const bool qsa = config.layer_types[i] == MixerKind::SparseAttention;
        require(qsa == (i % 4 == 3), "QSA every fourth block");
        attention += qsa;
    }
    require(attention == 12, "12 QSA blocks");
    require(config.ple_layers == std::vector<std::uint32_t>{1}, "PLE before block 1");
    require(config.eos_token_id == 248044 && !config.tie_word_embeddings, "EOS, untied head");
    require(config.indexer_block_budget() == 512, "512 selected blocks");
    require(config.ngram_heads() == 16, "16 n-gram heads");
    const NgramHashConstants constants = derive_ngram_hash_constants(config.ngram);
    require(constants.rows == 320001536ULL, "n-gram table rows");
    require(!config.fp32_direct && config.norm_unit_offset && !config.hc_prefill_inject &&
                config.gdn_a_is_log && !config.expert_output_scales && !config.expert_rotation,
            "existing artifacts retain their weight conventions");
    Json basalt                 = fixture();
    basalt["fp32_direct"]       = true;
    basalt["norm_unit_offset"]  = false;
    basalt["hc_prefill_inject"] = true;
    basalt["gdn_a_is_log"]      = false;
    basalt["expert_output_scales"] = true;
    const auto preserved        = parse_text_config(basalt);
    require(preserved.fp32_direct && !preserved.norm_unit_offset && preserved.hc_prefill_inject &&
                !preserved.gdn_a_is_log && preserved.expert_output_scales,
            "Basalt's stored weight conventions parse");
    require(!config.gdn_gate_silu, "Flash-Next gates Gated DeltaNet with a sigmoid");
    for (const char* field :
         {"fp32_direct", "norm_unit_offset", "hc_prefill_inject", "gdn_a_is_log", "gdn_gate_silu",
          "expert_output_scales", "expert_rotation", "shared_expert_rotation"}) {
        expect_refusal([&](Json& c) { c[field] = 1; }, std::string(field) + " must be boolean");
    }

    Json rotated               = fixture();
    rotated["expert_rotation"] = true;
    const auto rotated_experts = parse_text_config(rotated);
    require(rotated_experts.expert_rotation && rotated_experts.expert_rotation_block == 128 &&
                !rotated_experts.shared_expert_rotation,
            "rotated routed experts parse");
    rotated["shared_expert_rotation"] = true;
    require(parse_text_config(rotated).shared_expert_rotation, "a rotated shared expert parses");
    expect_refusal([](Json& c) { c["expert_rotation_block"] = 512; },
                   "a rotation block without a rotation");
    expect_refusal([](Json& c) { c["shared_expert_rotation"] = true; },
                   "a rotated shared expert without a rotation");
    for (const int block : {64, 512, 1024}) {
        // 512 does not divide this model's 640 middle values.
        expect_refusal(
            [&](Json& c) {
                c["expert_rotation"]       = true;
                c["expert_rotation_block"] = block;
            },
            "a rotation block of " + std::to_string(block));
    }
    rotated                           = a3b_fixture();
    rotated["expert_rotation"]        = true;
    rotated["shared_expert_rotation"] = true;
    rotated["expert_rotation_block"]  = 512;
    require(parse_text_config(rotated).expert_rotation_block == 512, "blocks of 512 parse");
    rotated["shared_expert_intermediate_size"] = 1024;
    bool refused                               = false;
    try {
        (void)parse_text_config(rotated);
    } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
    require(refused, "a wider rotated shared expert is refused");
    expect_refusal(
        [](Json& c) {
            c["expert_rotation"]      = true;
            c["expert_output_scales"] = true;
        },
        "rotated experts with multipliers");

    // A 3..5 source slice starts at a QSA block and contains no PLE. Local layer numbers
    // describe this stack; they do not imply the full checkpoint's every-fourth phase.
    Json slice = fixture();
    slice["num_hidden_layers"] = 2;
    slice["layer_types"] = Json::array({"full_attention", "linear_attention"});
    slice["ple_layers"] = Json::array();
    const auto sliced = parse_text_config(slice);
    require(sliced.num_hidden_layers == 2 && sliced.ple_layers.empty() &&
                sliced.layer_types.front() == MixerKind::SparseAttention,
            "non-prefix layer slice without PLE");
    slice["layer_types"] = Json::array({"linear_attention", "linear_attention"});
    slice["ple_layers"] = Json::array({0});
    require(parse_text_config(slice).ple_layers == std::vector<std::uint32_t>{0},
            "slice retains PLE at local block zero");

    // Agnes-3.1-Pro: 56 blocks, its rotation scaled by YaRN at factor 4 over the native window.
    require(config.yarn_factor == 1.0F, "a checkpoint without scaling");
    Json pro                 = fixture();
    pro["num_hidden_layers"] = 56;
    for (int i = 48; i < 56; ++i) {
        pro["layer_types"].push_back(i % 4 == 3 ? "full_attention" : "linear_attention");
    }
    pro["rope_parameters"]["yarn_factor"] = 4.0;
    const auto scaled                     = parse_text_config(pro);
    require(scaled.yarn_factor == 4.0F && scaled.num_hidden_layers == 56 &&
                scaled.max_position_embeddings == config.max_position_embeddings,
            "a checkpoint's own YaRN");

    // A Qwen4 MoE without PLE (transformers' empty ple_layer_ids): no PLE or n-gram field.
    Json plain          = fixture();
    plain["ple_layers"] = Json::array();
    for (const char* field : kPleFields) { plain.erase(field); }
    const auto no_ple = parse_text_config(plain);
    require(no_ple.ple_layers.empty() && no_ple.ngram_heads() == 0, "an MoE without PLE");
    expect_refusal([](Json& c) { c.erase("ngram_seed"); }, "part of the PLE fields");
    expect_refusal(
        [](Json& c) {
            for (const char* field : kPleFields) { c.erase(field); }
        },
        "PLE blocks without their fields");

    expect_refusal([](Json& c) { c["hidden_size"] = 2048; }, "another hidden width");
    // An expert-pruned release keeps 256 of the 512 experts; fewer than the ten a token selects,
    // or more than 512, are refused.
    Json pruned           = fixture();
    pruned["num_experts"] = 256;
    require(parse_text_config(pruned).num_experts == 256, "an expert-pruned release parses");
    expect_refusal([](Json& c) { c["num_experts"] = 9; }, "fewer experts than a token selects");
    expect_refusal([](Json& c) { c["num_experts"] = 1024; }, "more experts than implemented");
    expect_refusal([](Json& c) { c["ple_layers"] = Json::array({3}); }, "PLE on a QSA block");
    expect_refusal([](Json& c) { c.erase("hc_lowrank"); }, "a missing field");
    expect_refusal([](Json& c) { c["architectures"] = Json::array({"Qwen3_5ForCausalLM"}); },
                   "another architecture");
    expect_refusal([](Json& c) { c["eos_token_id"] = 248320; }, "EOS past the vocabulary");
    expect_refusal([](Json& c) { c["rope_parameters"]["mrope_section"] = Json::array({11, 11, 11}); },
                   "MRoPE sections past the rotary width");
    expect_refusal([](Json& c) { c["rope_parameters"]["yarn_factor"] = 0.0; },
                   "a YaRN factor of 0");

    // Edge0's latent MoE (tools/convert/qwen4_exp.py latent_moe_config): absent for Flash-Next's
    // own experts; widths in whole 256-value steps, one to sixteen groups, both flags boolean.
    require(!config.latent_moe, "Flash-Next's experts are not latent");
    Json latent          = fixture();
    latent["latent_moe"] = {{"width", 1792}, {"groups", 8}, {"expert_scales", true},
                            {"column_scale", false}};
    const auto edge0 = parse_text_config(latent);
    expect_refusal(
        [&](Json& c) {
            c["latent_moe"]           = latent["latent_moe"];
            c["expert_output_scales"] = true;
        },
        "ordinary expert scales on a latent MoE");
    expect_refusal(
        [&](Json& c) {
            c["latent_moe"]      = latent["latent_moe"];
            c["expert_rotation"] = true;
        },
        "rotated experts on a latent MoE");
    require(edge0.latent_moe && edge0.latent_moe->width == 1792 && edge0.latent_moe->groups == 8 &&
                edge0.latent_moe->expert_scales && !edge0.latent_moe->column_scale,
            "Edge0's latent MoE parses");
    const auto refuses_latent = [&](const std::function<void(Json&)>& edit, const std::string& label) {
        expect_refusal(
            [&](Json& c) {
                c["latent_moe"] = latent["latent_moe"];
                edit(c["latent_moe"]);
            },
            label);
    };
    refuses_latent([](Json& l) { l["width"] = 1800; }, "a latent width off 256-value steps");
    refuses_latent([](Json& l) { l["width"] = 0; }, "a zero latent width");
    refuses_latent([](Json& l) { l["groups"] = 0; }, "no groups");
    refuses_latent([](Json& l) { l["groups"] = 17; }, "more groups than implemented");
    refuses_latent([](Json& l) { l["expert_scales"] = 1; }, "a non-boolean flag");
    refuses_latent([](Json& l) { l.erase("column_scale"); }, "a missing latent field");
    refuses_latent([](Json& l) { l["rank"] = 4; }, "an unknown latent field");

    // The MTP block: the full model's 512 experts beside an expert-pruned text model, the text
    // model's theta, and nothing else.
    const Json mtp         = {{"architectures", Json::array({"Qwen4ExpMTP"})},
                              {"rope_theta", 10000000.0},
                              {"num_experts", 512}};
    const TextConfig coder = parse_text_config(pruned);
    require(parse_mtp_config(mtp, coder).num_experts == 512, "the MTP block keeps its experts");
    const auto refuses_mtp = [&](const std::function<void(Json&)>& edit, const std::string& label) {
        Json c = mtp;
        edit(c);
        bool refused = false;
        try {
            (void)parse_mtp_config(c, config);
        } catch (const ninfer::artifact::ArtifactError&) { refused = true; }
        require(refused, "not refused: " + label);
    };
    refuses_mtp([](Json& c) { c["rope_theta"] = 1000000.0; }, "another MTP theta");
    refuses_mtp([](Json& c) { c["num_experts"] = 9; }, "an MTP block with too few experts");
    refuses_mtp([](Json& c) { c["architectures"] = Json::array({"Qwen3_5MTP"}); },
                "another MTP architecture");
    refuses_mtp([](Json& c) { c["hidden"] = 1; }, "an unknown MTP field");
    expect_refusal([](Json& c) { c["hidden_size"] = 5120; c["hc_lowrank"] = 640; },
                   "Flash-Next at the dense model's width");
    check_loop();
    return a3b() + dense();
}

} // namespace

int main() {
    try {
        const int result = run();
        std::cout << "PASS qwen4_exp config\n";
        return result;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
