#include "artifact/binder.h"
#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "artifact/materializer.h"
#include "core/host_memory.h"
#include "core/mapped_host_copy.h"
#include "core/qtype.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/load/bindings.h"

#include <algorithm>
#include <array>
#include <iostream>

namespace {

using namespace ninfer;
using namespace ninfer::models;
namespace qwen = ninfer::models::qwen3_5;
using namespace ninfer::test::artifact_fixture;

Json added_token(int id, const std::string& content) {
    return {{"id", id},        {"content", content}, {"special", true},    {"single_word", false},
            {"lstrip", false}, {"rstrip", false},    {"normalized", false}};
}

struct ModelFixture {
    Fixture file;

    void tensor(const std::string& id, std::vector<std::uint64_t> shape, QType format = QType::BF16,
                QuantLayout layout = QuantLayout::Contiguous) {
        const auto geometry = weight_geometry(format, layout, shape);
        const auto offset   = (file.payload.size() + 255) / 256 * 256;
        file.payload.resize(offset + geometry.bytes);
        if (format == QType::NVFP4) {
            put_word(file.payload, offset + geometry.divisor_offset, 0x3f800000, 4);
        }
        file.root["objects"].push_back({{"id", id},
                                        {"kind", "tensor"},
                                        {"shape", shape},
                                        {"format", artifact::format_name(format)},
                                        {"layout", artifact::layout_name(layout)},
                                        {"offset", offset},
                                        {"bytes", geometry.bytes}});
        cover_payload();
    }

    void resource(const std::string& role, const std::string& bytes) {
        const auto offset = file.payload.size();
        for (const auto byte : bytes) { file.payload.push_back(std::byte(byte)); }
        file.root["objects"].push_back({{"id", role},
                                        {"kind", "resource"},
                                        {"encoding", "raw_bytes_v1"},
                                        {"offset", offset},
                                        {"bytes", bytes.size()}});
        file.root["components"]["text"]["resources"][role] = role;
        cover_payload();
    }

    // The entry file holds the whole payload, so an object added after construction stays in it.
    void cover_payload() {
        file.root["files"] =
            Json::array({{{"path", nullptr}, {"payload_bytes", file.payload.size()}}});
    }

    void use(const std::string& name, const std::string& input, std::optional<int> divisor = {}) {
        Json value{{"parameter", name}, {"input", input}, {"activation_policy", "AllowA4"}};
        if (divisor) {
            value["auxiliaries"] = {
                {"activation_input_divisor",
                 {{"parts", Json::array({{{"object", "calibration"},
                                          {"range", {*divisor, *divisor + 1}}}})}}}};
        }
        file.root["uses"].push_back(value);
    }

    void parameter(const std::string& name, std::vector<std::uint64_t> shape,
                   const std::string& input = {}) {
        tensor(name, shape);
        file.root["bindings"][name] = {{"object", name}};
        if (!input.empty()) { use(name, input); }
    }

    // A reversed input gather of `width` columns on the Use `name`@`input`.
    void gather(const std::string& name, const std::string& input, std::uint64_t width) {
        tensor("gather", {width}, QType::INT32);
        const auto offset = file.root["objects"].back()["offset"].get<std::size_t>();
        for (std::uint64_t column = 0; column < width; ++column) {
            put_word(file.payload, offset + 4 * column, width - 1 - column, 4);
        }
        for (auto& use : file.root["uses"]) {
            if (use["parameter"] == name && use["input"] == input) {
                use["auxiliaries"]["input_columns"] = {{"object", "gather"}};
            }
        }
    }

    explicit ModelFixture(std::uint64_t intermediate = 24, QType down = QType::Q6_G64_FP16,
                          QuantLayout down_layout = QuantLayout::RowSplit) {
        file.payload.clear();
        file.root = {{"components",
                      {{"text",
                        {{"config",
                          {{"architectures", {"Qwen3_5ForCausalLM"}},
                           {"model_type", "qwen3_5_text"},
                           {"hidden_size", 128},
                           {"vocab_size", 272},
                           {"num_hidden_layers", 1},
                           {"max_position_embeddings", 128},
                           {"tie_word_embeddings", true},
                           {"rms_norm_eps", 1e-6},
                           {"layer_types", {"full_attention"}},
                           {"num_attention_heads", 2},
                           {"num_key_value_heads", 1},
                           {"head_dim", 8},
                           {"intermediate_size", intermediate},
                           {"rope_parameters",
                            {{"rope_theta", 10000},
                             {"partial_rotary_factor", 0.5},
                             {"mrope_section", {1, 1, 0}}}}}}}}}},
                     {"objects", Json::array()},
                     {"bindings", Json::object()},
                     {"uses", Json::array()},
                     {"metadata", {{"name", "a-user-trained-model"}}}};
        tensor("embedding-storage", {272, 128});
        file.root["bindings"]["text/token_embedding"] = {{"object", "embedding-storage"}};
        file.root["bindings"]["text/output_head"]     = {{"object", "embedding-storage"}};
        use("text/output_head", "text/final_hidden");
        parameter("text/final_norm", {128});
        const std::string p = "text/layers/0/";
        parameter(p + "input_norm", {128});
        parameter(p + "post_attention_norm", {128});
        tensor("mixer-storage", {128, 128}, QType::NVFP4, QuantLayout::BlockScaleK16M128x4);
        tensor("calibration", {2}, QType::FP32);
        const auto calibration = file.root["objects"].back()["offset"].get<std::size_t>();
        put_word(file.payload, calibration, 0x40000000, 4);
        put_word(file.payload, calibration + 4, 0x40400000, 4);
        const std::array roles = {"query", "key", "gate", "value"};
        const std::array rows  = {0, 16, 24, 40, 48};
        for (std::size_t i = 0; i < roles.size(); ++i) {
            const auto name             = p + "attention/" + roles[i];
            file.root["bindings"][name] = {
                {"parts", Json::array({{{"object", "mixer-storage"},
                                        {"range", {rows[i] * 128, rows[i + 1] * 128}}}})}};
            use(name, p + "mixer_input", i < 2 ? 0 : 1);
        }
        parameter(p + "attention/query_norm", {8});
        parameter(p + "attention/key_norm", {8});
        parameter(p + "attention/output", {128, 16}, p + "attention/gated_output");
        parameter(p + "mlp/gate", {intermediate, 128}, p + "ffn_input");
        parameter(p + "mlp/up", {intermediate, 128}, p + "ffn_input");
        tensor("down-storage", {128, intermediate}, down, down_layout);
        file.root["bindings"][p + "mlp/down"] = {{"object", "down-storage"}};
        use(p + "mlp/down", p + "mlp/product");

        Json vocab    = Json::object();
        unsigned next = 256;
        for (unsigned byte = 0; byte < 256; ++byte) {
            const bool visible =
                (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
            const unsigned cp = visible ? byte : next++;
            std::string token;
            if (cp < 128) {
                token.push_back(static_cast<char>(cp));
            } else {
                token.push_back(static_cast<char>(0xc0 | (cp >> 6)));
                token.push_back(static_cast<char>(0x80 | (cp & 63)));
            }
            vocab[token] = byte;
        }
        Json added                = Json::array();
        Json decoder              = Json::object();
        const std::array specials = {"<|endoftext|>",  "<|im_start|>",  "<|im_end|>",
                                     "<think>",        "</think>",      "<|vision_start|>",
                                     "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"};
        for (std::size_t i = 0; i < specials.size(); ++i) {
            const auto token = added_token(static_cast<int>(256 + i), specials[i]);
            if (i < 8) { added.push_back(token); }
            decoder[std::to_string(256 + i)] = token;
        }
        resource("tokenizer.json",
                 Json{{"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", Json::array()}}},
                      {"added_tokens", added}}
                     .dump());
        resource("tokenizer_config.json", Json{{"added_tokens_decoder", decoder}}.dump());
        resource("generation_config.json", Json{{"eos_token_id", {256, 258}}}.dump());
        resource("chat_template.jinja", "a user-provided template, preserved as data");
    }
};

void logical_data_and_instances() {
    ModelFixture fixture;
    fixture.file.root["components"]["vision"] = {{"config", Json::object()}, {"target", "text"}};
    fixture.file.root["components"]["text"]["config"]["rope_parameters"]["partial_rotary_factor"] =
        0.4999999999;
    fixture.file.write();
    artifact::Reader reader(fixture.file.entry);
    auto plan = qwen::plan_load(reader);
    require(plan.config().text.rope_parameters->partial_rotary_factor == 0.5F &&
                plan.config().text.rope_parameters->rotary_dim == 4,
            "rotary width was derived before normalizing the PositiveF32 config value");
    require(plan.config().text.architecture == Architecture::Qwen3_5 &&
                plan.config().text.hidden_size == 128,
            "binding chose a checkpoint-specific geometry");
    require(plan.resources().public_token_count == 265 &&
                plan.resources().tokenizer->encode("<|video_pad|>") == std::vector<int>{264},
            "tokenizer_config added tokens were not included in the public domain");
    const auto& attention = std::get<qwen::AttentionWeights>(plan.weights().text.layers[0].mixer);
    const auto& query     = plan.parameter(attention.query);
    const auto& gate      = plan.parameter(attention.gate);
    require(query.binding.parts[0].object == gate.binding.parts[0].object &&
                query.binding.parts[0].begin == 0 && gate.binding.parts[0].begin == 24 * 128,
            "Q/gate logical row correspondence changed");
    require(plan.uses(attention.query)[0].activation_input_divisor == 2.0F &&
                plan.uses(attention.gate)[0].activation_input_divisor == 3.0F,
            "shared-parent Uses contaminated one another");
    require(plan.parameter(plan.weights().text.token_embedding).binding.parts[0].object ==
                plan.parameter(plan.weights().text.output_head).binding.parts[0].object,
            "explicit shared embedding/head did not bind the same parent");
    // A stored A4 permission stays only for a weight whose rank runs the 120a code; elsewhere the
    // weight takes its A16 route.
    const auto query_policy = [](const qwen::LoadPlan& loaded) {
        const auto& mixer = std::get<qwen::AttentionWeights>(loaded.weights().text.layers[0].mixer);
        return loaded.uses(mixer.query)[0].policy;
    };
    require(query_policy(qwen::plan_load(reader, {}, {}, {ops::DeviceTier::Ampere})) ==
                ops::LinearPolicy::A16Only,
            "a rank without the 120a code kept an A4 permission");
    require(query_policy(qwen::plan_load(reader, {}, {}, {ops::DeviceTier::Blackwell})) ==
                (ops::kBuildBlackwell ? ops::LinearPolicy::AllowA4 : ops::LinearPolicy::A16Only),
            "a rank running the 120a code lost an A4 permission");
    const auto capacity = plan.materialization().device_capacity(0);
    require(!plan.weights().vision && plan.resources().preprocessor_config_json.empty(),
            "unused Vision was required");
    rejects([&] { (void)qwen::plan_load(reader, {.vision = true}); },
            "incomplete selected Vision was accepted");
    rejects([&] { (void)qwen::plan_load(reader, {.speculative = SpeculativeBackend::Mtp}); },
            "absent MTP was accepted");

    fixture.file.root["metadata"]["name"] = "another-training-run-and-recipe";
    fixture.file.root["components"]["text"]["config"]["num_hidden_layers"] = 2;
    fixture.file.root["components"]["text"]["config"]["layer_types"]       = {"full_attention",
                                                                              "full_attention"};
    const auto original_bindings = fixture.file.root["bindings"];
    for (const auto& [name, binding] : original_bindings.items()) {
        if (name.starts_with("text/layers/0/")) {
            auto second = name;
            second.replace(12, 1, "1");
            fixture.file.root["bindings"][second] = binding;
        }
    }
    const auto original_uses = fixture.file.root["uses"];
    for (auto use : original_uses) {
        auto parameter = use["parameter"].get<std::string>();
        if (parameter.starts_with("text/layers/0/")) {
            auto input = use["input"].get<std::string>();
            parameter.replace(12, 1, "1");
            input.replace(12, 1, "1");
            use["parameter"] = parameter;
            use["input"]     = input;
            fixture.file.root["uses"].push_back(use);
        }
    }
    fixture.file.write();
    artifact::Reader changed(fixture.file.entry);
    auto expanded = qwen::plan_load(changed);
    require(expanded.weights().text.layers.size() == 2 &&
                expanded.config().text.compact_layer_indices == std::vector<std::uint32_t>{0, 1},
            "config did not drive layer geometry and compact indices");
    require(expanded.materialization().device_capacity(0) == capacity,
            "cross-layer sharing duplicated parent storage");

    // --devices: each stage owns whole layers. The two layers of this fixture share every parent
    // object, so putting them on different stages cannot be satisfied and must be refused rather
    // than left living on one of the two devices.
    rejects<artifact::ArtifactError>(
        [&] { (void)qwen::plan_load(changed, {.ranks = 2}); },
        "layers that share parent storage were split across stages");
    rejects<std::invalid_argument>(
        [&] { (void)qwen::plan_load(changed, {.ranks = 5}); },
        "a split with more devices than layers was accepted");
    rejects<std::invalid_argument>(
        [&] { (void)qwen::plan_load(changed, {.ranks = 2, .stage_layers = {1}}); },
        "--stage-layers with the wrong number of counts was accepted");
    rejects<std::invalid_argument>(
        [&] { (void)qwen::plan_load(changed, {.ranks = 2, .stage_layers = {2, 1}}); },
        "--stage-layers that overshoot the model were accepted");
    rejects<std::invalid_argument>(
        [&] { (void)qwen::plan_load(changed, {.stage_layers = {2}}); },
        "--stage-layers without a multi-device split was accepted");
}

void shared_stage_auxiliaries() {
    ModelFixture fixture;
    // An input gather is a GGUF linear's, so the gate and up this test shares are GGUF blocks.
    fixture.tensor("gate-storage", {24, 128}, QType::GGUF_Q8_0, QuantLayout::GgufBlocks);
    fixture.tensor("up-storage", {24, 128}, QType::GGUF_Q8_0, QuantLayout::GgufBlocks);
    fixture.file.root["bindings"]["text/layers/0/mlp/gate"] = {{"object", "gate-storage"}};
    fixture.file.root["bindings"]["text/layers/0/mlp/up"]   = {{"object", "up-storage"}};
    fixture.tensor("permutation", {128}, QType::INT32);
    fixture.file.root["files"][0]["payload_bytes"] = fixture.file.payload.size();
    const auto offset = fixture.file.root["objects"].back()["offset"].get<std::size_t>();
    for (std::size_t i = 0; i < 128; ++i) {
        put_word(fixture.file.payload, offset + i * 4, 127 - i, 4);
    }
    for (auto& use : fixture.file.root["uses"]) {
        const auto parameter = use["parameter"].get<std::string>();
        if (parameter.ends_with("/mlp/gate") || parameter.ends_with("/mlp/up")) {
            use["auxiliaries"]["input_columns"] = {{"object", "permutation"}};
        }
    }
    fixture.file.write();
    artifact::Reader reader(fixture.file.entry);
    artifact::Binder binder(reader);
    qwen::loading::Bindings bindings(binder);
    const std::string p = "text/layers/0/";
    const auto gate = bindings.parameter(p + "mlp/gate", {24, 128}, {p + "ffn_input"});
    const auto up = bindings.parameter(p + "mlp/up", {24, 128}, {p + "ffn_input"});
    const auto original = *bindings.at(gate).uses[0].input_columns;
    bindings.place(gate, 0);
    bindings.place(up, 1);
    const auto local = *bindings.at(up).uses[0].input_columns;
    require(original.index != local.index &&
                !bindings.at(original).reference.device_replica &&
                bindings.at(local).reference.device_replica == 1 &&
                bindings.at(local).reference.binding.parts[0].object ==
                    bindings.at(original).reference.binding.parts[0].object,
            "shared gather was not rebound to its consuming stage");
    const auto plan = std::move(binder).finish();
    const auto object = reader.find("permutation");
    require(std::count_if(plan.device_objects.begin(), plan.device_objects.end(),
                         [&](const auto& item) { return item.object == object; }) == 2,
            "shared gather does not have exactly one copy on each consuming rank");
}

void native_uses() {
    const std::array<std::uint64_t, 2> shape{128, 64};
    const auto geometry = weight_geometry(QType::NVFP4, QuantLayout::BlockScaleK16M128x4, shape);
    std::vector<std::byte> bytes(geometry.bytes);
    const WeightParent parent{geometry, bytes.data(), 8.0F};
    const WeightView gate{{64, 64}, {{&parent, 0, 4096}}};
    const WeightView up{{64, 64}, {{&parent, 4096, 8192}}};
    const auto joined = ops::prepare_linear_swiglu_weight({gate, ops::LinearPolicy::AllowA4, 2.0F},
                                                          {up, ops::LinearPolicy::AllowA8, 2.0F});
    require(joined.policy == ops::LinearPolicy::AllowA8 && joined.weight.payload == bytes.data() &&
                joined.weight.n == 128 && joined.weight.weight_scale_divisor == 8.0F &&
                joined.weight.input_scale_divisor == 2.0F,
            "shared quantization did not intersect Uses or preserve the complete parent");
    const WeightView full{{128, 64}, {{&parent, 0, 8192}}};
    for (const auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8}) {
        const auto no_aux = ops::prepare_linear_weight({full, policy});
        require(no_aux.policy == policy && no_aux.weight.payload == bytes.data(),
                "non-A4 NVFP4 use required an unused activation divisor");
        const auto mixed = ops::prepare_linear_swiglu_weight(
            {gate, ops::LinearPolicy::AllowA4, 2.0F}, {up, policy});
        require(mixed.policy == policy, "combined use required an unused child auxiliary");
        rejects<std::invalid_argument>(
            [&] { (void)ops::prepare_linear_weight({full, policy, 0.0F}); },
            "present activation divisor was accepted without value validation");
    }
    rejects<std::invalid_argument>(
        [&] { (void)ops::prepare_linear_weight({full, ops::LinearPolicy::AllowA4}); },
        "A4 NVFP4 use accepted a missing activation divisor");
    const auto a16 = ops::prepare_linear_swiglu_weight({gate, ops::LinearPolicy::A16Only, 2.0F},
                                                       {up, ops::LinearPolicy::AllowA4, 3.0F});
    require(a16.policy == ops::LinearPolicy::A16Only && a16.weight.input_scale_divisor == 2.0F,
            "A16-only use intersection rejected independent unused activation divisors");
    const auto second = ops::prepare_linear_weight({full, ops::LinearPolicy::A16Only, 3.0F});
    const auto first  = ops::prepare_linear_weight({full, ops::LinearPolicy::AllowA4, 2.0F});
    require(first.weight.input_scale_divisor == 2.0F && second.weight.input_scale_divisor == 3.0F &&
                first.policy == ops::LinearPolicy::AllowA4 &&
                second.policy == ops::LinearPolicy::A16Only && parent.weight_scale_divisor == 8.0F,
            "preparing one use modified another use or its shared parent");
    rejects<std::invalid_argument>(
        [&] {
            (void)ops::prepare_linear_swiglu_weight({gate, ops::LinearPolicy::AllowA4, 2.0F},
                                                    {up, ops::LinearPolicy::AllowA4, 3.0F});
        },
        "one native activation silently used differing divisors");
    rejects<std::invalid_argument>(
        [&] {
            (void)ops::prepare_linear_swiglu_weight({up, ops::LinearPolicy::A16Only, 2.0F},
                                                    {gate, ops::LinearPolicy::A16Only, 2.0F});
        },
        "reordered parent regions silently changed fused gate/up row order");
    const WeightView short_gate{{64, 64}, {{&parent, 0, 4032}}};
    const WeightView long_up{{64, 64}, {{&parent, 4032, 8192}}};
    rejects<std::invalid_argument>(
        [&] {
            (void)ops::prepare_linear_swiglu_weight({short_gate, ops::LinearPolicy::A16Only, 2.0F},
                                                    {long_up, ops::LinearPolicy::A16Only, 2.0F});
        },
        "combined coverage hid an incorrect gate/up boundary");
}

// An input gather (`input_columns`) names the order of a GGUF matrix's stored columns, which only
// the GGUF linears read. Every other format stores its columns in the input's order, so a gather on
// it is refused when the model binds it, by the Use's name.
void input_gathers() {
    const std::string down    = "text/layers/0/mlp/down";
    const std::string product = "text/layers/0/mlp/product";
    for (const bool gguf : {true, false}) {
        ModelFixture fixture(32, gguf ? QType::GGUF_Q8_0 : QType::Q6_G64_FP16,
                             gguf ? QuantLayout::GgufBlocks : QuantLayout::RowSplit);
        fixture.gather(down, product, 32);
        fixture.file.write();
        artifact::Reader reader(fixture.file.entry);
        if (gguf) {
            const auto plan = qwen::plan_load(reader);
            const auto& ffn = std::get<qwen::DenseWeights>(plan.weights().text.layers[0].ffn);
            require(plan.uses(ffn.down)[0].input_columns.has_value(),
                    "a GGUF matrix lost its input gather");
            continue;
        }
        try {
            (void)qwen::plan_load(reader);
        } catch (const artifact::ArtifactError& error) {
            const std::string message = error.what();
            require(message.starts_with(down + "@" + product + ": an input gather"),
                    "the refused input gather does not name its Use");
            continue;
        }
        throw std::runtime_error("a row-split Q6 matrix accepted an input gather");
    }

    // The Op preparation refuses it too.
    const std::array<std::uint64_t, 2> shape{128, 64};
    std::vector<std::int32_t> order(64);
    for (std::int32_t column = 0; column < 64; ++column) { order[column] = 63 - column; }
    const Tensor columns(order.data(), DType::I32, {64});
    const auto native = weight_geometry(QType::Q6_G64_FP16, QuantLayout::RowSplit, shape);
    const auto blocks = weight_geometry(QType::GGUF_Q8_0, QuantLayout::GgufBlocks, shape);
    std::vector<std::byte> bytes(std::max(native.bytes, blocks.bytes));
    const WeightParent native_parent{native, bytes.data(), 0.0F};
    const WeightParent gguf_parent{blocks, bytes.data(), 0.0F};
    const WeightView native_view{{128, 64}, {{&native_parent, 0, 8192}}};
    const WeightView gguf_view{{128, 64}, {{&gguf_parent, 0, 8192}}};
    require(ops::prepare_linear_weight({gguf_view, ops::LinearPolicy::A16Only, {}, {}, columns})
                    .weight.input_columns == order.data(),
            "a GGUF matrix lost its input gather");
    rejects<std::invalid_argument>(
        [&] {
            (void)ops::prepare_linear_weight(
                {native_view, ops::LinearPolicy::A16Only, {}, {}, columns});
        },
        "a native linear accepted an input gather it does not read");
}

// A dense GGUF release may keep an untied BF16 output head beside its block-format token table: the
// head binds as BF16 with its Use, the table as GGUF blocks.
void bf16_head_beside_gguf_blocks() {
    ModelFixture fixture;
    fixture.file.root["components"]["text"]["config"]["tie_word_embeddings"] = false;
    fixture.tensor("embedding-blocks", {272, 128}, QType::GGUF_Q8_0, QuantLayout::GgufBlocks);
    fixture.file.root["bindings"]["text/token_embedding"] = {{"object", "embedding-blocks"}};
    for (auto& use : fixture.file.root["uses"]) {
        if (use["parameter"] == "text/output_head") { use["activation_policy"] = "A16Only"; }
    }
    fixture.file.write();
    artifact::Reader reader(fixture.file.entry);
    const auto plan   = qwen::plan_load(reader);
    const auto format = [&](qwen::WeightId id) {
        return reader.geometry(plan.parameter(id).binding.parts.at(0).object).format;
    };
    const auto& text = plan.weights().text;
    require(format(text.output_head) == QType::BF16 &&
                format(text.token_embedding) == QType::GGUF_Q8_0,
            "a BF16 head beside a GGUF token table did not bind as stored");
    require(plan.uses(text.output_head).size() == 1 &&
                plan.uses(text.output_head)[0].policy == ops::LinearPolicy::A16Only,
            "the BF16 head lost its Use");
}

// `--embedding-residency auto` moves a table to host memory only where nothing else reads it on the
// device: a tied table, a transcode or a Vision overlay window keeps it there. Host or disk experts
// take host memory too, so the table goes beside them only where the host holds both. Only the Host
// answer depends on the machine (a WDDM driver, the host's pinning headroom).
void automatic_embedding_residency() {
    ModelFixture tied;
    tied.file.write();
    artifact::Reader tied_reader(tied.file.entry);
    require(!qwen::host_embedding_suits(tied_reader, {}),
            "auto moved a table the output head also reads to host memory");

    ModelFixture fixture;
    fixture.file.root["components"]["text"]["config"]["tie_word_embeddings"] = false;
    fixture.tensor("embedding-own", {272, 128});
    fixture.file.root["bindings"]["text/token_embedding"] = {{"object", "embedding-own"}};
    fixture.tensor("expert-0-down", {128, 64});
    fixture.file.root["bindings"]["text/layers/0/moe/experts/0/down_proj"] = {
        {"object", "expert-0-down"}};
    fixture.file.write();
    artifact::Reader reader(fixture.file.entry);
    const auto suits = [&](LoadOptions options) { return qwen::host_embedding_suits(reader, options); };
    require(!suits({.embedding_q4 = true}) && !suits({.embedding_q6 = true}),
            "auto moved a table that a transcode shrinks on the device to host memory");
    require(!suits({.vision = true, .vision_residency = VisionResidency::Overlay}),
            "auto took the table out of the memory a Vision overlay window borrows");
    // A margin far above the 68 KiB table keeps a host near the threshold from flaking.
    const std::optional<std::uint64_t> available = available_host_memory_bytes();
    const bool room = available && *available >= artifact::kPinnedHeadroomBytes + (256ULL << 20);
    if (!serialized_copy_queue() && room) {
        require(suits({}), "auto kept an untied table that only the gather reads on the device");
        require(suits({.expert_residency = ExpertResidency::Host}) &&
                    suits({.expert_residency = ExpertResidency::Disk}),
                "auto kept the table on the device beside host or disk experts the host holds");
    }
}

// The DFlash, DFlash2 and DSpine drafters predict the official 248320-row vocabulary's ids, so a
// model with another vocabulary (a condensed GGUF's, here the fixture's 272 rows) refuses them by
// name before reading a drafter, and loads without one.
void drafters_need_the_official_vocabulary() {
    ModelFixture fixture;
    fixture.file.write();
    artifact::Reader reader(fixture.file.entry);
    for (const auto backend : {SpeculativeBackend::DFlash, SpeculativeBackend::DFlash2,
                               SpeculativeBackend::DSpine}) {
        try {
            (void)qwen::plan_load(reader,
                                  {.speculative = backend, .draft_model = "absent.ninfer"});
        } catch (const artifact::ArtifactError& error) {
            const std::string message = error.what();
            if (message.find("official 248320-row vocabulary, and this model's has 272 rows "
                             "(a condensed vocabulary)") == std::string::npos) {
                throw std::runtime_error("a drafter on another vocabulary was refused without "
                                         "naming the reason: " + message);
            }
            continue;
        }
        throw std::runtime_error("a drafter was accepted on a vocabulary it was not trained on");
    }
    require(qwen::plan_load(reader).resources().public_token_count == 265,
            "a model with its own vocabulary did not load without a drafter");
}

void vision_direct_format() {
    artifact::Directory directory;
    auto& config = directory.components["vision"].config;
    config       = {{"model_type", "qwen3_5_vision"},
                    {"depth", 1},
                    {"hidden_size", 8},
                    {"intermediate_size", 12},
                    {"num_heads", 2},
                    {"patch_size", 2},
                    {"temporal_patch_size", 1},
                    {"spatial_merge_size", 2},
                    {"num_position_embeddings", 4}};
    require(qwen::parse_vision_config(directory).direct_format == QType::BF16,
            "existing Vision config lost its BF16 default");
    config["direct_format"] = "fp32";
    require(qwen::parse_vision_config(directory).direct_format == QType::FP32,
            "Vision did not preserve FP32 direct parameters");
    config["direct_format"] = "bf16";
    require(qwen::parse_vision_config(directory).direct_format == QType::BF16,
            "Vision did not accept explicit BF16 direct parameters");
    for (const Json value : {Json("fp16"), Json(32), Json(nullptr)}) {
        config["direct_format"] = value;
        rejects([&] { (void)qwen::parse_vision_config(directory); },
                "Vision accepted an invalid direct_format");
    }
}

void invalid_model_data() {
    ModelFixture fixture;
    const Json original = fixture.file.root;
    const auto bad      = [&](auto mutate) {
        fixture.file.root = original;
        mutate(fixture.file.root);
        fixture.file.write();
        rejects(
            [&] {
                artifact::Reader reader(fixture.file.entry);
                (void)qwen::plan_load(reader);
            },
            "invalid model data was accepted");
    };
    bad([](Json& root) { root["components"]["text"]["config"]["layer_types"] = Json::array(); });
    bad([](Json& root) { root["components"]["text"]["config"]["num_key_value_heads"] = 3; });
    bad([](Json& root) {
        root["components"]["text"]["config"]["rope_parameters"]["mrope_section"] = {0, 2, 0};
    });
    bad([](Json& root) {
        root["bindings"]["text/layers/0/attention/query"]["parts"][0]["range"] = {0, 8 * 128};
    });
    bad([](Json& root) { root["uses"][1].erase("activation_policy"); });
    bad([](Json& root) { root["components"]["text"]["config"]["vocab_size"] = 264; });
}

} // namespace

int main() {
    try {
        logical_data_and_instances();
        shared_stage_auxiliaries();
        native_uses();
        input_gathers();
        bf16_head_beside_gguf_blocks();
        automatic_embedding_residency();
        drafters_need_the_official_vocabulary();
        vision_direct_format();
        invalid_model_data();
        std::cout << "model config, binding, resources and Use checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
