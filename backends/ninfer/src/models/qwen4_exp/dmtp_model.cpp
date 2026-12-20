#include "models/qwen4_exp/dmtp_model.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/weight_view.h"
#include "models/qwen3_5/load/bindings.h"

#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen4_exp {

DmtpModel::DmtpModel(const std::filesystem::path& path, DeviceContext& device,
                     const StartupObserver* observer, artifact::WeightValues weights) {
    const artifact::Reader reader(path, {}, weights);
    const auto& components = reader.directory().components;
    if (components.size() != 1 || !components.contains("dmtp")) {
        throw std::invalid_argument("DMTP requires a standalone dmtp_bf16 artifact");
    }
    const auto& c = components.at("dmtp").config;
    if (!c.is_object() || c.at("architectures") != std::array{"Qwen4DmtpDraftModel"} ||
        c.at("target") != "Qwen4-35B-A3B" || c.at("target_layer_ids") != taps ||
        c.at("max_position_embeddings") != max_positions || c.at("mask_token_id") != 248280 ||
        c.at("block_size") != width) {
        throw std::invalid_argument("incompatible Qwen4-35B-A3B DMTP configuration");
    }
    for (const std::byte b : reader.artifact_id()) {
        constexpr char hex[] = "0123456789abcdef";
        artifact_hex += hex[std::to_integer<unsigned>(b) >> 4U];
        artifact_hex += hex[std::to_integer<unsigned>(b) & 15U];
    }

    artifact::Binder binder(reader);
    qwen3_5::loading::Bindings bindings(binder);
    // Keep typed destinations until the artifact is on the head device. Each K/V matrix serves
    // both the committed features and the eight temporary columns, with BF16 input in both cases.
    using qwen3_5::WeightId;
    std::vector<std::pair<Matrix*, WeightId>> matrices;
    std::vector<std::pair<Tensor*, WeightId>> tensors;
    const auto matrix = [&](Matrix& dst, std::string name, std::uint64_t n, std::uint64_t k) {
        name = "dmtp/" + name + "/weight";
        matrices.emplace_back(&dst,
                              bindings.parameter(name, {n, k}, {name + "/input"}, QType::BF16));
    };
    const auto direct = [&](Tensor& dst, const std::string& name, artifact::Shape shape) {
        tensors.emplace_back(&dst, bindings.direct("dmtp/" + name, std::move(shape)));
    };
    const auto mixer = [&](Mixer& m, const std::string& p, bool inject) {
        direct(m.norm, p + "hc_norm/weight", {8192});
        matrix(m.down, p + "input_mix_weight_down", 256, 8192);
        matrix(m.up, p + "input_mix_weight_up", 8192, 256);
        if (inject) { matrix(m.inject, p + "block_inject_weight", 4, 8192); }
    };
    matrix(features, "fc", 2048, 10240);
    direct(context_norm, "hidden_norm/weight", {2048});
    direct(condition_norm, "mtp_prefix_conditioner/norm/weight", {2048});
    matrix(condition_down, "mtp_prefix_conditioner/down_proj", 256, 2048);
    matrix(condition_up, "mtp_prefix_conditioner/proj", 2048, 256);
    matrix(selector, "candidate_selector/hidden_projection", 256, 2048);
    // The selector reads a few codebook rows a round: they stay in mapped host memory.
    const auto codebook = [&](Tensor& dst, const std::string& name) {
        tensors.emplace_back(&dst, bindings.direct("dmtp/candidate_selector/" + name,
                                                   {248320, 256}, QType::BF16,
                                                   artifact::Residency::Mapped));
    };
    codebook(predecessor, "predecessor_codebook");
    codebook(successor, "successor_codebook");
    mixer(final, "hc_mixer/", false);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        auto& l             = layers[i];
        const std::string p = "layers/" + std::to_string(i) + "/";
        const auto branch   = [&](Branch& dst, const std::string& hc, const std::string& conv) {
            mixer(dst.mixer, p + hc + "/", true);
            direct(dst.kernel, p + conv + "/base_kernel", {8192});
            matrix(dst.coefficients, p + conv + "/kernel_projection", 512, 2048);
        };
        branch(l.attention, "attn_hc", "attention_conv");
        branch(l.mlp, "mlp_hc", "mlp_conv");
        const auto a = p + "self_attn/";
        direct(l.q_norm, a + "q_norm/weight", {256});
        direct(l.k_norm, a + "k_norm/weight", {256});
        matrix(l.query, a + "q_proj", 4096, 2048);
        matrix(l.key, a + "k_proj", 512, 2048);
        matrix(l.value, a + "v_proj", 512, 2048);
        matrix(l.gate, a + "output_gate_proj", 4096, 2048);
        matrix(l.output, a + "o_proj", 2048, 4096);
        matrix(l.mlp_gate, p + "mlp/gate_proj", 512, 2048);
        matrix(l.up, p + "mlp/up_proj", 512, 2048);
        matrix(l.down, p + "mlp/down_proj", 2048, 512);
    }
    backing = artifact::materialize(reader, std::move(binder).finish(), device, observer);
    bound   = qwen3_5::loading::resolve_weights(std::move(bindings.weights), backing);
    for (auto [dst, id] : matrices) {
        const auto& w = bound.at(id.index);
        if (w.uses.size() != 1 || w.uses.front().hadamard_signs || w.uses.front().input_columns) {
            throw std::invalid_argument(w.name + ": DMTP requires a plain BF16 projection");
        }
        const auto& use = w.uses.front();
        *dst            = ops::prepare_linear_weight(
            ops::WeightInput{w.view, use.policy, use.activation_input_divisor});
    }
    for (auto [dst, id] : tensors) {
        const auto& view  = bound.at(id.index).view;
        const auto& shape = view.shape;
        *dst = shape.size() == 1
                   ? weight_tensor(view, {std::int32_t(shape[0])})
                   : weight_tensor(view, {std::int32_t(shape[1]), std::int32_t(shape[0])});
    }
}

} // namespace ninfer::models::qwen4_exp
