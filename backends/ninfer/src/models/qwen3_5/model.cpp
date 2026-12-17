#include "models/qwen3_5/model.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5 {

Model::Model(Config config, LoadOptions options, ModelWeights weights,
             std::vector<BoundWeight> bound, AuxiliaryReplicas replicas,
             FrontendResources resources, InstanceInfo info,
             artifact::MaterializedArtifact backing,
             std::optional<VisionOverlayLayout> vision_overlay,
             std::shared_ptr<const CpuVisionWeights> cpu_vision, NativeExpertSources experts)
    : backing_(std::move(backing)), config_(std::move(config)), options_(options),
      weights_(std::move(weights)), bound_(std::move(bound)), replicas_(std::move(replicas)),
      resources_(std::move(resources)), info_(std::move(info)),
      vision_overlay_(std::move(vision_overlay)), cpu_vision_(std::move(cpu_vision)),
      experts_(std::move(experts)) {}

Model::~Model() = default;

ops::WeightInput Model::input(WeightUseId id) const {
    const auto& parameter = weight(id.parameter);
    const auto& use       = parameter.uses.at(id.use_index);
    if (use.hadamard_signs) {
        throw std::invalid_argument(parameter.name + "@" + use.input +
                                    ": a Hadamard-rotated matrix is not supported at this input");
    }
    ops::WeightInput result{parameter.view, use.policy, use.activation_input_divisor};
    if (use.input_columns) {
        result.input_columns = replicas_.on_rank(bound_, *use.input_columns, parameter.rank);
    }
    return result;
}

ops::WeightInput Model::input(WeightId id) const {
    if (weight(id).uses.size() != 1) {
        throw std::invalid_argument("weight input requires an explicit mathematical use");
    }
    return input(WeightUseId{id, 0});
}

ops::WeightInput Model::rotated_input(WeightUseId id) const {
    const auto& parameter = weight(id.parameter);
    const auto& use       = parameter.uses.at(id.use_index);
    ops::WeightInput result{parameter.view, use.policy, use.activation_input_divisor};
    if (use.hadamard_signs) {
        const auto& signs = weight(*use.hadamard_signs).view;
        if (signs.shape.size() != 1 || parameter.view.shape.size() != 2 ||
            use.hadamard_begin + parameter.view.shape[1] > signs.shape[0]) {
            throw std::invalid_argument(parameter.name + "@" + use.input +
                                        ": Hadamard signs must cover the input width");
        }
        result.hadamard_signs = replicas_.on_rank(bound_, *use.hadamard_signs, parameter.rank)
                                    .slice(0, static_cast<std::int32_t>(use.hadamard_begin),
                                           static_cast<std::int32_t>(parameter.view.shape[1]));
    }
    if (use.input_columns) {
        result.input_columns = replicas_.on_rank(bound_, *use.input_columns, parameter.rank);
    }
    return result;
}

ops::WeightInput Model::rotated_input(WeightId id) const {
    if (weight(id).uses.size() != 1) {
        throw std::invalid_argument("weight input requires an explicit mathematical use");
    }
    return rotated_input(WeightUseId{id, 0});
}

// The draft adapter's factors: the runtime file tools/convert/solospec.py writes, stored BF16
// (the model's operand precision) in device buffers this Model owns.
void Model::load_solospec(const std::filesystem::path& directory, DeviceContext& device) {
    (void)device;
    const std::vector<ops::LoraFileEntry> entries = ops::read_lora_file(directory / "adapter.lora");
    const std::size_t layers = config_.text.num_hidden_layers;
    lora_.assign(layers * 2, {});
    lora_a_.reserve(entries.size());
    lora_b_.reserve(entries.size());
    for (const ops::LoraFileEntry& entry : entries) {
        if (entry.layer >= layers) {
            throw std::invalid_argument("the SoloSpec adapter adapts layer " +
                                        std::to_string(entry.layer) + " of " +
                                        std::to_string(layers));
        }
        const std::size_t at =
            std::size_t(entry.layer) * 2 + static_cast<std::size_t>(entry.module);
        if (lora_[at].b.data != nullptr) {
            throw std::invalid_argument("the SoloSpec adapter adapts one projection twice");
        }
        std::vector<__nv_bfloat16> a(entry.a.size()), b(entry.b.size());
        for (std::size_t i = 0; i < a.size(); ++i) { a[i] = __float2bfloat16_rn(entry.a[i]); }
        for (std::size_t i = 0; i < b.size(); ++i) { b[i] = __float2bfloat16_rn(entry.b[i]); }
        lora_a_.emplace_back(a.size() * sizeof(__nv_bfloat16));
        lora_b_.emplace_back(b.size() * sizeof(__nv_bfloat16));
        lora_a_.back().copy_from_host(a.data(), lora_a_.back().bytes);
        lora_b_.back().copy_from_host(b.data(), lora_b_.back().bytes);
        // The file stores A [rank, in] and B [out, rank] row-major; a ninfer Tensor's ne[0]
        // is its contiguous dimension, so the shapes are [in, rank] and [rank, out].
        lora_[at] = ops::LoraMatrices{
            Tensor(lora_a_.back().p, DType::BF16, {entry.input_size, entry.rank}),
            Tensor(lora_b_.back().p, DType::BF16, {entry.rank, entry.output_size}),
            entry.scale};
    }
    const std::filesystem::path tree = directory / "litetree";
    if (std::filesystem::exists(tree / "config.json")) {
        if (!std::filesystem::exists(tree / "head.bin") ||
            !std::filesystem::exists(tree / "tables.bin")) {
            throw std::runtime_error(
                "the SoloSpec adapter's LiteTree runtime files are missing; run "
                "tools/convert/solospec.py to write litetree/head.bin and tables.bin");
        }
        load_litetree(directory);
    }
}

void Model::load_litetree(const std::filesystem::path& directory) {
    constexpr std::int32_t kRows = 31, kK = 20, kSlots = 21, kR = 512, kMh = 32;
    const std::filesystem::path tree = directory / "litetree";
    const std::vector<ops::TreeTensor> tensors = ops::read_tree_file(tree / "head.bin");
    const auto find = [&](std::string_view name) -> const ops::TreeTensor& {
        for (const ops::TreeTensor& tensor : tensors) {
            if (tensor.name == name) { return tensor; }
        }
        throw std::runtime_error("LiteTree head.bin lacks " + std::string(name));
    };
    const auto expect = [](const ops::TreeTensor& tensor,
                           std::initializer_list<std::int32_t> shape) {
        if (tensor.shape.size() != shape.size() ||
            !std::equal(tensor.shape.begin(), tensor.shape.end(), shape.begin())) {
            throw std::runtime_error("LiteTree tensor " + tensor.name + " has an unexpected shape");
        }
    };
    const auto& mlp0           = find("mlp.0.weight");
    const auto& mlp0_bias      = find("mlp.0.bias");
    const auto& mlp2           = find("mlp.2.weight");
    const auto& mlp2_bias      = find("mlp.2.bias");
    const auto& hidden_weight  = find("Wh.weight");
    const auto& mix_m          = find("M.weight");
    const auto& mix_wm         = find("Wm.weight");
    const auto& g_tensor       = find("g");
    const auto& gh_tensor      = find("gh");
    const auto& t_tensor       = find("T");
    const auto& eq_tensor      = find("eq");
    const auto& bn_tensor      = find("bn");
    const auto& log_a_tensor   = find("log_a");
    const auto& q_tensor       = find("q.weight");
    (void)find("Wu.weight");
    (void)find("Wv.weight");
    (void)find("w.weight");
    expect(mlp0, {512, 147});
    expect(mlp0_bias, {512});
    expect(mlp2, {22, 512});
    expect(mlp2_bias, {22});
    expect(hidden_weight, {512, 5120});
    expect(mix_m, {512, 512});
    expect(mix_wm, {32, 512});
    expect(g_tensor, {kRows, kR});
    expect(gh_tensor, {kRows, kR});
    expect(t_tensor, {kRows, kSlots, kK});
    expect(eq_tensor, {kRows});
    expect(bn_tensor, {kRows});
    expect(log_a_tensor, {kRows});
    expect(q_tensor, {1, 2 * kSlots});

    const auto upload_f32 = [&](const std::vector<float>& values,
                                std::initializer_list<std::int32_t> shape) -> Tensor {
        litetree_buffers_.emplace_back(values.size() * sizeof(float));
        DeviceBuffer& buffer = litetree_buffers_.back();
        buffer.copy_from_host(values.data(), buffer.bytes);
        return Tensor(buffer.p, DType::FP32, shape);
    };
    const auto upload_bf16 = [&](const std::vector<__nv_bfloat16>& values,
                                 std::initializer_list<std::int32_t> shape) -> Tensor {
        litetree_buffers_.emplace_back(values.size() * sizeof(__nv_bfloat16));
        DeviceBuffer& buffer = litetree_buffers_.back();
        buffer.copy_from_host(values.data(), buffer.bytes);
        return Tensor(buffer.p, DType::BF16, shape);
    };

    // The head's first layer input order: lp_j (20), lp_{j-1} (20), none0 (1), row one-hot
    // (31), slot (21), parent log-prob (1), parent rank (21), hidden features (32).
    std::vector<float> row_weight(std::size_t(104) * kR);
    for (int h = 0; h < kR; ++h) {
        for (int col = 0; col < 72; ++col) {
            row_weight[std::size_t(col) * kR + h] =
                mlp0.values[std::size_t(h) * 147 + col];
        }
        for (int im = 0; im < 32; ++im) {
            row_weight[std::size_t(72 + im) * kR + h] =
                mlp0.values[std::size_t(h) * 147 + 115 + im];
        }
    }
    std::vector<float> slot_weight(std::size_t(kSlots) * kR);
    std::vector<float> parent_rank(std::size_t(kSlots) * kR);
    std::vector<float> parent_log_p(kR);
    for (int h = 0; h < kR; ++h) {
        parent_log_p[h] = mlp0.values[std::size_t(h) * 147 + 93];
        for (int s = 0; s < kSlots; ++s) {
            slot_weight[std::size_t(s) * kR + h] =
                mlp0.values[std::size_t(h) * 147 + 72 + s];
            parent_rank[std::size_t(s) * kR + h] =
                mlp0.values[std::size_t(h) * 147 + 94 + s];
        }
    }
    std::vector<__nv_bfloat16> hidden_weights(hidden_weight.values.size());
    for (std::size_t i = 0; i < hidden_weights.size(); ++i) {
        hidden_weights[i] = __float2bfloat16_rn(hidden_weight.values[i]);
    }
    std::vector<float> mix(std::size_t(kR) * (kR + kMh));
    for (int k = 0; k < kR; ++k) {
        for (int col = 0; col < kR; ++col) {
            mix[std::size_t(k) * (kR + kMh) + col] =
                mix_m.values[std::size_t(col) * kR + k];
        }
        for (int col = 0; col < kMh; ++col) {
            mix[std::size_t(k) * (kR + kMh) + kR + col] =
                mix_wm.values[std::size_t(col) * kR + k];
        }
    }
    std::vector<float> q_next(kSlots), q_prev(kSlots);
    for (int i = 0; i < kSlots; ++i) {
        q_next[i] = q_tensor.values[i];
        q_prev[i] = q_tensor.values[kSlots + i];
    }

    litetree_ = {};
    litetree_.vocab = static_cast<std::int32_t>(config_.text.vocab_size);
    // The projected vocabulary tables: "SLTT", version, vocab, r, then unary [vocab],
    // child [vocab][512] and parent [vocab][512], all little-endian FP32.
    std::ifstream table_file(tree / "tables.bin", std::ios::binary);
    if (!table_file) { throw std::runtime_error("cannot open LiteTree tables.bin"); }
    const auto read_u32 = [&]() {
        std::uint32_t value = 0;
        table_file.read(reinterpret_cast<char*>(&value), sizeof(value));
        if (!table_file) { throw std::runtime_error("truncated LiteTree tables.bin"); }
        return value;
    };
    char magic[4]{};
    table_file.read(magic, 4);
    if (!table_file || std::memcmp(magic, "SLTT", 4) != 0 || read_u32() != 1) {
        throw std::runtime_error("not a LiteTree tables.bin v1");
    }
    const std::uint32_t vocab = read_u32();
    const std::uint32_t rank  = read_u32();
    if (vocab != static_cast<std::uint32_t>(litetree_.vocab) || rank != kR) {
        throw std::runtime_error("LiteTree tables.bin geometry does not match the model");
    }
    const auto upload_stream = [&](DeviceBuffer& buffer, std::uint64_t bytes) {
        constexpr std::size_t kChunk = 64ULL << 20;
        std::vector<char> chunk(std::min<std::size_t>(kChunk, static_cast<std::size_t>(bytes)));
        std::uint64_t offset = 0;
        while (offset < bytes) {
            const std::size_t count = static_cast<std::size_t>(std::min<std::uint64_t>(
                chunk.size(), bytes - offset));
            table_file.read(chunk.data(), static_cast<std::streamsize>(count));
            if (!table_file) { throw std::runtime_error("truncated LiteTree tables.bin"); }
            buffer.copy_from_host(chunk.data(), count, static_cast<std::size_t>(offset));
            offset += count;
        }
    };
    const std::uint64_t unary_bytes  = std::uint64_t(vocab) * sizeof(float);
    const std::uint64_t table_bytes  = std::uint64_t(vocab) * kR * sizeof(float);
    litetree_buffers_.emplace_back(unary_bytes);
    litetree_buffers_.emplace_back(table_bytes);
    litetree_buffers_.emplace_back(table_bytes);
    DeviceBuffer& unary_buffer  = litetree_buffers_[litetree_buffers_.size() - 3];
    DeviceBuffer& child_buffer  = litetree_buffers_[litetree_buffers_.size() - 2];
    DeviceBuffer& parent_buffer = litetree_buffers_[litetree_buffers_.size() - 1];
    upload_stream(unary_buffer, unary_bytes);
    upload_stream(child_buffer, table_bytes);
    upload_stream(parent_buffer, table_bytes);
    if (table_file.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("trailing bytes in LiteTree tables.bin");
    }
    litetree_.unary  = Tensor(unary_buffer.p, DType::FP32, {litetree_.vocab});
    litetree_.child  = Tensor(child_buffer.p, DType::FP32, {kR, litetree_.vocab});
    litetree_.parent = Tensor(parent_buffer.p, DType::FP32, {kR, litetree_.vocab});
    litetree_.row_weight =
        upload_f32(row_weight, {104, kR});
    litetree_.slot_weight = upload_f32(slot_weight, {kSlots, kR});
    litetree_.parent_log_p = upload_f32(parent_log_p, {kR});
    litetree_.parent_rank  = upload_f32(parent_rank, {kSlots, kR});
    litetree_.b1           = upload_f32(mlp0_bias.values, {kR});
    litetree_.second_weight = upload_f32(mlp2.values, {22, kR});
    litetree_.b2 = upload_f32(mlp2_bias.values, {22});
    litetree_.hidden_weight = upload_bf16(hidden_weights, {5120, 512});
    litetree_.mix = upload_f32(mix, {kR * (kR + kMh)});
    litetree_.g   = upload_f32(g_tensor.values, {kRows * kR});
    litetree_.gh  = upload_f32(gh_tensor.values, {kRows * kR});
    litetree_.T   = upload_f32(t_tensor.values, {kRows * kSlots * kK});
    litetree_.eq  = upload_f32(eq_tensor.values, {kRows});
    litetree_.bn  = upload_f32(bn_tensor.values, {kRows});
    litetree_.log_a = upload_f32(log_a_tensor.values, {kRows});
    litetree_.q_next = upload_f32(q_next, {kSlots});
    litetree_.q_prev = upload_f32(q_prev, {kSlots});
}

} // namespace ninfer::models::qwen3_5
