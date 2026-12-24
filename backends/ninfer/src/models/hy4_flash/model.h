#pragma once

// Tencent Hy4-Flash (HYV4FlashForCausalLM): immutable model loaded from a v3 artifact.
// Matrices stay in their stored GGUF blocks (or BF16 where unquantized); vectors are FP32.
// Routed experts may be device-resident, divided over devices (--tensor-parallel), or streamed
// from pinned host memory / files (ExpertDelivery).

#include "artifact/materializer.h"
#include "core/device.h"
#include "core/startup.h"
#include "models/expert_banks.h"
#include "models/expert_parallel.h"
#include "models/hy4_flash/config.h"
#include "models/hy4_flash/engram.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/model.h"
#include "models/qwen3_5/weights.h"
#include "ninfer/ops/weight_input.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::models::hy4_flash {

using qwen3_5::BoundWeight;
using qwen3_5::FrontendResources;
using qwen3_5::InstanceInfo;
using qwen3_5::WeightId;

struct IhcSiteWeights {
    WeightId fn, base, scale;
};

struct AttentionWeights {
    WeightId q_a, q_a_norm, q_b;
    WeightId kv_a_mqa, kv_a_norm;
    WeightId k_b, v_b;
    WeightId gate, output, sinks;
};

struct IndexerWeights {
    WeightId q_b, k, k_norm, proj;
    WeightId comp_value, comp_gate, comp_ape, comp_norm;
};

struct EngramWeights {
    WeightId kv, kv_b, gate, lookup_norm, pre_gamma, hc_scale;
};

struct MoeWeights {
    WeightId router;
    std::optional<WeightId> router_bias;
    WeightId routed_down, routed_up;
    WeightId shared_gate, shared_up, shared_down;
    std::optional<WeightId> gate_up, down;
    // Set where the gate and up rows lie in two banks; gate_up is then the gate rows' bank.
    std::optional<WeightId> up;
    std::vector<WeightId> gate_up_shares, up_shares, down_shares;
};

struct LayerWeights {
    IhcSiteWeights hc_attn, hc_ffn;
    WeightId input_norm, post_attention_norm, ffn_norm, post_ffw_norm;
    AttentionWeights attention;
    std::optional<IndexerWeights> indexer;
    std::optional<EngramWeights> engram;
    std::optional<WeightId> mlp_gate, mlp_up, mlp_down;
    std::optional<MoeWeights> moe;
};

struct TextWeights {
    WeightId token_embedding, output_head, final_norm;
    WeightId hc_head_fn, hc_head_base, hc_head_scale;
    std::vector<LayerWeights> layers;
};

struct LoadOptions {
    std::filesystem::path artifact;
    std::optional<std::uint32_t> experts_per_token;
    ExpertResidency experts = ExpertResidency::Device;
    std::optional<std::uint64_t> expert_host_bytes;
    // Of the host experts not pinned, at most this many bytes held in locked host memory instead
    // of read from the artifact's files (--expert-locked-mib); unset, as many as the host's
    // available memory less 4 GiB holds.
    std::optional<std::uint64_t> expert_locked_bytes;
    ExpertPinning expert_pinning; // which experts those bytes hold
    std::vector<double> expert_split;
    std::vector<std::vector<std::uint64_t>> expert_counts;
    bool load_engram = true;
    std::filesystem::path engram_table;
};

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;

    [[nodiscard]] const TextConfig& config() const noexcept { return config_; }
    [[nodiscard]] const TextWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] ExpertResidency expert_residency() const noexcept { return expert_residency_; }
    [[nodiscard]] bool expert_parallel() const noexcept { return !expert_owners_.empty(); }
    [[nodiscard]] std::span<const std::uint32_t> experts_held(std::size_t block,
                                                              std::size_t rank) const {
        return expert_owners_.at(block).at(rank);
    }
    [[nodiscard]] const ExpertOwners& expert_owners() const noexcept { return expert_owners_; }
    [[nodiscard]] std::span<const ExpertBanks> expert_banks() const noexcept { return expert_banks_; }
    [[nodiscard]] std::uint64_t expert_pinned_bytes() const noexcept;
    [[nodiscard]] std::uint64_t expert_file_bytes() const noexcept;
    [[nodiscard]] const std::vector<std::filesystem::path>& expert_files() const noexcept {
        return expert_files_;
    }
    [[nodiscard]] const std::vector<std::int32_t>& engram_token_map() const noexcept {
        return engram_token_map_;
    }
    [[nodiscard]] const std::optional<EngramTableSource>& engram_table() const noexcept {
        return engram_table_;
    }
    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }
    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return bound_; }
    [[nodiscard]] ops::WeightInput input(WeightId id) const;
    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }
    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }
    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }

private:
    friend std::unique_ptr<Model> load_model(const artifact::Reader&, const LoadOptions&,
                                             DeviceContext&, const StartupObserver*);
    Model(TextConfig config, TextWeights weights, std::vector<BoundWeight> bound,
          FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing);

    artifact::MaterializedArtifact backing_;
    TextConfig config_;
    TextWeights weights_;
    std::vector<BoundWeight> bound_;
    FrontendResources resources_;
    InstanceInfo info_;
    ExpertResidency expert_residency_ = ExpertResidency::Device;
    ExpertOwners expert_owners_;
    std::vector<ExpertBanks> expert_banks_;
    std::vector<std::filesystem::path> expert_files_;
    std::vector<std::int32_t> engram_token_map_;
    std::optional<EngramTableSource> engram_table_;
};

[[nodiscard]] bool is_hy4_flash(const artifact::Reader& reader);

[[nodiscard]] std::unique_ptr<Model> load_model(const artifact::Reader& reader,
                                                const LoadOptions& options, DeviceContext& device,
                                                const StartupObserver* observer = nullptr);

[[nodiscard]] std::vector<double> default_expert_split(const artifact::Reader& reader,
                                                       std::span<const std::uint64_t> free_bytes,
                                                       std::span<const double> speed);

} // namespace ninfer::models::hy4_flash
