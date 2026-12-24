#pragma once

// Flint (FlintForCausalLM): the immutable model a v3 artifact describes. Matrices stay in the GGUF
// block formats the converter imported; vectors are FP32. The frontend resources are Flint's
// tokenizer and chat template, which the shared frontend serves in its Flint dialect.

#include "artifact/materializer.h"
#include "core/device.h"
#include "core/startup.h"
#include "models/dspine/model.h"
#include "models/expert_banks.h"
#include "models/expert_parallel.h"
#include "models/flint/config.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/model.h"
#include "models/qwen3_5/weights.h"
#include "ninfer/ops/weight_input.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::models::flint {

using qwen3_5::BoundWeight;
using qwen3_5::FrontendResources;
using qwen3_5::InstanceInfo;
using qwen3_5::WeightId;

struct AttentionWeights {
    WeightId query, key, value, output, query_norm, key_norm, sinks;
};

// A MoE block: the router, the shared expert's [gate; up] and down, and the routed experts' banks
// when they are resident on the device (gate and up rows interleaved per expert).
struct MoeWeights {
    WeightId router, shared_gate, shared_up, shared_down;
    std::optional<WeightId> gate_up, down; // without expert parallelism
    // Set where the gate and up rows lie in two banks; gate_up is then the gate rows' bank.
    std::optional<WeightId> up;
    // Expert parallelism: each rank's rows of the two banks (its experts), by rank.
    std::vector<WeightId> gate_up_shares, up_shares, down_shares;
};

struct LayerWeights {
    WeightId input_norm, ffn_norm;
    AttentionWeights attention;
    std::optional<WeightId> mlp_gate, mlp_up, mlp_down; // the dense blocks
    std::optional<MoeWeights> moe;                       // the rest
};

struct TextWeights {
    WeightId token_embedding, output_head, final_norm;
    std::vector<LayerWeights> layers;
};

struct LoadOptions {
    std::filesystem::path artifact;
    std::optional<std::uint32_t> experts_per_token;
    ExpertResidency experts = ExpertResidency::Device;
    // Host experts: at most this many bytes pinned, the rest read from the artifact's files
    // (--expert-host-mib); unset, as many as the host can pin.
    std::optional<std::uint64_t> expert_host_bytes;
    // Of the host experts not pinned, at most this many bytes held in locked host memory instead
    // of read from the artifact's files (--expert-locked-mib); unset, as many as the host's
    // available memory less 4 GiB holds.
    std::optional<std::uint64_t> expert_locked_bytes;
    ExpertPinning expert_pinning; // which experts those bytes hold
    // Expert parallelism (`--tensor-parallel`): each device rank's relative share of every MoE
    // block's routed experts; empty for one device. Everything else stays on rank 0, and the
    // experts must be device resident.
    std::vector<double> expert_split;
    // With expert_split, a routing profile's counts of each MoE block's experts (one row per
    // block, in block order): each block's most routed go to rank 0, the next to rank 1, and so on
    // (models::place_experts). Empty: each rank a run of consecutive experts.
    std::vector<std::vector<std::uint64_t>> expert_counts;
    // Loads the standalone DSpine drafter artifact at this path (--spec dspine --draft-model) on
    // rank 0, the head's device; empty for none.
    std::filesystem::path dspine;
};

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;

    [[nodiscard]] const TextConfig& config() const noexcept { return config_; }
    [[nodiscard]] const TextWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] ExpertResidency expert_residency() const noexcept { return expert_residency_; }

    // Expert parallelism: whether the routed experts are divided over the ranks, and the experts
    // (ascending ids) rank `rank` holds of MoE block `block` (blocks in order, from 0).
    [[nodiscard]] bool expert_parallel() const noexcept { return !expert_owners_.empty(); }
    [[nodiscard]] std::span<const std::uint32_t> experts_held(std::size_t block,
                                                              std::size_t rank) const {
        return expert_owners_.at(block).at(rank);
    }
    [[nodiscard]] const ExpertOwners& expert_owners() const noexcept { return expert_owners_; }
    // Host or disk experts: one bank per MoE block, in block order (block dense_layers + i).
    [[nodiscard]] std::span<const ExpertBanks> expert_banks() const noexcept { return expert_banks_; }
    [[nodiscard]] std::uint64_t expert_pinned_bytes() const noexcept {
        std::uint64_t bytes = 0;
        for (const auto& bank : expert_banks_) {
            for (const auto& expert : bank.delivery.experts) {
                for (const auto& blob : expert) { if (blob.pinned) { bytes += blob.bytes; } }
            }
        }
        return bytes;
    }

    // Bytes of host experts the pinned block could not hold, read from the artifact's files.
    [[nodiscard]] std::uint64_t expert_file_bytes() const noexcept {
        std::uint64_t bytes = 0;
        for (const auto& bank : expert_banks_) {
            for (const auto& expert : bank.delivery.experts) {
                for (const auto& blob : expert) { if (!blob.pinned) { bytes += blob.bytes; } }
            }
        }
        return bytes;
    }
    [[nodiscard]] const std::vector<std::filesystem::path>& expert_files() const noexcept {
        return expert_files_;
    }
    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }
    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return bound_; }
    [[nodiscard]] ops::WeightInput input(WeightId id) const;
    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }
    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }
    // The standalone DSpine drafter when the model was loaded with one (LoadOptions::dspine).
    [[nodiscard]] const dspine::Model* dspine() const noexcept { return dspine_.get(); }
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
    std::unique_ptr<dspine::Model> dspine_;
};

// Whether the artifact's text component is Flint.
[[nodiscard]] bool is_flint(const artifact::Reader& reader);

[[nodiscard]] std::unique_ptr<Model> load_model(const artifact::Reader& reader,
                                                const LoadOptions& options, DeviceContext& device,
                                                const StartupObserver* observer = nullptr);

// Expert parallelism's split of the routed experts when none is given: by `speed`, within each
// rank's `free_bytes` beside what the load puts on it (models::default_expert_split), a DSpine
// drafter at `dspine` (empty for none) on rank 0 included.
[[nodiscard]] std::vector<double> default_expert_split(const artifact::Reader& reader,
                                                       std::span<const std::uint64_t> free_bytes,
                                                       std::span<const double> speed,
                                                       const std::filesystem::path& dspine = {});

} // namespace ninfer::models::flint
