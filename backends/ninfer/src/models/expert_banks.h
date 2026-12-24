#pragma once

// The routed experts of a family that stores each layer's as two banks, every expert's [gate; up]
// rows and then every expert's down rows (Gemma 4, Flint, DeepSeek-V4.1, Inkling 2, Hy4-Flash), as
// ExpertDelivery copies them for host and disk placements. A layer whose GGUF stores gate and up
// rows in different formats has a bank of each (Flint, DeepSeek-V4.1, Hy4-Flash). Rows stay as
// stored: GGUF blocks, BF16, or MXFP8 (codes, and scales apart).

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/expert_delivery.h"
#include "core/qtype.h"
#include "models/expert_pinning.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models {

struct ExpertBanks {
    // gate_up: the [gate; up] rows, or the gate rows alone of a layer with `split` banks. up is the
    // same bank's without `split`.
    QType gate_up_type{}, up_type{}, down_type{};
    std::uint64_t gate_up_row_bytes = 0, up_row_bytes = 0, down_row_bytes = 0;
    bool split = false;
    ExpertDeliveryLayer delivery;
};

// A layer's banks as the binder names them: [gate; up] and down, or gate, up and down.
using ExpertBankReferences = std::vector<artifact::ParameterReference>;

// Whether the layer whose parameters start with `prefix` ("text/layers/3/moe/") stores its experts'
// gate and up rows apart, as `gate` and `up` in place of `gate_up`.
[[nodiscard]] bool split_expert_banks(const artifact::Binder& binder, const std::string& prefix);

// The banks of that layer for a host or disk placement: `experts` experts of `width` rows over
// `input` values whose gate and up rows read the activation `product_input`, the down rows
// `down_input`. Throws where a bank's use brings anything but an activation policy.
[[nodiscard]] ExpertBankReferences
expert_bank_references(artifact::Binder& binder, const std::string& prefix,
                       const std::string& product_input, const std::string& down_input,
                       std::uint64_t experts, std::uint64_t width, std::uint64_t input,
                       artifact::Residency residency);

struct ExpertBankShape {
    std::uint64_t experts = 0, width = 0, input = 0; // of a layer; gate and up are width x input
    bool gated = true; // An ungated MLP has only the up rows in the first bank.
    bool mxfp8_rows = false; // the family's products take MXFP8 rows too
};

// Every layer's banks before they are materialized: their formats, and where each expert lies.
class StoredExpertBanks {
public:
    StoredExpertBanks(const artifact::Reader& reader, std::span<const ExpertBankReferences> layers,
                      const ExpertBankShape& shape);

    // [layer][expert]: the [gate; up] rows (split banks: the gate rows, then the up rows) and the
    // down rows; for MXFP8 their codes, then the two runs of scales.
    [[nodiscard]] std::span<const std::vector<ExpertPieces>> pieces() const noexcept {
        return pieces_;
    }
    // The delivery of each layer from the pinned bytes `backing` holds and the artifact's files.
    [[nodiscard]] std::vector<ExpertBanks> resolve(const artifact::Reader& reader,
                                                   const artifact::MaterializedArtifact& backing) &&;

private:
    std::uint64_t width_ = 0;
    std::vector<ExpertBanks> banks_;
    std::vector<std::vector<ExpertPieces>> pieces_;
};

} // namespace ninfer::models
