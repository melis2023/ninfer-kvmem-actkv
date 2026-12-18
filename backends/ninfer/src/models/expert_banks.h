#pragma once

// The routed experts of a family that stores each layer's as two banks, every expert's [gate; up]
// rows and then every expert's down rows (Gemma 4, Flint, DeepSeek-V4.1, Inkling 2, Hy4-Flash), as
// ExpertDelivery copies them for host and disk placements. Their rows stay as stored: GGUF blocks,
// BF16, or MXFP8 (codes, and scales apart).

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/expert_delivery.h"
#include "core/qtype.h"
#include "models/expert_pinning.h"

#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::models {

struct ExpertBanks {
    QType gate_up_type{}, down_type{};
    std::uint64_t gate_up_row_bytes = 0, down_row_bytes = 0;
    ExpertDeliveryLayer delivery;
};

// A layer's [gate; up] and down banks as the binder names them.
using ExpertBankReferences = std::array<artifact::ParameterReference, 2>;

struct ExpertBankShape {
    std::uint64_t experts = 0, width = 0, input = 0; // of a layer; gate and up are width x input
    bool gated = true; // An ungated MLP has only the up rows in the first bank.
    bool native_rows = false; // the family's products also take BF16 and MXFP8 rows
};

// Every layer's banks before they are materialized: their formats, and where each expert lies.
class StoredExpertBanks {
public:
    StoredExpertBanks(const artifact::Reader& reader, std::span<const ExpertBankReferences> layers,
                      const ExpertBankShape& shape);

    // [layer][expert]: the [gate; up] rows and the down rows; for MXFP8 their codes, then the two
    // runs of scales.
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
