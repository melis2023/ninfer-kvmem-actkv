#pragma once

// Per-device copies of the auxiliaries a weight's Uses read: input-column gathers, Hadamard sign
// vectors and the tables of an STQ matrix's input basis. An artifact stores one object for every
// Use with the same auxiliary value (one gather serves every Gated DeltaNet output projection of a
// GGUF import), and one object is materialized on one device -- rank 0, since nothing places an
// auxiliary with a layer. A pipeline stage whose weights read such an auxiliary gets its own copy,
// so no Use reads another GPU's memory, which a device without peer access cannot address.

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "models/qwen3_5/weights.h"
#include "ninfer/ops/weight_input.h"

#include <cstddef>
#include <map>
#include <optional>
#include <span>
#include <utility>

namespace ninfer::models::qwen3_5 {

class AuxiliaryReplicas {
public:
    AuxiliaryReplicas() = default;
    // Copies every auxiliary to each rank whose weights read it from another rank.
    AuxiliaryReplicas(std::span<const BoundWeight> bound, DeviceContext& device);

    // Copies the tables of `basis` to device `rank`, which reads them for matrices that no rank
    // holds: experts in host memory or files that it serves.
    void add(std::span<const BoundWeight> bound, const RpbhUse& basis, std::size_t rank,
             DeviceContext& device);

    // The auxiliary `id` of `bound`, as a 1-D tensor in the memory of device `rank`. Throws where
    // the device has none.
    [[nodiscard]] Tensor on_rank(std::span<const BoundWeight> bound, WeightId id,
                                 std::size_t rank) const;

    // The input basis `basis` of an STQ matrix on device `rank`, its tables from the same place.
    [[nodiscard]] RpbhInput rpbh_input(std::span<const BoundWeight> bound, const RpbhUse& basis,
                                       std::size_t rank) const;

    [[nodiscard]] std::size_t copies() const noexcept { return copies_.size(); }

private:
    // Copies `id` to `rank`, unless it lies or was copied there.
    void copy(std::span<const BoundWeight> bound, WeightId id, std::size_t rank,
              DeviceContext& device);

    std::map<std::pair<std::size_t, std::size_t>, DeviceBuffer> copies_; // by (auxiliary, rank)
};

// The operand of matrix `id`, bound with exactly one Use: its view, that Use's policy and divisor,
// and an STQ matrix's input basis in the memory of its device.
[[nodiscard]] ops::WeightInput matrix_input(std::span<const BoundWeight> bound,
                                            const AuxiliaryReplicas& replicas, WeightId id);

// The token table `id`, whose rows, where they are STQ, leave the basis `basis`
// (loading::Bindings::table_basis).
[[nodiscard]] Weight token_table(std::span<const BoundWeight> bound,
                                 const AuxiliaryReplicas& replicas, WeightId id,
                                 const std::optional<RpbhUse>& basis);

} // namespace ninfer::models::qwen3_5
