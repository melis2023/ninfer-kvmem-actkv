#pragma once

// A layer's routed experts in OrbitQuant's STQ, for the families that keep an FP32 row for every
// routed pair (ExpertBankFormats): the [gate; up] rows of a call's pairs, then, from the family's
// activation of them, the down rows. A decode call runs all three in a few launches
// (ops/moe_experts/stq_products.h). An expert may take a width of its own. A pair's rows have the
// same bits in every call (ops/moe_experts/stq_rows.h).

#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/qtype.h"
#include "core/weight.h"
#include "models/qwen3_5/auxiliary_replicas.h"
#include "models/qwen3_5/weights.h"
#include "ninfer/ops/moe_experts.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/moe_experts/stq_products.h"
#include "ops/moe_experts/stq_rows.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models {

namespace qwen3_5::loading {
class Bindings;
} // namespace qwen3_5::loading

// The input bases that the Uses of a layer's two banks bring.
struct StqExpertUses {
    qwen3_5::RpbhUse gate_up, down;
};

// Those of the banks `prefix`gate_up, `hidden` values wide, and `prefix`down, `width` wide; none
// where the artifact stores the layer's experts in another format.
[[nodiscard]] std::optional<StqExpertUses>
stq_expert_uses(qwen3_5::loading::Bindings& bindings, const std::string& prefix,
                const std::string& product_input, const std::string& down_input,
                std::uint64_t hidden, std::uint64_t width);

// One device's side of a layer: its experts' widths and the tables of their inputs.
class StqExperts {
public:
    StqExperts() = default; // of a device that serves no expert
    // `gate_up` and `down`: every expert's format. Builds tables on the current device.
    StqExperts(std::span<const QType> gate_up, std::span<const QType> down,
               const RpbhInput& gate_up_basis, const RpbhInput& down_basis);

    // A call's pairs over the pointer table of ExpertBankFormats::stq_experts.
    struct Call {
        const void* const* tables = nullptr;
        int experts = 0, width = 0, hidden = 0;
        const ops::gguf::MoeRouting& routing;
        int max_active = 0, pairs = 0;
    };

    // A call of a few tokens whose products and activation run together, over the same table and
    // without a routing.
    struct DecodeCall {
        const void* const* tables = nullptr;
        int experts = 0, width = 0, hidden = 0, tokens = 0, top_k = 0;
        ops::StqActivation activation;
    };

    // Whether a call of `tokens` tokens is one (ops::stq_products_supported).
    [[nodiscard]] bool decodes(int hidden, int width, int tokens, int top_k) const;
    // The pairs' rows or their sum over x [tokens][hidden]. Takes scratch_bytes from `space`.
    void decode(const DecodeCall& call, const __nv_bfloat16* x, const ops::StqProductPairs& pairs,
                const ops::StqProductOut& out, WorkspaceArena& space, cudaStream_t stream) const;

    // Bytes of `scratch` below, 256-byte aligned, for a call of `tokens` tokens and `pairs` pairs
    // over tables of `experts` experts.
    [[nodiscard]] static std::size_t scratch_bytes(int hidden, int width, int tokens, int pairs,
                                                   int experts);

    // out [pairs][2 * width] <- the [gate; up] rows over x [pairs / top_k][hidden].
    void gate_up_rows(const Call& call, const __nv_bfloat16* x, int top_k, float* out,
                      void* scratch, cudaStream_t stream) const;
    // out [pairs][hidden] <- the down rows over middle [pairs][width].
    void down_rows(const Call& call, const __nv_bfloat16* middle, float* out, void* scratch,
                   cudaStream_t stream) const;

private:
    [[nodiscard]] ops::StqProductBanks decode_banks(const DecodeCall& call) const;

    ops::StqExpertWidths gate_up_, down_;
    RpbhInput gate_up_basis_, down_basis_;
};

// Where a layer stores each expert as two objects of its own, experts/E/gate_up (the gate rows, then
// the up rows) and experts/E/down: every expert's format and the bytes from its tiles to its rows'
// norms, for one of the two.
struct StqBank {
    std::vector<QType> formats;
    std::vector<std::uint64_t> norms;
};

// What the calls of such a layer read beside the tables of its experts (ops::StqMoeWeights).
struct StqExpertPlan {
    ops::StqExpertWidths gate_up, down;
    DeviceBuffer gate_up_norms, down_norms;
    std::array<Weight, 3> shared; // gate, up, down
    ops::StqMoeWeights weights;

    // Builds the tables on the current device.
    StqExpertPlan(const StqBank& gate_up_bank, const StqBank& down_bank, const RpbhInput& input,
                  const RpbhInput& middle);
    // The layer's shared expert, whose STQ matrices the decode calls add in the launches of the
    // routed experts (ops::moe_experts_stq_shared_supported).
    void share(const Weight& gate, const Weight& up, const Weight& down_rows);
    StqExpertPlan(const StqExpertPlan&)            = delete;
    StqExpertPlan& operator=(const StqExpertPlan&) = delete;
};

} // namespace ninfer::models
