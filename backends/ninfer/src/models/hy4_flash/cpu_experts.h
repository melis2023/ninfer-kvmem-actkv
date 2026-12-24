#pragma once

// Hy4-Flash's latent routed experts of a decode or verification call computed on CPU threads from
// the stored GGUF blocks of host or disk experts: ExpertDelivery's CPU share of a call's misses.
// Reproduces the GPU's vector products bit for bit (gguf_expert_cpu, clamped SwiGLU, 2^-32 fixed
// point sums over expert_latent_size).

#include "core/expert_delivery.h"
#include "core/qtype.h"
#include "ninfer/ops/batch_rows.h"
#include "ops/moe_experts/gguf_expert_cpu.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models::hy4_flash {

struct CpuExpertLayer {
    QType gate_up = QType::GGUF_Q8_0, down = QType::GGUF_Q8_0;
    std::int64_t gate_up_row_bytes = 0, down_row_bytes = 0;
    // Gate and up rows in two banks (ExpertBanks::split): gate_up is then the gate rows' format.
    bool split                = false;
    QType up                  = gate_up;
    std::int64_t up_row_bytes = 0;
};

class CpuExperts final : public ExpertCpuProducts {
public:
    static constexpr int kMaxTokens = ops::kMaximumDecodeRows;

    CpuExperts(std::vector<CpuExpertLayer> layers, int latent, int width, int top_k, float limit);

    [[nodiscard]] static bool computes(const CpuExpertLayer& layer, int latent, int width) noexcept;
    [[nodiscard]] std::size_t activation_bytes(int tokens) const;
    [[nodiscard]] std::size_t weight_bytes(int tokens) const;
    [[nodiscard]] static std::size_t scale_bytes(int tokens) { return std::size_t(tokens) * 4; }
    [[nodiscard]] std::size_t input_bytes() const;
    [[nodiscard]] std::size_t product_bytes() const;

    [[nodiscard]] bool supports(std::size_t layer) const override;
    Done compute(const Work& work) override;

private:
    struct Job {
        std::int32_t expert = -1;
        std::vector<int> pairs, tokens;
        const std::uint8_t* gate_up = nullptr;
        const std::uint8_t* up_rows = nullptr;
        const std::uint8_t* down    = nullptr;
        ops::GgufCpuActivation input, middle;
        ops::GgufCpuActivation up_input; // the up rows' of split banks in a layout of their own
        std::vector<float> gate, up, rows;
        std::vector<std::uint16_t> middle_bf16;
    };

    std::vector<CpuExpertLayer> layers_;
    int latent_ = 0, width_ = 0, top_k_ = 0;
    float limit_ = 10.0F;
    ops::GgufCpuBackend backend_;
    std::vector<Job> jobs_;
};

} // namespace ninfer::models::hy4_flash
