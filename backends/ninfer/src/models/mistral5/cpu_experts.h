#pragma once

// The routed experts of a decode or verification call computed on CPU threads from the stored
// GGUF_MXFP4 blocks of host or disk experts: ExpertDelivery's CPU share of a call's misses. For
// each of its pairs the CPU gives the row of products the GPU's narrow_kernel gives, bit for bit
// (cpu_rows.h, activation.h), so no split of a call's misses changes a result.

#include "core/expert_delivery.h"
#include "ops/moe_experts/gguf_expert_cpu.h"

#include <cstddef>
#include <vector>

namespace ninfer::models::mistral5 {

class CpuExperts final : public ExpertCpuProducts {
public:
    // The experts of a model whose latent rows have `latent` values and whose experts `width` rows,
    // `routes` of them a token (kernels::route).
    CpuExperts(int latent, int width, int routes,
               ops::GgufCpuBackend backend = ops::GgufCpuBackend::Automatic);

    // The tokens' BF16 latents [tokens][latent], what a call passes to ExpertDelivery::begin.
    [[nodiscard]] static std::size_t input_bytes(int latent, int tokens);
    // BF16 rows [pairs][latent] of a call; those of the GPU's pairs are left as they were.
    [[nodiscard]] static std::size_t product_bytes(int latent, int tokens, int routes);

    [[nodiscard]] bool supports(std::size_t) const override { return true; }

    Done compute(const Work& work) override;

private:
    // Up to kCpuColumns pairs of one expert, whose rows are decoded once.
    struct Group {
        const std::uint8_t* up   = nullptr;
        const std::uint8_t* down = nullptr;
        int pairs[4]             = {};
        int size                 = 0;
        std::size_t at           = 0; // its first column of middle_ and rows_
    };

    int latent_, width_, routes_;
    ops::GgufCpuBackend backend_;
    std::vector<Group> groups_;
    std::vector<float> inputs_, middle_, rows_;
};

} // namespace ninfer::models::mistral5
