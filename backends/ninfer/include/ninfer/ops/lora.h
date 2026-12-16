#pragma once

// The draft pass's LoRA product (tools/convert/solospec.py): an adapted layer's
// output gets `scale * B (A x)` beside its own product. A is [rank, in] and
// B is [out, rank], both BF16; the rank is small (at most 128 in the released
// SoloSpec adapter), so the intermediate is one narrow plane per token.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <span>
#include <string>
#include <vector>

namespace ninfer::ops {

// The projection a SoloSpec adapter adapts: the sparse attention's output
// projection, or the Gated DeltaNet's (the linear attention).
enum class LoraModule { AttentionOutput, LinearAttentionOutput };

struct LoraLayer {
    std::uint32_t layer = 0;
    LoraModule module   = LoraModule::AttentionOutput;

    [[nodiscard]] bool operator==(const LoraLayer&) const = default;
};

// One adapted projection's factors: A [rank, in] and B [out, rank] on the
// device, and the scale of their product. The model owns the tensors.
struct LoraMatrices {
    Tensor a, b;
    float scale = 1.0F;
};

// The layers a list of adapter module names adapts ("model.layers.<n>.
// self_attn.o_proj" or "...linear_attn.out_proj"), sorted by layer and module.
// Throws for a name that is not a supported target.
[[nodiscard]] std::vector<LoraLayer> parse_lora_layers(std::span<const std::string> modules);

// y += scale * B (A x). x is BF16 [in, tokens], a BF16 [rank, in],
// b BF16 [out, rank], y FP32 [out, tokens] (added to, not overwritten), and
// z a caller-provided FP32 [rank, tokens] scratch.
void lora_apply(const Tensor& x, const Tensor& a, const Tensor& b, Tensor& y, Tensor& z,
                float scale, cudaStream_t stream);

} // namespace ninfer::ops
