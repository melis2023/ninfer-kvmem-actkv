#pragma once

// The launches of a prompt-wide hyper-connection read (prompt_read.cu): the normalization with the
// inject rows, the down product with its activation, and the up product with the gated mix. None
// stores the normalized stack in FP32 or the gate logits: the mix recomputes the stack's values
// from the stack and its scales.

#include "ops/common/device_multiprocessors.h"
#include "ops/common/device_tier.h"
#include "ninfer/ops/hyper_connection.h"
#include "ops/common/direct_weight.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// Whether the current card reads `tokens` tokens on these launches: the products take BF16 tensor
// cores, and the widest block 91 KiB of shared memory. A hidden size of 5120 keeps the products of
// hyper_connection.cu beyond 256 tokens on the RTX 30 series, 1-5% faster there.
[[nodiscard]] inline bool runs_prompt_read(int hidden, int tokens) {
    const DeviceTier tier = current_device_tier();
    if (tier == DeviceTier::Blackwell) { return true; }
    return tier == DeviceTier::Ampere &&
           (hidden <= 2560 || tokens <= 256 ||
            current_device_compute_capability() == kSm89ComputeCapability);
}

// The widest call whose down product launch_prompt_down takes. It reads the matrix once for 64
// tokens; wider calls are faster as one cuBLAS product over the matrix in BF16.
[[nodiscard]] constexpr int prompt_down_tokens(int hidden) { return hidden <= 2048 ? 128 : 64; }

// The partial sums launch_prompt_down keeps of each of its outputs, one for 256 inputs.
[[nodiscard]] constexpr int prompt_down_parts(int hidden) { return 4 * hidden / 256; }

struct PromptRead {
    int hidden   = 0; // 2048, 2560 or 5120, with a low rank of hidden / 8
    int tokens   = 0;
    float* stack = nullptr; // [hidden, 4, tokens]
    DirectWeight norm{};
    float eps        = 0.0F;
    bool unit_offset = true;
    float* scales    = nullptr; // [4, tokens]: each stream's reciprocal root mean square
};

// The block output a fused write adds to the stack first; y null: none.
struct PromptWrite {
    const void* y         = nullptr; // [hidden, tokens], FP32 or BF16
    bool fp32             = false;
    const float* previous = nullptr; // [4, tokens]
};

// Writes the stack (with a write), `scales`, the normalized stack rounded to BF16 and, with inject
// rows, the injection: `parts` [4, 4, tokens] takes every row's sum over every stream on the way.
// `out` may be `write.previous`.
void launch_prompt_norm(const PromptRead& read, const PromptWrite& write,
                        const HyperConnectionMatrix& inject, __nv_bfloat16* normalized,
                        float* parts, float* out, cudaStream_t stream);

// The low-rank activations `low` [hidden / 8, tokens] from the normalized stack and the `down`
// matrix, with `partial` [hidden / 8, tokens, prompt_down_parts(hidden)] on the way.
void launch_prompt_down(const PromptRead& read, const HyperConnectionMatrix& down,
                        const __nv_bfloat16* normalized, float* partial, __nv_bfloat16* low,
                        cudaStream_t stream);

// mixed [hidden, tokens] from the low-rank activations and the `up` matrix, each row's hidden / 8
// inputs contiguous.
void launch_prompt_mix(const PromptRead& read, const HyperConnectionMatrix& up,
                       const __nv_bfloat16* low, __nv_bfloat16* mixed, cudaStream_t stream);

} // namespace ninfer::ops::detail
