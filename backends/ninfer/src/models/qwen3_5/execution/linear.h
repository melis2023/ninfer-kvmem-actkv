#pragma once

#include "core/qtype.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/rotation.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"

namespace ninfer::models::qwen3_5::execution {

// Whether a proposal head's projection can store FP32 logits. Its top-1 then ranks the unrounded
// scores, so two candidates BF16 would round to one value are told apart.
[[nodiscard]] inline bool fp32_proposal_logits(const LinearParameters& head) {
    return head.weight.qtype == QType::BF16 || is_gguf(head.weight.qtype);
}

// The dtype of the vocabulary head's logits, which the sampler, argmax, draft acceptance,
// logprobs and scoring read: FP32, the unrounded sums, where the head's format writes them. BF16
// rounding turns near-equal logits into exact ties that the token id then breaks.
[[nodiscard]] inline DType target_logits_dtype(const LinearParameters& head) {
    return ops::linear_writes_fp32(head.weight.qtype) ? DType::FP32 : DType::BF16;
}

inline void project(const Tensor& input, const LinearParameters& p, Tensor& output,
                    WorkspaceArena& workspace, cudaStream_t stream,
                    InputBasis basis = InputBasis::Primal) {
    auto scope     = workspace.scope();
    const Tensor x = rotated_input(input, p.hadamard_signs, workspace, stream, basis);
    ops::linear(x, p.weight, output, p.policy, workspace, stream);
    if (p.lora != nullptr) {
        // The adapter was trained on the projection's own input, before any rotation.
        Tensor z = workspace.alloc(DType::FP32, {p.lora->a.ne[0], input.ne[1]});
        ops::lora_apply(input, p.lora->a, p.lora->b, output, z, p.lora->scale, stream);
    }
}

// `wide_verification` keeps the neural path's residual activation precision in a wide
// single-row copy verification (see residual_projection_policy).
// `vector_input`: the GGUF q8_1 vector activation of `input` in the form ops::gguf_vector_input
// names for the weight, read where the product takes `input` as it is.
inline void project_add(const Tensor& input, const LinearParameters& p, Tensor& residual,
                        WorkspaceArena& workspace, cudaStream_t stream,
                        InputBasis basis = InputBasis::Primal, bool wide_verification = false,
                        const void* vector_input = nullptr) {
    auto scope     = workspace.scope();
    const Tensor x = rotated_input(input, p.hadamard_signs, workspace, stream, basis);
    ops::linear_add(x, p.weight, residual, residual_projection_policy(p, wide_verification),
                    workspace, stream, x.data == input.data ? vector_input : nullptr);
}

// The form of the GGUF q8_1 vector activation of its input that every product of an input
// projection reads at `tokens` columns (ops::gguf_vector_input, one form for all its parts), or
// None: the op that produces the input in the basis the parts read then writes it
// (ops::rmsnorm_quantize, gdn_norm_gating_proj, the Hadamard producers).
[[nodiscard]] inline ops::GgufVectorInput
vector_input_form(const ops::ProjectionWeights& projection, std::int32_t tokens) {
    const auto* parts = std::get_if<ops::PartProjectionWeights>(&projection);
    if (parts == nullptr || parts->parts.empty()) { return ops::GgufVectorInput::None; }
    const auto form = ops::gguf_vector_input(parts->parts.front().weight, tokens);
    for (const auto& part : parts->parts) {
        if (ops::gguf_vector_input(part.weight, tokens) != form) {
            return ops::GgufVectorInput::None;
        }
    }
    return form;
}

inline void project_swiglu(const Tensor& input, const LinearParameters& p, Tensor& output,
                           WorkspaceArena& workspace, cudaStream_t stream,
                           InputBasis basis = InputBasis::Primal) {
    auto scope     = workspace.scope();
    const Tensor x = rotated_input(input, p.hadamard_signs, workspace, stream, basis);
    ops::linear_swiglu(x, p.weight, output, p.policy, workspace, stream);
}

} // namespace ninfer::models::qwen3_5::execution
