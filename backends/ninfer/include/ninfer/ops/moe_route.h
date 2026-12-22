#pragma once

#include "core/arena.h"
#include "core/expert_route_bias.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * The router of Qwen3.8-Flash-Next's MoE (512 experts, or the 256 an expert-pruned release keeps)
 * and of Qwen4-35B-A3B's (256 experts) with its shared-expert gate, for `tokens` columns of the
 * block input m (BF16 or FP32 [H, tokens]; FP32 keeps the activation unrounded, which the
 * selection is sensitive to), choosing K experts a token:
 *
 *   logits = router . m                       router BF16 [H, E], K <= E <= 512
 *   p      = softmax(logits)                  over the E experts
 *   ids    = the K largest p (ties to the lower expert index), in decreasing p
 *   weights[j] = p[ids[j]] / sum_k p[ids[k]]
 *   shared = sigmoid(shared_gate . m)         shared_gate BF16 [H]
 *
 * H is 2560 (Flash-Next) or 2048 (Qwen4-35B-A3B), K is 1..16. A positive normalization_top
 * replaces K in the denominator only (token-alpha). It excludes held-expert bias.
 * Outputs: `ids` I32 [K, tokens], `weights`
 * FP32 [K, tokens], `shared` FP32 [tokens]. The oracle evaluates in FP64 from the represented
 * inputs; ids must match it up to experts whose FP64 logits tie the K-th within 1e-5, weights and
 * shared are compared as FP32. The logits pass through FP32 workspace.
 */
[[nodiscard]] std::size_t moe_route_workspace_bytes(std::int32_t tokens, std::int32_t experts,
                                                    std::int32_t hidden);

/**
 * `done`, when given, is a device counter that is zero before the call and that no other call
 * uses at the same time; the call leaves it at zero. With it, up to eight tokens at the trained K select
 * without a launch of its own. ids, weights and shared have the same bits either way.
 */
/**
 * With `held` (the route bias, core/expert_route_bias.h), ids are the K largest p + held.bias for
 * a held expert (p alone for the others), weighted as without.
 */
/**
 * With `update` (a loop adapter's low-rank router update, docs/looped-qwen.md), the expert logits
 * take it before the softmax:
 *
 *   logits[e, t] += sum_r up[r, e] * g[r] * u[rank_offset + r, t],
 *   g[r] = scale * (1 + pass[r] + remaining[r])
 *
 * u FP32 [>= rank_offset + R, tokens] contiguous (lowrank_project's product of m), up FP32 [R, E]
 * contiguous with R a multiple of four up to 128, pass and remaining FP32 [R] or empty. The shared
 * gate's logit takes none. The update is summed in FP32 and added to each FP32 logit once; the
 * oracle adds it in FP64.
 */
struct RouteLogitUpdate {
    Tensor u;
    std::int32_t rank_offset = 0;
    Tensor up;
    Tensor pass, remaining;
    float scale = 1.0F;
};

/**
 * Inside a pdl::ArchScope the router's kernel starts under the kernel before it (core/pdl_arch.cuh)
 * in a call of several tokens, and in a call of one token with `early`: for a caller whose next
 * kernel waits for the routes before it reads anything. The results do not depend on it.
 */
void moe_route(const Tensor& m, const Tensor& router, const Tensor& shared_gate,
               WorkspaceArena& workspace, Tensor& ids, Tensor& weights, Tensor& shared,
               cudaStream_t stream, std::uint32_t* done = nullptr, const ExpertRouteBias& held = {},
               const RouteLogitUpdate* update = nullptr, bool early = false,
               std::int32_t normalization_top = 0);

} // namespace ninfer::ops
