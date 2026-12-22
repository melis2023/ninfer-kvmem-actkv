#pragma once

#include "ninfer/ops/sparse_moe.h"
#include "ops/sparse_moe/small_t/sparse_moe_small_t.h"
#include "ops/sparse_moe/prefill/sparse_moe_prefill.h"
#include "core/expert_delivery.h"

namespace ninfer::ops::detail {

// SparseMoe over delivered routed experts: tables hold [gate/up code, high, scale, divisor,
// down ...][256] per layer. One delivery call per slice: below the prefill frontier the Small-T
// arithmetic runs the cached pairs while the rest arrive, then the missing ones; at and above it
// the grouped prefill waits for the whole slice's experts (one call per bounded native slice).
// The delivery needs top * kSparseMoePrefillSliceMax pairs.

// Whether a streamed call of `tokens` columns runs the grouped prefill: from the codec's prefill
// frontier on, except a call of up to kSparseMoeStreamSmallTMax columns with `small_t_wide` (a
// decode or verification call of Q4, Q5, Q6 or Q8 experts the delivery can miss), which runs the
// Small-T arithmetic so its cached pairs need not wait for its misses and the CPU can take a
// share. Such a call rounds as Small-T does, not as the resident experts' prefill route at the
// same width.
[[nodiscard]] bool sparse_moe_stream_uses_prefill(std::int32_t tokens, QType routed_gate_up,
                                                  QType routed_down, bool small_t_wide) noexcept;
// Workspace of one streamed call of `tokens` columns.
[[nodiscard]] std::size_t sparse_moe_stream_workspace_bytes(std::int32_t tokens, QType routed_gate_up,
                                                            QType routed_down,
                                                            bool small_t_wide = false, int top = 8);
// `route_bias` above 0: the routers' bias toward the experts the delivery holds
// (ExpertDelivery::route_bias, core/expert_route_bias.h). `small_t_wide`:
// sparse_moe_stream_uses_prefill.
void sparse_moe_stream(const Tensor& x, const SparseMoeWeights& weights, Tensor& destination,
                       ExpertDelivery& delivery, std::size_t layer, WorkspaceArena& workspace,
                       cudaStream_t stream, float route_bias = 0, bool small_t_wide = false);

void sparse_moe_stream_prefill(const Tensor& x, const SparseMoeWeights& weights,
                               Tensor& destination, const SparseMoePrefillPlan& plan,
                               const SparseMoePrefillWorkspace& workspace, ExpertDelivery& delivery,
                               std::size_t layer, cudaStream_t stream, float route_bias = 0);

void sparse_moe_stream_route(const Tensor& x, const Weight& router,
                              const SparseMoeSmallTWorkspace& workspace, cudaStream_t stream,
                              const ExpertRouteBias& held = {}, int top = 8,
                              bool normalize_trained = false);
void sparse_moe_stream_decode_route(const Tensor& x, const Weight& router,
                                     const SparseMoeSmallTWorkspace& workspace,
                                     cudaStream_t stream, const ExpertRouteBias& held = {});
void sparse_moe_stream_experts(const Tensor& x, const SparseMoeWeights& weights,
                                const void* const* tables, const std::int32_t* ids,
                                const float* alpha, const float* shared_scale,
                                float* activations, float* products, bool shared,
                                cudaStream_t stream);
// After the missing pairs: the CPU's product rows of the call (ExpertDelivery::Call::products,
// when *cpu is nonzero) into their pairs' slots of `products`.
void sparse_moe_stream_place(const std::int32_t* ids, const std::int32_t* cached,
                             const std::int32_t* missing, const std::int32_t* cpu,
                             const void* rows, std::int32_t pairs, int top, float* products,
                             cudaStream_t stream);
void sparse_moe_stream_merge(const float* products, int top, Tensor& destination, cudaStream_t stream);

} // namespace ninfer::ops::detail
