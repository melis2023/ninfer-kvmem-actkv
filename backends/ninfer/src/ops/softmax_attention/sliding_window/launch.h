#pragma once

#include "ninfer/ops/sliding_window_attention.h"

namespace ninfer::ops::detail {

inline constexpr std::int32_t kSlidingWindowMaxSplits = 32;

enum class SlidingWindowAttentionRoute {
    Direct,
    SplitKv,
};

// The registered head geometries of 128 lanes: 32 query heads over 8 KV heads (T up to 16), and
// 16 over 2 (T up to 8, one MMA row tile of 64 query rows a KV head).
[[nodiscard]] bool sliding_window_attention_heads_registered(AttentionHeadGeometry geometry);
[[nodiscard]] std::int32_t sliding_window_attention_max_tokens(AttentionHeadGeometry geometry);

struct SlidingWindowAttentionPlan {
    SlidingWindowAttentionRoute route;
    std::int32_t query_heads;
    std::int32_t kv_heads;
    std::int32_t tokens;
    std::int32_t warps;
    std::int32_t key_block;
    std::int32_t reduce_warps;
    std::int32_t split_capacity;
    std::int32_t max_context;
    std::int32_t window;
    bool causal;
};

[[nodiscard]] SlidingWindowAttentionPlan sliding_window_attention_resolve_plan(
    AttentionHeadGeometry geometry, std::uint32_t window, SlidingWindowMask mask,
    std::int32_t tokens, std::int32_t batch, SlidingWindowAttentionExecutionEnvelope envelope);
[[nodiscard]] const char* sliding_window_attention_route_name(SlidingWindowAttentionRoute route);

void sliding_window_attention_launch(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                     const Tensor& positions, const Tensor& valid_columns,
                                     const Tensor& lanes, float scale,
                                     const CyclicKVCacheLayerView& context,
                                     const SlidingWindowAttentionPlan& plan, Tensor& partial_acc,
                                     Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                     cudaStream_t stream,
                                     const Tensor& min_positions = {});

} // namespace ninfer::ops::detail
