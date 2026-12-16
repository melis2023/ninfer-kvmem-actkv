#pragma once

// Pascal's small-T partial launches (BF16, INT8 family, FP8/NVFP4/K8V4), called by the causal
// attention host launchers when current_device_pascal().

#include "ops/softmax_attention/dense/causal_cache/cache_input.h"
#include "ops/softmax_attention/dense/causal_cache/small_t_partial_launch.h"

namespace ninfer::ops::detail {

template <typename Geometry, typename CacheInput>
void launch_small_t_bf16_sm60(const SmallTPartialLaunch& launch, CacheInput input);

template <typename Geometry, typename CacheInput, bool KeyFp8, bool ValueFp8>
void launch_small_t_quantized_sm60(const SmallTPartialLaunch& launch, CacheInput input);

} // namespace ninfer::ops::detail
