#pragma once

#include "ggml_bridge_args.h"

#include <cuda_runtime.h>

namespace ninfer::ops::gguf {

inline constexpr char kGroupedQ5Key[] = "gguf_grouped_columns/q5_k";

// Each token has one vector activation and one FP32 output per group, in group order.
// Returns false without launching when the ordinary routed product should handle it.
[[nodiscard]] bool try_grouped_q5(const MoeTable& table, int groups, int tokens,
                                  const void* activation, float* output, cudaStream_t stream);

} // namespace ninfer::ops::gguf
