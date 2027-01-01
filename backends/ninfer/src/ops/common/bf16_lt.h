#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {
class DeviceArena;
}

namespace ninfer::ops::detail::bf16_lt {

// Resolve the exact width before the generic plan, for the loaded Lt version.
[[nodiscard]] std::string_view projection_schedule(int m, int n, int k, int ld, cudaDataType_t out,
                                                    bool scaled, bool allow_split);

// Eager calibration only. Return unique, checked, version-qualified zero-workspace plans.
[[nodiscard]] std::vector<std::string> projection_candidates(int m, int n, int k, cudaDataType_t out);

// Only the general Linear overload with a caller-owned arena can use FP32 split-K scratch.
[[nodiscard]] std::size_t split_workspace_bytes(int n, int k, int first, int last);
[[nodiscard]] bool try_split(const void* x, const void* w, void* y, int m, int n, int k,
                             DeviceArena& workspace, cudaStream_t stream);

// Try a profiled zero-workspace BF16 product. False leaves the caller's GEMM in charge.
// The optional device scalars are the adjacent alpha and beta of a scaled projection.
[[nodiscard]] bool try_projection(const void* x, const void* w, void* y, int m, int n, int k,
                                  int ld, cudaDataType_t out, cudaStream_t stream,
                                  const float* device_scalars = nullptr);

} // namespace ninfer::ops::detail::bf16_lt
