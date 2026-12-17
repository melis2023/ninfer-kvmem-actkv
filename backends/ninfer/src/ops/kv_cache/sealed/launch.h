#pragma once

// The kernels that seal pages from an edge store as kv_cache_seal.cpp calls them.

#include "ops/kv_cache/sealed/format.h"

#include <cuda_runtime_api.h>

#include <cstdint>

namespace ninfer::ops::sealed {

// One KV role of one layer: the edge page and the sealed page of its first KV head.
struct SealJob {
    const std::uint8_t* source = nullptr;
    std::uint8_t* destination  = nullptr;
};

inline constexpr int kSealJobs = 64;

// Seals `count` pages (at most kSealJobs) of one role across `heads` KV heads, whose edge
// pages lie `source_stride` bytes apart.
void launch_seal(const SealJob* jobs, std::int32_t count, bool values, Format format,
                 std::int32_t head_dim, std::int32_t heads, std::int64_t source_stride,
                 cudaStream_t stream);

void load_seal(std::int32_t head_dim, Format format);

} // namespace ninfer::ops::sealed
