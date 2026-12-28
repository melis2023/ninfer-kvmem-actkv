#pragma once

// RPBH rounds whose Hadamard block is longer than the shared memory of the device holds, which
// OrbitQuant's library refuses (orbitquant::stq::cuda::rotation_supported): 16,384 FP32 values on
// GPUs before Ampere except Volta. The stages across the parts of a block run on the way into
// shared memory, so a CUDA block turns one part of a column alone and nothing needs a workspace.
// The results follow the library's definition; the order of the FP32 additions differs.

#include "core/weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Values of a part. Blocks up to this length are the library's on every device.
inline constexpr std::int32_t kOrbitLongPart = 8192;

// out = round `round` of the basis over x, both BF16 [columns, k] and distinct.
void orbit_rotate_long(const __nv_bfloat16* x, const RpbhInput& basis, std::int32_t round,
                       std::int32_t k, std::int32_t columns, __nv_bfloat16* out,
                       cudaStream_t stream);

// The last round over x and its INT8 codes [columns, k], with one FP32 scale a column: its largest
// value over 127, or its norm for a basis with a codebook.
void orbit_quantize_long(const __nv_bfloat16* x, const RpbhInput& basis, std::int32_t k,
                         std::int32_t columns, std::int8_t* codes, float* scales,
                         cudaStream_t stream);

} // namespace ninfer::ops::detail
