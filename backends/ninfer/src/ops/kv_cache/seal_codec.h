#pragma once

// Host entry points of the SealKV seal3/seal4 block codec (seal_layout.h). The encoder takes
// 16 x 256 BF16 values a block and writes one coded block; the decoder rebuilds the rows in the
// rotated domain the attention kernels consume.

#include "ops/kv_cache/seal_layout.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

// `rows` holds `blocks` x 16 x 256 BF16 values, row-major; `out` holds `blocks` coded blocks.
void seal_encode_blocks2(const __nv_bfloat16* rows, std::uint8_t* out, int blocks,
                         cudaStream_t stream);
void seal_encode_blocks3(const __nv_bfloat16* rows, std::uint8_t* out, int blocks,
                         cudaStream_t stream);
void seal_encode_blocks4(const __nv_bfloat16* rows, std::uint8_t* out, int blocks,
                         cudaStream_t stream);

// `in` holds `blocks` coded blocks; `rows` receives `blocks` x 16 x 256 floats, row-major, still
// rotated by the D256 Hadamard the encoder applied.
void seal_decode_blocks2(const std::uint8_t* in, float* rows, int blocks, cudaStream_t stream);
void seal_decode_blocks3(const std::uint8_t* in, float* rows, int blocks, cudaStream_t stream);
void seal_decode_blocks4(const std::uint8_t* in, float* rows, int blocks, cudaStream_t stream);

} // namespace ninfer::ops
