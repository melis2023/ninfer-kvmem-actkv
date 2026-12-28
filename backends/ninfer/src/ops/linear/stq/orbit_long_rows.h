#pragma once

// The last RPBH round and the INT8 codes of a few long rows. OrbitQuant's kernel turns a whole row
// in one CUDA block, whose multiprocessor then works alone; here a row's Hadamard blocks share out
// the device, and a second launch writes the codes once the row's largest value is known. The bits
// are those of the library's kernel.

#include "core/weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// Bytes of the workspace of orbit_quantize_parts for calls of up to `columns` columns, 0 where no
// such call takes it.
[[nodiscard]] std::size_t orbit_parts_bytes(std::int32_t k, std::int32_t columns);

// orbit_quantize of round basis.rounds - 1 where that is the faster way, else false.
[[nodiscard]] bool orbit_quantize_parts(const __nv_bfloat16* x, const RpbhInput& basis,
                                        std::int32_t k, std::int32_t columns, void* workspace,
                                        std::int8_t* codes, float* scales, cudaStream_t stream);

} // namespace ninfer::ops::detail
