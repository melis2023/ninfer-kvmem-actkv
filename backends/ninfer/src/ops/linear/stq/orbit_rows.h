#pragma once

// Rows of OrbitQuant's STQ matrices as floating-point values, for the uses that are no product of
// the library (orbit_linear.h):
//
//   w[n][k] = norm[n] / sqrt(K) * unit_scale(bits) * code_scale * decode(tile)[n][k]
//
// in the matrix's input basis (RpbhInput). The decoded values are the codebook's own; a product of
// the library multiplies their INT8 codes instead.

#include "core/weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Of each `group` consecutive rows of `w`, the rows [first, first + count) in the input basis,
// rounded to BF16: out [w.n / group * count, K].
void orbit_decode_rows(const Weight& w, std::int32_t group, std::int32_t first, std::int32_t count,
                       __nv_bfloat16* out, cudaStream_t stream);

// Rows ids[0, n) of a token table, `stride` values apart, turned back out of the basis and rounded
// to BF16 values.
void orbit_table_rows(const Weight& table, const std::int32_t* ids, std::int32_t n, float* out,
                      std::int64_t stride, cudaStream_t stream);
// The same rows in BF16 words, of a table of at most 8192 columns if its basis has two rounds.
void orbit_table_rows(const Weight& table, const std::int32_t* ids, std::int32_t n,
                      __nv_bfloat16* out, std::int64_t stride, cudaStream_t stream);
// Throws unless orbit_table_rows can run `table`: a row fits a block's shared memory.
void require_orbit_table(const Weight& table);

} // namespace ninfer::ops::detail
