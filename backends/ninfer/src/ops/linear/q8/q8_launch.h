#pragma once

#include "core/weight.h"
#include "core/tensor.h"
#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops::detail {

using Q8Launch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

void launch_q8_gemv_n2048_k16384(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_simt_r8_c4(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_simt_r8_c8(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_mma_r32_c64(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_mma_r32_c96(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_mma_r32_c128(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_mma_r48_c64(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_mma_r64_c96(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_mma_r64_c128(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_mma_r96_c96(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_mma_r128_c64(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_mma_r128_c80(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_mma_r64x16_c48_k128_a1(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_mma_r64x32_c64_k128_a1(const Tensor&, const Weight&, Tensor&, cudaStream_t);

// Unified-template launches (ops/linear/common/route_table.h selects their table).
void launch_q8_a16_gemv_r4_w1_k16384(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_a16_simt_r8_t4(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_a16_simt_r8_t8(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_a16_mma_r32_t64(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_a16_mma_r32_t96(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_a16_mma_r32_t128(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_a16_mma_r48_t64(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_a16_mma_r64_t96(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_a16_mma_r64_t128(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_a16_mma_r96_t96(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_a16_mma_r128_t64(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_a16_mma_r128_t80(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_a16_mma_r64x16_t48_k128_a1(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_a16_mma_r64x32_t64_k128_a1(const Tensor&, const Weight&, Tensor&, cudaStream_t);

void launch_q8_a16_simt_r4_t4_w2_g16_s2(const Tensor&, const Weight&, Tensor&, cudaStream_t);

// The rows kernel (q8_a16_rows.cuh) for BF16 or FP32 results: one to kQ8RowsColumns columns a
// launch, each column the bytes of a call of that column alone. q8_rows_supported: K in whole
// scale groups.
inline constexpr std::int32_t kQ8RowsColumns = 8;
[[nodiscard]] bool q8_rows_supported(const Weight&);
void launch_q8_a16_rows_w4_r4(const Tensor&, const Weight&, Tensor&, cudaStream_t);

// Products of one x of up to kQ8RowsColumns columns with results of one type (BF16 for the rows
// kernel) and equal padded widths: every four share a launch, each with the bytes of a launch of
// its own.
struct Q8RowsProduct {
    const Weight* weight = nullptr;
    Tensor* out          = nullptr;
    std::int32_t row     = 0; // the first of out's rows it writes
};

void launch_q8_a16_rows_together(const Tensor& x, std::span<const Q8RowsProduct> list,
                                 cudaStream_t stream);

// The tile kernel takes the same products with K a multiple of 1024. q8_tile_route selects it
// on Blackwell from kQ8TileColumns columns through kQ8RowsColumns. The tensor-core reduction
// can differ from the rows kernel in the last bits.
inline constexpr std::int32_t kQ8TileColumns = 5;
void launch_q8_a16_tiles(const Tensor& x, std::span<const Q8RowsProduct> list, cudaStream_t stream);
void launch_q8_a16_sliced_r16_t16_w8_s2(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_a16_sliced_r16_t16_w4_s2(const Tensor&, const Weight&, Tensor&, cudaStream_t);
void launch_q8_a16_sliced_r16_t32_w4_s2(const Tensor&, const Weight&, Tensor&, cudaStream_t);
} // namespace ninfer::ops::detail
