#pragma once

// Rows on their way into a sealed cache: rotated, rounded to INT8 and stored in the fragment order
// the attention reads (docs/maintainer/sealed-kv.md). One warp a row.

#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/kv_cache/sealed/format.h"
#include "ops/softmax_attention/dense/sealed/launch.h"
#include "ops/softmax_attention/dense/sealed/rotate.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace ninfer::ops::sealed {

// The live columns of batch row `batch`.
__device__ __forceinline__ int live_columns(const Call& call, int batch) {
    return call.valid_columns == nullptr ? call.width
                                         : max(0, min(call.width, call.valid_columns[batch]));
}

// The block table of batch row `batch`.
__device__ __forceinline__ const std::int32_t* block_table(const Call& call, int batch) {
    return call.table_rows == nullptr
               ? call.tables
               : call.tables +
                     static_cast<std::int64_t>(call.table_rows[batch]) * call.table_stride;
}

// The edge-store slot of batch row `batch`.
__device__ __forceinline__ int edge_slot(const Call& call, int batch) {
    return call.slots == nullptr ? call.slot : call.slots[batch];
}

__device__ __forceinline__ std::uint8_t* edge_page(const EdgeArea& area, int head_dim, int slot,
                                                   int head, int page) {
    return area.data + area.slot_bytes * slot +
           static_cast<std::int64_t>(sealed_kv_edge_page_bytes(head_dim)) *
               (head * area.pages + page);
}

// Row `row` of `rows` rotated into values, and its largest magnitude.
template <int D>
__device__ __forceinline__ float load_rotated(const Rows& rows, std::int64_t row, int lane,
                                              float (&values)[D / 32]) {
    const auto load = [&](const auto* from, const auto& decode) {
        from += row * D + lane;
#pragma unroll
        for (int i = 0; i < D / 32; ++i) { values[i] = decode(from[32 * i]); }
    };
    if (rows.type == RowType::Bf16) {
        load(static_cast<const __nv_bfloat16*>(rows.data),
             [](__nv_bfloat16 x) { return __bfloat162float(x); });
    } else if (rows.type == RowType::F16) {
        load(static_cast<const __half*>(rows.data), [](__half x) { return __half2float(x); });
    } else {
        load(static_cast<const float*>(rows.data), [](float x) { return x; });
    }
    rotate_row<D>(values, lane);
    float widest = 0.0F;
#pragma unroll
    for (int i = 0; i < D / 32; ++i) { widest = fmaxf(widest, fabsf(values[i])); }
    return warp_max(widest);
}

__device__ __forceinline__ int byte_code(float x, float inverse) {
    return max(-127, min(127, __float2int_rn(x * inverse)));
}

// Stores row `source_row` of a caller's keys or values as row `row` of the edge pages given (null
// pages are skipped).
template <int D>
__device__ __forceinline__ void
store_edge_row(const Rows& source, std::int64_t source_row, bool value, ValueOrder order, int row,
               std::uint8_t* first, std::uint8_t* second, int lane) {
    float values[D / 32];
    const float widest = load_rotated<D>(source, source_row, lane, values);
    // Codes follow from the scale as stored.
    const __nv_bfloat16 scale = __float2bfloat16_rn(widest / 127.0F);
    const float represented   = __bfloat162float(scale);
    const float inverse       = represented > 0.0F ? 1.0F / represented : 0.0F;
    const int scale_at        = kPageRows * D + 2 * row_scale_index(row);
    if (lane == 0) {
        if (first != nullptr) { *reinterpret_cast<__nv_bfloat16*>(first + scale_at) = scale; }
        if (second != nullptr) { *reinterpret_cast<__nv_bfloat16*>(second + scale_at) = scale; }
    }
#pragma unroll
    for (int i = 0; i < D / 32; ++i) {
        const int d  = lane + 32 * i;
        const int at = value ? decoded_value_byte(order, D, row, d) : decoded_key_byte(D, row, d);
        const auto code = static_cast<std::uint8_t>(byte_code(values[i], inverse) + kByteBias);
        if (first != nullptr) { first[at] = code; }
        if (second != nullptr) { second[at] = code; }
    }
}

// Stores row `source_row` of a caller's queries as row `row` of the 16-row tile `tile`. `scale` is
// the attention's.
template <int D>
__device__ __forceinline__ void store_query_row(const Rows& source, std::int64_t source_row,
                                                const Queries& queries, std::int64_t tile, int row,
                                                float scale, int lane) {
    float values[D / 32];
    const float widest  = load_rotated<D>(source, source_row, lane, values);
    const float unit    = widest * (1.0F / 127.0F);
    const float inverse = widest > 0.0F ? 127.0F / widest : 0.0F;
    const int set       = row >> 3;
    std::uint8_t* codes = queries.codes + tile * 16 * D;
    int sum             = 0;
#pragma unroll
    for (int i = 0; i < D / 32; ++i) {
        const int d    = lane + 32 * i;
        const int code = byte_code(values[i], inverse);
        sum += code;
        const int fragment = ((row & 7) * 4 + ((d >> 2) & 3)) * 16 + (d >> 5) * 512;
        codes[fragment + (2 * ((d >> 4) & 1) + set) * 4 + (d & 3)] =
            static_cast<std::uint8_t>(code);
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        queries.scales[tile * 16 + row] = unit * scale * kLog2e;
        queries.sums[tile * 16 + row]   = sum;
    }
}

} // namespace ninfer::ops::sealed
