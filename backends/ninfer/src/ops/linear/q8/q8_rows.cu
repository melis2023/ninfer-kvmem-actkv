#include "ops/linear/q8/q8_a16_rows.cuh"
#include "ops/linear/q8/q8_a16_tile.cuh"
#include "ops/linear/q8/q8_launch.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// Four warps of four rows each, one phase of a row in flight: the fastest of the six schedules
// compared on an RTX 5090 over Qwen4-35B-A3B's projections (warps x rows 8x4, 4x4, 4x8, 4x2, 8x2,
// and 4x4 with two phases in flight).
using Schedule = Q8A16RowsSchedule<4, 4, 1>;
static_assert(Schedule::kMaxTokens == kQ8RowsColumns);

} // namespace

bool q8_rows_supported(const Weight& w) { return w.k % 32 == 0; }

void launch_q8_a16_rows_w4_r4(const Tensor& x, const Weight& w, Tensor& out,
                              cudaStream_t stream) {
    const Q8LinearOperands operands = q8_linear_operands(x, w);
    if (out.dtype == DType::FP32) {
        launch_q8_a16_rows<Schedule>(operands, LinearFp32Output{static_cast<float*>(out.data), w.n},
                                     LinearIdentityEpilogue{}, stream);
        return;
    }
    launch_q8_a16_rows<Schedule>(
        operands, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
        LinearIdentityEpilogue{}, stream);
}

void launch_q8_a16_rows_together(const Tensor& x, std::span<const Q8RowsProduct> list,
                                 cudaStream_t stream) {
    for (std::size_t first = 0; first < list.size(); first += kQ8RowsTogether) {
        const auto group =
            list.subspan(first, std::min<std::size_t>(kQ8RowsTogether, list.size() - first));
        const std::int32_t padded_k = group.front().weight->padded_shape[1];
        Q8RowsProducts products{};
        int blocks = 0;
        for (const Q8RowsProduct& product : group) {
            const Q8LinearOperands operands = q8_linear_operands(x, *product.weight);
            validate_q8_operands(operands);
            if (product.out->dtype != DType::BF16 || operands.tokens > Schedule::kMaxTokens ||
                operands.k != x.ne[0] || operands.padded_k != padded_k) {
                throw std::invalid_argument("Q8 rows: a product outside the shared launch");
            }
            const int i             = products.count++;
            products.codes[i]       = operands.codes;
            products.scales[i]      = operands.scales;
            products.out[i]         = static_cast<__nv_bfloat16*>(product.out->data) + product.row;
            products.stride[i]      = product.out->ne[0];
            products.rows[i]        = operands.rows;
            products.first_block[i] = blocks;
            blocks += div_up(operands.rows, Schedule::kBlockRows);
        }
        launch_q8_a16_rows_together<Schedule>(static_cast<const __nv_bfloat16*>(x.data), products,
                                              blocks, x.ne[0], padded_k, x.ne[1], stream);
    }
}

void launch_q8_a16_tiles(const Tensor& x, std::span<const Q8RowsProduct> list,
                         cudaStream_t stream) {
    for (std::size_t first = 0; first < list.size(); first += kQ8RowsTogether) {
        const auto group =
            list.subspan(first, std::min<std::size_t>(kQ8RowsTogether, list.size() - first));
        const DType type            = group.front().out->dtype;
        const std::int32_t padded_k = group.front().weight->padded_shape[1];
        Q8RowsProducts products{};
        int blocks = 0;
        for (const Q8RowsProduct& product : group) {
            const Q8LinearOperands operands = q8_linear_operands(x, *product.weight);
            validate_q8_operands(operands);
            if (product.out->dtype != type || operands.tokens > kQ8RowsColumns ||
                operands.k != x.ne[0] || operands.k % kQ8TileInputs != 0 ||
                operands.padded_k != padded_k) {
                throw std::invalid_argument("Q8 tiles: a product outside the shared launch");
            }
            const int i             = products.count++;
            products.codes[i]       = operands.codes;
            products.scales[i]      = operands.scales;
            products.out[i]         = static_cast<std::byte*>(product.out->data) +
                                      std::size_t(product.row) * dtype_size(type);
            products.stride[i]      = product.out->ne[0];
            products.rows[i]        = operands.rows;
            products.first_block[i] = blocks;
            blocks += div_up(operands.rows, kQ8TileRows);
        }
        pdl::launch_arch(dim3(static_cast<unsigned>(blocks)), dim3(kQ8TileSlices * 32), 0, stream,
                         type == DType::FP32 ? q8_a16_tile_kernel<true> : q8_a16_tile_kernel<false>,
                         static_cast<const __nv_bfloat16*>(x.data), products, x.ne[0], padded_k,
                         x.ne[1]);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::detail
