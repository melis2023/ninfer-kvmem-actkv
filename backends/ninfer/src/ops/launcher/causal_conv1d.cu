// ninfer::ops - causal_conv1d launcher: grid/block/stream configuration + kernel launch.
#include "ops/launcher/causal_conv1d.h"

#include "ops/common/math.h"
#include "ops/kernel/causal_conv1d.cuh"
#include "core/device_launch.h" // CUDA_CHECK

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {

// The small-T routes launch one thread per channel and token in one block, so the bound and the
// channel tile together may not exceed the hardware block ceiling.
static_assert(kCausalConvChannelTile * kCausalConvParallelMaxTokens <= 1024,
              "small-T block would exceed 1024 threads");
namespace {

int grid_for(std::int64_t n, int block, const char* label) {
    const std::int64_t grid = div_up(n, static_cast<std::int64_t>(block));
    if (grid > std::numeric_limits<int>::max()) {
        throw std::overflow_error(std::string("causal_conv1d: ") + label +
                                  " grid exceeds CUDA limit");
    }
    return static_cast<int>(std::max<std::int64_t>(1, grid));
}

int prefill_output_grid_for(std::int32_t C, std::int32_t T, int block) {
    const std::int64_t c_blocks =
        div_up(static_cast<std::int64_t>(C), static_cast<std::int64_t>(block));
    const std::int64_t grid = c_blocks * static_cast<std::int64_t>(T);
    if (grid > std::numeric_limits<int>::max()) {
        throw std::overflow_error("causal_conv1d: prefill output grid exceeds CUDA limit");
    }
    return static_cast<int>(std::max<std::int64_t>(1, grid));
}

} // namespace

void causal_conv1d_prefill_launch(const Tensor& x, const Tensor& weight,
                                  const Tensor& conv_state_in, Tensor& conv_state_out, Tensor& out,
                                  cudaStream_t stream) {
    constexpr int kOutputBlock  = 256;
    constexpr int kChannelBlock = 256;
    constexpr int kPairBlock    = 256;
    const std::int32_t C        = x.ne[0];
    const std::int32_t T        = x.ne[1];
    const auto x_addr           = reinterpret_cast<std::uintptr_t>(x.data);
    const auto w_addr           = reinterpret_cast<std::uintptr_t>(weight.data);
    const auto in_addr          = reinterpret_cast<std::uintptr_t>(conv_state_in.data);
    const auto out_state_addr   = reinterpret_cast<std::uintptr_t>(conv_state_out.data);
    const auto out_addr         = reinterpret_cast<std::uintptr_t>(out.data);

    if (weight.dtype == DType::FP32) {
        const CausalConvContiguousOutput<__nv_bfloat16> out_map{
            static_cast<__nv_bfloat16*>(out.data), C};
        causal_conv1d_prefill_kernel<<<prefill_output_grid_for(C, T, kOutputBlock), kOutputBlock, 0,
                                       stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const float*>(weight.data),
            static_cast<const __nv_bfloat16*>(conv_state_in.data), out_map, C, T);
        CUDA_CHECK(cudaGetLastError());
    } else if (((x_addr | w_addr | in_addr | out_state_addr | out_addr) &
                (alignof(__nv_bfloat162) - 1)) == 0 &&
               (C & 1) == 0) {
        const CausalConvContiguousOutput<__nv_bfloat162> out_map{
            reinterpret_cast<__nv_bfloat162*>(out.data), C / 2};
        causal_conv1d_prefill_pairs_kernel<<<prefill_output_grid_for(C / 2, T, kPairBlock),
                                             kPairBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<const __nv_bfloat16*>(conv_state_in.data), out_map, C, T);
        CUDA_CHECK(cudaGetLastError());
    } else {
        const CausalConvContiguousOutput<__nv_bfloat16> out_map{
            static_cast<__nv_bfloat16*>(out.data), C};
        causal_conv1d_prefill_kernel<<<prefill_output_grid_for(C, T, kOutputBlock), kOutputBlock, 0,
                                       stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<const __nv_bfloat16*>(conv_state_in.data), out_map, C, T);
        CUDA_CHECK(cudaGetLastError());
    }

    causal_conv1d_prefill_state_kernel<<<grid_for(C, kChannelBlock, "prefill state"), kChannelBlock,
                                         0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(conv_state_in.data),
        static_cast<__nv_bfloat16*>(conv_state_out.data), C, T);
    CUDA_CHECK(cudaGetLastError());
}

void causal_conv1d_smallt_launch(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                                 Tensor& conv_state_out, Tensor& out, cudaStream_t stream) {
    if (weight.dtype == DType::FP32) {
        causal_conv1d_prefill_launch(x, weight, conv_state_in, conv_state_out, out, stream);
        return;
    }
    const std::int32_t C = x.ne[0];
    const std::int32_t T = x.ne[1];
    const dim3 block(kCausalConvChannelTile, static_cast<unsigned int>(T));
    const int grid = grid_for(C, kCausalConvChannelTile, "small-T");

    const CausalConvContiguousOutput<__nv_bfloat16> out_map{static_cast<__nv_bfloat16*>(out.data),
                                                            C};
    ninfer::pdl::launch_arch(
        dim3(static_cast<unsigned>(grid)), block, 0, stream,
        causal_conv1d_smallt_kernel<CausalConvContiguousOutput<__nv_bfloat16>>,
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<const __nv_bfloat16*>(conv_state_in.data),
        static_cast<__nv_bfloat16*>(conv_state_out.data), out_map, C, T, CausalConvGating{},
        static_cast<const std::int32_t*>(nullptr), std::int64_t{0});
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// The three destinations' map: compile-time rows for the whole-layer profiles, run-time otherwise.
template <class Element, class Launch>
void with_split_output(Element* out0, Element* out1, Element* out2,
                       const CausalConvSplitGeometry& rows, std::int32_t divisor,
                       const Launch& launch) {
    if (rows == CausalConvSplitGeometry{2048, 2048, 4096}) {
        if (divisor == 1) {
            launch(CausalConvSplitOutput3<Element, 2048, 2048, 4096>{out0, out1, out2});
        } else {
            launch(CausalConvSplitOutput3<Element, 1024, 1024, 2048>{out0, out1, out2});
        }
        return;
    }
    if (rows == CausalConvSplitGeometry{2048, 2048, 6144}) {
        if (divisor == 1) {
            launch(CausalConvSplitOutput3<Element, 2048, 2048, 6144>{out0, out1, out2});
        } else {
            launch(CausalConvSplitOutput3<Element, 1024, 1024, 3072>{out0, out1, out2});
        }
        return;
    }
    launch(CausalConvSplitOutput3Dynamic<Element>{out0, out1, out2, rows.rows0 / divisor,
                                                  rows.rows1 / divisor, rows.rows2 / divisor});
}

void require_split_cover(const CausalConvSplitGeometry& rows, std::int32_t channels) {
    if (rows.rows0 + rows.rows1 + rows.rows2 != channels) {
        throw std::invalid_argument("causal_conv1d: split geometry does not cover the channels");
    }
}

} // namespace

void causal_conv1d_smallt_split_launch(const Tensor& x, const Tensor& weight,
                                       const Tensor& conv_state_in, Tensor& conv_state_out,
                                       Tensor& out0, Tensor& out1, Tensor& out2,
                                       CausalConvSplitGeometry geometry, cudaStream_t stream,
                                       const CausalConvGating* gating) {
    if (weight.dtype == DType::FP32) {
        if (gating != nullptr) {
            throw std::invalid_argument("causal_conv1d: fused gating needs the small-T kernel");
        }
        causal_conv1d_prefill_split_launch(x, weight, conv_state_in, conv_state_out, out0, out1,
                                           out2, geometry, stream);
        return;
    }
    const std::int32_t C = x.ne[0];
    const std::int32_t T = x.ne[1];
    require_split_cover(geometry, C);
    const dim3 block(kCausalConvChannelTile, static_cast<unsigned int>(T));
    const CausalConvGating gates = gating != nullptr ? *gating : CausalConvGating{};
    const int grid = grid_for(C, kCausalConvChannelTile, "small-T") + (gates.n > 0 ? 1 : 0);
    with_split_output(
        static_cast<__nv_bfloat16*>(out0.data), static_cast<__nv_bfloat16*>(out1.data),
        static_cast<__nv_bfloat16*>(out2.data), geometry, 1, [&](auto out_map) {
            ninfer::pdl::launch_arch(dim3(static_cast<unsigned>(grid)), block, 0, stream,
                                     causal_conv1d_smallt_kernel<decltype(out_map)>,
                                     static_cast<const __nv_bfloat16*>(x.data),
                                     static_cast<const __nv_bfloat16*>(weight.data),
                                     static_cast<const __nv_bfloat16*>(conv_state_in.data),
                                     static_cast<__nv_bfloat16*>(conv_state_out.data), out_map, C,
                                     T, gates, static_cast<const std::int32_t*>(nullptr),
                                     std::int64_t{0});
        });
    CUDA_CHECK(cudaGetLastError());
}

void causal_conv1d_smallt_split_slots_launch(const Tensor& x, const Tensor& weight,
                                             Tensor& conv_states, const Tensor& slots, Tensor& out0,
                                             Tensor& out1, Tensor& out2,
                                             CausalConvSplitGeometry geometry, cudaStream_t stream,
                                             const CausalConvGating* gating) {
    const std::int32_t C = x.ne[0];
    const std::int32_t B = x.ne[1];
    require_split_cover(geometry, C);
    const dim3 block(kCausalConvChannelTile, 1);
    const CausalConvGating gates = gating != nullptr ? *gating : CausalConvGating{};
    const int grid = grid_for(C, kCausalConvChannelTile, "small-T") + (gates.n > 0 ? 1 : 0);
    const std::int64_t slot_stride = static_cast<std::int64_t>(conv_states.nb[2]) /
                                     static_cast<std::int64_t>(sizeof(__nv_bfloat16));
    auto* states = static_cast<__nv_bfloat16*>(conv_states.data);
    with_split_output(
        static_cast<__nv_bfloat16*>(out0.data), static_cast<__nv_bfloat16*>(out1.data),
        static_cast<__nv_bfloat16*>(out2.data), geometry, 1, [&](auto out_map) {
            ninfer::pdl::launch_arch(
                dim3(static_cast<unsigned>(grid), static_cast<unsigned>(B)), block, 0, stream,
                causal_conv1d_smallt_kernel<decltype(out_map), true>,
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const __nv_bfloat16*>(weight.data),
                static_cast<const __nv_bfloat16*>(states), states, out_map, C, 1, gates,
                static_cast<const std::int32_t*>(slots.data), slot_stride);
        });
    CUDA_CHECK(cudaGetLastError());
}

void causal_conv1d_prefill_split_launch(const Tensor& x, const Tensor& weight,
                                        const Tensor& conv_state_in, Tensor& conv_state_out,
                                        Tensor& out0, Tensor& out1, Tensor& out2,
                                        CausalConvSplitGeometry geometry, cudaStream_t stream) {
    constexpr int kChannelBlock = 256;
    constexpr int kPairBlock    = 256;
    const std::int32_t C        = x.ne[0];
    const std::int32_t T        = x.ne[1];
    require_split_cover(geometry, C);
    if (geometry.rows0 % 2 != 0 || geometry.rows1 % 2 != 0 || geometry.rows2 % 2 != 0) {
        throw std::invalid_argument("causal_conv1d: a pair must not straddle two destinations");
    }
    if (weight.dtype == DType::FP32) {
        with_split_output(
            static_cast<__nv_bfloat16*>(out0.data), static_cast<__nv_bfloat16*>(out1.data),
            static_cast<__nv_bfloat16*>(out2.data), geometry, 1, [&](auto out_map) {
                causal_conv1d_prefill_kernel<<<prefill_output_grid_for(C, T, kPairBlock),
                                               kPairBlock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const float*>(weight.data),
                    static_cast<const __nv_bfloat16*>(conv_state_in.data), out_map, C, T);
            });
    } else {
        // Pairs: the map counts rows in pairs.
        with_split_output(
            reinterpret_cast<__nv_bfloat162*>(out0.data),
            reinterpret_cast<__nv_bfloat162*>(out1.data),
            reinterpret_cast<__nv_bfloat162*>(out2.data), geometry, 2, [&](auto out_map) {
                causal_conv1d_prefill_pairs_kernel<<<prefill_output_grid_for(C / 2, T, kPairBlock),
                                                     kPairBlock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(x.data),
                    static_cast<const __nv_bfloat16*>(weight.data),
                    static_cast<const __nv_bfloat16*>(conv_state_in.data), out_map, C, T);
            });
    }
    CUDA_CHECK(cudaGetLastError());

    causal_conv1d_prefill_state_kernel<<<grid_for(C, kChannelBlock, "prefill state"), kChannelBlock,
                                         0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(conv_state_in.data),
        static_cast<__nv_bfloat16*>(conv_state_out.data), C, T);
    CUDA_CHECK(cudaGetLastError());
}

void causal_conv1d_decode_launch(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                                 Tensor& conv_state_out, Tensor& out, cudaStream_t stream) {
    if (weight.dtype == DType::FP32) {
        causal_conv1d_prefill_launch(x, weight, conv_state_in, conv_state_out, out, stream);
        return;
    }
    constexpr int kBlock = 256;
    const std::int32_t C = x.ne[0];

    if (conv_state_in.data == conv_state_out.data) {
        causal_conv1d_decode_kernel<<<grid_for(C, kBlock, "decode"), kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<__nv_bfloat16*>(conv_state_out.data), static_cast<__nv_bfloat16*>(out.data),
            C);
    } else {
        causal_conv1d_decode_distinct_kernel<<<grid_for(C, kBlock, "distinct decode"), kBlock, 0,
                                               stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<const __nv_bfloat16*>(conv_state_in.data),
            static_cast<__nv_bfloat16*>(conv_state_out.data), static_cast<__nv_bfloat16*>(out.data),
            C);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool Masked>
void launch_batched_sequence_snapshot(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                      const Tensor& valid_columns,
                                      const Tensor& initial_state_slots,
                                      const Tensor& snapshot_base_slots, Tensor& out,
                                      std::int64_t slot_stride, cudaStream_t stream) {
    const std::int32_t C     = x.ne[0];
    const std::int32_t width = x.ne[1];
    const std::int32_t batch = x.ne[2];
    const int block          = width == 1 ? 256 : 32;
    const dim3 grid(grid_for(C, block, "batched sequence snapshot"),
                    static_cast<unsigned int>(batch));
    causal_conv1d_batched_sequence_snapshot_kernel<Masked><<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<__nv_bfloat16*>(conv_states.data),
        Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        static_cast<const std::int32_t*>(initial_state_slots.data),
        static_cast<const std::int32_t*>(snapshot_base_slots.data),
        static_cast<__nv_bfloat16*>(out.data), C, width, slot_stride);
}

template <bool Masked>
void launch_batched_smallt_snapshot(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                    const Tensor& valid_columns, const Tensor& initial_state_slots,
                                    const Tensor& snapshot_base_slots, Tensor& out,
                                    std::int64_t slot_stride, cudaStream_t stream) {
    const std::int32_t C     = x.ne[0];
    const std::int32_t width = x.ne[1];
    const std::int32_t batch = x.ne[2];
    const dim3 block(kCausalConvChannelTile, static_cast<unsigned int>(width));
    const dim3 grid(grid_for(C, kCausalConvChannelTile, "batched small-T snapshot"),
                    static_cast<unsigned int>(batch));
    causal_conv1d_batched_snapshot_smallt_kernel<Masked><<<grid, block, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<__nv_bfloat16*>(conv_states.data),
        Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
        static_cast<const std::int32_t*>(initial_state_slots.data),
        static_cast<const std::int32_t*>(snapshot_base_slots.data),
        static_cast<__nv_bfloat16*>(out.data), C, width, slot_stride);
}

void causal_conv1d_snapshot_launch(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                   const Tensor& valid_columns, const Tensor& initial_state_slots,
                                   const Tensor& snapshot_base_slots, Tensor& out,
                                   cudaStream_t stream) {
    const std::int32_t C = x.ne[0];
    const std::int32_t T = x.ne[1];
    const std::int32_t B = x.ne[2];
    const std::int64_t slot_stride =
        static_cast<std::int64_t>(conv_states.ne[0]) * static_cast<std::int64_t>(conv_states.ne[1]);

    if (weight.dtype == DType::FP32) {
        const dim3 grid(grid_for(C, 256, "FP32 snapshot"), static_cast<unsigned>(B));
        const auto launch = [&]<bool Masked>() {
            causal_conv1d_batched_sequence_snapshot_kernel<Masked, float><<<grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(x.data), static_cast<const float*>(weight.data),
                static_cast<__nv_bfloat16*>(conv_states.data),
                static_cast<const std::int32_t*>(valid_columns.data),
                static_cast<const std::int32_t*>(initial_state_slots.data),
                static_cast<const std::int32_t*>(snapshot_base_slots.data),
                static_cast<__nv_bfloat16*>(out.data), C, T, slot_stride);
        };
        if (valid_columns.data == nullptr) {
            launch.template operator()<false>();
        } else {
            launch.template operator()<true>();
        }
    } else if (B == 1 && valid_columns.data == nullptr && T == 1) {
        constexpr int kBlock = 256;
        causal_conv1d_snapshot_decode_kernel<<<grid_for(C, kBlock, "snapshot decode"), kBlock, 0,
                                               stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<__nv_bfloat16*>(conv_states.data),
            static_cast<const std::int32_t*>(initial_state_slots.data),
            static_cast<const std::int32_t*>(snapshot_base_slots.data),
            static_cast<__nv_bfloat16*>(out.data), C, slot_stride);
    } else if (B == 1 && valid_columns.data == nullptr && T <= kCausalConvParallelMaxTokens) {
        const dim3 block(kCausalConvChannelTile, static_cast<unsigned int>(T));
        const int grid = grid_for(C, kCausalConvChannelTile, "small-T snapshot");
        causal_conv1d_snapshot_smallt_kernel<<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<__nv_bfloat16*>(conv_states.data),
            static_cast<const std::int32_t*>(initial_state_slots.data),
            static_cast<const std::int32_t*>(snapshot_base_slots.data),
            static_cast<__nv_bfloat16*>(out.data), C, T, slot_stride);
    } else if (B == 1 && valid_columns.data == nullptr) {
        constexpr int kBlock = 32;
        causal_conv1d_sequence_snapshot_kernel<<<grid_for(C, kBlock, "sequence snapshot"), kBlock,
                                                 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data),
            static_cast<__nv_bfloat16*>(conv_states.data),
            static_cast<const std::int32_t*>(initial_state_slots.data),
            static_cast<const std::int32_t*>(snapshot_base_slots.data),
            static_cast<__nv_bfloat16*>(out.data), C, T, slot_stride);
    } else if (T == 1) {
        if (valid_columns.data == nullptr) {
            launch_batched_sequence_snapshot<false>(x, weight, conv_states, valid_columns,
                                                    initial_state_slots, snapshot_base_slots, out,
                                                    slot_stride, stream);
        } else {
            launch_batched_sequence_snapshot<true>(x, weight, conv_states, valid_columns,
                                                   initial_state_slots, snapshot_base_slots, out,
                                                   slot_stride, stream);
        }
    } else if (T <= kCausalConvParallelMaxTokens) {
        if (valid_columns.data == nullptr) {
            launch_batched_smallt_snapshot<false>(x, weight, conv_states, valid_columns,
                                                  initial_state_slots, snapshot_base_slots, out,
                                                  slot_stride, stream);
        } else {
            launch_batched_smallt_snapshot<true>(x, weight, conv_states, valid_columns,
                                                 initial_state_slots, snapshot_base_slots, out,
                                                 slot_stride, stream);
        }
    } else if (valid_columns.data == nullptr) {
        launch_batched_sequence_snapshot<false>(x, weight, conv_states, valid_columns,
                                                initial_state_slots, snapshot_base_slots, out,
                                                slot_stride, stream);
    } else {
        launch_batched_sequence_snapshot<true>(x, weight, conv_states, valid_columns,
                                               initial_state_slots, snapshot_base_slots, out,
                                               slot_stride, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
