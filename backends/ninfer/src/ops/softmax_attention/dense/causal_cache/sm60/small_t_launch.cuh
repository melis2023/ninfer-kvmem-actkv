#pragma once

// Definitions of Pascal's small-T partial launches (sm60/small_t_launch.h). Included only by
// generated units (kernel_unit.cu.in) compiled for Pascal architectures alone in multiarch builds.

#include "core/device_launch.h" // CUDA_CHECK
#include "ops/softmax_attention/dense/causal_cache/int8/small_t_launch.h"
#include "ops/softmax_attention/dense/causal_cache/sm60/small_t.cuh"
#include "ops/softmax_attention/dense/causal_cache/sm60/small_t_launch.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {

template <typename Geometry, typename CacheInput>
__global__ void small_t_i8_sm60_module_anchor() {}

template <typename Geometry, typename Profile, typename CacheInput>
void issue_small_t_sm60(const SmallTPartialLaunch& launch, CacheInput input,
                        std::int32_t wave_splits) {
    const dim3 grid(launch.q_heads / Geometry::GroupSize, launch.splits, launch.batch_size);
    const auto run = [&]<int RowsPerWarp>() {
        sm60_attention::causal_attention_small_t_sm60_kernel<Geometry, Profile, RowsPerWarp,
                                                             CacheInput>
            <<<grid, 256, 0, launch.stream>>>(
                static_cast<const __nv_bfloat16*>(launch.q), input, launch.positions,
                launch.cache_k, launch.cache_v, launch.cache_k_scale, launch.cache_v_scale,
                launch.block_tables, launch.masked ? launch.valid_columns : nullptr,
                launch.table_rows, launch.table_stride, launch.width, launch.full_width,
                launch.column_begin, launch.logical_capacity, wave_splits, launch.scale,
                launch.partial_acc, launch.partial_m, launch.partial_l, launch.partition);
        CUDA_CHECK(cudaGetLastError());
    };
    if (launch.width == 1) {
        run.template operator()<1>();
    } else {
        run.template operator()<2>();
    }
}

template <typename Geometry, typename CacheInput>
void launch_small_t_bf16_sm60(const SmallTPartialLaunch& launch, CacheInput input) {
    using Profile = sm60_attention::SmallTProfile<sm60_attention::SplitFamily::Bf16,
                                                  sm60_attention::Coding::Bf16,
                                                  sm60_attention::Coding::Bf16, false>;
    issue_small_t_sm60<Geometry, Profile>(launch, input, 0);
}

template <typename Geometry, typename CacheInput, bool KeyFp8, bool ValueFp8>
void launch_small_t_quantized_sm60(const SmallTPartialLaunch& launch, CacheInput input) {
    using Profile = sm60_attention::SmallTProfile<
        sm60_attention::SplitFamily::Quantized,
        KeyFp8 ? sm60_attention::Coding::Fp8 : sm60_attention::Coding::Nvfp4,
        ValueFp8 ? sm60_attention::Coding::Fp8 : sm60_attention::Coding::Nvfp4, true>;
    issue_small_t_sm60<Geometry, Profile>(launch, input, 0);
}

template <typename Geometry, typename CacheInput>
void launch_small_t_i8_sm60(const SmallTI8Launch& launch, CacheInput input) {
    if (launch.load_module_only) {
        cudaKernel_t kernel = nullptr;
        CUDA_CHECK(cudaGetKernel(&kernel, small_t_i8_sm60_module_anchor<Geometry, CacheInput>));
        return;
    }
    using sm60_attention::Coding;
    using sm60_attention::SmallTProfile;
    using sm60_attention::SplitFamily;
    switch (launch.coding) {
    case CausalI8Coding::Int8:
        issue_small_t_sm60<
            Geometry, SmallTProfile<SplitFamily::Int8, Coding::Int8, Coding::Int8, true,
                                    KvKeyCoding::Int8, false>>(launch, input, launch.wave_splits);
        return;
    case CausalI8Coding::PackedValues:
        issue_small_t_sm60<
            Geometry, SmallTProfile<SplitFamily::Int8, Coding::Int8, Coding::Int4, true,
                                    KvKeyCoding::Int8, true>>(launch, input, launch.wave_splits);
        return;
    case CausalI8Coding::Lloyd4:
        issue_small_t_sm60<
            Geometry, SmallTProfile<SplitFamily::Int8, Coding::Lloyd4, Coding::Int4, true,
                                    KvKeyCoding::Lloyd4, true>>(launch, input, launch.wave_splits);
        return;
    case CausalI8Coding::Int4E8:
        issue_small_t_sm60<
            Geometry, SmallTProfile<SplitFamily::Int8, Coding::Int4E8, Coding::Int4, true,
                                    KvKeyCoding::Int4E8, true>>(launch, input, launch.wave_splits);
        return;
    case CausalI8Coding::RootE8:
        issue_small_t_sm60<
            Geometry, SmallTProfile<SplitFamily::Int8, Coding::RootE8, Coding::Int4, true,
                                    KvKeyCoding::RootE8, true>>(launch, input, launch.wave_splits);
        return;
    }
}

} // namespace ninfer::ops::detail
