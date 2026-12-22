// Implements: include/ninfer/ops/sampling.h
// Match: validated contiguous BF16 or FP32 logits, I32 tensors and a shared-layout workspace.
// Algorithm assumptions: launcher and kernels use sampler_multiblock_ok() from
// the same layout authority, so exactly one finite route owns each shape.
#include "ops/launcher/sampling.h"

#include "ops/common/math.h"
#include "ops/kernel/sampling.cuh"
#include "core/device_launch.h"

namespace ninfer::ops::detail {

__global__ void increment_token_counts_kernel(const std::int32_t* token_ids, std::int32_t count,
                                              std::int32_t* token_counts) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) { atomicAdd(&token_counts[token_ids[index]], 1); }
}

std::size_t sampling_workspace_exact_bytes(std::int32_t token_domain, std::int32_t columns) {
    return make_sampling_workspace_layout(token_domain, columns).bytes;
}

namespace {

template <typename Logit>
void sample_batch_typed_launch(const Tensor& logits, Tensor& out, std::int32_t token_domain,
                               const SamplingConfig* configs, const Tensor& logical_positions,
                               std::int32_t purpose, std::int32_t position_offset,
                               DeviceSpan workspace, cudaStream_t stream) {
    const std::int32_t physical_rows     = logits.ne[0];
    const std::int32_t batch             = logits.ne[1];
    const auto* positions                = static_cast<const std::int32_t*>(logical_positions.data);
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(token_domain, batch);
    if (!layout.multiblock) {
        sample_row_kernel<Logit><<<static_cast<unsigned int>(batch), kSamplerBlock, 0, stream>>>(
            static_cast<const Logit*>(logits.data), static_cast<std::int32_t*>(out.data), configs,
            positions, position_offset, purpose, token_domain, physical_rows);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int32_t partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const std::int32_t groups         = sampler_group_count(partial_blocks);
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(partial_blocks),
                            static_cast<unsigned int>(batch));
    sampling_partial_topk_kernel<Logit><<<partial_grid, kSamplerBlock, 0, stream>>>(
        static_cast<const Logit*>(logits.data), configs, token_domain, physical_rows, scratch);
    CUDA_CHECK(cudaGetLastError());
    const dim3 group_grid(static_cast<unsigned int>(groups), static_cast<unsigned int>(batch));
    sampling_group_finalize_sample_kernel<<<group_grid, kSamplerGroupBlock, 0, stream>>>(
        static_cast<std::int32_t*>(out.data), configs, positions, position_offset, purpose,
        token_domain, partial_blocks, groups, scratch);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void sample_batch_launch(const Tensor& logits, Tensor& out, std::int32_t token_domain,
                         const SamplingConfig* configs, const Tensor& logical_positions,
                         std::int32_t purpose, std::int32_t position_offset, DeviceSpan workspace,
                         cudaStream_t stream) {
    if (logits.dtype == DType::FP32) {
        sample_batch_typed_launch<float>(logits, out, token_domain, configs, logical_positions,
                                         purpose, position_offset, workspace, stream);
        return;
    }
    sample_batch_typed_launch<__nv_bfloat16>(logits, out, token_domain, configs, logical_positions,
                                             purpose, position_offset, workspace, stream);
}

__global__ void draft_shard_merge_kernel(unsigned long long* src, unsigned long long* dst,
                                         int lists, int groups) {
    const int column = blockIdx.y;
    const int group  = blockIdx.x;
    const int first  = group * kSamplerPartialsPerGroup;
    SamplingWorkspace input{};
    input.partial_keys = src + std::int64_t(column) * lists * kSamplerCandidateCap;
    __shared__ SamplingMergeStorage storage;
    sampling_merge_workspace_lists(input, 0, first, min(kSamplerPartialsPerGroup, lists - first),
                                   kSamplerCandidateCap, storage);
    if (threadIdx.x < kSamplerCandidateCap) {
        dst[(std::int64_t(column) * groups + group) * kSamplerCandidateCap + threadIdx.x] =
            storage.merged[threadIdx.x];
    }
}

void draft_shard_candidates_launch(const Tensor& logits, int first, int valid, Tensor& keys,
                                   WorkspaceArena& workspace, cudaStream_t stream) {
    if (valid == 0) {
        CUDA_CHECK(cudaMemsetAsync(keys.data, 0, keys.bytes(), stream));
        return;
    }
    const int columns = logits.ne[1];
    const auto output = [&](int lists) {
        if (lists == 1) { return static_cast<unsigned long long*>(keys.data); }
        return static_cast<unsigned long long*>(
            workspace.alloc(DType::I64, {kSamplerCandidateCap, lists, columns}).data);
    };
    int lists = 1 + (valid - 1) / kSamplerPartialTileItems;
    SamplingWorkspace tiles{};
    tiles.partial_stride = lists;
    tiles.partial_keys   = output(lists);
    draft_shard_tiles_kernel<<<dim3(lists, columns), kSamplerBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), first, valid, logits.ne[0], tiles);
    CUDA_CHECK(cudaGetLastError());
    auto* src = tiles.partial_keys;
    while (lists > 1) {
        const int groups = 1 + (lists - 1) / kSamplerPartialsPerGroup;
        auto* dst        = output(groups);
        draft_shard_merge_kernel<<<dim3(groups, columns), kSamplerGroupBlock, 0, stream>>>(
            src, dst, lists, groups);
        CUDA_CHECK(cudaGetLastError());
        src   = dst;
        lists = groups;
    }
}

__global__ void sample_draft_shards_kernel(const unsigned long long* keys, int columns, int ranks,
                                           int domain, const SamplingConfig* configs,
                                           const int* positions, int purpose, int* out) {
    const int col            = blockIdx.x;
    const int tid            = threadIdx.x;
    const SamplingConfig cfg = configs[col];
    const bool greedy        = !(cfg.temperature > 0.0F);
    const int cap            = greedy ? 1 : sampling_candidate_cap(cfg, domain);
    __shared__ unsigned long long lists[8 * kSamplerCandidateCap], merged[kSamplerCandidateCap];
    __shared__ float values[kSamplerCandidateCap], prob[kSamplerCandidateCap];
    __shared__ int ids[kSamplerCandidateCap], support;
    for (int i = tid; i < ranks * cap; i += blockDim.x) {
        const int rank = i / cap;
        lists[i] = keys[(std::int64_t(rank) * columns + col) * kSamplerCandidateCap + i % cap];
    }
    __syncthreads();
    if (tid < 32) { sampling_merge_sorted_lists(lists, ranks, cap, cap, merged); }
    __syncthreads();
    if (tid < cap) {
        ids[tid]    = sampling_key_index(merged[tid]);
        values[tid] = sampling_key_float(merged[tid]);
    }
    __syncthreads();
    if (!greedy) { sampling_normalize_support(cfg, values, ids, prob, &support, cap); }
    if (tid == 0) {
        const int pick =
            greedy ? 0 : sampling_pick(cfg, prob, ids, support, positions[col], purpose);
        out[col] = sampling_value_is_finite(values[pick]) ? ids[pick] : cfg.non_finite_token;
    }
}

void sample_draft_shards_launch(const Tensor& keys, int domain, const SamplingConfig* configs,
                                const Tensor& positions, int purpose, Tensor& out,
                                cudaStream_t stream) {
    sample_draft_shards_kernel<<<keys.ne[1], kSamplerCandidateCap, 0, stream>>>(
        static_cast<const unsigned long long*>(keys.data), keys.ne[1], keys.ne[2], domain, configs,
        static_cast<const int*>(positions.data), purpose, static_cast<int*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void increment_token_counts_launch(const Tensor& token_ids, Tensor& token_counts,
                                   cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int count      = token_ids.ne[0];
    increment_token_counts_kernel<<<div_up(count, kBlock), kBlock, 0, stream>>>(
        static_cast<const std::int32_t*>(token_ids.data), count,
        static_cast<std::int32_t*>(token_counts.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
