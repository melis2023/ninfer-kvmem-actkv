#pragma once

// Implements: include/ninfer/ops/sampling.h
// Match: contiguous BF16 or FP32 logits, physical stride >= token domain, and at most
// sixteen columns on the multi-block route.
// Algorithm assumptions: 256-thread/2-item partial tiles feed bounded top-cap
// warp merges of up to 32 sorted lists through caller-owned workspace; unsupported
// finite geometries use the semantically identical single-block fallback.

#include "ops/kernel/sampling_device.cuh"

namespace ninfer::ops {

template <typename Logit>
__launch_bounds__(kSamplerBlock) __global__
    void sample_row_kernel(const Logit* logits, std::int32_t* out, const SamplingConfig* configs,
                           const std::int32_t* logical_positions, std::int32_t position_offset,
                           std::int32_t purpose, std::int32_t token_domain,
                           std::int32_t physical_rows) {
    const int row            = static_cast<int>(blockIdx.x);
    const std::int64_t base  = static_cast<std::int64_t>(row) * physical_rows;
    const int tid            = threadIdx.x;
    const SamplingConfig cfg = configs[row];

    __shared__ float red_val[kSamplerBlock];
    __shared__ int red_idx[kSamplerBlock];

    // With penalties disabled this remains the exact raw-logit argmax route.
    if (!(cfg.temperature > 0.0f)) {
        float bv             = -CUDART_INF_F;
        int bi               = INT_MAX;
        const bool penalties = cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f ||
                               cfg.token_mask != nullptr;
        if (!penalties) {
            for (int v = tid; v < token_domain; v += blockDim.x) {
                const float x = sampling_logit(logits[base + v]);
                if (sampling_better(x, v, bv, bi)) {
                    bv = x;
                    bi = v;
                }
            }
        } else {
            for (int v = tid; v < token_domain; v += blockDim.x) {
                const float x = sampling_adjusted_logit(sampling_logit(logits[base + v]), v, cfg);
                if (sampling_better(x, v, bv, bi)) {
                    bv = x;
                    bi = v;
                }
            }
        }
        red_val[tid] = bv;
        red_idx[tid] = bi;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s &&
                sampling_better(red_val[tid + s], red_idx[tid + s], red_val[tid], red_idx[tid])) {
                red_val[tid] = red_val[tid + s];
                red_idx[tid] = red_idx[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int picked = red_idx[0];
            if (!sampling_selected_logit_is_finite(logits, base, picked)) {
                out[row] = cfg.non_finite_token;
            } else {
                out[row] = picked;
                if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
            }
        }
        return;
    }

    const int partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const int group_count    = sampler_group_count(partial_blocks);
    // No-op when the scratch/group path owns this shape (see sample_batch_launch).
    if (sampler_multiblock_ok(token_domain, static_cast<int>(gridDim.x), partial_blocks,
                              group_count)) {
        return;
    }

    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ SamplingBlockTopKStorage block_storage;

    if (token_domain <= kSamplerTileItems) {
        sampling_build_truncated_small(logits, base, token_domain, cfg, red_val, red_idx, cand_val,
                                       cand_idx, prob, &n_support);
    } else {
        sampling_build_truncated_block_fast(logits, base, token_domain, cfg, block_storage,
                                            cand_val, cand_idx, prob, &n_support);
    }

    if (tid != 0) { return; }
    const int picked =
        cand_idx[sampling_pick(cfg, prob, cand_idx, n_support,
                               logical_positions[row] + position_offset, purpose)];
    if (!sampling_selected_logit_is_finite(logits, base, picked)) {
        out[row] = cfg.non_finite_token;
        return;
    }
    out[row] = picked;
    if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
}

template <typename Logit>
__launch_bounds__(kSamplerBlock) __global__
    void sampling_partial_topk_kernel(const Logit* logits, const SamplingConfig* cfg_ptr,
                                      std::int32_t token_domain, std::int32_t physical_rows,
                                      SamplingWorkspace workspace) {
    const int col            = static_cast<int>(blockIdx.y);
    const int partial        = static_cast<int>(blockIdx.x);
    const SamplingConfig cfg = cfg_ptr[col];
    if (partial == 0 && threadIdx.x == 0) { workspace.group_done[col] = 0; }

    __shared__ typename SamplingPartialSort::TempStorage sort_storage;
    __shared__ unsigned long long greedy_warp_keys[kSamplerBlock / 32];
    unsigned long long keys[kSamplerItemsPerThread];

    const bool greedy       = !(cfg.temperature > 0.0f);
    const bool penalties =
        cfg.presence_penalty != 0.0f || cfg.frequency_penalty != 0.0f || cfg.token_mask != nullptr;
    const int cap           = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base = static_cast<std::int64_t>(col) * physical_rows;
    const int tile_start    = partial * kSamplerPartialTileItems;
#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int v = tile_start + item * blockDim.x + threadIdx.x;
        if (v < token_domain) {
            const float raw = sampling_logit(logits[base + v]);
            const float x   = penalties ? sampling_adjusted_logit(raw, v, cfg) : raw;
            keys[item]      = sampling_sort_key(x, v);
        } else {
            keys[item] = 0ull;
        }
    }
    if (greedy) {
        unsigned long long best = keys[0];
#pragma unroll
        for (int item = 1; item < kSamplerItemsPerThread; ++item) {
            if (keys[item] > best) { best = keys[item]; }
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (threadIdx.x == 0) {
            const int off               = sampling_partial_offset(workspace, col, partial, 0);
            workspace.partial_keys[off] = best;
        }
        return;
    }
    SamplingPartialSort(sort_storage).Sort(keys, SamplingKeyGreater{});

#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int rank = threadIdx.x * kSamplerItemsPerThread + item;
        if (rank < cap) {
            const int off               = sampling_partial_offset(workspace, col, partial, rank);
            workspace.partial_keys[off] = keys[item];
        }
    }
}

__launch_bounds__(kSamplerBlock) __global__
    void draft_shard_tiles_kernel(const __nv_bfloat16* logits, std::int32_t first,
                                  std::int32_t valid, std::int32_t rows,
                                  SamplingWorkspace workspace) {
    const int col = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    const auto* column = logits + std::int64_t(col) * rows;
    auto* out = workspace.partial_keys +
                (std::int64_t(col) * workspace.partial_stride + tile) * kSamplerCandidateCap;
    __shared__ SamplingPartialSort::TempStorage storage;
    unsigned long long keys[kSamplerItemsPerThread];
#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int row = tile * kSamplerPartialTileItems + item * blockDim.x + threadIdx.x;
        keys[item] = row < valid ? sampling_sort_key(sampling_logit(column[row]), first + row) : 0ull;
    }
    SamplingPartialSort(storage).Sort(keys, SamplingKeyGreater{});
#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int rank = threadIdx.x * kSamplerItemsPerThread + item;
        if (rank < kSamplerCandidateCap) { out[rank] = keys[item]; }
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__ void sampling_group_finalize_sample_kernel(
    std::int32_t* out, const SamplingConfig* cfg_ptr, const std::int32_t* logical_positions,
    std::int32_t position_offset, std::int32_t purpose, std::int32_t token_domain,
    std::int32_t partial_blocks, std::int32_t group_count, SamplingWorkspace workspace) {
    const int group          = static_cast<int>(blockIdx.x);
    const int col            = static_cast<int>(blockIdx.y);
    const int tid            = threadIdx.x;
    const SamplingConfig cfg = cfg_ptr[col];
    __shared__ SamplingMergeStorage merge_storage;
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ int is_last;
    __shared__ unsigned long long greedy_warp_keys[kSamplerGroupBlock / 32];

    const bool greedy = !(cfg.temperature > 0.0f);
    const int cap     = greedy ? 1 : sampling_candidate_cap(cfg, token_domain);
    // The preceding partial launch initializes group_done[col], so caller-owned
    // workspace does not rely on prior contents or a separate memset launch.

    const int group_begin = group * kSamplerPartialsPerGroup;
    int group_partials    = partial_blocks - group_begin;
    if (group_partials < 0) { group_partials = 0; }
    if (group_partials > kSamplerPartialsPerGroup) { group_partials = kSamplerPartialsPerGroup; }

    if (greedy) {
        unsigned long long best = 0ull;
        for (int p = tid; p < group_partials; p += blockDim.x) {
            const int off = sampling_partial_offset(workspace, col, group_begin + p, 0);
            if (workspace.partial_keys[off] > best) { best = workspace.partial_keys[off]; }
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            const int out_off = sampling_partial_offset(workspace, col, partial_blocks + group, 0);
            workspace.partial_keys[out_off] = best;
            __threadfence();
            const int done = atomicAdd(&workspace.group_done[col], 1) + 1;
            is_last        = (done == group_count) ? 1 : 0;
        }
        __syncthreads();
        if (!is_last) { return; }

        best = 0ull;
        for (int p = tid; p < group_count; p += blockDim.x) {
            const int off = sampling_partial_offset(workspace, col, partial_blocks + p, 0);
            if (workspace.partial_keys[off] > best) { best = workspace.partial_keys[off]; }
        }
        best = sampling_block_max_key(best, greedy_warp_keys);
        if (tid == 0) {
            const int picked = sampling_key_index(best);
            // This kernel never sees the logits, so the winner's own ordered value carries the
            // check. An empty key (0ull) decodes to NaN, which is the same rejection.
            if (picked == INT_MAX || !sampling_value_is_finite(sampling_key_float(best))) {
                out[col] = cfg.non_finite_token;
            } else {
                out[col] = picked;
                if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
            }
            workspace.group_done[col] = 0;
        }
        return;
    }

    sampling_merge_workspace_lists(workspace, col, group_begin, group_partials, cap,
                                   merge_storage);
    sampling_store_merged(workspace, col, partial_blocks + group, cap, merge_storage);
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const int done = atomicAdd(&workspace.group_done[col], 1) + 1;
        is_last        = (done == group_count) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) { return; }

    sampling_merge_workspace_lists(workspace, col, partial_blocks, group_count, cap,
                                   merge_storage);
    for (int rank = tid; rank < cap; rank += blockDim.x) {
        cand_val[rank] = sampling_key_float(merge_storage.merged[rank]);
        cand_idx[rank] = sampling_key_index(merge_storage.merged[rank]);
    }
    __syncthreads();

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);
    if (tid == 0) {
        const int rank = sampling_pick(cfg, prob, cand_idx, n_support,
                                       logical_positions[col] + position_offset, purpose);
        const int picked       = cand_idx[rank];
        const float picked_val = cand_val[rank];
        // The candidate's own adjusted value stands in for the logit: this kernel is fed by the
        // partial/group workspace and never receives the logits themselves.
        if (!sampling_value_is_finite(picked_val)) {
            out[col] = cfg.non_finite_token;
        } else {
            out[col] = picked;
            if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
        }
        workspace.group_done[col] = 0;
    }
}

} // namespace ninfer::ops
