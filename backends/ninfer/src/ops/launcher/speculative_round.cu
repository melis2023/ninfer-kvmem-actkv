// Implements: include/ninfer/ops/speculative_round.h
// Match: validated speculative state and BF16 verification logits.
// Algorithm assumptions: the shared sampling layout selects either one block
// or a two-launch partial/group pipeline without host reads of device config.
#include "ops/launcher/speculative_round.h"

#include "ops/common/math.h"
#include "ops/kernel/speculative_round.cuh"
#include "core/device_launch.h"
#include "core/pdl.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace ninfer::ops::detail {

void speculative_prepare_verify_inputs_launch(const Tensor& anchors, const Tensor& drafts,
                                              const Tensor& base_positions,
                                              const Tensor& current_extents, Tensor& verify_ids,
                                              Tensor& positions, cudaStream_t stream) {
    constexpr int kBlock = 32;
    const int k          = drafts.ne[0];
    const int batch      = drafts.ne[1];
    const dim3 grid(static_cast<unsigned int>(div_up(k + 1, kBlock)),
                    static_cast<unsigned int>(batch));
    CUDA_CHECK(pdl::launch_consumer({dim3(grid), dim3(kBlock), 0, stream},
                                    speculative_prepare_verify_inputs_kernel,
                                    static_cast<const std::int32_t*>(anchors.data),
                                    static_cast<const std::int32_t*>(drafts.data),
                                    static_cast<const std::int32_t*>(base_positions.data),
                                    static_cast<const std::int32_t*>(current_extents.data),
                                    static_cast<std::int32_t*>(verify_ids.data),
                                    static_cast<std::int32_t*>(positions.data), k));
    CUDA_CHECK(cudaGetLastError());
}

void speculative_prepare_verify_ids_launch(const Tensor& anchors, const Tensor& drafts,
                                           const Tensor& current_extents, Tensor& verify_ids,
                                           cudaStream_t stream) {
    constexpr int kBlock = 32;
    const int k          = drafts.ne[0];
    const int batch      = drafts.ne[1];
    const dim3 grid(static_cast<unsigned int>(div_up(k + 1, kBlock)),
                    static_cast<unsigned int>(batch));
    CUDA_CHECK(pdl::launch_consumer({dim3(grid), dim3(kBlock), 0, stream},
                                    speculative_prepare_verify_inputs_kernel,
                                    static_cast<const std::int32_t*>(anchors.data),
                                    static_cast<const std::int32_t*>(drafts.data), nullptr,
                                    static_cast<const std::int32_t*>(current_extents.data),
                                    static_cast<std::int32_t*>(verify_ids.data), nullptr, k));
    CUDA_CHECK(cudaGetLastError());
}

void speculative_overlay_copy_proposals_launch(const Tensor& copy_rows, const Tensor& copy_drafts,
                                               const Tensor& copy_candidates, const Tensor& copy_q,
                                               Tensor& drafts, Tensor& candidates,
                                               Tensor& proposal_q, cudaStream_t stream) {
    constexpr int kBlock = 128;
    const int k          = drafts.ne[0];
    const int batch      = drafts.ne[1];
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(batch), dim3(kBlock), 0, stream}, speculative_overlay_copy_proposals_kernel,
        static_cast<const std::int32_t*>(copy_rows.data),
        static_cast<const std::int32_t*>(copy_drafts.data),
        static_cast<const std::int32_t*>(copy_candidates.data),
        static_cast<const float*>(copy_q.data), static_cast<std::int32_t*>(drafts.data),
        static_cast<std::int32_t*>(candidates.data), static_cast<float*>(proposal_q.data), k,
        kSparseSpeculativeCandidates));
    CUDA_CHECK(cudaGetLastError());
}

namespace {

template <typename Logit>
void accept_coupled_drafts_typed(const Tensor& target_tokens, const Tensor& logits,
                                 const Tensor& drafts, const Tensor& current_extents,
                                 Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
                                 Tensor& licensed_counts, Tensor& accepted,
                                 std::int32_t token_domain, const SamplingConfig* configs,
                                 const std::int32_t* column_starts, const float* draft_q,
                                 DeviceSpan workspace, cudaStream_t stream) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t cols          = drafts.ne[0] + 1;
    const std::int32_t batch         = drafts.ne[1];
    const SamplingWorkspaceLayout layout =
        make_sampling_workspace_layout(token_domain, cols, kSpeculativeSamplerMaxColumns);
    if (!layout.multiblock) {
        speculative_accept_coupled_drafts_kernel<Logit><<<batch, kSamplerBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(target_tokens.data),
            static_cast<const Logit*>(logits.data), static_cast<const std::int32_t*>(drafts.data),
            static_cast<const std::int32_t*>(current_extents.data),
            static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
            static_cast<std::int32_t*>(licensed_tokens.data),
            static_cast<std::int32_t*>(licensed_counts.data),
            static_cast<std::int32_t*>(accepted.data), configs, token_domain, physical_rows,
            drafts.ne[0], column_starts);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int32_t partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const std::int32_t groups         = sampler_group_count(partial_blocks);
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(partial_blocks),
                            static_cast<unsigned int>(cols), static_cast<unsigned int>(batch));
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(partial_grid), dim3(kSamplerBlock), 0, stream},
        speculative_sampling_partial_topk_kernel<Logit>, static_cast<const Logit*>(logits.data),
        static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(current_extents.data), configs, token_domain,
        physical_rows, cols, drafts.ne[0], scratch, layout.bytes, column_starts));
    CUDA_CHECK(cudaGetLastError());
    const dim3 batched_group_grid(static_cast<unsigned int>(groups),
                                  static_cast<unsigned int>(cols),
                                  static_cast<unsigned int>(batch));
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(batched_group_grid), dim3(kSamplerGroupBlock), 0, stream},
        speculative_sampling_group_finalize_kernel<Logit, false>,
        static_cast<const std::int32_t*>(target_tokens.data),
        static_cast<const Logit*>(logits.data), static_cast<const std::int32_t*>(drafts.data),
        nullptr, nullptr, static_cast<const std::int32_t*>(current_extents.data),
        static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
        static_cast<std::int32_t*>(licensed_tokens.data),
        static_cast<std::int32_t*>(licensed_counts.data), static_cast<std::int32_t*>(accepted.data),
        configs, token_domain, cols, partial_blocks, groups, physical_rows, scratch, layout.bytes,
        column_starts, draft_q));
    CUDA_CHECK(cudaGetLastError());
}

template <typename Logit>
void accept_sparse_drafts_typed(const Tensor& target_tokens, const Tensor& logits,
                                const Tensor& drafts, const Tensor& candidate_ids,
                                const Tensor& proposal_q, const Tensor& current_extents,
                                Tensor& round_lengths, Tensor& round_anchors,
                                Tensor& licensed_tokens, Tensor& licensed_counts,
                                Tensor& accepted_drafts, std::int32_t token_domain,
                                const SamplingConfig* configs, bool raw_greedy,
                                const std::int32_t* column_starts, DeviceSpan workspace,
                                cudaStream_t stream) {
    const std::int32_t batch         = drafts.ne[1];
    const std::int32_t k             = drafts.ne[0];
    const std::int32_t cols          = k + 1;
    const std::int32_t physical_rows = logits.ne[0];
    if (raw_greedy) {
        speculative_accept_sparse_warp_greedy_kernel<Logit><<<1, 32 * batch, 0, stream>>>(
            static_cast<const int*>(target_tokens.data), static_cast<const Logit*>(logits.data),
            static_cast<const int*>(drafts.data), static_cast<const int*>(current_extents.data),
            static_cast<int*>(round_lengths.data), static_cast<int*>(round_anchors.data),
            static_cast<int*>(licensed_tokens.data), static_cast<int*>(licensed_counts.data),
            static_cast<int*>(accepted_drafts.data), k, physical_rows, column_starts);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const SamplingWorkspaceLayout layout =
        make_sampling_workspace_layout(token_domain, cols, kSpeculativeSamplerMaxColumns);
    const std::int32_t partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const std::int32_t groups         = sampler_group_count(partial_blocks);
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(partial_blocks),
                            static_cast<unsigned int>(cols), static_cast<unsigned int>(batch));
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(partial_grid), dim3(kSamplerBlock), 0, stream},
        speculative_sampling_partial_topk_kernel<Logit>, static_cast<const Logit*>(logits.data),
        static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(current_extents.data), configs, token_domain, logits.ne[0],
        cols, k, scratch, layout.bytes, column_starts));
    CUDA_CHECK(cudaGetLastError());

    const dim3 group_grid(static_cast<unsigned int>(groups), static_cast<unsigned int>(cols),
                          static_cast<unsigned int>(batch));

    CUDA_CHECK(pdl::launch_consumer(
        {dim3(group_grid), dim3(kSamplerGroupBlock), 0, stream},
        speculative_sampling_group_finalize_kernel<Logit, true>,
        static_cast<const std::int32_t*>(target_tokens.data),
        static_cast<const Logit*>(logits.data), static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(candidate_ids.data),
        static_cast<const float*>(proposal_q.data),
        static_cast<const std::int32_t*>(current_extents.data),
        static_cast<std::int32_t*>(round_lengths.data),
        static_cast<std::int32_t*>(round_anchors.data),
        static_cast<std::int32_t*>(licensed_tokens.data),
        static_cast<std::int32_t*>(licensed_counts.data),
        static_cast<std::int32_t*>(accepted_drafts.data), configs, token_domain, cols,
        partial_blocks, groups, physical_rows, scratch, layout.bytes, column_starts, nullptr));

    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void speculative_accept_coupled_drafts_launch(const Tensor& target_tokens, const Tensor& logits,
                                              const Tensor& drafts, const Tensor& current_extents,
                                              Tensor& lengths, Tensor& anchors,
                                              Tensor& licensed_tokens, Tensor& licensed_counts,
                                              Tensor& accepted, std::int32_t token_domain,
                                              const SamplingConfig* configs,
                                              const std::int32_t* column_starts,
                                              const float* draft_q, DeviceSpan workspace,
                                              cudaStream_t stream) {
    if (logits.dtype == DType::FP32) {
        accept_coupled_drafts_typed<float>(target_tokens, logits, drafts, current_extents, lengths,
                                           anchors, licensed_tokens, licensed_counts, accepted,
                                           token_domain, configs, column_starts, draft_q, workspace,
                                           stream);
        return;
    }
    accept_coupled_drafts_typed<__nv_bfloat16>(
        target_tokens, logits, drafts, current_extents, lengths, anchors, licensed_tokens,
        licensed_counts, accepted, token_domain, configs, column_starts, draft_q, workspace, stream);
}

void speculative_accept_sparse_drafts_launch(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
    const Tensor& candidate_ids, const Tensor& proposal_q, const Tensor& current_extents,
    Tensor& round_lengths, Tensor& round_anchors, Tensor& licensed_tokens, Tensor& licensed_counts,
    Tensor& accepted_drafts, std::int32_t token_domain, const SamplingConfig* configs,
    bool raw_greedy, const std::int32_t* column_starts, DeviceSpan workspace,
    cudaStream_t stream) {
    if (logits.dtype == DType::FP32) {
        accept_sparse_drafts_typed<float>(target_tokens, logits, drafts, candidate_ids, proposal_q,
                                          current_extents, round_lengths, round_anchors,
                                          licensed_tokens, licensed_counts, accepted_drafts,
                                          token_domain, configs, raw_greedy, column_starts,
                                          workspace, stream);
        return;
    }
    accept_sparse_drafts_typed<__nv_bfloat16>(
        target_tokens, logits, drafts, candidate_ids, proposal_q, current_extents, round_lengths,
        round_anchors, licensed_tokens, licensed_counts, accepted_drafts, token_domain, configs,
        raw_greedy, column_starts, workspace, stream);
}

void speculative_select_accepted_hidden_launch(const Tensor& hidden, const Tensor& selectors,
                                               Tensor& out, cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int rows       = hidden.ne[0];
    const int batch      = hidden.ne[2];
    const dim3 grid(static_cast<unsigned int>(std::max(1, div_up(rows, kBlock))),
                    static_cast<unsigned int>(batch));
    CUDA_CHECK(pdl::launch_consumer({dim3(grid), dim3(kBlock), 0, stream},
                                    speculative_select_accepted_hidden_kernel,
                                    static_cast<const __nv_bfloat16*>(hidden.data),
                                    static_cast<const std::int32_t*>(selectors.data),
                                    static_cast<__nv_bfloat16*>(out.data), rows, hidden.ne[1]));
    CUDA_CHECK(cudaGetLastError());
}

void proposal_remap_token_ids_launch(Tensor& proposal_tokens, const std::int32_t* id_map,
                                     std::int32_t n, cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int count      = proposal_tokens.ne[0];
    const int grid       = std::max(1, div_up(count, kBlock));
    proposal_remap_token_ids_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<std::int32_t*>(proposal_tokens.data), count, id_map, n);
    CUDA_CHECK(cudaGetLastError());
}

void proposal_expand_logits_launch(const Tensor& subset, const std::int32_t* id_map,
                                   std::int32_t n, Tensor& expanded, cudaStream_t stream) {
    constexpr int kBlock        = 256;
    const std::int32_t rows     = expanded.ne[0];
    const std::int32_t columns  = expanded.ne[1];
    const std::int64_t elements = static_cast<std::int64_t>(rows) * columns;
    const auto fill_grid        = static_cast<unsigned int>(
        std::min<std::int64_t>(div_up(elements, std::int64_t{kBlock}), 4096));
    auto* out                   = static_cast<float*>(expanded.data);
    proposal_fill_logits_kernel<<<fill_grid, kBlock, 0, stream>>>(out, elements);
    CUDA_CHECK(cudaGetLastError());
    const dim3 grid(static_cast<unsigned int>(div_up(n, kBlock)),
                    static_cast<unsigned int>(columns));
    if (subset.dtype == DType::FP32) {
        proposal_scatter_logits_kernel<<<grid, kBlock, 0, stream>>>(
            static_cast<const float*>(subset.data), id_map, n, rows, out);
    } else {
        proposal_scatter_logits_kernel<<<grid, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(subset.data), id_map, n, rows, out);
    }
    CUDA_CHECK(cudaGetLastError());
}

void proposal_join_logits_launch(const Tensor& head, const Tensor& rows, Tensor& joined,
                                 cudaStream_t stream) {
    constexpr int kBlock    = 256;
    const std::int64_t wide = (head.ne[0] + rows.ne[0]) / 8;
    const std::int64_t grid = div_up(wide * joined.ne[1], std::int64_t{kBlock});
    proposal_join_logits_kernel<<<static_cast<unsigned int>(grid), kBlock, 0, stream>>>(
        static_cast<const uint4*>(head.data), static_cast<const uint4*>(rows.data),
        static_cast<uint4*>(joined.data), head.ne[0] / 8, rows.ne[0] / 8, joined.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

void proposal_select_sampled_launch(Tensor& proposal_tokens, const Tensor& sampled,
                                    const SamplingConfig* configs, cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int count      = proposal_tokens.ne[0];
    const int grid       = std::max(1, div_up(count, kBlock));
    proposal_select_sampled_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<std::int32_t*>(proposal_tokens.data),
        static_cast<const std::int32_t*>(sampled.data), configs, count);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
