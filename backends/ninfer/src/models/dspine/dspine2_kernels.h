#pragma once

// The DSpine2 drafter's private kernels (models/dspine/dspine2.cpp): each one transcribes a
// stage of the reference Qwen4DSpine2DraftModel forward. Every tensor is contiguous with its
// fastest axis first, as core/tensor.h indexes them.

#include "core/tensor.h"
#include "ninfer/ops/sampling.h"

#include <cstdint>

#include <cuda_runtime.h>

namespace ninfer::models::dspine::detail {

void gather_rk8v4(const Tensor& keys, const Tensor& values, const Tensor& ks, const Tensor& vs,
                  const Tensor& table, const Tensor& slots, const Tensor& counts, int layer,
                  Tensor& k, Tensor& v, cudaStream_t stream);

void gdn_conv4_prep(const Tensor& q_draft, const Tensor& k_v, const Tensor& a_in,
                    const Tensor& b_in, const Tensor& bnd_x, const Tensor& bnd_valid,
                    const Tensor& conv_q, const Tensor& conv_kv, const Tensor& dt_bias,
                    const Tensor& a_log, Tensor& q_hv, Tensor& k_hv, Tensor& v_hv, Tensor& g,
                    Tensor& beta, std::int32_t key_heads, std::int32_t value_heads, bool is_wy,
                    cudaStream_t stream);

void gdn_state_wy7(const Tensor& q_hv, const Tensor& k_hv, const Tensor& v_hv, const Tensor& g,
                   const Tensor& beta, const Tensor& z_in, const Tensor& ssm, const Tensor& lanes,
                   const Tensor& valid, const Tensor& norm_weight, Tensor& o_out,
                   std::int32_t z_col_off, bool is_wy, cudaStream_t stream);

void entry_stage(const Tensor& lanes, const Tensor& frontiers, const Tensor& h_pool,
                 const Tensor& aux_pool, Tensor& h_rows, Tensor& aux_rows, Tensor& valid,
                 std::int32_t max_requests, cudaStream_t stream);

void silu_inplace(Tensor& x, cudaStream_t stream);

void add_one_fp32(const Tensor& in, Tensor& out, cudaStream_t stream);

void clsm_gate_apply_add(Tensor& out, const Tensor& gate, const Tensor& dynamic,
                         const Tensor& base_scale, cudaStream_t stream);

void clsm_latent(const Tensor& stats, const Tensor& down, const Tensor& bias, const Tensor& h_proj,
                 Tensor& lat, cudaStream_t stream);

void gather_dot_2d(const Tensor& x, const Tensor& w, const Tensor& ids, Tensor& out,
                   cudaStream_t stream);

// The same gather-dot against Q8_G32_FP16 head rows (codes [n, k] int8, scales [n, k / 32] FP16).
void gather_dot_2d_q8(const Tensor& x, const void* codes, const void* scales, int n,
                      const Tensor& ids, Tensor& out, cudaStream_t stream);

void gather_dot_2d_q8_masked(const Tensor& x, const void* codes, const void* scales, int n,
                             const Tensor& ids, const Tensor& mask, float neg_fill, Tensor& out,
                             cudaStream_t stream);

// Embedding rows from Q8_G32_FP16 codes/scales: out [hidden, batch] BF16.
void embedding_q8_g32(const Tensor& ids, const void* codes, const void* scales, int n, int hidden,
                      Tensor& out, cudaStream_t stream);

// Quantizes a row-major BF16 matrix [rows, k] to Q8_G32_FP16 RowSplit planes (int8 codes
// [rows, k], FP16 scales [rows, k / 32]). k must be a multiple of 32.
void quantize_q8_g32(const void* w, void* codes, void* scales, long long rows, int k,
                     cudaStream_t stream);

// Q4_G64_FP16 RowSplit planes: packed nibble codes [rows, k / 2], FP16 scales [rows, k / 64].
void quantize_q4_g64(const void* w, void* codes, void* scales, long long rows, int k,
                     cudaStream_t stream);

void gather_dot_2d_q4(const Tensor& x, const void* codes, const void* scales, int n,
                      const Tensor& ids, Tensor& out, cudaStream_t stream);

void gather_dot_2d_q4_masked(const Tensor& x, const void* codes, const void* scales, int n,
                             const Tensor& ids, const Tensor& mask, float neg_fill, Tensor& out,
                             cudaStream_t stream);

// Tail step: gather-dot of (x + add) against Q4 rows (one query row).
void gather_dot_2d_q4_add(const Tensor& x, const Tensor& add, const void* codes,
                          const void* scales, int n, const Tensor& ids, Tensor& out,
                          cudaStream_t stream);

void embedding_q4_g64(const Tensor& ids, const void* codes, const void* scales, int n, int hidden,
                      Tensor& out, cudaStream_t stream);

void weighted_gather_acc_q4(const Tensor& p, const void* codes, const void* scales,
                            const Tensor& ids, Tensor& out, Tensor& scratch, bool accumulate,
                            cudaStream_t stream);

void qsp_core_dyn_softmax(const Tensor& core, const Tensor& dyn, float beta, Tensor& p_core,
                          Tensor& p_dyn, cudaStream_t stream);

void weighted_gather_acc(const Tensor& p, const Tensor& embed, const Tensor& ids, Tensor& out,
                         Tensor& scratch, bool accumulate, cudaStream_t stream);

void weighted_gather_acc_q8(const Tensor& p, const void* codes, const void* scales,
                            const Tensor& ids, Tensor& out, Tensor& scratch, bool accumulate,
                            cudaStream_t stream);

void fast_vocab_topk(const Tensor& logits, Tensor& ids, Tensor& scratch, int domain,
                     cudaStream_t stream);

void innovation(const Tensor& e, const Tensor& predicted, const Tensor& spine, int step,
                const Tensor& ew, const Tensor& sw, Tensor& out, cudaStream_t stream);

void fold_weight(const Tensor& w, const Tensor& scale, int hop, Tensor& out);

void dyn_cluster_ids(const Tensor& cluster, const Tensor& tokens, const Tensor& novel, Tensor& ids,
                     Tensor& out_novel, cudaStream_t stream);

void take_columns(const Tensor& src, Tensor& dst, std::int32_t dst_columns, cudaStream_t stream);

void take_column(const Tensor& src, Tensor& dst, std::int32_t index, cudaStream_t stream);

void sampling_params(const ops::SamplingConfig* configs, Tensor& temps, Tensor& top_ks,
                     Tensor& top_ps, Tensor& min_ps, Tensor& greedy, cudaStream_t stream);

void commit_target(const Tensor& features, const Tensor& positions, const Tensor& counts,
                   const Tensor& selected, Tensor hidden, Tensor aux, Tensor b34, Tensor b38,
                   Tensor valid, Tensor slots, Tensor lengths, cudaStream_t stream);

void assemble_anchor_columns(const Tensor& anchor, const Tensor& proposals, Tensor& out,
                             cudaStream_t stream);

void qsp_write_back(const Tensor& h_rows, const Tensor& projected, const Tensor& ctx_next,
                    const Tensor& valid, const Tensor& next_norm, float write_scale, float eps,
                    Tensor& h_out, Tensor& hn_out, bool has_ctx, bool do_norm, cudaStream_t stream);

void gather_dot_2d_masked(const Tensor& x, const Tensor& w, const Tensor& ids, const Tensor& mask,
                          float neg_fill, Tensor& out, cudaStream_t stream);

void topk2(const Tensor& logits, Tensor& out, cudaStream_t stream);

void pfx7_kv_store_and_attn(const Tensor& qkv, Tensor& k_plane, Tensor& v_plane,
                            const Tensor& alibi, Tensor& ao, std::int32_t step,
                            cudaStream_t stream);

void add_and_rmsnorm(const Tensor& a, const Tensor& b, const Tensor& w, float eps, Tensor& sum,
                     Tensor& normed, cudaStream_t stream);

void cand_topk_topp_sample(const Tensor& scores, const Tensor& ids, const Tensor& temps,
                           const Tensor& top_ks, const Tensor& top_ps, const Tensor& min_ps,
                           const Tensor& greedy, const ops::SamplingConfig* configs,
                           const Tensor& positions, int step, Tensor& probs, Tensor& out_tokens,
                           float* confidence, cudaStream_t stream);

void tail_norm_cat(const Tensor& h, const Tensor& e, const Tensor& w, const Tensor& hn_w,
                   const Tensor& en_w, const Tensor& ln_w, float eps, Tensor& cat,
                   cudaStream_t stream);

void taps6_fusion(const Tensor& taps6, const Tensor& probs, const Tensor* base, Tensor& out,
                  cudaStream_t stream);

void softmax_transpose(const Tensor& fusion, Tensor& out, cudaStream_t stream);

void slot_bmm(const Tensor& lat, const Tensor& up, Tensor& out, cudaStream_t stream);

void aux5_rmsnorm(const Tensor& aux_prev, const Tensor& valid, const Tensor& aux_norm, float eps,
                  Tensor& out, cudaStream_t stream);

void entry_dual_eh_norm(const Tensor& token_rows, const Tensor& hidden, const Tensor& valid,
                        const Tensor& mtp_ew, const Tensor& mtp_hw, const Tensor& si_ew,
                        const Tensor& si_hw, float eps, Tensor& mtp_cat, Tensor& si_cat,
                        Tensor& anc_rms, cudaStream_t stream);

void slot_init_assemble(const Tensor& e, const Tensor& mtp_delta, const Tensor& tail_delta,
                        const Tensor& si_embed, const Tensor& anc_rms, const Tensor& valid,
                        const Tensor& ctx0, const Tensor& in_norm, float eps, Tensor& h, Tensor& hn,
                        cudaStream_t stream);

void conv2_prep(const Tensor& x, const Tensor& projection, const Tensor& base, const Tensor& steer,
                bool has_steer, Tensor& out, Tensor& query, Tensor& key_value, cudaStream_t stream);

void conv2_finish(const Tensor& sub, const Tensor& projection, const Tensor& base,
                  const Tensor& residual, const Tensor& extra, bool has_extra,
                  const Tensor& norm_weight, bool do_norm, float eps, Tensor& out, Tensor& normed,
                  cudaStream_t stream);

void qsa_qkv_exact_prep(const Tensor& q_in, const Tensor& k_in, const Tensor& v_in,
                        const Tensor& anc_pos, const Tensor& inv_freq, const Tensor& q_norm_1p,
                        const Tensor& q_scale_1p, const Tensor& k_norm_1p, Tensor& q_grp,
                        Tensor& k_blk, Tensor& v_blk, float eps, cudaStream_t stream);

void qsa_splitk_flash(const Tensor& q_grp, const Tensor& k_pages, const Tensor& v_pages,
                      const Tensor& table, std::int32_t table_stride, const Tensor& sel_slots,
                      const Tensor& sel_cnts, std::int32_t layer, std::int32_t requests,
                      const Tensor& lanes, std::int32_t page_tokens, std::int32_t kv_heads,
                      Tensor& o_part, Tensor& lse_part, std::int32_t split, cudaStream_t stream);

void qsa_combine_blk7_sink_gate(const Tensor& q_grp, const Tensor& k_blk, const Tensor& v_blk,
                                const Tensor& q_in, const Tensor& o_part, const Tensor& lse_part,
                                const Tensor& sink, Tensor& ao, Tensor& stats, std::int32_t split,
                                std::int32_t rows, std::int32_t kv_heads, std::int32_t heads_per_kv,
                                std::int32_t stride_qm, cudaStream_t stream);

void qsp_spine7(const Tensor& pfx_q, const Tensor& gate_q, const Tensor& ctx, const Tensor& pfx_k,
                const Tensor& pfx_v, const Tensor& adj, const Tensor& gate_e, const Tensor& steer_e,
                const Tensor& alibi, const Tensor& gate_bias, const Tensor& rec_bias,
                const Tensor& u_prev, Tensor& u_next, Tensor& u_mod, Tensor* steer_in,
                bool has_uprev, cudaStream_t stream);

// The same hop from joined projections: q_planes {3 * 512, 7} = (prefix_q, gate_q, ctx) and
// e_planes {5 * 512, 7} = (prefix_k, prefix_v, adj, gate_e, steer_e), one sequence.
void qsp_spine7_planes(const Tensor& q_planes, const Tensor& e_planes, const Tensor& alibi,
                       const Tensor& gate_bias, const Tensor& rec_bias, const Tensor& u_prev,
                       Tensor& u_next, Tensor& u_mod, Tensor* steer_in, bool has_uprev,
                       cudaStream_t stream);

} // namespace ninfer::models::dspine::detail
