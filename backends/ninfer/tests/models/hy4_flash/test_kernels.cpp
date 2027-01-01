// Independent FP64 oracle tests for Tencent Hy4-Flash (HYV4FlashForCausalLM) CUDA kernels:
//  - expand_streams, ihc_mix_split, ihc_pre_norm, ihc_post, ihc_head_norm (including + hc_eps on
//    both pre and post, identity comb, and 4-stream output collapse)
//  - split_rotate_q, pack_absorbed_q, mla_kv_post (SWA ring and linear sparse)
//  - indexer_pool_update, indexer_scores, indexer_select_pools (kpool=4, multi-step streaming and
//    tail-ring preservation across speculative verification rollback)
//  - mla_attention with learnable attn_sinks: calls of 1 to 8 tokens of three sequences at 1, 8 and
//    16 splits, over a sliding window in a wrapped ring and over the sparse mode's dense and
//    selected keys, fewer than the splits among them
//  - indexer_prompt_scores over several tiles of pools, indexer_scores of the same tokens, and
//    indexer_select_pools of their scores, ties included, against a sort
//  - mla_prompt_attention of a prompt's run: a sliding window that fills and wraps its ring within
//    the call, and dense then selected keys of the sparse mode
//  - engram_norm (of rows ops::ngram_embed_rows decodes; independent FP64 decoding of Q4_0 blocks)
//  and
//    engram_apply (HY_V4_FLASH_ENGRAM_EPS, kv_b bias, signed-sqrt gate + hc_scale, valid=0 no-op)
//  - route_sigmoid_bias against a sort at banks of 40 to 1024 experts, with and without a bias
//    toward experts the device holds; rows of NaN scores name distinct experts of the bank and
//    leave the other rows as they are
//  - swiglu, clamped_swiglu (min(g, 10) * clamp(u, -10, 10)), and its middles
//    bit for bit as the CPU's share of the decode misses computes them
//    (gguf_cpu_clamped_swiglu_bf16 with FP32 inputs, every CPU backend, rows scaled per token)

#include "core/device_buffer.h"
#include "core/expert_delivery.h"
#include "core/qtype.h"
#include "largest_error.h"
#include "models/hy4_flash/cpu_experts.h"
#include "models/hy4_flash/kernels.h"
#include "ninfer/ops/ngram_rows.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/common/fixed_point.cuh"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/moe_experts/gguf_expert_cpu.h"
#include "ops/moe_experts/stq_rows.h"
#include "ops/stq_oracle.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace K = ninfer::models::hy4_flash::kernels;

void check_cuda_test(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void require(bool cond, const std::string& msg) {
    if (!cond) { throw std::runtime_error(msg); }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<double>& b) {
    require(a.size() == b.size(), "size mismatch in max_abs_diff");
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ninfer::test::keep_largest(worst, std::abs(double(a[i]) - b[i]));
    }
    return float(worst);
}

std::vector<float> rand_vec(std::mt19937& rng, std::size_t n, float lo = -1.0F, float hi = 1.0F) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) { x = dist(rng); }
    return v;
}

void test_ihc(std::mt19937& rng, cudaStream_t stream) {
    const int T = 5, S = 4, H = 256;
    const float rms_eps = 1e-5F, hc_eps = 1e-6F, mag = 2.0F;
    auto h_init = rand_vec(rng, std::size_t(T) * S * H, -1.5F, 1.5F);
    auto fn     = rand_vec(rng, std::size_t(2) * S * S * H, -0.05F, 0.05F);
    auto scale  = std::vector<float>{0.15F, 0.25F};
    auto base   = rand_vec(rng, std::size_t(2) * S, -0.5F, 0.5F);
    auto norm_w = rand_vec(rng, H, 0.5F, 1.5F);
    auto y_sub  = rand_vec(rng, std::size_t(T) * H, -1.0F, 1.0F);

    // FP64 oracle
    std::vector<double> pre_ref(std::size_t(T) * S);
    std::vector<double> post_ref(std::size_t(T) * S);
    std::vector<double> norm_ref(std::size_t(T) * H);
    std::vector<double> h_after_ref(h_init.begin(), h_init.end());

    const int K_dim = S * H;
    for (int t = 0; t < T; ++t) {
        double sq = 0.0;
        for (int i = 0; i < K_dim; ++i) {
            const double v = h_init[std::size_t(t) * K_dim + i];
            sq += v * v;
        }
        const double inv = 1.0 / std::sqrt(sq / double(K_dim) + double(rms_eps));
        for (int r = 0; r < 2 * S; ++r) {
            double dot = 0.0;
            for (int i = 0; i < K_dim; ++i) {
                dot += (double(h_init[std::size_t(t) * K_dim + i]) * inv) *
                       double(fn[std::size_t(r) * K_dim + i]);
            }
            const int half = r < S ? 0 : 1;
            const double x = dot * double(scale[half]) + double(base[r]);
            const double sig = 1.0 / (1.0 + std::exp(-x));
            if (half == 0) {
                pre_ref[std::size_t(t) * S + r] = sig + double(hc_eps);
            } else {
                post_ref[std::size_t(t) * S + (r - S)] = double(mag) * sig + double(hc_eps);
            }
        }
        std::vector<double> collapsed(H, 0.0);
        double sq_c = 0.0;
        for (int i = 0; i < H; ++i) {
            double acc = 0.0;
            for (int s = 0; s < S; ++s) {
                acc += pre_ref[std::size_t(t) * S + s] *
                       double(h_init[(std::size_t(t) * S + s) * H + i]);
            }
            collapsed[i] = acc;
            sq_c += acc * acc;
        }
        const double inv_c = 1.0 / std::sqrt(sq_c / double(H) + double(rms_eps));
        for (int i = 0; i < H; ++i) {
            norm_ref[std::size_t(t) * H + i] = collapsed[i] * inv_c * double(norm_w[i]);
        }
        for (int s = 0; s < S; ++s) {
            for (int i = 0; i < H; ++i) {
                h_after_ref[(std::size_t(t) * S + s) * H + i] +=
                    post_ref[std::size_t(t) * S + s] * double(y_sub[std::size_t(t) * H + i]);
            }
        }
    }

    DeviceBuffer d_h(h_init.size() * 4), d_fn(fn.size() * 4), d_scale(scale.size() * 4),
        d_base(base.size() * 4), d_nw(norm_w.size() * 4), d_y(y_sub.size() * 4),
        d_scratch(K::ihc_mix_scratch_floats(T, S) * 4), d_pre(T * S * 4), d_post(T * S * 4),
        d_norm_bf16(T * H * 2), d_norm_f32(T * H * 4);
    d_h.copy_from_host(h_init.data(), h_init.size() * 4);
    d_fn.copy_from_host(fn.data(), fn.size() * 4);
    d_scale.copy_from_host(scale.data(), scale.size() * 4);
    d_base.copy_from_host(base.data(), base.size() * 4);
    d_nw.copy_from_host(norm_w.data(), norm_w.size() * 4);
    d_y.copy_from_host(y_sub.data(), y_sub.size() * 4);

    K::ihc_mix_split({static_cast<const float*>(d_h.p), static_cast<const float*>(d_fn.p),
                      static_cast<float*>(d_scratch.p), T, S, H,
                      static_cast<const float*>(d_scale.p), static_cast<const float*>(d_base.p),
                      rms_eps, hc_eps, mag, static_cast<float*>(d_pre.p),
                      static_cast<float*>(d_post.p)},
                     stream);
    K::ihc_pre_norm(static_cast<const float*>(d_h.p), static_cast<const float*>(d_pre.p),
                    static_cast<const float*>(d_nw.p), T, S, H, rms_eps,
                    static_cast<__nv_bfloat16*>(d_norm_bf16.p), static_cast<float*>(d_norm_f32.p),
                    stream);
    K::ihc_post(static_cast<float*>(d_h.p), static_cast<const float*>(d_y.p),
                static_cast<const float*>(d_post.p), T, S, H, stream);
    check_cuda_test(cudaStreamSynchronize(stream), "ihc sync");

    std::vector<float> pre_got(T * S), post_got(T * S), norm_got(T * H), h_got(h_init.size());
    d_pre.copy_to_host(pre_got.data(), pre_got.size() * 4);
    d_post.copy_to_host(post_got.data(), post_got.size() * 4);
    d_norm_f32.copy_to_host(norm_got.data(), norm_got.size() * 4);
    d_h.copy_to_host(h_got.data(), h_got.size() * 4);

    require(max_abs_diff(pre_got, pre_ref) < 2e-5F, "ihc pre mismatch");
    require(max_abs_diff(post_got, post_ref) < 2e-5F, "ihc post mismatch");
    require(max_abs_diff(norm_got, norm_ref) < 2e-4F, "ihc pre_norm mismatch");
    require(max_abs_diff(h_got, h_after_ref) < 2e-4F, "ihc residual post mismatch");

    // Test ihc_head_norm (output 4-stream collapse)
    auto hfn = rand_vec(rng, std::size_t(S) * S * H, -0.05F, 0.05F);
    auto hsc = std::vector<float>{0.2F};
    auto hbs = rand_vec(rng, S, -0.3F, 0.3F);
    std::vector<double> head_ref(std::size_t(T) * H);
    for (int t = 0; t < T; ++t) {
        double sq = 0.0;
        for (int i = 0; i < K_dim; ++i) {
            const double v = h_after_ref[std::size_t(t) * K_dim + i];
            sq += v * v;
        }
        const double inv = 1.0 / std::sqrt(sq / double(K_dim) + double(rms_eps));
        std::vector<double> w(S);
        for (int s = 0; s < S; ++s) {
            double dot = 0.0;
            for (int i = 0; i < K_dim; ++i) {
                dot += (h_after_ref[std::size_t(t) * K_dim + i] * inv) *
                       double(hfn[std::size_t(s) * K_dim + i]);
            }
            w[s] = 1.0 / (1.0 + std::exp(-(dot * double(hsc[0]) + double(hbs[s])))) + double(hc_eps);
        }
        std::vector<double> col(H, 0.0);
        double sq_c = 0.0;
        for (int i = 0; i < H; ++i) {
            for (int s = 0; s < S; ++s) { col[i] += w[s] * h_after_ref[(std::size_t(t) * S + s) * H + i]; }
            sq_c += col[i] * col[i];
        }
        const double inv_c = 1.0 / std::sqrt(sq_c / double(H) + double(rms_eps));
        for (int i = 0; i < H; ++i) { head_ref[std::size_t(t) * H + i] = col[i] * inv_c * double(norm_w[i]); }
    }
    DeviceBuffer d_hfn(hfn.size() * 4), d_hsc(4), d_hbs(S * 4);
    d_hfn.copy_from_host(hfn.data(), hfn.size() * 4);
    d_hsc.copy_from_host(hsc.data(), 4);
    d_hbs.copy_from_host(hbs.data(), S * 4);
    K::ihc_head_norm(static_cast<const float*>(d_h.p), static_cast<const float*>(d_hfn.p),
                     static_cast<const float*>(d_hsc.p), static_cast<const float*>(d_hbs.p),
                     static_cast<const float*>(d_nw.p), static_cast<float*>(d_scratch.p), T, S, H,
                     rms_eps, hc_eps, static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                     static_cast<float*>(d_norm_f32.p), stream);
    check_cuda_test(cudaStreamSynchronize(stream), "ihc_head sync");
    d_norm_f32.copy_to_host(norm_got.data(), norm_got.size() * 4);
    require(max_abs_diff(norm_got, head_ref) < 2e-4F, "ihc_head_norm mismatch");
}

void test_indexer_and_mla(std::mt19937& rng, cudaStream_t stream) {
    // Verify compressed k-pool indexer (kpool=4) incremental streaming + tail_ring safety +
    // MLA attention with learnable sinks (both SWA and sparse, splits=1 vs splits=4).
    const int idx_d = 128, rope_d = 64, kpool = 4, tail_ring = 32, max_pools = 8, idx_h = 16;
    const int n_tok = 14;
    const float rms_eps = 1e-5F;
    auto iv        = rand_vec(rng, n_tok * idx_d, -1.0F, 1.0F);
    auto ig        = rand_vec(rng, n_tok * idx_d, -1.0F, 1.0F);
    auto comp_ape  = rand_vec(rng, kpool * idx_d, -0.5F, 0.5F);
    auto comp_norm = rand_vec(rng, idx_d, 0.5F, 1.5F);
    std::vector<float> freq(rope_d / 2);
    for (int p = 0; p < rope_d / 2; ++p) {
        freq[p] = float(std::pow(1e7, -2.0 * double(p) / double(rope_d)));
    }

    // FP64 oracle for completed pools 0, 1, 2 (positions 0..11)
    std::vector<double> pools_ref(3 * idx_d, 0.0);
    for (int g = 0; g < 3; ++g) {
        std::vector<double> pooled(idx_d, 0.0);
        for (int c = 0; c < idx_d; ++c) {
            double mx = -1e30;
            double lg[4];
            for (int m = 0; m < 4; ++m) {
                lg[m] = double(ig[(g * 4 + m) * idx_d + c]) + double(comp_ape[m * idx_d + c]);
                mx    = std::max(mx, lg[m]);
            }
            double sum = 0.0;
            for (int m = 0; m < 4; ++m) { lg[m] = std::exp(lg[m] - mx); sum += lg[m]; }
            double acc = 0.0;
            for (int m = 0; m < 4; ++m) { acc += (lg[m] / sum) * double(iv[(g * 4 + m) * idx_d + c]); }
            pooled[c] = acc;
        }
        double sq = 0.0;
        for (int c = 0; c < idx_d; ++c) { sq += pooled[c] * pooled[c]; }
        const double inv = 1.0 / std::sqrt(sq / double(idx_d) + double(rms_eps));
        for (int c = 0; c < idx_d; ++c) { pooled[c] *= inv * double(comp_norm[c]); }
        const int nope = idx_d - rope_d;
        for (int c = 0; c < nope; ++c) { pools_ref[g * idx_d + c] = pooled[c]; }
        for (int p = 0; p < rope_d / 2; ++p) {
            const double ang = double(g * 4) * double(freq[p]);
            const double s = std::sin(ang), c = std::cos(ang);
            const double x0 = pooled[nope + 2 * p], x1 = pooled[nope + 2 * p + 1];
            pools_ref[g * idx_d + nope + 2 * p]     = x0 * c - x1 * s;
            pools_ref[g * idx_d + nope + 2 * p + 1] = x0 * s + x1 * c;
        }
    }

    // Run in 3 chunks (0..4, then 5..5, then fake rejected verify at 6..10, then real 6..13) to
    // prove tail_ring=32 preserves accepted slot 5 across speculative rollback!
    DeviceBuffer d_iv(n_tok * idx_d * 4), d_ig(n_tok * idx_d * 4), d_pos(n_tok * 4),
        d_ape(comp_ape.size() * 4), d_cn(comp_norm.size() * 4), d_freq(freq.size() * 4),
        d_tiv(tail_ring * idx_d * 4), d_tig(tail_ring * idx_d * 4),
        d_pc(max_pools * idx_d * 2);
    d_ape.copy_from_host(comp_ape.data(), comp_ape.size() * 4);
    d_cn.copy_from_host(comp_norm.data(), comp_norm.size() * 4);
    d_freq.copy_from_host(freq.data(), freq.size() * 4);
    d_tiv.fill(0);
    d_tig.fill(0);
    d_pc.fill(0);

    auto run_chunk = [&](int start, int count, const float* iv_src, const float* ig_src) {
        std::vector<std::int32_t> pos(count);
        for (int i = 0; i < count; ++i) { pos[i] = start + i; }
        d_iv.copy_from_host(iv_src, std::size_t(count) * idx_d * 4);
        d_ig.copy_from_host(ig_src, std::size_t(count) * idx_d * 4);
        d_pos.copy_from_host(pos.data(), std::size_t(count) * 4);
        K::indexer_pool_update({static_cast<const float*>(d_iv.p),
                                static_cast<const float*>(d_ig.p), count, idx_d, rope_d, kpool,
                                tail_ring, static_cast<const std::int32_t*>(d_pos.p), nullptr, 0,
                                static_cast<const float*>(d_ape.p),
                                static_cast<const float*>(d_cn.p), rms_eps,
                                static_cast<const float*>(d_freq.p),
                                static_cast<float*>(d_tiv.p), static_cast<float*>(d_tig.p),
                                std::int64_t(tail_ring) * idx_d, static_cast<__half*>(d_pc.p),
                                std::int64_t(max_pools) * idx_d},
                               stream);
    };
    run_chunk(0, 6, iv.data(), ig.data());
    auto garbage = rand_vec(rng, 5 * idx_d, -9.0F, 9.0F);
    run_chunk(6, 5, garbage.data(), garbage.data()); // simulated rejected verify at pos 6..10
    run_chunk(6, 8, iv.data() + 6 * idx_d, ig.data() + 6 * idx_d); // real tokens 6..13
    check_cuda_test(cudaStreamSynchronize(stream), "indexer sync");

    std::vector<__half> got_h(3 * idx_d);
    d_pc.copy_to_host(got_h.data(), got_h.size() * 2);
    std::vector<float> got_f(3 * idx_d);
    for (std::size_t i = 0; i < got_h.size(); ++i) { got_f[i] = __half2float(got_h[i]); }
    require(max_abs_diff(got_f, pools_ref) < 5e-3F, "indexer pooled cache mismatch");

    // Test mla_attention with sinks (splits=1 vs splits=4 vs FP64 oracle)
    const int heads = 4, kv_l = 512, qk_r = 64, lat_d = kv_l + qk_r, ctx = 37;
    auto kv_f = rand_vec(rng, ctx * lat_d, -0.5F, 0.5F);
    auto q_f  = rand_vec(rng, heads * lat_d, -0.5F, 0.5F);
    auto sinks = rand_vec(rng, heads, -1.0F, 2.0F);
    std::vector<__half> kv_h(kv_f.size()), q_h(q_f.size());
    for (std::size_t i = 0; i < kv_f.size(); ++i) { kv_h[i] = __float2half(kv_f[i]); }
    for (std::size_t i = 0; i < q_f.size(); ++i) { q_h[i] = __float2half(q_f[i]); }
    const float kq_scale = 1.0F / std::sqrt(256.0F);

    std::vector<double> mla_ref(heads * kv_l, 0.0);
    for (int h = 0; h < heads; ++h) {
        std::vector<double> sc(ctx);
        double mx = double(sinks[h]);
        for (int j = 0; j < ctx; ++j) {
            double dot = 0.0;
            for (int d = 0; d < lat_d; ++d) {
                dot += double(__half2float(q_h[h * lat_d + d])) *
                       double(__half2float(kv_h[j * lat_d + d]));
            }
            sc[j] = dot * double(kq_scale);
            mx    = std::max(mx, sc[j]);
        }
        double denom = std::exp(double(sinks[h]) - mx);
        for (int j = 0; j < ctx; ++j) {
            sc[j] = std::exp(sc[j] - mx);
            denom += sc[j];
        }
        for (int d = 0; d < kv_l; ++d) {
            double acc = 0.0;
            for (int j = 0; j < ctx; ++j) {
                acc += (sc[j] / denom) * double(__half2float(kv_h[j * lat_d + d]));
            }
            mla_ref[h * kv_l + d] = acc;
        }
    }

    DeviceBuffer d_kv(kv_h.size() * 2), d_q(q_h.size() * 2), d_sinks(heads * 4),
        d_apos(4), d_part(K::mla_attention_workspace_floats(1, heads, kv_l, 4) * 4),
        d_out1(heads * kv_l * 2), d_out4(heads * kv_l * 2);
    const std::int32_t pos_last = ctx - 1;
    d_kv.copy_from_host(kv_h.data(), kv_h.size() * 2);
    d_q.copy_from_host(q_h.data(), q_h.size() * 2);
    d_sinks.copy_from_host(sinks.data(), heads * 4);
    d_apos.copy_from_host(&pos_last, 4);

    K::mla_attention({static_cast<const __half*>(d_q.p), 1, heads, kv_l, qk_r,
                      static_cast<const std::int32_t*>(d_apos.p), nullptr, 0,
                      static_cast<const __half*>(d_kv.p), std::int64_t(ctx) * lat_d, 0, 0, nullptr,
                      nullptr, 0, static_cast<const float*>(d_sinks.p), kq_scale, 1,
                      static_cast<float*>(d_part.p), static_cast<__nv_bfloat16*>(d_out1.p)},
                     stream);
    K::mla_attention({static_cast<const __half*>(d_q.p), 1, heads, kv_l, qk_r,
                      static_cast<const std::int32_t*>(d_apos.p), nullptr, 0,
                      static_cast<const __half*>(d_kv.p), std::int64_t(ctx) * lat_d, 0, 0, nullptr,
                      nullptr, 0, static_cast<const float*>(d_sinks.p), kq_scale, 4,
                      static_cast<float*>(d_part.p), static_cast<__nv_bfloat16*>(d_out4.p)},
                     stream);
    check_cuda_test(cudaStreamSynchronize(stream), "mla sync");

    std::vector<__nv_bfloat16> o1(heads * kv_l), o4(heads * kv_l);
    d_out1.copy_to_host(o1.data(), o1.size() * 2);
    d_out4.copy_to_host(o4.data(), o4.size() * 2);
    std::vector<float> f1(heads * kv_l), f4(heads * kv_l);
    for (std::size_t i = 0; i < f1.size(); ++i) {
        f1[i] = __bfloat162float(o1[i]);
        f4[i] = __bfloat162float(o4[i]);
    }
    require(max_abs_diff(f1, mla_ref) < 5e-3F, "mla_attention splits=1 mismatch");
    require(max_abs_diff(f4, mla_ref) < 5e-3F, "mla_attention splits=4 mismatch");
}

std::vector<__half> to_half(const std::vector<float>& x) {
    std::vector<__half> out(x.size());
    std::transform(x.begin(), x.end(), out.begin(), [](float v) { return __float2half(v); });
    return out;
}

// One query's attention over the latent rows `keys` with the head's sink: out[0 .. kv_l).
void attend(const __half* q, const std::vector<const __half*>& keys, int kv_l, int row, float sink,
            float scale, double* out) {
    std::vector<double> scores;
    double best = sink;
    for (const __half* key : keys) {
        double dot = 0.0;
        for (int d = 0; d < row; ++d) {
            dot += double(__half2float(q[d])) * double(__half2float(key[d]));
        }
        scores.push_back(dot * scale);
        best = std::max(best, scores.back());
    }
    double sum = std::exp(sink - best);
    for (double& x : scores) { sum += x = std::exp(x - best); }
    for (std::size_t i = 0; i < keys.size(); ++i) {
        for (int d = 0; d < kv_l; ++d) {
            out[d] += scores[i] / sum * double(__half2float(keys[i][d]));
        }
    }
}

// A query's split and rotation, its packed row, and the latent rows of two sequences' tokens in a
// ring and in a linear cache.
void test_latent_rows(std::mt19937& rng, cudaStream_t stream) {
    const int tokens = 3, heads = 2, nope = 192, rope = 64, kv_l = 512, row = kv_l + rope;
    const float eps = 1e-5F;
    const std::vector<std::int32_t> position{5, 70, 71}, sequence{1, 0, 1};
    std::vector<float> freq(rope / 2);
    for (int p = 0; p < rope / 2; ++p) {
        freq[p] = float(std::pow(1e4, -2.0 * double(p) / double(rope)));
    }
    const auto rotate = [&](const float* x, int pos, double* out) {
        for (int p = 0; p < rope / 2; ++p) {
            const double angle = double(pos) * double(freq[p]);
            const double s = std::sin(angle), c = std::cos(angle);
            out[2 * p]     = x[2 * p] * c - x[2 * p + 1] * s;
            out[2 * p + 1] = x[2 * p] * s + x[2 * p + 1] * c;
        }
    };
    const auto q           = rand_vec(rng, std::size_t(tokens) * heads * (nope + rope));
    const auto q_abs       = rand_vec(rng, std::size_t(tokens) * heads * kv_l);
    const auto latent      = rand_vec(rng, std::size_t(tokens) * row);
    const auto norm        = rand_vec(rng, kv_l, 0.5F, 1.5F);
    const std::size_t rows = std::size_t(tokens) * heads;
    std::vector<double> want_nope(rows * nope), want_rope(rows * rope), want_row(rows * row);
    for (std::size_t r = 0; r < rows; ++r) {
        const float* from = q.data() + r * (nope + rope);
        std::copy_n(from, nope, want_nope.begin() + std::ptrdiff_t(r) * nope);
        rotate(from + nope, position[r / heads], want_rope.data() + r * rope);
        std::copy_n(q_abs.begin() + std::ptrdiff_t(r) * kv_l, kv_l,
                    want_row.begin() + std::ptrdiff_t(r) * row);
        std::copy_n(want_rope.begin() + std::ptrdiff_t(r) * rope, rope,
                    want_row.begin() + std::ptrdiff_t(r) * row + kv_l);
    }
    DeviceBuffer d_q(q.size() * 4), d_abs(q_abs.size() * 4), d_latent(latent.size() * 4),
        d_norm(norm.size() * 4), d_freq(freq.size() * 4), d_pos(tokens * 4), d_seq(tokens * 4),
        d_nope(rows * nope * 2), d_rope(rows * rope * 4), d_row(rows * row * 2);
    d_q.copy_from_host(q.data(), d_q.bytes);
    d_abs.copy_from_host(q_abs.data(), d_abs.bytes);
    d_latent.copy_from_host(latent.data(), d_latent.bytes);
    d_norm.copy_from_host(norm.data(), d_norm.bytes);
    d_freq.copy_from_host(freq.data(), d_freq.bytes);
    d_pos.copy_from_host(position.data(), d_pos.bytes);
    d_seq.copy_from_host(sequence.data(), d_seq.bytes);
    K::split_rotate_q(static_cast<const float*>(d_q.p), tokens, heads, nope, rope,
                      static_cast<const std::int32_t*>(d_pos.p),
                      static_cast<const float*>(d_freq.p), static_cast<__nv_bfloat16*>(d_nope.p),
                      static_cast<float*>(d_rope.p), stream);
    K::pack_absorbed_q(static_cast<const float*>(d_abs.p), static_cast<const float*>(d_rope.p),
                       tokens, heads, kv_l, rope, static_cast<__half*>(d_row.p), stream);
    check_cuda_test(cudaStreamSynchronize(stream), "query rows sync");
    std::vector<__nv_bfloat16> got_nope(rows * nope);
    std::vector<float> got_rope(rows * rope), wide_nope(rows * nope), wide_row(rows * row);
    std::vector<__half> got_row(rows * row);
    d_nope.copy_to_host(got_nope.data(), d_nope.bytes);
    d_rope.copy_to_host(got_rope.data(), d_rope.bytes);
    d_row.copy_to_host(got_row.data(), d_row.bytes);
    std::transform(got_nope.begin(), got_nope.end(), wide_nope.begin(),
                   [](__nv_bfloat16 v) { return __bfloat162float(v); });
    std::transform(got_row.begin(), got_row.end(), wide_row.begin(),
                   [](__half v) { return __half2float(v); });
    require(max_abs_diff(wide_nope, want_nope) <= 0x1p-9F, "split_rotate_q nope mismatch");
    require(max_abs_diff(got_rope, want_rope) < 2e-5F, "split_rotate_q rotary mismatch");
    require(max_abs_diff(wide_row, want_row) < 6e-4F, "pack_absorbed_q mismatch");

    for (const int ring : {64, 0}) {
        const int slots = ring > 0 ? ring : 80;
        std::vector<double> want(std::size_t(2) * slots * row, 0.0);
        for (int t = 0; t < tokens; ++t) {
            const float* from = latent.data() + std::size_t(t) * row;
            const int slot    = ring > 0 ? position[t] % ring : position[t];
            double* to        = want.data() + (std::size_t(sequence[t]) * slots + slot) * row;
            double square     = 0.0;
            for (int i = 0; i < kv_l; ++i) { square += double(from[i]) * from[i]; }
            const double inverse = 1.0 / std::sqrt(square / kv_l + eps);
            for (int i = 0; i < kv_l; ++i) { to[i] = from[i] * inverse * norm[i]; }
            rotate(from + kv_l, position[t], to + kv_l);
        }
        DeviceBuffer d_cache(want.size() * 2);
        d_cache.fill(0);
        K::mla_kv_post({.kv_pe      = static_cast<const float*>(d_latent.p),
                        .tokens     = tokens,
                        .kv_lora    = kv_l,
                        .qk_rope    = rope,
                        .kv_norm    = static_cast<const float*>(d_norm.p),
                        .rms_eps    = eps,
                        .positions  = static_cast<const std::int32_t*>(d_pos.p),
                        .freq       = static_cast<const float*>(d_freq.p),
                        .cache      = static_cast<__half*>(d_cache.p),
                        .seq_stride = std::int64_t(slots) * row,
                        .sequences  = static_cast<const std::int32_t*>(d_seq.p),
                        .ring       = ring},
                       stream);
        check_cuda_test(cudaStreamSynchronize(stream), "latent rows sync");
        std::vector<__half> cache(want.size());
        std::vector<float> got(want.size());
        d_cache.copy_to_host(cache.data(), d_cache.bytes);
        std::transform(cache.begin(), cache.end(), got.begin(),
                       [](__half v) { return __half2float(v); });
        require(max_abs_diff(got, want) < 2e-3F, "mla_kv_post mismatch");
    }
}

// Decode calls of 1 to 8 tokens of three sequences: one that starts, one within the first keys and
// one past them, whose ring has wrapped.
void test_decode_attention(bool sliding, std::mt19937& rng, cudaStream_t stream) {
    const int heads = 5, kv_l = 512, qk_r = 64, row = kv_l + qk_r, sequences = 3;
    const int window = 48, ring = sliding ? 64 : 0, top_k = 64, last = 203;
    const int slots   = sliding ? ring : last;
    const float scale = 1.0F / 16.0F;
    const std::vector<std::int32_t> sequence{0, 0, 1, 2, 2, 2, 1, 2};
    const std::vector<std::int32_t> position{0, 1, 39, 199, 200, 201, 40, 202};
    const std::vector<int> reached{2, 41, last}; // positions of each sequence
    const auto rows = to_half(rand_vec(rng, std::size_t(sequences) * last * row, -0.5F, 0.5F));
    const auto key  = [&](int s, int p) { return rows.data() + (std::size_t(s) * last + p) * row; };
    std::vector<__half> cache(std::size_t(sequences) * slots * row, __float2half(1000.0F));
    for (int s = 0; s < sequences; ++s) {
        for (int p = sliding ? std::max(0, reached[s] - ring) : 0; p < reached[s]; ++p) {
            std::copy_n(key(s, p), row,
                        cache.begin() +
                            (std::ptrdiff_t(s) * slots + (sliding ? p % ring : p)) * row);
        }
    }
    const int most   = int(sequence.size());
    const auto q     = to_half(rand_vec(rng, std::size_t(most) * heads * row, -6.0F, 6.0F));
    const auto sinks = rand_vec(rng, heads, -4.0F, 4.0F);
    std::vector<std::int32_t> vis_pos(std::size_t(most) * top_k, 0), vis_count(most, 0);
    std::vector<double> want(std::size_t(most) * heads * kv_l, 0.0);
    for (int t = 0; t < most; ++t) {
        std::vector<std::int32_t> seen;
        for (int p = sliding ? std::max(0, position[t] - window + 1) : 0; p <= position[t]; ++p) {
            seen.push_back(p);
        }
        if (!sliding && position[t] >= top_k) {
            std::shuffle(seen.begin(), seen.end(), rng);
            seen.resize(position[t] == 200 ? 3 : top_k - position[t] % 4);
            std::sort(seen.begin(), seen.end());
            std::copy(seen.begin(), seen.end(), vis_pos.begin() + std::ptrdiff_t(t) * top_k);
            vis_count[t] = int(seen.size());
        }
        std::vector<const __half*> keys;
        for (const int p : seen) { keys.push_back(key(sequence[t], p)); }
        for (int h = 0; h < heads; ++h) {
            attend(q.data() + (std::size_t(t) * heads + h) * row, keys, kv_l, row, sinks[h], scale,
                   want.data() + (std::size_t(t) * heads + h) * kv_l);
        }
    }
    DeviceBuffer d_cache(cache.size() * 2), d_q(q.size() * 2), d_sinks(sinks.size() * 4),
        d_seq(most * 4), d_position(most * 4), d_pos(vis_pos.size() * 4), d_count(most * 4),
        d_partial(K::mla_attention_workspace_floats(most, heads, kv_l, 16) * 4),
        d_out(want.size() * 2);
    d_cache.copy_from_host(cache.data(), cache.size() * 2);
    d_q.copy_from_host(q.data(), q.size() * 2);
    d_sinks.copy_from_host(sinks.data(), sinks.size() * 4);
    d_seq.copy_from_host(sequence.data(), most * 4);
    d_position.copy_from_host(position.data(), most * 4);
    d_pos.copy_from_host(vis_pos.data(), vis_pos.size() * 4);
    d_count.copy_from_host(vis_count.data(), most * 4);
    for (const int splits : {1, 8, 16}) {
        for (const int tokens : {1, 2, 5, 8}) {
            d_out.fill(0xff);
            d_partial.fill(0xff);
            K::mla_attention(
                {.q                = static_cast<const __half*>(d_q.p),
                 .tokens           = tokens,
                 .heads            = heads,
                 .kv_lora          = kv_l,
                 .qk_rope          = qk_r,
                 .positions        = static_cast<const std::int32_t*>(d_position.p),
                 .sequences        = static_cast<const std::int32_t*>(d_seq.p),
                 .cache            = static_cast<const __half*>(d_cache.p),
                 .cache_seq_stride = std::int64_t(slots) * row,
                 .ring             = ring,
                 .window_size      = sliding ? window : 0,
                 .vis_pos          = sliding ? nullptr : static_cast<const std::int32_t*>(d_pos.p),
                 .vis_count = sliding ? nullptr : static_cast<const std::int32_t*>(d_count.p),
                 .top_k     = sliding ? 0 : top_k,
                 .sinks     = static_cast<const float*>(d_sinks.p),
                 .scale     = scale,
                 .splits    = splits,
                 .partial   = static_cast<float*>(d_partial.p),
                 .out       = static_cast<__nv_bfloat16*>(d_out.p)},
                stream);
            check_cuda_test(cudaStreamSynchronize(stream), "decode attention sync");
            std::vector<__nv_bfloat16> out(std::size_t(tokens) * heads * kv_l);
            d_out.copy_to_host(out.data(), out.size() * 2);
            double worst = 0.0;
            for (std::size_t i = 0; i < out.size(); ++i) {
                ninfer::test::keep_largest(worst,
                                           std::abs(double(__bfloat162float(out[i])) - want[i]));
            }
            const std::string what = std::string("mla_attention ") +
                                     (sliding ? "sliding" : "sparse") + ", " +
                                     std::to_string(tokens) + " tokens, " + std::to_string(splits) +
                                     " splits: worst " + std::to_string(worst);
            if (tokens == most) { std::cout << what << '\n'; }
            require(worst < 2e-3, what);
        }
    }
}

// A prompt's scores against FP64, then the pools each token selects against a stable sort.
void test_prompt_indexer(std::mt19937& rng, cudaStream_t stream) {
    const int idx_h = 3, idx_d = 128, kpool = 4, top_k = 64, tokens = 70, first = 33100;
    const int n_top = top_k / kpool - 1, width = (first + tokens) / kpool + 1, skipped = 2;
    const float scale = 0.05F;
    const auto iq     = rand_vec(rng, std::size_t(tokens) * idx_h * idx_d);
    const auto wt     = rand_vec(rng, std::size_t(tokens) * idx_h, 0.0F, 1.0F);
    auto pools_f      = rand_vec(rng, std::size_t(width) * idx_d);
    // Equal pools score the same: the first ones win.
    for (int g = 0; g < width; ++g) {
        if (g % 5 == 0) {
            std::copy_n(pools_f.begin() + (g % 40) * idx_d, idx_d, pools_f.begin() + g * idx_d);
        }
    }
    std::vector<__half> pools(pools_f.size());
    std::transform(pools_f.begin(), pools_f.end(), pools.begin(),
                   [](float v) { return __float2half(v); });
    std::vector<std::int32_t> pos(tokens);
    std::iota(pos.begin(), pos.end(), first);
    DeviceBuffer d_iq(iq.size() * 4), d_wt(wt.size() * 4), d_pools(pools.size() * 2),
        d_pos(pos.size() * 4), d_scores(std::size_t(tokens) * width * 4),
        d_out(std::size_t(tokens) * top_k * 4), d_count(std::size_t(tokens) * 4);
    const std::size_t work_bytes = K::indexer_prompt_scores_bytes(idx_h, idx_d);
    DeviceBuffer d_work(work_bytes);
    d_iq.copy_from_host(iq.data(), iq.size() * 4);
    d_wt.copy_from_host(wt.data(), wt.size() * 4);
    d_pools.copy_from_host(pools.data(), pools.size() * 2);
    d_pos.copy_from_host(pos.data(), pos.size() * 4);
    d_scores.fill(0);
    K::indexer_prompt_scores({static_cast<const float*>(d_iq.p), static_cast<const float*>(d_wt.p),
                              scale, tokens, idx_h, idx_d, kpool, width,
                              static_cast<const std::int32_t*>(d_pos.p), nullptr, 0,
                              static_cast<const __half*>(d_pools.p), std::int64_t(width) * idx_d,
                              static_cast<float*>(d_scores.p)},
                             first, skipped, d_work.p, work_bytes, stream);
    std::vector<float> scores(std::size_t(tokens) * width);
    check_cuda_test(cudaStreamSynchronize(stream), "indexer sync");
    d_scores.copy_to_host(scores.data(), scores.size() * 4);
    std::vector<double> want(scores.size(), 0.0);
    for (int t = skipped; t < tokens; ++t) {
        for (int g = 0; g < pos[t] / kpool; ++g) {
            double total = 0.0;
            for (int h = 0; h < idx_h; ++h) {
                double dot = 0.0;
                for (int d = 0; d < idx_d; ++d) {
                    dot += double(iq[(std::size_t(t) * idx_h + h) * idx_d + d]) *
                           double(__half2float(pools[std::size_t(g) * idx_d + d]));
                }
                total += std::max(dot, 0.0) * wt[std::size_t(t) * idx_h + h];
            }
            want[std::size_t(t) * width + g] = total * scale;
        }
    }
    require(max_abs_diff(scores, want) < 2e-6F, "indexer_prompt_scores mismatch");
    DeviceBuffer d_step(d_scores.bytes);
    d_step.fill(0);
    K::indexer_scores({static_cast<const float*>(d_iq.p), static_cast<const float*>(d_wt.p), scale,
                       tokens, idx_h, idx_d, kpool, width,
                       static_cast<const std::int32_t*>(d_pos.p), nullptr, 0,
                       static_cast<const __half*>(d_pools.p), std::int64_t(width) * idx_d,
                       static_cast<float*>(d_step.p)},
                      stream);
    check_cuda_test(cudaStreamSynchronize(stream), "indexer step sync");
    std::vector<float> step(scores.size());
    d_step.copy_to_host(step.data(), step.size() * 4);
    std::fill_n(step.begin(), std::size_t(skipped) * width, 0.0F);
    require(max_abs_diff(step, want) < 2e-6F, "indexer_scores mismatch");
    K::indexer_select_pools(static_cast<const float*>(d_scores.p), width, tokens,
                            static_cast<const std::int32_t*>(d_pos.p), kpool, top_k, true,
                            static_cast<std::int32_t*>(d_out.p),
                            static_cast<std::int32_t*>(d_count.p), stream);
    check_cuda_test(cudaStreamSynchronize(stream), "selection sync");
    std::vector<std::int32_t> got(std::size_t(tokens) * top_k), count(tokens);
    d_out.copy_to_host(got.data(), got.size() * 4);
    d_count.copy_to_host(count.data(), count.size() * 4);
    int tied = 0;
    for (int t = 0; t < tokens; ++t) {
        const float* row = scores.data() + std::size_t(t) * width;
        const int group  = pos[t] / kpool;
        std::vector<int> order(group);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return row[a] > row[b]; });
        tied += row[order[n_top - 1]] == row[order[n_top]];
        order.resize(n_top);
        std::sort(order.begin(), order.end());
        std::vector<std::int32_t> expected;
        for (const int g : order) {
            for (int m = 0; m < kpool; ++m) { expected.push_back(g * kpool + m); }
        }
        for (int p = group * kpool; p <= pos[t]; ++p) { expected.push_back(p); }
        require(count[t] == int(expected.size()) &&
                    std::equal(expected.begin(), expected.end(),
                               got.begin() + std::ptrdiff_t(t) * top_k),
                "indexer_select_pools differs from the sort at token " + std::to_string(t));
    }
    std::cout << "indexer: " << tied << " of " << tokens << " selections end in a tie\n";
    require(tied > 0, "no selection of the test ends in a tie");
}

// A run of tokens against the FP64 attention of each token over the keys it sees.
void test_prompt_attention(bool sliding, std::mt19937& rng, cudaStream_t stream) {
    const int heads = 5, kv_l = 512, qk_r = 64, row = kv_l + qk_r;
    const int window = 48, top_k = 64;
    const int tokens = sliding ? 150 : 61, first = sliding ? 30 : 40, last = first + tokens;
    const int ring    = sliding ? window - 1 + tokens : 0;
    const int slots   = sliding ? ring : last;
    const float scale = 1.0F / 16.0F;
    const auto rows   = to_half(rand_vec(rng, std::size_t(last) * row, -0.5F, 0.5F)); // by position
    const auto q      = to_half(rand_vec(rng, std::size_t(tokens) * heads * row, -6.0F, 6.0F));
    const auto sinks  = rand_vec(rng, heads, -4.0F, 4.0F);
    std::vector<__half> cache(std::size_t(slots) * row, __float2half(1000.0F));
    for (int p = sliding ? std::max(0, first - window + 1) : 0; p < last; ++p) {
        std::copy_n(rows.begin() + std::ptrdiff_t(p) * row, row,
                    cache.begin() + std::ptrdiff_t(sliding ? p % ring : p) * row);
    }
    // Tokens below position top_k see every key, the others a sorted selection.
    std::vector<std::int32_t> vis_pos(std::size_t(tokens) * top_k, 0), vis_count(tokens, 0);
    std::vector<std::vector<int>> seen(tokens);
    for (int t = 0; t < tokens; ++t) {
        const int pos = first + t;
        for (int p = sliding ? std::max(0, pos - window + 1) : 0; p <= pos; ++p) {
            seen[t].push_back(p);
        }
        if (sliding || pos < top_k) { continue; }
        std::shuffle(seen[t].begin(), seen[t].end(), rng);
        seen[t].resize(top_k - pos % 4);
        std::sort(seen[t].begin(), seen[t].end());
        std::copy(seen[t].begin(), seen[t].end(), vis_pos.begin() + std::ptrdiff_t(t) * top_k);
        vis_count[t] = int(seen[t].size());
    }
    std::vector<double> want(std::size_t(tokens) * heads * kv_l, 0.0);
    for (int t = 0; t < tokens; ++t) {
        std::vector<const __half*> keys;
        for (const int p : seen[t]) { keys.push_back(rows.data() + std::size_t(p) * row); }
        for (int h = 0; h < heads; ++h) {
            attend(q.data() + (std::size_t(t) * heads + h) * row, keys, kv_l, row, sinks[h], scale,
                   want.data() + (std::size_t(t) * heads + h) * kv_l);
        }
    }
    const std::size_t work_bytes =
        K::mla_prompt_attention_bytes(heads, kv_l, qk_r, sliding ? window : top_k);
    DeviceBuffer d_cache(cache.size() * 2), d_q(q.size() * 2), d_sinks(sinks.size() * 4),
        d_pos(vis_pos.size() * 4), d_count(vis_count.size() * 4), d_work(work_bytes),
        d_out(want.size() * 2);
    d_cache.copy_from_host(cache.data(), cache.size() * 2);
    d_q.copy_from_host(q.data(), q.size() * 2);
    d_sinks.copy_from_host(sinks.data(), sinks.size() * 4);
    d_pos.copy_from_host(vis_pos.data(), vis_pos.size() * 4);
    d_count.copy_from_host(vis_count.data(), vis_count.size() * 4);
    K::mla_prompt_attention(
        {.q              = static_cast<const __half*>(d_q.p),
         .tokens         = tokens,
         .heads          = heads,
         .kv_lora        = kv_l,
         .qk_rope        = qk_r,
         .first_position = first,
         .cache          = static_cast<const __half*>(d_cache.p),
         .ring           = ring,
         .window_size    = sliding ? window : 0,
         .dense_below    = sliding ? 0 : top_k,
         .vis_pos        = sliding ? nullptr : static_cast<const std::int32_t*>(d_pos.p),
         .vis_count      = sliding ? nullptr : static_cast<const std::int32_t*>(d_count.p),
         .top_k          = sliding ? 0 : top_k,
         .sinks          = static_cast<const float*>(d_sinks.p),
         .scale          = scale,
         .out            = static_cast<__nv_bfloat16*>(d_out.p)},
        d_work.p, work_bytes, stream);
    check_cuda_test(cudaStreamSynchronize(stream), "prompt attention sync");
    std::vector<__nv_bfloat16> out(want.size());
    d_out.copy_to_host(out.data(), out.size() * 2);
    std::vector<float> got(out.size());
    std::transform(out.begin(), out.end(), got.begin(),
                   [](__nv_bfloat16 v) { return __bfloat162float(v); });
    const float worst = max_abs_diff(got, want);
    std::cout << "mla_prompt_attention " << (sliding ? "sliding" : "sparse") << ": worst " << worst
              << "\n";
    require(worst < 2e-3F, "mla_prompt_attention mismatch");
}

void test_engram_and_moe_ops(std::mt19937& rng, cudaStream_t stream) {
    // 1. Engram Q4_0 block decode + lookup_norm + engram_apply
    const int T = 2, n_cols = 2, hd = 32, S = 4, H = 64;
    const int row_bytes = 18; // one Q4_0 block (2B f16 d + 16B qs)
    std::vector<std::uint8_t> raw(std::size_t(T) * n_cols * row_bytes, 0);
    std::vector<double> raw_fp64(std::size_t(T) * n_cols * hd);
    for (int r = 0; r < T * n_cols; ++r) {
        const __half dh = __float2half(0.125F * float(r + 1));
        std::memcpy(raw.data() + r * row_bytes, &dh, 2);
        const double d = double(__half2float(dh));
        for (int j = 0; j < 16; ++j) {
            const std::uint8_t lo = std::uint8_t((r * 7 + j) & 0xF);
            const std::uint8_t hi = std::uint8_t((r * 5 + 15 - j) & 0xF);
            raw[r * row_bytes + 2 + j] = std::uint8_t(lo | (hi << 4));
            raw_fp64[r * hd + j]       = (double(int(lo) - 8)) * d;
            raw_fp64[r * hd + 16 + j]  = (double(int(hi) - 8)) * d;
        }
    }
    auto lnorm = rand_vec(rng, n_cols * hd, 0.5F, 1.5F);
    std::vector<std::uint8_t> valid = {1, 0};

    std::vector<double> rows_ref(std::size_t(T) * n_cols * hd, 0.0);
    for (int t = 0; t < T; ++t) {
        if (!valid[t]) { continue; }
        for (int c = 0; c < n_cols; ++c) {
            double sq = 0.0;
            for (int d = 0; d < hd; ++d) {
                const double v = raw_fp64[(t * n_cols + c) * hd + d];
                sq += v * v;
            }
            const double inv = 1.0 / std::sqrt(sq / double(hd) + double(K::kEngramEps));
            for (int d = 0; d < hd; ++d) {
                rows_ref[(t * n_cols + c) * hd + d] =
                    raw_fp64[(t * n_cols + c) * hd + d] * inv * double(lnorm[c * hd + d]);
            }
        }
    }

    DeviceBuffer d_raw(raw.size()), d_ln(lnorm.size() * 4), d_val(valid.size()),
        d_rows(rows_ref.size() * 2);
    d_raw.copy_from_host(raw.data(), raw.size());
    d_ln.copy_from_host(lnorm.data(), lnorm.size() * 4);
    d_val.copy_from_host(valid.data(), valid.size());
    DeviceBuffer d_decoded(rows_ref.size() * 4);
    Tensor decoded(d_decoded.p, DType::FP32, {n_cols * hd, T});
    ops::ngram_embed_rows(Tensor(d_raw.p, DType::U8, {row_bytes, n_cols * T}), QType::GGUF_Q4_0,
                          n_cols, decoded, stream);
    K::engram_norm(static_cast<const float*>(d_decoded.p), T, n_cols, hd,
                   static_cast<const float*>(d_ln.p), static_cast<const std::uint8_t*>(d_val.p),
                   static_cast<__nv_bfloat16*>(d_rows.p), stream);
    check_cuda_test(cudaStreamSynchronize(stream), "engram_decode sync");
    std::vector<__nv_bfloat16> rows_got_b(rows_ref.size());
    d_rows.copy_to_host(rows_got_b.data(), rows_got_b.size() * 2);
    std::vector<float> rows_got(rows_ref.size());
    for (std::size_t i = 0; i < rows_got.size(); ++i) { rows_got[i] = __bfloat162float(rows_got_b[i]); }
    require(max_abs_diff(rows_got, rows_ref) < 2e-2F, "engram_norm of Q4_0 rows mismatch");

    // 2. engram_apply (valid[0]=1 updates h, valid[1]=0 leaves h untouched)
    auto h0   = rand_vec(rng, T * S * H, -1.0F, 1.0F);
    auto kv   = rand_vec(rng, T * (S + 1) * H, -1.0F, 1.0F);
    auto kv_b = rand_vec(rng, (S + 1) * H, -0.2F, 0.2F);
    auto eg   = rand_vec(rng, S * H, 0.5F, 1.5F);
    auto pg   = rand_vec(rng, H, 0.5F, 1.5F);
    auto hcs  = rand_vec(rng, S * H, -0.3F, 0.3F);

    std::vector<double> h_ref(h0.begin(), h0.end());
    const double eps = double(K::kEngramEps);
    for (int t = 0; t < T; ++t) {
        if (!valid[t]) { continue; }
        std::vector<double> v(H);
        double sq_v = 0.0;
        for (int i = 0; i < H; ++i) {
            v[i] = double(kv[(t * (S + 1) + S) * H + i]) + double(kv_b[S * H + i]);
            sq_v += v[i] * v[i];
        }
        const double inv_v = 1.0 / std::sqrt(sq_v / double(H) + eps);
        std::vector<double> sig(H);
        for (int i = 0; i < H; ++i) { sig[i] = v[i] * inv_v * double(pg[i]); }
        for (int s = 0; s < S; ++s) {
            double sq_h = 0.0, sq_k = 0.0;
            std::vector<double> kv_s(H);
            for (int i = 0; i < H; ++i) {
                const double hv = h_ref[(t * S + s) * H + i];
                kv_s[i] = double(kv[(t * (S + 1) + s) * H + i]) + double(kv_b[s * H + i]);
                sq_h += hv * hv;
                sq_k += kv_s[i] * kv_s[i];
            }
            const double inv_h = 1.0 / std::sqrt(sq_h / double(H) + eps);
            const double inv_k = 1.0 / std::sqrt(sq_k / double(H) + eps);
            double dot = 0.0;
            for (int i = 0; i < H; ++i) {
                const double hn = h_ref[(t * S + s) * H + i] * inv_h;
                const double kn = kv_s[i] * inv_k * double(eg[s * H + i]);
                dot += hn * kn;
            }
            const double d_sc = dot / std::sqrt(double(H));
            const double ss   = (d_sc >= 0.0 ? 1.0 : -1.0) * std::sqrt(std::abs(d_sc) + eps);
            const double gate = 1.0 / (1.0 + std::exp(-ss));
            for (int i = 0; i < H; ++i) {
                h_ref[(t * S + s) * H + i] += (gate + double(hcs[s * H + i])) * sig[i];
            }
        }
    }

    DeviceBuffer dh(h0.size() * 4), dkv(kv.size() * 4), dkvb(kv_b.size() * 4), deg(eg.size() * 4),
        dpg(pg.size() * 4), dhcs(hcs.size() * 4);
    dh.copy_from_host(h0.data(), h0.size() * 4);
    dkv.copy_from_host(kv.data(), kv.size() * 4);
    dkvb.copy_from_host(kv_b.data(), kv_b.size() * 4);
    deg.copy_from_host(eg.data(), eg.size() * 4);
    dpg.copy_from_host(pg.data(), pg.size() * 4);
    dhcs.copy_from_host(hcs.data(), hcs.size() * 4);
    K::engram_apply({static_cast<float*>(dh.p), static_cast<const float*>(dkv.p),
                     static_cast<const float*>(dkvb.p), static_cast<const float*>(deg.p),
                     static_cast<const float*>(dpg.p), static_cast<const float*>(dhcs.p),
                     static_cast<const std::uint8_t*>(d_val.p), T, S, H},
                    stream);
    check_cuda_test(cudaStreamSynchronize(stream), "engram_apply sync");
    std::vector<float> h_got(h0.size());
    dh.copy_to_host(h_got.data(), h_got.size() * 4);
    require(max_abs_diff(h_got, h_ref) < 2e-4F, "engram_apply mismatch");

    // 3. route_sigmoid_bias + clamped_swiglu
    const int E = 64, top_k = 8;
    const float rscale = 3.998F;
    auto logits = rand_vec(rng, T * E, -3.0F, 3.0F);
    auto rbias  = rand_vec(rng, E, -0.5F, 0.5F);
    DeviceBuffer dlg(logits.size() * 4), drb(rbias.size() * 4), dids(T * top_k * 4),
        dwts(T * top_k * 4);
    dlg.copy_from_host(logits.data(), logits.size() * 4);
    drb.copy_from_host(rbias.data(), rbias.size() * 4);
    K::route_sigmoid_bias(static_cast<const float*>(dlg.p), static_cast<const float*>(drb.p), T, E,
                          top_k, rscale, static_cast<std::int32_t*>(dids.p),
                          static_cast<float*>(dwts.p), stream);
    check_cuda_test(cudaStreamSynchronize(stream), "route sync");
    std::vector<std::int32_t> ids(T * top_k);
    std::vector<float> wts(T * top_k);
    dids.copy_to_host(ids.data(), ids.size() * 4);
    dwts.copy_to_host(wts.data(), wts.size() * 4);
    for (int t = 0; t < T; ++t) {
        double sum = 0.0;
        for (int k = 0; k < top_k; ++k) {
            require(ids[t * top_k + k] >= 0 && ids[t * top_k + k] < E, "route id out of range");
            sum += wts[t * top_k + k];
        }
        require(std::abs(sum - double(rscale)) < 1e-4, "route weight sum != routed_scaling_factor");
    }

    // The selection against a stable sort by score plus bias, at the family's bank, a pruned one
    // and the widest, with rounded logits so that experts tie across warps. A held run adds its
    // bias to the experts whose table entries lie in the device's range or in one of its extra
    // ranges; the weights stay the plain scores'.
    struct RouteCase {
        int experts, chosen;
        bool held;
    };

    for (const auto [experts, chosen, held] : std::vector<RouteCase>{{512, 16, false},
                                                                     {512, 16, true},
                                                                     {384, 16, false},
                                                                     {40, 16, true},
                                                                     {1024, 32, false},
                                                                     {1024, 32, true}}) {
        const int rows = 9;
        auto scores    = rand_vec(rng, rows * experts, -4.0F, 4.0F);
        for (int i = 0; i < rows * experts; ++i) {
            if (i / experts % 3 != 0) { scores[i] = std::round(scores[i] * 4.0F) / 4.0F; }
        }
        auto bias = rand_vec(rng, experts, -0.2F, 0.2F);
        for (float& b : bias) { b = std::round(b * 8.0F) / 8.0F; }
        DeviceBuffer dscores(scores.size() * 4), dbias(bias.size() * 4), dchosen(rows * chosen * 4),
            dweights(rows * chosen * 4);
        dscores.copy_from_host(scores.data(), scores.size() * 4);
        dbias.copy_from_host(bias.data(), bias.size() * 4);
        std::vector<const void*> table(experts);
        for (int e = 0; e < experts; ++e) {
            table[e] = reinterpret_cast<const void*>(std::uintptr_t(0x1000 + 0x100 * (e * 7 % 97)));
        }
        const std::vector<std::uintptr_t> ranges{0x4000, 0x4400, 0x6000, 0x6100};
        DeviceBuffer dtable(table.size() * sizeof(void*)),
            dranges(ranges.size() * sizeof(std::uintptr_t));
        dtable.copy_from_host(table.data(), dtable.bytes);
        dranges.copy_from_host(ranges.data(), dranges.bytes);
        ExpertRouteBias toward;
        if (held) {
            toward = {.tables = static_cast<const void* const*>(dtable.p),
                      .low    = 0x1000,
                      .high   = 0x2000,
                      .ranges = static_cast<const std::uintptr_t*>(dranges.p),
                      .count  = 2,
                      .bias   = 0.25F};
        }
        K::route_sigmoid_bias(static_cast<const float*>(dscores.p),
                              static_cast<const float*>(dbias.p), rows, experts, chosen, rscale,
                              static_cast<std::int32_t*>(dchosen.p),
                              static_cast<float*>(dweights.p), stream, toward);
        for (int e = 0; e < experts && held; ++e) {
            const auto at = reinterpret_cast<std::uintptr_t>(table[e]);
            if (at < 0x2000 || (at >= 0x4000 && at < 0x4400) || (at >= 0x6000 && at < 0x6100)) {
                bias[e] += toward.bias;
            }
        }
        check_cuda_test(cudaStreamSynchronize(stream), "route sync");
        std::vector<std::int32_t> got(rows * chosen);
        std::vector<float> weights(rows * chosen);
        dchosen.copy_to_host(got.data(), got.size() * 4);
        dweights.copy_to_host(weights.data(), weights.size() * 4);
        for (int t = 0; t < rows; ++t) {
            const auto score = [&](int e) {
                return 1.0 / (1.0 + std::exp(-double(scores[t * experts + e])));
            };
            std::vector<int> order(experts);
            std::iota(order.begin(), order.end(), 0);
            // Equal logits and biases tie; other pairs differ by far more than FP32 rounds.
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                const double x = score(a) + bias[a], y = score(b) + bias[b];
                return x - y > 1e-9;
            });
            double sum = 0.0;
            for (int k = 0; k < chosen; ++k) { sum += score(order[k]); }
            for (int k = 0; k < chosen; ++k) {
                const int e = got[t * chosen + k];
                require(e >= 0 && e < experts &&
                            std::abs(score(e) + bias[e] - score(order[k]) - bias[order[k]]) < 3e-7,
                        "route rank " + std::to_string(k) + " of " + std::to_string(experts));
                if (scores[t * experts + e] == scores[t * experts + order[k]] &&
                    bias[e] == bias[order[k]]) {
                    require(e == order[k], "a tie went to a higher expert id");
                }
                const double want = score(e) * rscale / sum;
                require(std::abs(weights[t * chosen + k] - want) < 1e-6 * want + 1e-7,
                        "route weight");
            }
        }
    }

    // NaN scores (a hidden state that overflowed): a row of them selects experts 0..top_k-1, a row
    // with three finite scores those and then the lowest ids, the other rows as before.
    {
        const int rows   = 4;
        auto scores      = rand_vec(rng, rows * E, -3.0F, 3.0F);
        const auto route = [&](const std::vector<float>& bias) {
            DeviceBuffer dscores(scores.size() * 4), dbias(bias.size() * 4),
                drouted(rows * top_k * 4), dweights(rows * top_k * 4);
            dscores.copy_from_host(scores.data(), scores.size() * 4);
            dbias.copy_from_host(bias.data(), bias.size() * 4);
            K::route_sigmoid_bias(static_cast<const float*>(dscores.p),
                                  static_cast<const float*>(dbias.p), rows, E, top_k, rscale,
                                  static_cast<std::int32_t*>(drouted.p),
                                  static_cast<float*>(dweights.p), stream);
            check_cuda_test(cudaStreamSynchronize(stream), "route NaN rows");
            std::vector<std::int32_t> routed(rows * top_k);
            drouted.copy_to_host(routed.data(), routed.size() * 4);
            return routed;
        };
        const auto clean = route(rbias);
        std::vector<float> partly(E, 0.0F);
        partly[50] = 0.3F;
        partly[33] = 0.2F;
        partly[2]  = 0.1F;
        for (int e = 0; e < E; ++e) {
            scores[E + e]     = std::nanf("");
            scores[2 * E + e] = partly[e] != 0.0F ? 40.0F : std::nanf("");
        }
        const auto poisoned = route(rbias), three = route(partly);
        const std::vector<std::int32_t> expected{50, 33, 2, 0, 1, 3, 4, 5};
        for (int k = 0; k < top_k; ++k) {
            require(poisoned[top_k + k] == k && three[top_k + k] == k, "route of a NaN row");
            require(three[2 * top_k + k] == expected[k], "route of a partly NaN row");
            require(poisoned[k] == clean[k] && poisoned[3 * top_k + k] == clean[3 * top_k + k],
                    "a NaN row changed another row's experts");
        }
    }

    // clamped_swiglu with values beyond +/-10
    const int pairs = 2, w = 32;
    auto gu = rand_vec(rng, pairs * 2 * w, -18.0F, 18.0F);
    std::vector<double> sw_ref(pairs * w);
    for (int p = 0; p < pairs; ++p) {
        for (int i = 0; i < w; ++i) {
            const double g = std::min(double(gu[p * 2 * w + i]), 10.0);
            const double u = std::clamp(double(gu[p * 2 * w + w + i]), -10.0, 10.0);
            sw_ref[p * w + i] = (g / (1.0 + std::exp(-g))) * u;
        }
    }
    DeviceBuffer dgu(gu.size() * 4), dout(pairs * w * 2);
    dgu.copy_from_host(gu.data(), gu.size() * 4);
    K::clamped_swiglu(static_cast<const float*>(dgu.p), 2 * w, pairs, w, 10.0F, nullptr, 1,
                      static_cast<__nv_bfloat16*>(dout.p), w, stream);
    check_cuda_test(cudaStreamSynchronize(stream), "clamped_swiglu sync");
    std::vector<__nv_bfloat16> sw_b(pairs * w);
    dout.copy_to_host(sw_b.data(), sw_b.size() * 2);
    std::vector<float> sw_f(pairs * w);
    for (std::size_t i = 0; i < sw_f.size(); ++i) { sw_f[i] = __bfloat162float(sw_b[i]); }
    require(max_abs_diff(sw_f, sw_ref) < 0.8F, "clamped_swiglu mismatch");

    // The same middles from the CPU's expert products, which add a share of a decode call's misses
    // into the GPU's fixed-point sums: equal words, rows scaled per token (the guard's factor).
    {
        constexpr int kPairs = 6, kTopK = 3, kWidth = 1536;
        auto x             = rand_vec(rng, std::size_t(kPairs) * 2 * kWidth, -14.0F, 14.0F);
        const std::vector<float> scales{1.0F, 4.0F};
        DeviceBuffer dx(x.size() * 4), dsc(scales.size() * 4), dmid(std::size_t(kPairs) * kWidth * 2);
        dx.copy_from_host(x.data(), x.size() * 4);
        dsc.copy_from_host(scales.data(), scales.size() * 4);
        for (const bool scaled : {false, true}) {
            K::clamped_swiglu(static_cast<const float*>(dx.p), 2 * kWidth, kPairs, kWidth, 10.0F,
                              scaled ? static_cast<const float*>(dsc.p) : nullptr, kTopK,
                              static_cast<__nv_bfloat16*>(dmid.p), kWidth, stream);
            check_cuda_test(cudaStreamSynchronize(stream), "clamped_swiglu sync");
            std::vector<std::uint16_t> gpu(std::size_t(kPairs) * kWidth);
            dmid.copy_to_host(gpu.data(), gpu.size() * 2);
            for (const auto backend : {ops::GgufCpuBackend::Scalar, ops::GgufCpuBackend::Avx2}) {
                if (!ops::gguf_cpu_backend_available(backend)) { continue; }
                std::vector<std::uint16_t> cpu(gpu.size());
                for (int p = 0; p < kPairs; ++p) {
                    const float* row = x.data() + std::size_t(p) * 2 * kWidth;
                    ops::gguf_cpu_clamped_swiglu_bf16(row, row + kWidth, kWidth,
                                                      scaled ? scales[std::size_t(p / kTopK)] : 1.0F,
                                                      10.0F, false, cpu.data() + std::size_t(p) * kWidth,
                                                      backend);
                }
                require(cpu == gpu, std::string("the CPU's clamped middle (") +
                                        ops::gguf_cpu_backend_name(backend) +
                                        (scaled ? ", scaled" : "") + ") differs from the GPU's");
            }
        }
    }
}

const char* format_name(QType q) {
    switch (q) {
    case QType::GGUF_IQ1_S: return "IQ1_S";
    case QType::GGUF_Q2_K: return "Q2_K";
    case QType::GGUF_IQ2_S: return "IQ2_S";
    case QType::GGUF_IQ3_S: return "IQ3_S";
    default: return "?";
    }
}

// Random stored blocks with binary16 scales in range (Q2_K keeps d and dmin after its codes).
std::vector<std::uint8_t> expert_blocks(QType q, int rows, int depth, std::mt19937& rng) {
    const auto block = gguf_block_shape(q);
    std::vector<std::uint8_t> bytes(std::size_t(rows) * (depth / block.elements) * block.bytes);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(0.002F, 0.02F);
    for (auto& b : bytes) { b = static_cast<std::uint8_t>(byte(rng)); }
    const auto half_bits = [](float v) {
        const __half h = __float2half(v);
        std::uint16_t d = 0;
        std::memcpy(&d, &h, 2);
        return d;
    };
    for (std::size_t at = 0; at < bytes.size(); at += block.bytes) {
        if (q == QType::GGUF_Q2_K) {
            const std::uint16_t d = half_bits(scale(rng)), m = half_bits(scale(rng));
            std::memcpy(&bytes[at + 80], &d, 2);
            std::memcpy(&bytes[at + 82], &m, 2);
        } else {
            const std::uint16_t d = half_bits(scale(rng));
            std::memcpy(&bytes[at], &d, 2);
        }
    }
    return bytes;
}

// A decode call's routed experts as the executor runs them on the GPU (run_experts_gpu: the
// guarded latent input's q8_1 activation, the [gate; up] vector product, the clamped middle, its
// activation, the weighted down rows) and as the CPU computes them from the inputs ExpertDelivery
// copies (CpuExperts), at Hy4-Flash's shape (latent 1536, width 1536, 16 experts a token): their
// 2^-32 fixed-point sums must be the same bits, all on the CPU and split between the two.
// With `up_type` the gate rows (gate_up_type) and the up rows are two banks.
void test_cpu_experts(QType gate_up_type, QType down_type, int tokens, std::mt19937& rng,
                      cudaStream_t stream, std::optional<QType> up_type = std::nullopt) {
    namespace gguf     = ops::gguf;
    namespace md       = models::hy4_flash;
    constexpr int kLat = 1536, kWidth = 1536, kTopK = 16, kExperts = 64, distinct = 3;
    constexpr float limit = 10.0F;
    const int pairs       = tokens * kTopK;
    const auto gu_block = gguf_block_shape(gate_up_type), dn_block = gguf_block_shape(down_type);
    const std::int64_t gu_row = std::int64_t(kLat / gu_block.elements) * gu_block.bytes;
    const std::int64_t dn_row = std::int64_t(kWidth / dn_block.elements) * dn_block.bytes;
    const bool apart          = up_type.has_value();
    const int gate_rows       = apart ? kWidth : 2 * kWidth;
    const auto up_block       = gguf_block_shape(up_type.value_or(gate_up_type));
    const std::int64_t up_row = std::int64_t(kLat / up_block.elements) * up_block.bytes;
    std::vector<std::vector<std::uint8_t>> gate_up, up, down;
    std::vector<DeviceBuffer> banks, up_banks;
    for (int i = 0; i < distinct; ++i) {
        gate_up.push_back(expert_blocks(gate_up_type, gate_rows, kLat, rng));
        if (apart) {
            up.push_back(expert_blocks(*up_type, kWidth, kLat, rng));
            up_banks.emplace_back(up.back().size());
            up_banks.back().copy_from_host(up.back().data(), up.back().size());
        }
        down.push_back(expert_blocks(down_type, kLat, kWidth, rng));
        banks.emplace_back(gate_up.back().size());
        banks.back().copy_from_host(gate_up.back().data(), gate_up.back().size());
        banks.emplace_back(down.back().size());
        banks.back().copy_from_host(down.back().data(), down.back().size());
    }
    std::vector<const void*> table(3 * std::size_t(kExperts));
    for (int e = 0; e < kExperts; ++e) {
        table[std::size_t(e)]            = banks[2 * std::size_t(e % distinct)].p;
        table[std::size_t(kExperts + e)] = banks[2 * std::size_t(e % distinct) + 1].p;
        if (apart) { table[std::size_t(2 * kExperts + e)] = up_banks[std::size_t(e % distinct)].p; }
    }
    DeviceBuffer d_table(table.size() * sizeof(void*));
    d_table.copy_from_host(table.data(), d_table.bytes);
    const auto* tables = static_cast<const void* const*>(d_table.p);
    const gguf::MoeTable gu_table{tables, gu_row, gate_rows, kLat, true, false};
    const gguf::MoeTable up_table{tables + 2 * kExperts, up_row, kWidth, kLat, true, false};
    const gguf::MoeTable dn_table{tables + kExperts, dn_row, kLat, kWidth, true, false};
    const auto gu_type = ops::detail::gguf_type(gate_up_type);
    const auto dn_type = ops::detail::gguf_type(down_type);

    // The last token large enough that the guard scales it.
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<__nv_bfloat16> x(std::size_t(tokens) * kLat);
    for (int t = 0; t < tokens; ++t) {
        const float magnitude = t == tokens - 1 && tokens > 1 ? 3e4F : 1.0F;
        for (int i = 0; i < kLat; ++i) {
            x[std::size_t(t) * kLat + i] = __float2bfloat16(magnitude * normal(rng));
        }
    }
    std::vector<std::int32_t> ids(static_cast<std::size_t>(pairs));
    std::vector<float> weights(ids.size());
    std::uniform_real_distribution<float> unit(0.05F, 2.5F);
    std::vector<int> pool(24);
    std::iota(pool.begin(), pool.end(), 37);
    for (int t = 0; t < tokens; ++t) {
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int j = 0; j < kTopK; ++j) {
            ids[std::size_t(t) * kTopK + j]     = pool[std::size_t(j) % pool.size()] % kExperts;
            weights[std::size_t(t) * kTopK + j] = unit(rng);
        }
    }
    DeviceBuffer d_x(x.size() * 2), d_scale(std::size_t(tokens) * 4), d_ids(ids.size() * 4),
        d_w(weights.size() * 4);
    d_x.copy_from_host(x.data(), d_x.bytes);
    d_ids.copy_from_host(ids.data(), d_ids.bytes);
    d_w.copy_from_host(weights.data(), d_w.bytes);
    K::guard_columns(static_cast<__nv_bfloat16*>(d_x.p), kLat, tokens,
                     static_cast<float*>(d_scale.p), stream);
    DeviceBuffer d_xq(gguf::vector_activation_bytes(kLat, tokens));
    gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_x.p), kLat, tokens,
                                     nullptr, d_xq.p, stream,
                                     gguf::vector_activation_transposed(gu_type, tokens));
    DeviceBuffer d_routing(gguf::moe_routing_bytes(kExperts, pairs));
    const gguf::MoeRouting routing = gguf::moe_sort_routes(
        static_cast<const std::int32_t*>(d_ids.p), pairs, kExperts, d_routing.p, stream);

    const std::size_t sums = std::size_t(tokens) * kLat;
    DeviceBuffer d_gu(std::size_t(pairs) * 2 * kWidth * 4), d_mid(std::size_t(pairs) * kWidth * 2),
        d_act(gguf::vector_activation_bytes(kWidth, pairs)), d_fixed(sums * 8);
    const int chunk      = tokens <= 1 ? 1 : tokens <= 2 ? 2 : tokens <= 4 ? 4 : 8;
    const int max_active = std::min(pairs, kExperts);
    const auto gpu       = [&](const gguf::MoeRouting& part) {
        check_cuda_test(cudaMemsetAsync(d_fixed.p, 0, sums * 8, stream), "zero the sums");
        check_cuda_test(cudaMemsetAsync(d_gu.p, 0, d_gu.bytes, stream), "zero the rows");
        gguf::MoeOutput rows;
        rows.f32 = static_cast<float*>(d_gu.p);
        gguf::moe_vector_product(gu_type, gu_table, part, max_active, kTopK, kTopK, d_xq.p, tokens,
                                 rows, chunk, stream);
        if (apart) {
            rows.f32 += std::size_t(pairs) * kWidth;
            gguf::moe_vector_product(ops::detail::gguf_type(*up_type), up_table, part, max_active,
                                     kTopK, kTopK, d_xq.p, tokens, rows, chunk, stream);
        }
        K::clamped_swiglu(static_cast<const float*>(d_gu.p), apart ? kWidth : 2 * kWidth, pairs,
                          kWidth, limit, static_cast<const float*>(d_scale.p), kTopK,
                          static_cast<__nv_bfloat16*>(d_mid.p), kWidth, stream, apart);
        gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(d_mid.p), kWidth, pairs,
                                         nullptr, d_act.p, stream,
                                         gguf::vector_activation_transposed(dn_type, pairs));
        gguf::MoeOutput out;
        out.weighted = static_cast<unsigned long long*>(d_fixed.p);
        out.weights  = static_cast<const float*>(d_w.p);
        gguf::moe_vector_product(dn_type, dn_table, part, max_active, 1, kTopK, d_act.p, pairs, out,
                                 chunk, stream);
    };
    gpu(routing);
    check_cuda_test(cudaStreamSynchronize(stream), "routed experts");
    std::vector<unsigned long long> whole(sums);
    d_fixed.copy_to_host(whole.data(), sums * 8);

    // The stages apart, for a diagnosis: the GPU's [gate; up] rows against the CPU's from the
    // GPU's own activation, the middle's activation against the CPU's from the GPU's middle, and
    // the weighted down rows from the GPU's middle activation.
    const auto backend = ops::gguf_cpu_backend_selected(ops::GgufCpuBackend::Automatic);
    std::vector<std::uint8_t> xq(d_xq.bytes), act(d_act.bytes);
    d_xq.copy_to_host(xq.data(), xq.size());
    d_act.copy_to_host(act.data(), act.size());
    std::vector<float> gu(std::size_t(pairs) * 2 * kWidth);
    d_gu.copy_to_host(gu.data(), gu.size() * 4);
    std::vector<std::uint16_t> mid(std::size_t(pairs) * kWidth);
    d_mid.copy_to_host(mid.data(), mid.size() * 2);
    std::vector<int> all_tokens(static_cast<std::size_t>(tokens)), all_pairs(ids.size());
    std::iota(all_tokens.begin(), all_tokens.end(), 0);
    std::iota(all_pairs.begin(), all_pairs.end(), 0);
    ops::GgufCpuActivation in(tokens, kLat);
    in.load_q8_1(gate_up_type, reinterpret_cast<const std::int8_t*>(xq.data()),
                 reinterpret_cast<const std::uint16_t*>(
                     xq.data() + gguf::vector_activation_scales_offset(kLat, tokens)),
                 all_tokens);
    std::size_t gu_wrong = 0;
    std::vector<float> rows(std::size_t(tokens) * 2 * kWidth);
    for (int p = 0; p < pairs && !apart; ++p) { // split banks: the sums below cover their rows
        const auto b = std::size_t(ids[std::size_t(p)] % distinct);
        ops::gguf_cpu_rows({gate_up_type, gate_up[b].data(), gu_row, 2 * kWidth, kLat}, in, 0,
                           2 * kWidth, rows.data(), std::size_t(2 * kWidth), backend);
        const float* want = rows.data() + std::size_t(p / kTopK) * 2 * kWidth;
        for (int r = 0; r < 2 * kWidth; ++r) {
            gu_wrong += std::memcmp(&want[r], &gu[std::size_t(p) * 2 * kWidth + r], 4) != 0 ? 1 : 0;
        }
    }
    ops::GgufCpuActivation g_mid(pairs, kWidth), c_mid(pairs, kWidth);
    g_mid.load_q8_1(down_type, reinterpret_cast<const std::int8_t*>(act.data()),
                    reinterpret_cast<const std::uint16_t*>(
                        act.data() + gguf::vector_activation_scales_offset(kWidth, pairs)),
                    all_pairs);
    c_mid.prepare_bf16(down_type, mid.data(), kWidth, pairs);
    std::size_t act_wrong = 0;
    for (int p = 0; p < pairs; ++p) {
        act_wrong += std::memcmp(g_mid.codes(p), c_mid.codes(p), kWidth) != 0 ? 1 : 0;
        for (int gi = 0; gi < kWidth / 32; ++gi) {
            act_wrong += g_mid.scales(p)[gi] != c_mid.scales(p)[gi] ? 1 : 0;
            act_wrong += g_mid.value_sums(p)[gi] != c_mid.value_sums(p)[gi] ? 1 : 0;
            act_wrong += g_mid.sums(p)[gi] != c_mid.sums(p)[gi] ? 1 : 0;
        }
    }
    std::vector<unsigned long long> down_sums(sums, 0);
    std::vector<float> down_rows(std::size_t(pairs) * kLat);
    for (int b = 0; b < distinct; ++b) {
        ops::gguf_cpu_rows({down_type, down[std::size_t(b)].data(), dn_row, kLat, kWidth}, g_mid, 0,
                           kLat, down_rows.data(), std::size_t(kLat), backend);
        for (int p = 0; p < pairs; ++p) {
            if (ids[std::size_t(p)] % distinct != b) { continue; }
            for (int r = 0; r < kLat; ++r) {
                down_sums[std::size_t(p / kTopK) * kLat + r] += static_cast<unsigned long long>(
                    ops::fixed_product(down_rows[std::size_t(p) * kLat + r], weights[std::size_t(p)]));
            }
        }
    }
    std::size_t down_wrong = 0;
    for (std::size_t i = 0; i < sums; ++i) { down_wrong += down_sums[i] != whole[i] ? 1 : 0; }

    md::CpuExperts cpu({md::CpuExpertLayer{gate_up_type, down_type, gu_row, dn_row, apart,
                                           up_type.value_or(gate_up_type), up_row}},
                       kLat, kWidth, kTopK, limit);
    std::vector<std::byte> inputs(cpu.input_bytes()), products(cpu.product_bytes());
    std::memcpy(inputs.data(), xq.data(), cpu.activation_bytes(0, tokens));
    d_w.copy_to_host(inputs.data() + cpu.activation_bytes(0, tokens), cpu.weight_bytes(tokens));
    d_scale.copy_to_host(inputs.data() + cpu.activation_bytes(0, tokens) + cpu.weight_bytes(tokens),
                         md::CpuExperts::scale_bytes(tokens));
    const auto on_cpu = [&](const std::vector<std::int32_t>& experts) {
        std::vector<std::vector<const std::byte*>> blobs;
        for (const std::int32_t e : experts) {
            const auto b = std::size_t(e % distinct);
            blobs.push_back({reinterpret_cast<const std::byte*>(gate_up[b].data())});
            if (apart) { blobs.back().push_back(reinterpret_cast<const std::byte*>(up[b].data())); }
            blobs.back().push_back(reinterpret_cast<const std::byte*>(down[b].data()));
        }
        ExpertCpuProducts::Work work;
        work.experts  = experts;
        work.blobs    = blobs;
        work.ids      = ids;
        work.inputs   = inputs.data();
        work.products = products.data();
        (void)cpu.compute(work);
        std::vector<unsigned long long> out(sums);
        std::memcpy(out.data(), products.data(), sums * 8);
        return out;
    };
    std::vector<std::int32_t> active(ids.begin(), ids.end()), even, odd;
    std::sort(active.begin(), active.end());
    active.erase(std::unique(active.begin(), active.end()), active.end());
    for (const std::int32_t e : active) { (e % 2 == 0 ? even : odd).push_back(e); }
    const auto all_cpu = on_cpu(active);
    std::size_t wrong = 0, zero = 0;
    for (std::size_t i = 0; i < sums; ++i) {
        wrong += all_cpu[i] != whole[i] ? 1 : 0;
        zero += whole[i] == 0 ? 1 : 0;
    }
    std::vector<std::int32_t> set{std::int32_t(even.size())};
    set.insert(set.end(), even.begin(), even.end());
    const auto odd_sums = on_cpu(odd);
    DeviceBuffer d_set(set.size() * 4), d_products(sums * 8), d_on(4);
    d_set.copy_from_host(set.data(), d_set.bytes);
    d_products.copy_from_host(odd_sums.data(), d_products.bytes);
    const std::int32_t on = 1;
    d_on.copy_from_host(&on, 4);
    gguf::MoeRouting part = routing;
    part.active_count     = static_cast<std::int32_t*>(d_set.p);
    part.active           = static_cast<std::int32_t*>(d_set.p) + 1;
    gpu(part);
    K::add_fixed(static_cast<unsigned long long*>(d_fixed.p), d_products.p,
                 static_cast<const std::int32_t*>(d_on.p), std::int64_t(sums), stream);
    check_cuda_test(cudaStreamSynchronize(stream), "the split call");
    std::vector<unsigned long long> split(sums);
    d_fixed.copy_to_host(split.data(), sums * 8);
    std::size_t split_wrong = 0;
    for (std::size_t i = 0; i < sums; ++i) { split_wrong += split[i] != whole[i] ? 1 : 0; }
    const std::string what =
        std::string("Hy4-Flash CPU experts ") + format_name(gate_up_type) + "/" +
        (apart ? std::string(format_name(*up_type)) + "/" : std::string()) +
        format_name(down_type) + " T=" + std::to_string(tokens) + " (" +
        ops::gguf_cpu_backend_name(backend) + "): " + std::to_string(active.size()) + " experts, " +
        std::to_string(wrong) + " sums differ all on the CPU, " + std::to_string(split_wrong) +
        " split, " + std::to_string(zero) + " zero; stages: " + std::to_string(gu_wrong) +
        " gate/up rows, " + std::to_string(act_wrong) + " middle activation words, " +
        std::to_string(down_wrong) + " down sums";
    std::cout << what << '\n';
    require(wrong == 0 && split_wrong == 0 && zero * 100 < sums && !even.empty() && !odd.empty(),
            what);
}

// The same of experts in OrbitQuant's STQ rows, as run_stq_experts runs them and as the CPU
// computes them from the input the GPU rotated and quantized. Expert e has the rate rates[e mod n]
// of the n given.
void test_stq_cpu_experts(const std::vector<int>& rates, int tokens, std::mt19937& rng,
                          cudaStream_t stream) {
    namespace gguf     = ops::gguf;
    namespace md       = models::hy4_flash;
    namespace stq      = test::stq;
    constexpr int kLat = 1536, kWidth = 1536, kTopK = 16, kExperts = 40;
    constexpr float limit = 10.0F;
    const int pairs       = tokens * kTopK, distinct = std::max<int>(3, int(rates.size()));
    const auto rate       = [&](int e) { return rates[std::size_t(e) % rates.size()]; };
    const stq::DeviceBasis up_basis(stq::make_basis(rng, kLat, 512, 1, 0));
    const stq::DeviceBasis down_basis(stq::make_basis(rng, kWidth, 512, 1, 0));
    std::vector<stq::Matrix> gate_up, down;
    std::vector<DeviceBuffer> banks;
    std::vector<const void*> table(4 * std::size_t(kExperts));
    for (int i = 0; i < distinct; ++i) {
        gate_up.push_back(stq::make_matrix(rng, 2 * kWidth, kLat, rate(i), {}));
        down.push_back(stq::make_matrix(rng, kLat, kWidth, rate(i), {}));
        banks.push_back(test::to_device(gate_up.back().payload));
        banks.push_back(test::to_device(down.back().payload));
    }
    std::vector<QType> formats;
    for (int e = 0; e < kExperts; ++e) {
        const auto i = std::size_t(e % distinct);
        formats.push_back(stq::stq_format(gate_up[i].rate));
        for (const int bank : {0, 1}) {
            const auto* tiles = static_cast<const std::byte*>(banks[2 * i + std::size_t(bank)].p);
            table[std::size_t(bank * kExperts + e)]       = tiles;
            table[std::size_t((2 + bank) * kExperts + e)] =
                tiles + (bank == 0 ? gate_up : down)[i].geometry.scale_offset;
        }
    }
    const DeviceBuffer d_table = test::to_device(table);
    const auto* tables         = static_cast<const void* const*>(d_table.p);

    std::vector<float> x(std::size_t(tokens) * kLat), weights(static_cast<std::size_t>(pairs));
    std::normal_distribution<float> normal(0.0F, 2.0F);
    std::uniform_real_distribution<float> unit(0.05F, 2.5F);
    std::generate(x.begin(), x.end(), [&] { return normal(rng); });
    std::generate(weights.begin(), weights.end(), [&] { return unit(rng); });
    std::vector<std::int32_t> ids(weights.size()), pool(kExperts);
    std::iota(pool.begin(), pool.end(), 0);
    for (int t = 0; t < tokens; ++t) {
        std::shuffle(pool.begin(), pool.end(), rng);
        std::copy_n(pool.begin(), kTopK, ids.begin() + std::ptrdiff_t(t) * kTopK);
    }
    const DeviceBuffer d_x = test::to_device_bf16(x), d_ids = test::to_device(ids),
                       d_w = test::to_device(weights);
    DeviceBuffer d_in(ops::stq_expert_input_bytes(tokens, kLat, up_basis.input)),
        d_middle_in(ops::stq_expert_input_bytes(pairs, kWidth, down_basis.input)),
        d_routing(gguf::moe_routing_bytes(kExperts, pairs));
    const auto input   = ops::stq_expert_input(static_cast<const __nv_bfloat16*>(d_x.p), tokens, kLat,
                                               up_basis.input, d_in.p, stream);
    const auto routing = gguf::moe_sort_routes(static_cast<const std::int32_t*>(d_ids.p), pairs,
                                               kExperts, d_routing.p, stream);
    const std::size_t sums = std::size_t(tokens) * kLat;
    DeviceBuffer d_gu(std::size_t(pairs) * 2 * kWidth * 4), d_mid(std::size_t(pairs) * kWidth * 2),
        d_dn(std::size_t(pairs) * kLat * 4), d_fixed(sums * 8);
    check_cuda_test(cudaMemsetAsync(d_fixed.p, 0, d_fixed.bytes, stream), "zero the sums");
    const int max_active = std::min(pairs, kExperts);
    const ops::StqExpertWidths widths(formats);
    ops::stq_expert_rows({tables, tables + 2 * kExperts, &widths}, 2 * kWidth, kLat, up_basis.input,
                         routing, max_active, pairs, input, kTopK, static_cast<float*>(d_gu.p),
                         stream);
    K::clamped_swiglu(static_cast<const float*>(d_gu.p), 2 * kWidth, pairs, kWidth, limit, nullptr,
                      kTopK, static_cast<__nv_bfloat16*>(d_mid.p), kWidth, stream);
    const auto middle = ops::stq_expert_input(static_cast<const __nv_bfloat16*>(d_mid.p), pairs, kWidth,
                                              down_basis.input, d_middle_in.p, stream);
    ops::stq_expert_rows({tables + kExperts, tables + 3 * kExperts, &widths}, kLat, kWidth,
                         down_basis.input, routing, max_active, pairs, middle, 1,
                         static_cast<float*>(d_dn.p), stream);
    gguf::moe_weighted_rows(static_cast<const float*>(d_dn.p),
                            static_cast<const std::int32_t*>(d_ids.p),
                            static_cast<const float*>(d_w.p), tokens, kTopK, kLat,
                            static_cast<unsigned long long*>(d_fixed.p), stream);
    check_cuda_test(cudaStreamSynchronize(stream), "STQ experts");
    std::vector<unsigned long long> gpu(sums), cpu_sums(sums);
    d_fixed.copy_to_host(gpu.data(), d_fixed.bytes);

    md::CpuExpertLayer layer;
    layer.gate_up = layer.up = layer.down = formats.front();
    layer.down_basis = std::make_shared<ops::StqCpuBasis>(down_basis.input, kWidth);
    for (const QType format : formats) {
        layer.stq_gate_up.push_back(
            {format, ops::stq_expert_factor(format, kLat, up_basis.input)});
        layer.stq_down.push_back(
            {format, ops::stq_expert_factor(format, kWidth, down_basis.input)});
    }
    md::CpuExperts cpu({layer}, kLat, kWidth, kTopK, limit);
    require(cpu.supports(0), "the CPU takes STQ experts");
    std::vector<std::byte> inputs(cpu.input_bytes()), products(cpu.product_bytes());
    // The parts as the executor hands them to ExpertDelivery::begin.
    std::byte* at     = inputs.data();
    const auto append = [&](const void* data, std::size_t bytes) {
        check_cuda_test(cudaMemcpy(at, data, bytes, cudaMemcpyDeviceToHost), "a CPU input");
        at += bytes;
    };
    append(input.codes, std::size_t(tokens) * kLat);
    append(input.scales, std::size_t(tokens) * 4);
    append(d_w.p, cpu.weight_bytes(tokens));
    std::vector<std::int32_t> active = ids;
    std::sort(active.begin(), active.end());
    active.erase(std::unique(active.begin(), active.end()), active.end());
    std::vector<std::vector<const std::byte*>> blobs;
    for (const std::int32_t e : active) {
        const auto i      = std::size_t(e % distinct);
        const auto* up    = reinterpret_cast<const std::byte*>(gate_up[i].payload.data());
        const auto* rows  = reinterpret_cast<const std::byte*>(down[i].payload.data());
        blobs.push_back({up, rows, up + gate_up[i].geometry.scale_offset,
                         rows + down[i].geometry.scale_offset});
    }
    ExpertCpuProducts::Work work;
    work.experts  = active;
    work.blobs    = blobs;
    work.ids      = ids;
    work.inputs   = inputs.data();
    work.products = products.data();
    (void)cpu.compute(work);
    std::memcpy(cpu_sums.data(), products.data(), sums * 8);
    std::size_t wrong = 0, zero = 0;
    for (std::size_t i = 0; i < sums; ++i) {
        wrong += cpu_sums[i] != gpu[i] ? 1 : 0;
        zero += gpu[i] == 0 ? 1 : 0;
    }
    const std::string what = "Hy4-Flash CPU experts of " + std::to_string(rates.size()) +
                             " STQ widths from " + std::to_string(rates.front() / 16.0) +
                             " bits T=" + std::to_string(tokens) + ": " +
                             std::to_string(active.size()) +
                             " experts, " + std::to_string(wrong) + " sums differ, " +
                             std::to_string(zero) + " zero";
    std::cout << what << '\n';
    require(wrong == 0 && zero * 100 < sums, what);
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) { return 77; }
    try {
        cudaStream_t stream = nullptr;
        check_cuda_test(cudaStreamCreate(&stream), "stream create");
        std::mt19937 rng(20261204);
        test_ihc(rng, stream);
        test_indexer_and_mla(rng, stream);
        test_latent_rows(rng, stream);
        test_prompt_indexer(rng, stream);
        for (const bool sliding : {true, false}) {
            test_decode_attention(sliding, rng, stream);
            test_prompt_attention(sliding, rng, stream);
        }
        test_engram_and_moe_ops(rng, stream);
        for (const int tokens : {1, 3, 8}) {
            test_cpu_experts(QType::GGUF_IQ1_S, QType::GGUF_IQ1_S, tokens, rng, stream);
            test_cpu_experts(QType::GGUF_IQ1_S, QType::GGUF_Q2_K, tokens, rng, stream);
            test_cpu_experts(QType::GGUF_IQ2_S, QType::GGUF_IQ3_S, tokens, rng, stream);
            test_cpu_experts(QType::GGUF_IQ1_S, QType::GGUF_Q2_K, tokens, rng, stream,
                             QType::GGUF_IQ2_S);
            test_stq_cpu_experts({32}, tokens, rng, stream);
            test_stq_cpu_experts({24, 28, 32, 40, 48, 64}, tokens, rng, stream);
        }
        check_cuda_test(cudaStreamDestroy(stream), "stream destroy");
        std::cout << "hy4_flash_kernels_test: PASS\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
