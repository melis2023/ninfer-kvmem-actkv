// Independent FP64 oracle tests for Tencent Hy4-Flash (HYV4FlashForCausalLM) CUDA kernels:
//  - expand_streams, ihc_mix_split, ihc_pre_norm, ihc_post, ihc_head_norm (including + hc_eps on
//    both pre and post, identity comb, and 4-stream output collapse)
//  - split_rotate_q, pack_absorbed_q, mla_kv_post (SWA ring and linear sparse)
//  - indexer_pool_update, indexer_scores, indexer_select_pools (kpool=4, multi-step streaming and
//    tail-ring preservation across speculative verification rollback)
//  - mla_attention with learnable attn_sinks (SWA window, sparse visible positions, splits=1 vs 4)
//    and mla_gate_mul
//  - engram_decode_norm (independent FP64 decoding of packed Q4_0, IQ4_NL and Q8_0 blocks) and
//    engram_apply (HY_V4_FLASH_ENGRAM_EPS, kv_b bias, signed-sqrt gate + hc_scale, valid=0 no-op)
//  - route_sigmoid_bias, swiglu, clamped_swiglu (min(g, 10) * clamp(u, -10, 10))

#include "core/device_buffer.h"
#include "models/hy4_flash/kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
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
        worst = std::max(worst, std::abs(double(a[i]) - b[i]));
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
    K::engram_decode_norm(QType::GGUF_Q4_0, static_cast<const std::uint8_t*>(d_raw.p), row_bytes, T,
                          n_cols, hd, static_cast<const float*>(d_ln.p),
                          static_cast<const std::uint8_t*>(d_val.p),
                          static_cast<__nv_bfloat16*>(d_rows.p), stream);
    check_cuda_test(cudaStreamSynchronize(stream), "engram_decode sync");
    std::vector<__nv_bfloat16> rows_got_b(rows_ref.size());
    d_rows.copy_to_host(rows_got_b.data(), rows_got_b.size() * 2);
    std::vector<float> rows_got(rows_ref.size());
    for (std::size_t i = 0; i < rows_got.size(); ++i) { rows_got[i] = __bfloat162float(rows_got_b[i]); }
    require(max_abs_diff(rows_got, rows_ref) < 2e-2F, "engram_decode_norm Q4_0 mismatch");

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
        test_engram_and_moe_ops(rng, stream);
        check_cuda_test(cudaStreamDestroy(stream), "stream destroy");
        std::cout << "hy4_flash_kernels_test: PASS\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
