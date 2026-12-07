#pragma once

// Tencent Hy4-Flash (HYV4FlashForCausalLM) CUDA kernels: iHC hyper-connections, absorbed gated
// MLA with learnable sinks (sliding-window and sparse), compressed k-pool indexer, Engram
// (Q4_0/IQ4_NL/Q8_0 rows, lookup norm, kv bias, signed-sqrt gate + hc_scale), sigmoid+bias
// top-k routing, and clamped SwiGLU.

#include "core/expert_route_bias.h"
#include "core/qtype.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ninfer::models::hy4_flash::kernels {

// Reference Engram RMS epsilon (FP32 machine epsilon, matching llama.cpp HY_V4_FLASH_ENGRAM_EPS).
inline constexpr float kEngramEps = 1.1920929e-07F;

// FP32 matrix product: out[t][m] = sum_k w[m][k] * x[t][k].
void gemm_f32(int m, int n, int k, const float* w, const float* x, float* out, cudaStream_t stream);

// BF16 matrix products (row-major w[m][k], x[n][k] -> out[n][m]).
void gemm_bf16_f32(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x, float* out,
                   cudaStream_t stream);
void gemm_bf16_bf16(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x,
                    __nv_bfloat16* out, cudaStream_t stream);

// BF16 strided batched GEMM with FP32 output (row-major):
// out[h][t][n] = sum_k a[t][h][k] * b[h][n][k]
// (when a_token_stride == heads * k, b is [heads][n][k] row-major, out is [T][heads][n] row-major).
void batched_head_gemm_bf16_f32(int tokens, int heads, int n, int k, const __nv_bfloat16* a,
                                int a_head_stride, int a_token_stride, const __nv_bfloat16* b,
                                float* out, int out_head_stride, int out_token_stride,
                                cudaStream_t stream);

// Copy token embeddings [T][H] from BF16 table [vocab][H] into stream 0 of h [T][S][H] FP32.
void gather_bf16_to_f32(const __nv_bfloat16* table, const std::int32_t* tokens, int count,
                        int hidden, std::int64_t dst_stride, float* dst, cudaStream_t stream);

// h[t][s] = h[t][0] for s = 1..streams-1.
void expand_streams(float* h, int tokens, int streams, int hidden, cudaStream_t stream);

// iHC mix + split:
//   m = (fn . flatten(h[t])) * rsqrt(mean(h[t]^2) + rms_eps)
//   pre[t][s]  = sigmoid(m[s] * scale[0] + base[s]) + hc_eps
//   post[t][s] = hc_mag * sigmoid(m[S + s] * scale[1] + base[S + s]) + hc_eps
struct IhcMixArgs {
    const float* h     = nullptr; // [T][S][H]
    const float* fn    = nullptr; // [2*S][S*H]
    float* scratch     = nullptr; // ihc_mix_scratch_floats(T, S)
    int tokens = 0, streams = 4, hidden = 0;
    const float* scale = nullptr; // [2]
    const float* base  = nullptr; // [2*S]
    float rms_eps = 1e-5F, hc_eps = 1e-6F, hc_mag = 2.0F;
    float* pre  = nullptr; // [T][S]
    float* post = nullptr; // [T][S]
};
[[nodiscard]] std::size_t ihc_mix_scratch_floats(int tokens, int streams);
void ihc_mix_split(const IhcMixArgs& args, cudaStream_t stream);

// Output head iHC collapse + final RMSNorm -> BF16 [T][H] (and optional FP32).
void ihc_head_norm(const float* h, const float* fn, const float* scale, const float* base,
                   const float* output_norm, float* scratch, int tokens, int streams, int hidden,
                   float rms_eps, float hc_eps, __nv_bfloat16* out, float* out_f32,
                   cudaStream_t stream);

// y = sum_s pre[t][s] * h[t][s]; out[t] = rms_norm(y, rms_eps) * w (BF16, optional FP32, optional
// f16-sum guard_scale).
void ihc_pre_norm(const float* h, const float* pre, const float* w, int tokens, int streams,
                  int hidden, float rms_eps, __nv_bfloat16* out, float* out_f32,
                  cudaStream_t stream, float* guard_scale = nullptr);

// Identity-comb iHC residual update: h[t][s][i] += post[t][s] * y[t][i].
void ihc_post(float* h, const float* y, const float* post, int tokens, int streams, int hidden,
              cudaStream_t stream);

// Row-wise RMSNorm: out[t] = rms_norm(x[t], eps) * w (rows of width `n`, `x_stride` apart).
void rms_rows(const float* x, std::int64_t x_stride, int n, int tokens, const float* w, float eps,
              __nv_bfloat16* out, float* out_f32, cudaStream_t stream);

// Adjacent-pair RoPE on the last `rope_dim` elements of [T][heads][dim].
void rotate_heads_f32(float* x, int tokens, int heads, int dim, int rope_dim,
                      const std::int32_t* positions, const float* freq, cudaStream_t stream);

// Split q [T][heads][qk_nope + qk_rope] FP32 into q_nope [T][heads][qk_nope] BF16 and rotated
// q_pe [T][heads][qk_rope] FP32.
void split_rotate_q(const float* q, int tokens, int heads, int qk_nope, int qk_rope,
                    const std::int32_t* positions, const float* freq, __nv_bfloat16* q_nope_bf16,
                    float* q_pe_out, cudaStream_t stream);

// Assemble absorbed Q [T][heads][kv_lora + qk_rope] F16 from q_abs [T][heads][kv_lora] FP32 and
// q_pe [T][heads][qk_rope] FP32.
void pack_absorbed_q(const float* q_abs, const float* q_pe, int tokens, int heads, int kv_lora,
                     int qk_rope, __half* out_q, cudaStream_t stream);

// KV latent post: rms_norm(kv_pe[:, :kv_lora], eps) * kv_norm + rotate(kv_pe[:, kv_lora:], pos)
// written as F16 [kv_lora + qk_rope] into cache[seq][slot] (slot = pos % ring if ring > 0 else pos).
struct MlaKvPostArgs {
    const float* kv_pe = nullptr; // [T][kv_lora + qk_rope]
    int tokens = 0, kv_lora = 512, qk_rope = 64;
    const float* kv_norm          = nullptr; // [kv_lora]
    float rms_eps                 = 1e-5F;
    const std::int32_t* positions = nullptr;
    const std::int32_t* slots     = nullptr; // optional override (e.g. verification)
    const float* freq             = nullptr; // [qk_rope / 2]
    __half* cache                 = nullptr;
    std::int64_t seq_stride       = 0;       // elements (__half) between sequences
    const std::int32_t* sequences = nullptr; // null -> single `sequence`
    int sequence = 0, ring = 0;              // ring == 0 -> direct index by pos/slot
};
void mla_kv_post(const MlaKvPostArgs& args, cudaStream_t stream);

// Compressed k-pool indexer update:
// Writes iv/ig [T][index_dim] into per-sequence tail [kpool][2*index_dim] (F32); for every token
// whose position completes a pool (pos % kpool == kpool - 1), pools the kpool members using
// softmax(pg + ape) * pv, RMS-norms with comp_norm, rotates trailing rope_dim at pool start pos,
// and writes F16 [index_dim] into pool_cache[seq][pos / kpool].
struct IndexerPoolArgs {
    const float* iv               = nullptr; // [T][index_dim]
    const float* ig               = nullptr; // [T][index_dim]
    int tokens = 0, index_dim = 128, rope_dim = 64, kpool = 4, tail_ring = 4;
    const std::int32_t* positions = nullptr;
    const std::int32_t* sequences = nullptr;
    int sequence                  = 0;
    const float* comp_ape         = nullptr; // [kpool][index_dim]
    const float* comp_norm        = nullptr; // [index_dim]
    float rms_eps                 = 1e-5F;
    const float* freq             = nullptr; // [rope_dim / 2]
    float* tail_iv                = nullptr; // [S][tail_ring][index_dim]
    float* tail_ig                = nullptr; // [S][tail_ring][index_dim]
    std::int64_t tail_seq_stride  = 0;       // floats between sequences
    __half* pool_cache            = nullptr; // [S][max_pools][index_dim]
    std::int64_t pool_seq_stride  = 0;       // __half between sequences
};
void indexer_pool_update(const IndexerPoolArgs& args, cudaStream_t stream);

// Score complete pools g < positions[t] / kpool:
//   scores[t][g] = sum_h relu(iq[t][h] . pool_cache[seq][g]) * weights[t][h] * weight_scale
struct IndexerScoreArgs {
    const float* iq               = nullptr; // [T][index_heads][index_dim]
    const float* weights          = nullptr; // [T][index_heads]
    float weight_scale            = 1.0F;
    int tokens = 0, index_heads = 16, index_dim = 128, kpool = 4, width = 0;
    const std::int32_t* positions = nullptr;
    const std::int32_t* sequences = nullptr;
    int sequence                  = 0;
    const __half* pool_cache      = nullptr;
    std::int64_t pool_seq_stride  = 0;
    float* scores                 = nullptr; // [T][width]
};
void indexer_scores(const IndexerScoreArgs& args, cudaStream_t stream);

// Select top `n_top_pool` pools from scores[t][0 .. group), expand each pool g to kpool positions
// (sorted ascending), and append tail positions [group*kpool .. pos] when select_tail is true.
// Writes out_pos[t][0..top_k-1] and out_count[t]. When group <= n_top_pool, sets out_count[t] = 0
// to signal dense attention over [0 .. pos].
void indexer_select_pools(const float* scores, int width, int tokens, const std::int32_t* positions,
                          int kpool, int top_k, bool select_tail, std::int32_t* out_pos,
                          std::int32_t* out_count, cudaStream_t stream);

// Unified absorbed MLA attention over F16 KV latent [kv_lora + qk_rope] (1 KV head, V = first
// kv_lora elements), learnable sink per head, scale = 1 / sqrt(qk_dim).
// - Sliding-window mode (`window_size > 0`): attends over [max(0, pos - window_size + 1), pos]
//   indexed modulo `ring`.
// - Sparse mode (`window_size == 0`): if `vis_count[t] > 0`, attends over `vis_pos[t][0..count-1]`;
//   otherwise attends densely over [0 .. pos].
struct MlaAttentionArgs {
    const __half* q               = nullptr; // [T][heads][kv_lora + qk_rope]
    int tokens = 0, heads = 32, kv_lora = 512, qk_rope = 64;
    const std::int32_t* positions = nullptr;
    const std::int32_t* sequences = nullptr;
    int sequence                  = 0;
    const __half* cache           = nullptr; // [S][slots][kv_lora + qk_rope]
    std::int64_t cache_seq_stride = 0;       // __half elements
    int ring                      = 0;       // >0 for SWA ring
    int window_size               = 0;       // >0 for SWA
    const std::int32_t* vis_pos   = nullptr; // [T][top_k] for sparse
    const std::int32_t* vis_count = nullptr; // [T] for sparse (0 => dense 0..pos)
    int top_k                     = 0;
    const float* sinks            = nullptr; // [heads]
    float scale                   = 0.0625F; // 1 / sqrt(256)
    int splits                    = 1;
    float* partial                = nullptr; // mla_attention_workspace_floats
    __nv_bfloat16* out            = nullptr; // [T][heads][kv_lora]
};
[[nodiscard]] std::size_t mla_attention_workspace_floats(int tokens, int heads, int kv_lora,
                                                         int splits);
void mla_attention(const MlaAttentionArgs& args, cudaStream_t stream);

// out[t][i] = bf16(attn[t][i] * sigmoid(gate[t][i])).
void mla_gate_mul(const float* attn, const float* gate, int tokens, int width, __nv_bfloat16* out,
                  cudaStream_t stream);

// Decode Engram table rows (`Q4_0`, `IQ4_NL`, or `Q8_0`), RMS-norm each row (eps = kEngramEps),
// multiply by lookup_norm[col][d] and valid[t], store BF16 [T][n_cols * head_dim].
void engram_decode_norm(QType format, const std::uint8_t* raw_rows, int row_bytes, int tokens,
                        int n_cols, int head_dim, const float* lookup_norm,
                        const std::uint8_t* valid, __nv_bfloat16* out, cudaStream_t stream);

// Apply Engram delta in place to residual streams h[T][S][H]:
//   kv_full = kv + kv_b  ([T][S+1][H]), key = kv_full[:S], value = kv_full[S]
//   dot = sum_d(rms(h[s]) * rms(key[s]) * gate_w[s]) / sqrt(H)
//   g   = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
//   h[s] += (rms(value) * pre_gamma) * (g + hc_scale[s]) * valid[t]
struct EngramApplyArgs {
    float* h                 = nullptr; // [T][S][H]
    const float* kv          = nullptr; // [T][(S+1)*H]
    const float* kv_b        = nullptr; // [(S+1)*H]
    const float* gate_w      = nullptr; // [S*H]
    const float* pre_gamma   = nullptr; // [H]
    const float* hc_scale    = nullptr; // [S*H]
    const std::uint8_t* valid = nullptr; // [T], null => all valid
    int tokens = 0, streams = 4, hidden = 0;
};
void engram_apply(const EngramApplyArgs& args, cudaStream_t stream);

// Sigmoid + optional bias top-k routing: scores = sigmoid(logits), pick top_k by scores + bias
// (+ held.bias when device-held), weights = scores[picked] / max(sum, 1e-20) * scale.
void route_sigmoid_bias(const float* logits, const float* bias, int tokens, int experts, int top_k,
                        float scale, std::int32_t* ids, float* weights, cudaStream_t stream,
                        const ExpertRouteBias& held = {});

// Unclamped SwiGLU (dense layer 0 & shared expert): out = bf16(silu(gate) * up).
void swiglu(const float* gate, const float* up, int rows, int width, __nv_bfloat16* out,
            cudaStream_t stream);

// Clamped SwiGLU (routed experts): out = bf16(silu(min(g, limit)) * clamp(u, -limit, limit)).
void clamped_swiglu(const float* x, std::int64_t x_stride, int rows, int width, float limit,
                    const float* scale, int per_token, __nv_bfloat16* out, std::int64_t out_stride,
                    cudaStream_t stream);

void clamped_swiglu_matrix(const float* x, int pairs, int width, float limit, const float* scale,
                           int per_token, const ops::gguf::MoeMatrixActivation& plan,
                           const ops::gguf::MoeRouting& routing, void* out, cudaStream_t stream);

// y[t] = sum_k weights[t*top_k+k] * rows[t*top_k+k] (or from 2^-32 fixed-point sums).
void moe_combine_replace(float* y, int tokens, int width, const float* rows, const float* weights,
                         int top_k, const unsigned long long* fixed, cudaStream_t stream);

void add_fixed(unsigned long long* sums, const void* products, const std::int32_t* flag,
               std::int64_t n, cudaStream_t stream);

// dst[i] += src[i] for FP32 arrays.
void add_f32(float* dst, const float* src, std::int64_t n, cudaStream_t stream);

// F16-sum activation guard & unscale (matches deepseek_v41).
inline constexpr float kF16SumLimit = 16384.0F;
__host__ __device__ inline int f16_sum_exponent(float largest) {
    if (!(largest > kF16SumLimit) || !(largest <= 3.40282347e38F)) { return 0; }
    int k = 0;
    frexpf(largest / kF16SumLimit, &k);
    return k;
}
void guard_columns(__nv_bfloat16* x, int rows, int columns, float* scale, cudaStream_t stream);
void unscale_columns(float* out, std::int64_t out_stride, int out_rows, int columns,
                     const float* scale, cudaStream_t stream);
void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream);

} // namespace ninfer::models::hy4_flash::kernels
