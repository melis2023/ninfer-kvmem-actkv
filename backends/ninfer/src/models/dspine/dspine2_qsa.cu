// The QSA reader of the DSpine2 drafter (models/dspine/dspine2_kernels.h): the exact
// normalization, RoPE and scaling of the block's queries and keys, the split-K attention over the
// target's selected pages, and the merge with the block's own causal attention, its sink logit
// and its query gate. The reference is sglang_dspine/qwen4/kernels.py
// (_qsa_qkv_exact_prep_kernel, _qsa_splitk_indirect_flash_kernel,
// _qsa_combine_blk7_sink_gate_kernel).
#include "models/dspine/dspine2_kernels.h"
#include "ops/kv_cache/hadamard_d256.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace ninfer::models::dspine::detail {
namespace {

using Bf16 = __nv_bfloat16;

constexpr int kThreads = 256;
constexpr int kWarps   = kThreads / 32;

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float block_sum(float value, float* partials) {
    value          = warp_sum(value);
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    if (lane == 0) { partials[warp] = value; }
    __syncthreads();
    float total = 0.0F;
    for (int w = 0; w < kWarps; ++w) { total += partials[w]; }
    __syncthreads();
    return total;
}

__device__ __forceinline__ Bf16 round_bf16(float value) { return __float2bfloat16_rn(value); }

__device__ __forceinline__ float sigmoid(float value) { return 1.0F / (1.0F + expf(-value)); }

// ---- 1. Query/key preparation --------------------------------------------------------------

__global__ void __launch_bounds__(kThreads)
    qkv_exact_prep_kernel(const Bf16* __restrict__ q_in, const Bf16* __restrict__ k_in,
                          const Bf16* __restrict__ v_in, const std::int32_t* __restrict__ anc_pos,
                          const float* __restrict__ inv_freq, const float* __restrict__ q_norm_1p,
                          const float* __restrict__ q_scale_1p, const float* __restrict__ k_norm_1p,
                          Bf16* __restrict__ q_grp, Bf16* __restrict__ k_blk,
                          Bf16* __restrict__ v_blk, float eps, int query_heads, int kv_heads,
                          int heads_per_kv, int q_columns, int kv_columns) {
    __shared__ float partials[kWarps];
    const int row        = blockIdx.x;
    const int hid        = blockIdx.y;
    const int d          = threadIdx.x;
    const int m          = row / 7;
    const int s          = row - m * 7;
    const float position = float(anc_pos[m] + s);
    const int pair       = d < 32 ? d : d - 32;
    const float cos_v    = d < 64 ? cosf(position * inv_freq[pair]) : 0.0F;
    const float sin_v    = d < 64 ? sinf(position * inv_freq[pair]) : 0.0F;

    if (hid < query_heads) {
        const int h       = hid;
        const Bf16* base  = q_in + std::int64_t(row) * q_columns + std::int64_t(h) * 512;
        const float qf    = float(base[d]);
        const float q_inv = rsqrtf(block_sum(qf * qf, partials) / 256.0F + eps);
        const int kvh     = h / heads_per_kv;
        const int gsub    = h - kvh * heads_per_kv;
        const int m_row   = s * heads_per_kv + gsub;
        Bf16* dst = q_grp + (std::int64_t(m * kv_heads + kvh) * (7 * heads_per_kv) + m_row) * 256;
        if (d >= 64) {
            const float qn_all = float(round_bf16(qf * q_inv * q_norm_1p[d]));
            dst[d]             = round_bf16(qn_all * float(round_bf16(q_scale_1p[h * 256 + d])));
        } else {
            const float x1 = float(round_bf16(float(base[pair]) * q_inv * q_norm_1p[pair]));
            const float x2 =
                float(round_bf16(float(base[32 + pair]) * q_inv * q_norm_1p[32 + pair]));
            const float rotated = d < 32 ? x1 * cos_v - x2 * sin_v : x2 * cos_v + x1 * sin_v;
            dst[d] =
                round_bf16(float(round_bf16(rotated)) * float(round_bf16(q_scale_1p[h * 256 + d])));
        }
        return;
    }
    const int kvh          = hid - query_heads;
    const float kf         = float(k_in[std::int64_t(row) * kv_columns + kvh * 256 + d]);
    const float k_inv      = rsqrtf(block_sum(kf * kf, partials) / 256.0F + eps);
    const std::int64_t dst = (std::int64_t(m * kv_heads + kvh) * 7 + s) * 256;
    if (d >= 64) {
        k_blk[dst + d] = round_bf16(float(round_bf16(kf * k_inv * k_norm_1p[d])));
    } else {
        const float x1 =
            float(round_bf16(float(k_in[std::int64_t(row) * kv_columns + kvh * 256 + pair]) *
                             k_inv * k_norm_1p[pair]));
        const float x2 =
            float(round_bf16(float(k_in[std::int64_t(row) * kv_columns + kvh * 256 + 32 + pair]) *
                             k_inv * k_norm_1p[32 + pair]));
        k_blk[dst + d] = round_bf16(d < 32 ? x1 * cos_v - x2 * sin_v : x2 * cos_v + x1 * sin_v);
    }
    v_blk[dst + d] = v_in[std::int64_t(row) * kv_columns + kvh * 256 + d];
}

// ---- 2. Split-K attention over the selected pages -----------------------------------------

// One launch a (request, KV head) group and eight of the block's 56 query rows: a warp a row.
__global__ void __launch_bounds__(kThreads)
    splitk_flash_kernel(const Bf16* __restrict__ q_grp, const Bf16* __restrict__ k_pages,
                        const Bf16* __restrict__ v_pages, const std::int32_t* __restrict__ table,
                        int table_stride, const std::int32_t* __restrict__ sel_slots,
                        const std::int32_t* __restrict__ sel_cnts, int layer, int requests,
                        const std::int32_t* __restrict__ lanes, int page_tokens, int kv_heads,
                        int k_sel, float* __restrict__ o_part, float* __restrict__ lse_part) {
    constexpr float kScaleLog2 = 0.09016844005556021F;
    const int group            = blockIdx.x; // m * kv_heads + kvh
    const int m                = group / kv_heads;
    const int kvh              = group - m * kv_heads;
    const int warp             = static_cast<int>(threadIdx.x) / 32;
    const int lane             = static_cast<int>(threadIdx.x) % 32;
    const int row              = blockIdx.y * 8 + warp; // query row in [0, 56)
    if (row >= 56) { return; }
    const int request = lanes[m];
    const int entry   = layer * requests + request;
    const int count   = sel_cnts[entry];
    const Bf16* q     = q_grp + (std::int64_t(group) * 56 + row) * 256;
    const int split   = gridDim.z;
    const int part    = group * split + blockIdx.z;
    const int chunk   = k_sel / split;
    const int start   = blockIdx.z * chunk;
    const int end     = min(start + chunk, count);
    const int output  = part * 56 + row;
    if (start >= end) {
        if (!lane) lse_part[output] = -1.e30f;
        return;
    }
    const int* slots = sel_slots + entry * k_sel;
    const int* pages = table ? table + request * table_stride : nullptr;
    float query[8], acc[8] = {};
    for (int i = 0; i < 8; ++i) query[i] = float(round_bf16(float(q[lane + 32 * i]) * kScaleLog2));
    float running_max = -1.e30f, sum = 0.f;
    __shared__ float scores[8][64];
    __shared__ long long offsets[8][64];
    for (int first = start; first < end; first += 64) {
        const int n   = min(64, end - first);
        float maximum = running_max;
        for (int j = 0; j < n; ++j) {
            const int pos = pages ? slots[first + j] : first + j;
            const int page = pages ? pages[pos / page_tokens] : pos / page_tokens;
            const long long offset = 256LL * (pos % page_tokens + page_tokens * (kvh + kv_heads * page));
            float dot = 0;
            for (int i = 0; i < 8; ++i) dot += query[i] * float(k_pages[offset + lane + 32 * i]);
            const float score = __shfl_sync(0xffffffffu, warp_sum(dot), 0);
            if (lane == 0) {
                scores[warp][j]  = score;
                offsets[warp][j] = offset;
            }
            maximum = fmaxf(maximum, score);
        }
        __syncwarp();
        const float alpha = exp2f(running_max - maximum);
        sum *= alpha;
        for (auto& a : acc) a *= alpha;
        for (int j = 0; j < n; ++j) {
            const float prob = exp2f(scores[warp][j] - maximum);
            sum += prob;
            const auto offset = offsets[warp][j];
            for (int i = 0; i < 8; ++i)
                acc[i] += float(round_bf16(prob)) * float(v_pages[offset + lane + 32 * i]);
        }
        __syncwarp();
        running_max = maximum;
    }
    for (int i = 0; i < 8; ++i) o_part[output * 256 + lane + i * 32] = acc[i] / sum;
    if (!lane) lse_part[output] = running_max * 0.6931471805599453F + logf(sum);
}

// ---- 3. Merge, 7x7 block, sink and gate -----------------------------------------------------

__global__ void __launch_bounds__(kThreads)
    combine_kernel(const Bf16* __restrict__ q_grp, const Bf16* __restrict__ k_blk,
                   const Bf16* __restrict__ v_blk, const Bf16* __restrict__ q_in,
                   const float* __restrict__ o_part, const float* __restrict__ lse_part,
                   const float* __restrict__ sink, Bf16* __restrict__ ao, float* __restrict__ stats,
                   int split, int query_heads, int kv_heads, int heads_per_kv, int stride_qm) {
    __shared__ float partials[kWarps];
    const int row_g    = blockIdx.x;
    const int pid_h    = blockIdx.y;
    const int d        = threadIdx.x;
    const int m        = row_g / 7;
    const int s        = row_g - m * 7;
    const int kvh      = pid_h / heads_per_kv;
    const int gsub     = pid_h - kvh * heads_per_kv;
    const int m_row    = s * heads_per_kv + gsub;
    const int group    = m * kv_heads + kvh;
    const float s_sink = sink[pid_h];

    // 1. The split-K merge.
    float m_pre = -1.0e30F, l_pre = 0.0F, o_pre = 0.0F;
    for (int sk = 0; sk < split; ++sk) {
        const float lse_k = lse_part[(std::int64_t(group) * split + sk) * 56 + m_row];
        if (lse_k > -1.0e20F) {
            const float ok    = o_part[((std::int64_t(group) * split + sk) * 56 + m_row) * 256 + d];
            const float m_new = fmaxf(m_pre, lse_k);
            const float a0    = expf(m_pre - m_new);
            const float a1    = expf(lse_k - m_new);
            o_pre             = o_pre * a0 + ok * a1;
            l_pre             = l_pre * a0 + a1;
            m_pre             = m_new;
        }
    }
    float lse_pre = -1.0e30F;
    if (l_pre > 0.0F) {
        o_pre /= l_pre;
        lse_pre = m_pre + logf(l_pre);
    }

    // 2. The exact 7x7 causal block attention over the block's own keys and values.
    const float qs = float(q_grp[(std::int64_t(group) * 56 + m_row) * 256 + d]);
    float m_blk = -1.0e30F, l_blk = 0.0F, o_blk = 0.0F;
    for (int j = 0; j <= s; ++j) {
        const float kj    = float(k_blk[(std::int64_t(group) * 7 + j) * 256 + d]);
        const float vj    = float(v_blk[(std::int64_t(group) * 7 + j) * 256 + d]);
        const float score = block_sum(qs * kj, partials) * 0.0625F;
        const float m_new = fmaxf(m_blk, score);
        const float a0    = expf(m_blk - m_new);
        const float pj    = expf(score - m_new);
        o_blk             = o_blk * a0 + pj * vj;
        l_blk             = l_blk * a0 + pj;
        m_blk             = m_new;
    }
    o_blk /= l_blk;
    const float lse_blk = m_blk + logf(l_blk);

    // 3. The prefix, block and sink merge.
    const float m_kv = fmaxf(lse_pre, lse_blk);
    const float lse_kv =
        lse_pre > -1.0e20F ? m_kv + logf(expf(lse_pre - m_kv) + expf(lse_blk - m_kv)) : lse_blk;
    const float p_sink  = sigmoid(s_sink - lse_kv);
    const float m_all   = fmaxf(lse_kv, s_sink);
    const float lse_all = m_all + logf(expf(lse_kv - m_all) + expf(s_sink - m_all));
    const float w_pre   = lse_pre > -1.0e20F ? expf(lse_pre - lse_all) : 0.0F;
    const float w_blk   = expf(lse_blk - lse_all);
    const float gate    = float(q_in[std::int64_t(row_g) * stride_qm + pid_h * 512 + 256 + d]);
    const float value   = (w_pre * o_pre + w_blk * o_blk) * sigmoid(gate);
    ao[std::int64_t(row_g) * (query_heads * 256) + pid_h * 256 + d] = round_bf16(value);
    if (d == 0) {
        stats[std::int64_t(row_g) * (2 * query_heads) + pid_h] = p_sink;
        stats[std::int64_t(row_g) * (2 * query_heads) + query_heads + pid_h] =
            2.0F * sigmoid(0.2F * lse_kv) - 1.0F;
    }
}

// Read each selected token once from the canonical 64-token pages, including
// mapped host pages. Only the keys of rk8v4 are in the Hadamard basis.
__global__ void decode_selected(const signed char* keys, const unsigned char* values,
                                const __half* ks, const __half* vs, const int* pages,
                                const int* slots, const int* count, Bf16* k, Bf16* v) {
    const int lane = threadIdx.x % 32, head = blockIdx.y;
    const int i = blockIdx.x * 8 + threadIdx.x / 32;
    if (i >= *count) return;
    const int pos = slots[i];
    const int src = (pages[pos / 64] * 2 + head) * 64 + pos % 64;
    const int dst = ((i / 64) * 2 + head) * 64 + i % 64;
    float key[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = lane + 32 * j;
        key[j] = float(keys[src * 256 + d]) * __half2float(ks[src * 4 + j / 2]);
        const int packed = values[src * 128 + d / 2];
        const int code = (((packed >> (4 * (d & 1))) & 15) ^ 8) - 8;
        v[dst * 256 + d] = round_bf16(float(code) * __half2float(vs[src * 8 + j]));
    }
    ops::normalized_hadamard_d256_inplace(key, lane);
    for (int j = 0; j < 8; ++j) k[dst * 256 + lane + 32*j] = round_bf16(key[j]);
}

} // namespace

void gather_rk8v4(const Tensor& keys, const Tensor& values, const Tensor& ks, const Tensor& vs,
                  const Tensor& table, const Tensor& slots, const Tensor& counts, int layer,
                  Tensor& k, Tensor& v, cudaStream_t stream) {
    decode_selected<<<dim3(256,2),256,0,stream>>>(static_cast<const signed char*>(keys.data),
        static_cast<const unsigned char*>(values.data), static_cast<const __half*>(ks.data),
        static_cast<const __half*>(vs.data), static_cast<const int*>(table.data),
        static_cast<const int*>(slots.data) + 2048 * layer, static_cast<const int*>(counts.data) + layer,
        static_cast<Bf16*>(k.data), static_cast<Bf16*>(v.data));
}

void qsa_qkv_exact_prep(const Tensor& q_in, const Tensor& k_in, const Tensor& v_in,
                        const Tensor& anc_pos, const Tensor& inv_freq, const Tensor& q_norm_1p,
                        const Tensor& q_scale_1p, const Tensor& k_norm_1p, Tensor& q_grp,
                        Tensor& k_blk, Tensor& v_blk, float eps, cudaStream_t stream) {
    const int m            = q_grp.ne[0];
    const int kv_heads     = q_grp.ne[1];
    const int heads_per_kv = q_grp.ne[2] / 7;
    const int query_heads  = kv_heads * heads_per_kv;
    qkv_exact_prep_kernel<<<dim3(m * 7, query_heads + kv_heads), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(q_in.data), static_cast<const Bf16*>(k_in.data),
        static_cast<const Bf16*>(v_in.data), static_cast<const std::int32_t*>(anc_pos.data),
        static_cast<const float*>(inv_freq.data), static_cast<const float*>(q_norm_1p.data),
        static_cast<const float*>(q_scale_1p.data), static_cast<const float*>(k_norm_1p.data),
        static_cast<Bf16*>(q_grp.data), static_cast<Bf16*>(k_blk.data),
        static_cast<Bf16*>(v_blk.data), eps, query_heads, kv_heads, heads_per_kv, q_in.ne[0],
        k_in.ne[0]);
}

void qsa_splitk_flash(const Tensor& q_grp, const Tensor& k_pages, const Tensor& v_pages,
                      const Tensor& table, std::int32_t table_stride, const Tensor& sel_slots,
                      const Tensor& sel_cnts, std::int32_t layer, std::int32_t requests,
                      const Tensor& lanes, std::int32_t page_tokens, std::int32_t kv_heads,
                      Tensor& o_part, Tensor& lse_part, std::int32_t split, cudaStream_t stream) {

    const int m = q_grp.ne[0];
    splitk_flash_kernel<<<dim3(m * kv_heads, 7, split), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(q_grp.data), static_cast<const Bf16*>(k_pages.data),
        static_cast<const Bf16*>(v_pages.data), static_cast<const std::int32_t*>(table.data),
        table_stride, static_cast<const std::int32_t*>(sel_slots.data),
        static_cast<const std::int32_t*>(sel_cnts.data), layer, requests,
        static_cast<const std::int32_t*>(lanes.data), page_tokens, kv_heads, sel_slots.ne[0],
        static_cast<float*>(o_part.data), static_cast<float*>(lse_part.data));
}

void qsa_combine_blk7_sink_gate(const Tensor& q_grp, const Tensor& k_blk, const Tensor& v_blk,
                                const Tensor& q_in, const Tensor& o_part, const Tensor& lse_part,
                                const Tensor& sink, Tensor& ao, Tensor& stats, std::int32_t split,
                                std::int32_t rows, std::int32_t kv_heads, std::int32_t heads_per_kv,
                                std::int32_t stride_qm, cudaStream_t stream) {
    const int query_heads = kv_heads * heads_per_kv;
    combine_kernel<<<dim3(rows * 7, query_heads), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(q_grp.data), static_cast<const Bf16*>(k_blk.data),
        static_cast<const Bf16*>(v_blk.data), static_cast<const Bf16*>(q_in.data),
        static_cast<const float*>(o_part.data), static_cast<const float*>(lse_part.data),
        static_cast<const float*>(sink.data), static_cast<Bf16*>(ao.data),
        static_cast<float*>(stats.data), split, query_heads, kv_heads, heads_per_kv, stride_qm);
}

} // namespace ninfer::models::dspine::detail
