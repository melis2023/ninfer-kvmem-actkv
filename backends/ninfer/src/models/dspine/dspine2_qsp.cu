// The QSP bridge of the DSpine2 drafter (models/dspine/dspine2_kernels.h): the spine attention
// over the block's seven columns with its ALiBi bias, gate, recurrent state and context
// modulation. The reference is sglang_dspine/qwen4/kernels.py (_qsp_spine7_fused_kernel).
#include "models/dspine/dspine2_kernels.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace ninfer::models::dspine::detail {
namespace {

using Bf16 = __nv_bfloat16;

constexpr int kThreads = 256;
constexpr int kHeadDim = 64;
constexpr float kScale = 0.125F;

__device__ __forceinline__ Bf16 round_bf16(float value) { return __float2bfloat16_rn(value); }

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float sigmoid(float value) { return 1.0F / (1.0F + expf(-value)); }

// One row a block: a warp a head, two dimensions a lane, over the seven columns. Every plane is
// [512, 7, rows] at a row's column i: 512 * (i + 7 * row).
__global__ void qsp_spine7_kernel(const Bf16* __restrict__ pfx_q, const Bf16* __restrict__ gate_q,
                                  const Bf16* __restrict__ ctx, const Bf16* __restrict__ pfx_k,
                                  const Bf16* __restrict__ pfx_v, const Bf16* __restrict__ adj,
                                  const Bf16* __restrict__ gate_e, const Bf16* __restrict__ steer_e,
                                  const float* __restrict__ alibi,
                                  const float* __restrict__ gate_bias,
                                  const float* __restrict__ rec_bias,
                                  const float* __restrict__ u_prev, float* __restrict__ u_next,
                                  Bf16* __restrict__ u_mod, Bf16* __restrict__ steer_in,
                                  bool has_uprev, bool has_steer) {
    const int row               = blockIdx.x;
    const int head              = static_cast<int>(threadIdx.x) / 32;
    const int lane              = static_cast<int>(threadIdx.x) % 32;
    const int d0                = lane * 2;
    const float rec_gate        = sigmoid(rec_bias[head * kHeadDim + d0]);
    const std::int64_t row_base = 512 * 7 * std::int64_t(row);
    for (int i = 0; i < 7; ++i) {
        const std::int64_t at_i = row_base + 512 * std::int64_t(i);
        const float q0          = float(pfx_q[at_i + head * kHeadDim + d0]);
        const float q1          = float(pfx_q[at_i + head * kHeadDim + d0 + 1]);
        float m = -1.0e30F, l = 0.0F;
        float acc0 = 0.0F, acc1 = 0.0F;
        for (int j = 0; j <= i; ++j) {
            const std::int64_t at_j = row_base + 512 * std::int64_t(j);
            const float k0          = float(pfx_k[at_j + head * kHeadDim + d0]);
            const float k1          = float(pfx_k[at_j + head * kHeadDim + d0 + 1]);
            float dot               = q0 * k0 + q1 * k1;
            dot                     = warp_sum(dot);
            const float score =
                __shfl_sync(0xffffffffu, dot, 0) * kScale + alibi[head * 49 + i * 7 + j];
            const float m_new = fmaxf(m, score);
            const float alpha = expf(m - m_new);
            const float p     = expf(score - m_new);
            const float v0    = float(pfx_v[at_j + head * kHeadDim + d0]);
            const float v1    = float(pfx_v[at_j + head * kHeadDim + d0 + 1]);
            acc0              = acc0 * alpha + p * v0;
            acc1              = acc1 * alpha + p * v1;
            l                 = l * alpha + p;
            m                 = m_new;
        }
        acc0 /= l;
        acc1 /= l;
        const float adj0  = float(adj[at_i + head * kHeadDim + d0]);
        const float adj1  = float(adj[at_i + head * kHeadDim + d0 + 1]);
        const float ge0   = float(gate_e[at_i + head * kHeadDim + d0]);
        const float ge1   = float(gate_e[at_i + head * kHeadDim + d0 + 1]);
        const float gq0   = float(gate_q[at_i + head * kHeadDim + d0]);
        const float gq1   = float(gate_q[at_i + head * kHeadDim + d0 + 1]);
        const float gate0 = sigmoid(gq0 + ge0 + gate_bias[head * kHeadDim + d0]);
        const float gate1 = sigmoid(gq1 + ge1 + gate_bias[head * kHeadDim + d0 + 1]);
        float u0          = gate0 * (acc0 + adj0);
        float u1          = gate1 * (acc1 + adj1);
        if (has_uprev) {
            u0 += rec_gate * float(u_prev[head * kHeadDim + d0 + at_i]);
            u1 += sigmoid(rec_bias[head * kHeadDim + d0 + 1]) *
                  float(u_prev[head * kHeadDim + d0 + 1 + at_i]);
        }
        const std::int64_t u_at = at_i + head * kHeadDim + d0;
        u_next[u_at]            = u0;
        u_next[u_at + 1]        = u1;
        const float cx0         = float(ctx[at_i + head * kHeadDim + d0]);
        const float cx1         = float(ctx[at_i + head * kHeadDim + d0 + 1]);
        const float mod0        = 2.0F * sigmoid(2.0F * cx0) - 1.0F;
        const float mod1        = 2.0F * sigmoid(2.0F * cx1) - 1.0F;
        u_mod[u_at]             = round_bf16(u0 * (1.0F + mod0));
        u_mod[u_at + 1]         = round_bf16(u1 * (1.0F + mod1));
        if (has_steer) {
            const std::int64_t st = (std::int64_t(i) * 1024) + std::int64_t(row) * 1024 * 7;
            steer_in[st + head * kHeadDim + d0]       = steer_e[at_i + head * kHeadDim + d0];
            steer_in[st + head * kHeadDim + d0 + 1]   = steer_e[at_i + head * kHeadDim + d0 + 1];
            steer_in[st + 512 + head * kHeadDim + d0] = round_bf16(u0);
            steer_in[st + 512 + head * kHeadDim + d0 + 1] = round_bf16(u1);
        }
    }
}

// The same bridge hop when its eight operands arrive as two joined projections: q_planes
// [3 * 512, 7] (prefix_q, gate_q, ctx) and e_planes [5 * 512, 7] (prefix_k, prefix_v, adj_v,
// gate_e, steer_e), one column-major block of seven columns each.
__global__ void qsp_spine7_planes_kernel(const Bf16* __restrict__ q_planes,
                                         const Bf16* __restrict__ e_planes,
                                         const float* __restrict__ alibi,
                                         const float* __restrict__ gate_bias,
                                         const float* __restrict__ rec_bias,
                                         const float* __restrict__ u_prev,
                                         float* __restrict__ u_next, Bf16* __restrict__ u_mod,
                                         Bf16* __restrict__ steer_in, bool has_uprev) {
    const int head       = static_cast<int>(threadIdx.x) / 32;
    const int lane       = static_cast<int>(threadIdx.x) % 32;
    const int hd         = head * kHeadDim + lane * 2;
    const float rec_gate = sigmoid(rec_bias[hd]);
    for (int i = 0; i < 7; ++i) {
        const int qi   = 1536 * i;
        const int ei   = 2560 * i;
        const float q0 = float(q_planes[qi + hd]);
        const float q1 = float(q_planes[qi + hd + 1]);
        float m = -1.0e30F, l = 0.0F, acc0 = 0.0F, acc1 = 0.0F;
        for (int j = 0; j <= i; ++j) {
            const int ej      = 2560 * j;
            const float k0    = float(e_planes[ej + hd]);
            const float k1    = float(e_planes[ej + hd + 1]);
            float dot         = q0 * k0 + q1 * k1;
            dot               = warp_sum(dot);
            const float score =
                __shfl_sync(0xffffffffu, dot, 0) * kScale + alibi[head * 49 + i * 7 + j];
            const float m_new = fmaxf(m, score);
            const float alpha = expf(m - m_new);
            const float p     = expf(score - m_new);
            const float v0    = float(e_planes[ej + 512 + hd]);
            const float v1    = float(e_planes[ej + 512 + hd + 1]);
            acc0              = acc0 * alpha + p * v0;
            acc1              = acc1 * alpha + p * v1;
            l                 = l * alpha + p;
            m                 = m_new;
        }
        acc0 /= l;
        acc1 /= l;
        const float adj0  = float(e_planes[ei + 1024 + hd]);
        const float adj1  = float(e_planes[ei + 1024 + hd + 1]);
        const float ge0   = float(e_planes[ei + 1536 + hd]);
        const float ge1   = float(e_planes[ei + 1536 + hd + 1]);
        const float gq0   = float(q_planes[qi + 512 + hd]);
        const float gq1   = float(q_planes[qi + 512 + hd + 1]);
        const float gate0 = sigmoid(gq0 + ge0 + gate_bias[hd]);
        const float gate1 = sigmoid(gq1 + ge1 + gate_bias[hd + 1]);
        float u0          = gate0 * (acc0 + adj0);
        float u1          = gate1 * (acc1 + adj1);
        if (has_uprev) {
            u0 += rec_gate * float(u_prev[hd + 512 * i]);
            u1 += sigmoid(rec_bias[hd + 1]) * float(u_prev[hd + 1 + 512 * i]);
        }
        const int ua    = 512 * i + hd;
        u_next[ua]      = u0;
        u_next[ua + 1]  = u1;
        const float cx0 = float(q_planes[qi + 1024 + hd]);
        const float cx1 = float(q_planes[qi + 1024 + hd + 1]);
        const float mod0 = 2.0F * sigmoid(2.0F * cx0) - 1.0F;
        const float mod1 = 2.0F * sigmoid(2.0F * cx1) - 1.0F;
        u_mod[ua]        = round_bf16(u0 * (1.0F + mod0));
        u_mod[ua + 1]    = round_bf16(u1 * (1.0F + mod1));
        const int st     = i * 1024;
        steer_in[st + hd]           = e_planes[ei + 2048 + hd];
        steer_in[st + hd + 1]       = e_planes[ei + 2048 + hd + 1];
        steer_in[st + 512 + hd]     = round_bf16(u0);
        steer_in[st + 512 + hd + 1] = round_bf16(u1);
    }
}

} // namespace

void qsp_spine7_planes(const Tensor& q_planes, const Tensor& e_planes, const Tensor& alibi,
                       const Tensor& gate_bias, const Tensor& rec_bias, const Tensor& u_prev,
                       Tensor& u_next, Tensor& u_mod, Tensor* steer_in, bool has_uprev,
                       cudaStream_t stream) {
    qsp_spine7_planes_kernel<<<1, kThreads, 0, stream>>>(
        static_cast<const Bf16*>(q_planes.data), static_cast<const Bf16*>(e_planes.data),
        static_cast<const float*>(alibi.data), static_cast<const float*>(gate_bias.data),
        static_cast<const float*>(rec_bias.data), static_cast<const float*>(u_prev.data),
        static_cast<float*>(u_next.data), static_cast<Bf16*>(u_mod.data),
        static_cast<Bf16*>(steer_in->data), has_uprev);
}

void qsp_spine7(const Tensor& pfx_q, const Tensor& gate_q, const Tensor& ctx, const Tensor& pfx_k,
                const Tensor& pfx_v, const Tensor& adj, const Tensor& gate_e, const Tensor& steer_e,
                const Tensor& alibi, const Tensor& gate_bias, const Tensor& rec_bias,
                const Tensor& u_prev, Tensor& u_next, Tensor& u_mod, Tensor* steer_in,
                bool has_uprev, cudaStream_t stream) {
    const int rows = pfx_q.ne[2];
    qsp_spine7_kernel<<<rows, kThreads, 0, stream>>>(
        static_cast<const Bf16*>(pfx_q.data), static_cast<const Bf16*>(gate_q.data),
        static_cast<const Bf16*>(ctx.data), static_cast<const Bf16*>(pfx_k.data),
        static_cast<const Bf16*>(pfx_v.data), static_cast<const Bf16*>(adj.data),
        static_cast<const Bf16*>(gate_e.data), static_cast<const Bf16*>(steer_e.data),
        static_cast<const float*>(alibi.data), static_cast<const float*>(gate_bias.data),
        static_cast<const float*>(rec_bias.data), static_cast<const float*>(u_prev.data),
        static_cast<float*>(u_next.data), static_cast<Bf16*>(u_mod.data),
        steer_in != nullptr ? static_cast<Bf16*>(steer_in->data) : nullptr, has_uprev,
        steer_in != nullptr);
}

} // namespace ninfer::models::dspine::detail
