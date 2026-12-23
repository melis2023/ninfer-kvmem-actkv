// The CLSM Gated DeltaNet reader of the DSpine2 drafter (models/dspine/dspine2_kernels.h): the
// convolution, SiLU, L2 normalization and gate preparation, and the WY recurrence over the
// target's recurrent state. The reference is sglang_dspine/qwen4/kernels.py
// (_gdn_conv4_silu_l2norm_prep_kernel, _gdn_state_wy7_gated_norm_kernel).
#include "models/dspine/dspine2_kernels.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace ninfer::models::dspine::detail {
namespace {

using Bf16 = __nv_bfloat16;

constexpr int kHeadDim = 128;

__device__ __forceinline__ Bf16 round_bf16(float value) { return __float2bfloat16_rn(value); }

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float block_sum4(float value, float* partials) {
    value          = warp_sum(value);
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    if (lane == 0) { partials[warp] = value; }
    __syncthreads();
    const float total = partials[0] + partials[1] + partials[2] + partials[3];
    __syncthreads();
    return total;
}

// One (request, value head) launch of 128 threads, one a head dimension, over the seven columns.
__global__ void
gdn_conv4_prep_kernel(const Bf16* __restrict__ q_draft, const Bf16* __restrict__ k_v,
                      const Bf16* __restrict__ a_in, const Bf16* __restrict__ b_in,
                      const Bf16* __restrict__ bnd_x, const std::int32_t* __restrict__ bnd_valid,
                      const Bf16* __restrict__ conv_q, const Bf16* __restrict__ conv_kv,
                      const float* __restrict__ dt_bias, const float* __restrict__ a_log,
                      float* __restrict__ q_hv, float* __restrict__ k_hv, float* __restrict__ v_hv,
                      float* __restrict__ g_out, float* __restrict__ beta_out, int value_heads,
                      int key_heads, bool is_wy) {
    __shared__ float partials[4];
    const int request      = blockIdx.x;
    const int hv           = blockIdx.y;
    const int hk           = hv / 2;
    const int d            = threadIdx.x;
    const int k_dim        = key_heads * kHeadDim;
    const int v_dim        = value_heads * kHeadDim;
    const std::int64_t bnd = std::int64_t(request) * 3 * 8192;
    const int bv0          = bnd_valid[request * 3 + 0];
    const int bv1          = bnd_valid[request * 3 + 1];
    const int bv2          = bnd_valid[request * 3 + 2];

    float cwq[4], cwk[4], cwv[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        cwq[t] = float(conv_q[(hk * kHeadDim + d) * 4 + t]);
        if (is_wy) {
            cwk[t] = float(conv_kv[(hk * kHeadDim + d) * 4 + t]);
            cwv[t] = float(conv_kv[(k_dim + hv * kHeadDim + d) * 4 + t]);
        }
    }
    float qm3 = bv0 ? float(bnd_x[bnd + 0 * 8192 + hk * kHeadDim + d]) : 0.0F;
    float qm2 = bv1 ? float(bnd_x[bnd + 1 * 8192 + hk * kHeadDim + d]) : 0.0F;
    float qm1 = bv2 ? float(bnd_x[bnd + 2 * 8192 + hk * kHeadDim + d]) : 0.0F;
    float km3 = 0.0F, km2 = 0.0F, km1 = 0.0F, vm3 = 0.0F, vm2 = 0.0F, vm1 = 0.0F;
    if (is_wy) {
        km3 = bv0 ? float(bnd_x[bnd + 0 * 8192 + k_dim + hk * kHeadDim + d]) : 0.0F;
        km2 = bv1 ? float(bnd_x[bnd + 1 * 8192 + k_dim + hk * kHeadDim + d]) : 0.0F;
        km1 = bv2 ? float(bnd_x[bnd + 2 * 8192 + k_dim + hk * kHeadDim + d]) : 0.0F;
        vm3 = bv0 ? float(bnd_x[bnd + 0 * 8192 + 2 * k_dim + hv * kHeadDim + d]) : 0.0F;
        vm2 = bv1 ? float(bnd_x[bnd + 1 * 8192 + 2 * k_dim + hv * kHeadDim + d]) : 0.0F;
        vm1 = bv2 ? float(bnd_x[bnd + 2 * 8192 + 2 * k_dim + hv * kHeadDim + d]) : 0.0F;
    }
    const float exp_a = is_wy ? expf(a_log[hv]) : 0.0F;
    const float dtb   = is_wy ? dt_bias[hv] : 0.0F;
    for (int s = 0; s < 7; ++s) {
        const std::int64_t row = std::int64_t(request) * 7 + s;
        const float q_cur      = float(q_draft[row * k_dim + hk * kHeadDim + d]);
        const float qc         = cwq[3] * q_cur + cwq[2] * qm1 + cwq[1] * qm2 + cwq[0] * qm3;
        const float q_silu     = qc / (1.0F + expf(-qc));
        const float q_l2       = q_silu * rsqrtf(block_sum4(q_silu * q_silu, partials) + 1.0e-6F);
        q_hv[((std::int64_t(request) * value_heads + hv) * 7 + s) * kHeadDim + d] = q_l2;
        qm3                                                                       = qm2;
        qm2                                                                       = qm1;
        qm1                                                                       = q_cur;
        if (is_wy) {
            const float k_cur  = float(k_v[row * (k_dim + v_dim) + hk * kHeadDim + d]);
            const float kc     = cwk[3] * k_cur + cwk[2] * km1 + cwk[1] * km2 + cwk[0] * km3;
            const float k_silu = kc / (1.0F + expf(-kc));
            const float k_l2   = k_silu * rsqrtf(block_sum4(k_silu * k_silu, partials) + 1.0e-6F);
            const float v_cur  = float(k_v[row * (k_dim + v_dim) + k_dim + hv * kHeadDim + d]);
            const float vc     = cwv[3] * v_cur + cwv[2] * vm1 + cwv[1] * vm2 + cwv[0] * vm3;
            const float v_silu = vc / (1.0F + expf(-vc));
            const std::int64_t at =
                ((std::int64_t(request) * value_heads + hv) * 7 + s) * kHeadDim + d;
            k_hv[at] = k_l2;
            v_hv[at] = v_silu;
            km3      = km2;
            km2      = km1;
            km1      = k_cur;
            vm3      = vm2;
            vm2      = vm1;
            vm1      = v_cur;
            if (d == 0) {
                const float a_val     = float(a_in[row * 32 + hv]);
                const float b_val     = float(b_in[row * 32 + hv]);
                const float x_sp      = a_val + dtb;
                const float sp        = x_sp > 20.0F ? x_sp : log1pf(expf(x_sp));
                const std::int64_t gb = (std::int64_t(request) * value_heads + hv) * 7 + s;
                g_out[gb]             = -exp_a * sp;
                beta_out[gb]          = 1.0F / (1.0F + expf(-b_val));
            }
        }
    }
}

} // namespace

__global__ void gdn_state_wy7_kernel(
    const float* __restrict__ q_hv, const float* __restrict__ k_hv, const float* __restrict__ v_hv,
    const float* __restrict__ g, const float* __restrict__ beta, const Bf16* __restrict__ z_in,
    const float* __restrict__ ssm, const std::int32_t* __restrict__ lanes,
    const std::uint8_t* __restrict__ valid, const Bf16* __restrict__ norm_w,
    Bf16* __restrict__ o_out, int z_width, int z_col_off, int value_heads, float eps, bool is_wy) {
    __shared__ float partials[4];
    __shared__ Bf16 state[128][129];
    __shared__ float q_s[7][128], k_s[7][128], v_s[7][128];
    __shared__ float g_s[7], beta_s[7], cg_s[7];
    __shared__ float lower[7][7], qk_mat[7][7];
    constexpr float kScale = 0.08838834764831845F;
    const int request = blockIdx.x, hv = blockIdx.y;
    const int d             = threadIdx.x;
    const std::int32_t lane = lanes[request];
    const bool ok           = valid[request] != 0 && lane >= 0;
    for (int i = 0; i < 128; ++i) {
        state[i][d] = ok ? round_bf16(ssm[i + 128 * (d + 128 * (hv + value_heads * lane))])
                         : round_bf16(0.0F);
    }
    for (int s = 0; s < 7; ++s) {
        const std::int64_t at =
            (std::int64_t(request) * value_heads + hv) * 7 * 128 + std::int64_t(s) * 128 + d;
        q_s[s][d] = q_hv[at];
        if (is_wy) {
            k_s[s][d] = k_hv[at];
            v_s[s][d] = v_hv[at];
        }
        if (d == 0) {
            const std::int64_t gb = (std::int64_t(request) * value_heads + hv) * 7 + s;
            g_s[s]                = is_wy ? g[gb] : 0.0F;
            beta_s[s]             = is_wy ? beta[gb] : 0.0F;
        }
    }
    __syncthreads();
    float rq[7], rk[7];
    for (int s = 0; s < 7; ++s) {
        float aq = 0.0F, ak = 0.0F;
        for (int i = 0; i < 128; ++i) {
            const float si = float(state[i][d]);
            aq             = fmaf(float(round_bf16(q_s[s][i])), si, aq);
            if (is_wy) { ak = fmaf(float(round_bf16(k_s[s][i])), si, ak); }
        }
        rq[s] = ok ? aq : 0.0F;
        rk[s] = ok ? ak : 0.0F;
    }
    if (!is_wy) {
        for (int s = 0; s < 7; ++s) {
            const float o       = rq[s] * kScale;
            const float inverse = rsqrtf(block_sum4(o * o, partials) / 128.0F + eps);
            const std::int64_t zz =
                (std::int64_t(request) * 7 + s) * z_width + z_col_off + hv * 128 + d;
            const float gate = 1.0F / (1.0F + expf(-float(z_in[zz])));
            o_out[(std::int64_t(request) * 7 + s) * (value_heads * 128) + hv * 128 + d] =
                round_bf16(o * inverse * float(norm_w[d]) * gate);
        }
        return;
    }
    if (d < 7) {
        float sum = 0;
        for (int j = 0; j <= d; ++j) sum += g_s[j];
        cg_s[d] = sum;
    }
    __syncthreads();
    if (d < 49) {
        const int i = d / 7, j = d % 7;
        float kk = 0, qk = 0;
        for (int t = 0; t < 128; ++t) {
            kk += k_s[i][t] * k_s[j][t];
            qk += q_s[i][t] * k_s[j][t];
        }
        const float decay = i >= j ? expf(cg_s[i] - cg_s[j]) : 0.f;
        lower[i][j]       = kk * beta_s[i] * decay;
        qk_mat[i][j]      = qk * kScale * decay;
    }
    __syncthreads();
    // Solve the seven-row unit lower triangular system by forward substitution.
    float delta[7];
    for (int i = 0; i < 7; ++i) {
        float x = (v_s[i][d] - rk[i] * expf(cg_s[i])) * beta_s[i];
        for (int j = 0; j < i; ++j) x -= lower[i][j] * delta[j];
        delta[i] = x;
    }
    for (int s = 0; s < 7; ++s) {
        float intra = 0.0F;
        for (int j = 0; j < 7; ++j) { intra += qk_mat[s][j] * delta[j]; }
        const float o       = (rq[s] * kScale) * expf(cg_s[s]) + intra;
        const float inverse = rsqrtf(block_sum4(o * o, partials) / 128.0F + eps);
        const std::int64_t zz =
            (std::int64_t(request) * 7 + s) * z_width + z_col_off + hv * 128 + d;
        const float gate = 1.0F / (1.0F + expf(-float(z_in[zz])));
        o_out[(std::int64_t(request) * 7 + s) * (value_heads * 128) + hv * 128 + d] =
            round_bf16(o * inverse * float(norm_w[d]) * gate);
    }
}

void gdn_conv4_prep(const Tensor& q_draft, const Tensor& k_v, const Tensor& a_in,
                    const Tensor& b_in, const Tensor& bnd_x, const Tensor& bnd_valid,
                    const Tensor& conv_q, const Tensor& conv_kv, const Tensor& dt_bias,
                    const Tensor& a_log, Tensor& q_hv, Tensor& k_hv, Tensor& v_hv, Tensor& g,
                    Tensor& beta, std::int32_t key_heads, std::int32_t value_heads, bool is_wy,
                    cudaStream_t stream) {
    const int requests = q_hv.ne[0];
    gdn_conv4_prep_kernel<<<dim3(requests, value_heads), kHeadDim, 0, stream>>>(
        static_cast<const Bf16*>(q_draft.data), static_cast<const Bf16*>(k_v.data),
        static_cast<const Bf16*>(a_in.data), static_cast<const Bf16*>(b_in.data),
        static_cast<const Bf16*>(bnd_x.data), static_cast<const std::int32_t*>(bnd_valid.data),
        static_cast<const Bf16*>(conv_q.data), static_cast<const Bf16*>(conv_kv.data),
        static_cast<const float*>(dt_bias.data), static_cast<const float*>(a_log.data),
        static_cast<float*>(q_hv.data), static_cast<float*>(k_hv.data),
        static_cast<float*>(v_hv.data), static_cast<float*>(g.data), static_cast<float*>(beta.data),
        value_heads, key_heads, is_wy);
}

void gdn_state_wy7(const Tensor& q_hv, const Tensor& k_hv, const Tensor& v_hv, const Tensor& g,
                   const Tensor& beta, const Tensor& z_in, const Tensor& ssm, const Tensor& lanes,
                   const Tensor& valid, const Tensor& norm_weight, Tensor& o_out,
                   std::int32_t z_col_off, bool is_wy, cudaStream_t stream) {
    const int requests    = lanes.ne[0];
    const int value_heads = q_hv.ne[1];
    gdn_state_wy7_kernel<<<dim3(requests, value_heads), kHeadDim, 0, stream>>>(
        static_cast<const float*>(q_hv.data), static_cast<const float*>(k_hv.data),
        static_cast<const float*>(v_hv.data), static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data), static_cast<const Bf16*>(z_in.data),
        static_cast<const float*>(ssm.data), static_cast<const std::int32_t*>(lanes.data),
        static_cast<const std::uint8_t*>(valid.data), static_cast<const Bf16*>(norm_weight.data),
        static_cast<Bf16*>(o_out.data), z_in.ne[0], z_col_off, value_heads, 1.0e-6F, is_wy);
}

} // namespace ninfer::models::dspine::detail
