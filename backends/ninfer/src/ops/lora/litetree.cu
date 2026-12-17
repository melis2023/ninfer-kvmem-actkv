// The SoloSpec LiteTree head: top-20 candidates per draft row, the conditioned score lattice
// and its greedy root-to-leaf chain. The arithmetic follows NVlabs/SoloSpec's
// litetree_head.py and litetree_kernels.py.

#include "ninfer/ops/litetree.h"

#include "core/device_launch.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kK        = 20;
constexpr int kSlots    = kK + 1;
constexpr int kRows     = 31;
constexpr int kHidden   = 5120;
constexpr int kR        = 512;
constexpr int kMh       = 32;
constexpr int kOut      = 22;
constexpr int kBlock    = 256;
constexpr float kInvSqrtR = 0.044194173824159216f;

__device__ __forceinline__ float load_logit(const __nv_bfloat16* logits, std::int64_t at) {
    return __bfloat162float(logits[at]);
}
__device__ __forceinline__ float load_logit(const float* logits, std::int64_t at) {
    return logits[at];
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffU, value, offset);
    }
    return value;
}

template <typename T>
__global__ void litetree_topk_kernel(const T* __restrict__ logits, int* __restrict__ ids,
                                     float* __restrict__ log_probs, int vocab, int rows,
                                     int mask_id) {
    const int j   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (j >= rows) { return; }
    const T* row = logits + static_cast<std::int64_t>(j) * vocab;
    __shared__ float smax[kBlock];
    __shared__ float ssum[kBlock];
    __shared__ float sval[kBlock];
    __shared__ int sid[kBlock];
    __shared__ float prev_val;
    __shared__ int prev_id;

    float local_max = -INFINITY;
    for (int v = tid; v < vocab; v += kBlock) {
        if (v == mask_id) { continue; }
        local_max = fmaxf(local_max, load_logit(row, v));
    }
    smax[tid] = local_max;
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (tid < stride) { smax[tid] = fmaxf(smax[tid], smax[tid + stride]); }
        __syncthreads();
    }
    const float row_max = smax[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int v = tid; v < vocab; v += kBlock) {
        if (v == mask_id) { continue; }
        local_sum += expf(load_logit(row, v) - row_max);
    }
    ssum[tid] = local_sum;
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (tid < stride) { ssum[tid] += ssum[tid + stride]; }
        __syncthreads();
    }
    const float lse = row_max + logf(ssum[0]);
    if (tid == 0) {
        prev_val = INFINITY;
        prev_id  = -1;
    }
    __syncthreads();

    for (int k = 0; k < kK; ++k) {
        const float previous_value = prev_val;
        const int previous_id      = prev_id;
        float best                 = -INFINITY;
        int best_id                = 0x7fffffff;
        for (int v = tid; v < vocab; v += kBlock) {
            if (v == mask_id) { continue; }
            const float value = load_logit(row, v);
            if (!(value < previous_value ||
                  (value == previous_value && v > previous_id))) {
                continue;
            }
            if (value > best || (value == best && v < best_id)) {
                best    = value;
                best_id = v;
            }
        }
        sval[tid] = best;
        sid[tid]  = best_id;
        __syncthreads();
        for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float other = sval[tid + stride];
                const int other_id = sid[tid + stride];
                if (other > sval[tid] || (other == sval[tid] && other_id < sid[tid])) {
                    sval[tid] = other;
                    sid[tid]  = other_id;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            ids[static_cast<std::int64_t>(j) * kK + k]        = sid[0];
            log_probs[static_cast<std::int64_t>(j) * kK + k]  = sval[0] - lse;
            prev_val = sval[0];
            prev_id  = sid[0];
        }
        __syncthreads();
    }
}

__global__ void litetree_prep_norm_kernel(const __nv_bfloat16* __restrict__ hidden,
                                          __nv_bfloat16* __restrict__ norm, int rows) {
    const int j   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ double partial[kBlock];
    if (j >= rows) { return; }
    const __nv_bfloat16* source = hidden + static_cast<std::int64_t>(j) * kHidden;
    __nv_bfloat16* destination  = norm + static_cast<std::int64_t>(j) * kHidden;
    double sum = 0.0;
    for (int d = tid; d < kHidden; d += kBlock) {
        const float value = __bfloat162float(source[d]);
        sum += static_cast<double>(value) * static_cast<double>(value);
    }
    partial[tid] = sum;
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (tid < stride) { partial[tid] += partial[tid + stride]; }
        __syncthreads();
    }
    const float mean_square = static_cast<float>(partial[0] / static_cast<double>(kHidden));
    const float inverse     = rsqrtf(mean_square + 1.0e-5f);
    for (int d = tid; d < kHidden; d += kBlock) {
        const float value = __bfloat162float(source[d]) * inverse;
        destination[d] = __float2bfloat16_rn(value);
    }
}

__global__ void litetree_none0_kernel(const float* __restrict__ log_probs,
                                      float* __restrict__ none0, int rows) {
    const int j = static_cast<int>(blockIdx.x);
    if (j >= rows || threadIdx.x != 0) { return; }
    const float* lp = log_probs + static_cast<std::int64_t>(j) * kK;
    float maximum   = -INFINITY;
    for (int c = 0; c < kK; ++c) { maximum = fmaxf(maximum, lp[c]); }
    if (isinf(fabsf(maximum))) { maximum = 0.0f; }
    float sum = 0.0f;
    for (int c = 0; c < kK; ++c) { sum += expf(lp[c] - maximum); }
    const float mass = fminf(logf(sum) + maximum, 0.0f);
    const float tail = fmaxf(-expm1f(mass), 1.0e-6f);
    none0[j]         = logf(tail);
}

__global__ void litetree_wh_kernel(const __nv_bfloat16* __restrict__ norm,
                                   const __nv_bfloat16* __restrict__ weight,
                                   __nv_bfloat16* __restrict__ raw, int rows) {
    const int row  = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int out  = static_cast<int>(blockIdx.y) * 4 + warp;
    if (row >= rows || out >= kR) { return; }
    const __nv_bfloat16* source = norm + static_cast<std::int64_t>(row) * kHidden;
    const __nv_bfloat16* wrow   = weight + static_cast<std::int64_t>(out) * kHidden;
    float sum                   = 0.0f;
    for (int i = lane; i < kHidden; i += 32) {
        sum += __bfloat162float(source[i]) * __bfloat162float(wrow[i]);
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        raw[static_cast<std::int64_t>(row) * kR + out] = __float2bfloat16_rn(sum);
    }
}

__global__ void litetree_ln_mix_kernel(const __nv_bfloat16* __restrict__ raw,
                                       const float* __restrict__ mix,
                                       float* __restrict__ hp, float* __restrict__ mixed,
                                       int rows) {
    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    if (row >= rows) { return; }
    __shared__ float hb[kR];
    __shared__ float partial[kBlock];
    const __nv_bfloat16* source = raw + static_cast<std::int64_t>(row) * kR;
    const float x0              = __bfloat162float(source[tid]);
    const float x1              = __bfloat162float(source[tid + kBlock]);
    partial[tid]                = x0 + x1;
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (tid < stride) { partial[tid] += partial[tid + stride]; }
        __syncthreads();
    }
    const float mean = partial[0] / static_cast<float>(kR);
    __syncthreads();
    const float d0 = x0 - mean;
    const float d1 = x1 - mean;
    partial[tid]   = d0 * d0 + d1 * d1;
    __syncthreads();
    for (int stride = kBlock / 2; stride > 0; stride >>= 1) {
        if (tid < stride) { partial[tid] += partial[tid + stride]; }
        __syncthreads();
    }
    const float variance = partial[0] / static_cast<float>(kR);
    const float inverse  = rsqrtf(variance + 1.0e-5f);
    const float h0       = d0 * inverse;
    const float h1       = d1 * inverse;
    hb[tid]              = h0;
    hb[tid + kBlock]     = h1;
    hp[static_cast<std::int64_t>(row) * kR + tid]            = h0;
    hp[static_cast<std::int64_t>(row) * kR + tid + kBlock]   = h1;
    __syncthreads();
    float* destination = mixed + static_cast<std::int64_t>(row) * (kR + kMh);
    for (int col = tid; col < kR + kMh; col += kBlock) {
        float sum = 0.0f;
        for (int k = 0; k < kR; ++k) {
            sum += hb[k] * mix[static_cast<std::int64_t>(k) * (kR + kMh) + col];
        }
        destination[col] = sum;
    }
}

__device__ __forceinline__ float silu_value(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void litetree_head_kernel(
    const int* __restrict__ ids, const float* __restrict__ log_probs,
    const float* __restrict__ none0, const float* __restrict__ row_weight,
    const float* __restrict__ b1, const float* __restrict__ mixed,
    const float* __restrict__ hp, const float* __restrict__ g,
    const float* __restrict__ gh, const float* __restrict__ slot_weight,
    const float* __restrict__ parent_log_p, const float* __restrict__ parent_rank,
    const float* __restrict__ second_weight, const float* __restrict__ b2,
    const float* __restrict__ q_next, const float* __restrict__ q_prev,
    const float* __restrict__ log_a, const float* __restrict__ T,
    const float* __restrict__ unary, const float* __restrict__ eq,
    const float* __restrict__ parent_table, const float* __restrict__ child_table,
    const float* __restrict__ bn, float* __restrict__ scores, const int* __restrict__ root_ptr) {
    const int j   = static_cast<int>(blockIdx.y);
    const int s   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (j >= kRows || s >= kSlots) { return; }
    __shared__ float a_value[kR];
    __shared__ float act[kR];
    __shared__ float q_value[kR];
    __shared__ float acc_o[kOut];
    __shared__ float acc_q[kK];
    __shared__ float z_value[kK];
    __shared__ int ptok;
    __shared__ int pin;
    __shared__ float plp;

    const int* ids_j        = ids + static_cast<std::int64_t>(j) * kK;
    const float* lp_j       = log_probs + static_cast<std::int64_t>(j) * kK;
    const float* mixed_j    = mixed + static_cast<std::int64_t>(j) * (kR + kMh);
    const float* hp_j       = hp + static_cast<std::int64_t>(j) * kR;
    const float* g_j        = g + static_cast<std::int64_t>(j) * kR;
    const float* gh_j       = gh + static_cast<std::int64_t>(j) * kR;
    float* score_row        = scores + (static_cast<std::int64_t>(j) * kSlots + s) * kK;

    for (int h = tid; h < kR; h += kBlock) {
        float value = b1[h] + row_weight[static_cast<std::int64_t>(2 * kK + 1 + j) * kR + h];
        for (int i0 = 0; i0 < kK; ++i0) {
            value += lp_j[i0] * row_weight[static_cast<std::int64_t>(i0) * kR + h];
        }
        if (j >= 1) {
            const float* lp_prev = log_probs + static_cast<std::int64_t>(j - 1) * kK;
            for (int i0 = 0; i0 < kK; ++i0) {
                value += lp_prev[i0] * row_weight[static_cast<std::int64_t>(kK + i0) * kR + h];
            }
        }
        value += none0[j] * row_weight[static_cast<std::int64_t>(2 * kK) * kR + h];
        for (int im = 0; im < kMh; ++im) {
            value += mixed_j[kR + im] *
                     row_weight[static_cast<std::int64_t>(2 * kK + 1 + kRows + im) * kR + h];
        }
        a_value[h] = value;
    }
    if (tid == 0) {
        const bool has_parent = (j >= 1) && (s < kK);
        ptok = has_parent ? ids[static_cast<std::int64_t>(j - 1) * kK + s] : root_ptr[0];
        plp  = has_parent ? log_probs[static_cast<std::int64_t>(j - 1) * kK + s] : 0.0f;
        int match = kK;
        for (int c = 0; c < kK; ++c) {
            if (ids_j[c] == ptok) { match = c; break; }
        }
        pin = match;
    }
    __syncthreads();
    const int parent_token = ptok;
    const int pin_slot     = pin;
    const float parent_lp  = plp;
    const float* tu_row    = parent_table + static_cast<std::int64_t>(parent_token) * kR;
    for (int h = tid; h < kR; h += kBlock) {
        const float pre = a_value[h] + slot_weight[static_cast<std::int64_t>(s) * kR + h] +
                          parent_lp * parent_log_p[h] +
                          parent_rank[static_cast<std::int64_t>(pin_slot) * kR + h];
        act[h] = silu_value(pre);
        const float gm = g_j[h] + mixed_j[h];
        q_value[h] = tu_row[h] * gm + gh_j[h] * hp_j[h];
    }
    __syncthreads();
    if (tid < kOut) {
        float sum = b2[tid];
        const float* w = second_weight + static_cast<std::int64_t>(tid) * kR;
        for (int h = 0; h < kR; ++h) { sum += act[h] * w[h]; }
        acc_o[tid] = sum;
    } else if (tid >= 32 && tid < 32 + kK) {
        const int c   = tid - 32;
        const int tok = ids_j[c];
        const float* tv = child_table + static_cast<std::int64_t>(tok) * kR;
        float sum = 0.0f;
        for (int r = 0; r < kR; ++r) { sum += q_value[r] * tv[r]; }
        acc_q[c] = sum * kInvSqrtR;
    }
    __syncthreads();
    if (tid < kK) {
        const int c   = tid;
        const int tok = ids_j[c];
        const int* next_ids = j + 1 < kRows ? ids + static_cast<std::int64_t>(j + 1) * kK : nullptr;
        int rn = kK;
        if (next_ids != nullptr) {
            for (int cc = 0; cc < kK; ++cc) {
                if (next_ids[cc] == tok) { rn = cc; break; }
            }
        }
        int rp = kK;
        if (j >= 1) {
            const int* prev_ids = ids + static_cast<std::int64_t>(j - 1) * kK;
            for (int cc = 0; cc < kK; ++cc) {
                if (prev_ids[cc] == tok) { rp = cc; break; }
            }
        }
        const float qcf  = q_next[rn] + q_prev[rp];
        const float tw   = unary[tok];
        const float tl   = T[(static_cast<std::int64_t>(j) * kSlots + s) * kK + c];
        const float temp = expf(log_a[j] + acc_o[kK + 1]);
        float value = temp * lp_j[c] + acc_o[c] + tl + tw + qcf;
        if (tok == parent_token) { value += eq[j]; }
        value += acc_q[c];
        z_value[c] = value;
    }
    __syncthreads();
    if (tid == 0) {
        const float none_logit = none0[j] + bn[j] + acc_o[kK];
        float maximum          = none_logit;
        for (int c = 0; c < kK; ++c) { maximum = fmaxf(maximum, z_value[c]); }
        float sum = expf(none_logit - maximum);
        for (int c = 0; c < kK; ++c) { sum += expf(z_value[c] - maximum); }
        const float lse = maximum + logf(sum);
        for (int c = 0; c < kK; ++c) { score_row[c] = z_value[c] - lse; }
    }
}

__global__ void litetree_chain_kernel(const float* __restrict__ scores,
                                      const int* __restrict__ ids,
                                      int* __restrict__ chain) {
    if (blockIdx.x != 0 || threadIdx.x != 0) { return; }
    int slot = kSlots - 1;
    for (int j = 0; j < kRows; ++j) {
        const float* row = scores + (static_cast<std::int64_t>(j) * kSlots + slot) * kK;
        int best         = 0;
        float best_value = row[0];
        for (int c = 1; c < kK; ++c) {
            if (row[c] > best_value) {
                best_value = row[c];
                best       = c;
            }
        }
        chain[j] = ids[static_cast<std::int64_t>(j) * kK + best];
        slot     = best;
    }
}

void require_litetree(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("litetree: ") + message); }
}

} // namespace

void litetree_topk(const Tensor& logits, Tensor& ids, Tensor& log_probs, std::int32_t rows,
                   std::int32_t mask_id, cudaStream_t stream) {
    require_litetree(logits.is_contiguous() && logits.data != nullptr && rows > 0 &&
                         (logits.dtype == DType::BF16 || logits.dtype == DType::FP32),
                     "invalid logits");
    require_litetree(ids.dtype == DType::I32 && ids.is_contiguous() &&
                         ids.numel() >= static_cast<std::int64_t>(rows) * kK &&
                         log_probs.dtype == DType::FP32 && log_probs.is_contiguous() &&
                         log_probs.numel() >= static_cast<std::int64_t>(rows) * kK,
                     "invalid top-k outputs");
    const int vocab = static_cast<int>(logits.ne[0]);
    require_litetree(logits.ne[1] >= rows && vocab > kK, "logits shape");
    if (logits.dtype == DType::BF16) {
        litetree_topk_kernel<__nv_bfloat16><<<static_cast<unsigned>(rows), kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data), static_cast<int*>(ids.data),
            static_cast<float*>(log_probs.data), vocab, rows, mask_id);
    } else {
        litetree_topk_kernel<float><<<static_cast<unsigned>(rows), kBlock, 0, stream>>>(
            static_cast<const float*>(logits.data), static_cast<int*>(ids.data),
            static_cast<float*>(log_probs.data), vocab, rows, mask_id);
    }
    CUDA_CHECK(cudaGetLastError());
}

std::size_t litetree_scores_workspace_bytes() noexcept {
    return std::size_t(kHidden) * kRows * 2 + std::size_t(kR) * kRows * 2 +
           std::size_t(kR) * kRows * 4 + std::size_t(kR + kMh) * kRows * 4 +
           std::size_t(kRows) * 4 + 5U * 256U;
}

void litetree_scores(const LiteTreeWeights& weights, const Tensor& hidden, const Tensor& ids,
                     const Tensor& log_probs, const Tensor& root, WorkspaceArena& workspace,
                     Tensor& scores, cudaStream_t stream) {
    require_litetree(weights.valid() && hidden.dtype == DType::BF16 && hidden.is_contiguous() &&
                         hidden.numel() >= static_cast<std::int64_t>(kRows) * kHidden,
                     "invalid weights or hidden");
    require_litetree(root.dtype == DType::I32 && root.is_contiguous() && root.data != nullptr &&
                         root.numel() >= 1,
                     "invalid root");
    require_litetree(ids.dtype == DType::I32 && ids.is_contiguous() &&
                         ids.numel() >= static_cast<std::int64_t>(kRows) * kK,
                     "invalid ids");
    require_litetree(log_probs.dtype == DType::FP32 && log_probs.is_contiguous() &&
                         log_probs.numel() >= static_cast<std::int64_t>(kRows) * kK,
                     "invalid log probs");
    require_litetree(scores.dtype == DType::FP32 && scores.is_contiguous() &&
                         scores.numel() >= static_cast<std::int64_t>(kRows) * kSlots * kK,
                     "invalid scores");
    auto scope = workspace.scope();
    Tensor norm  = workspace.alloc(DType::BF16, {kHidden, kRows});
    Tensor raw   = workspace.alloc(DType::BF16, {kR, kRows});
    Tensor hp    = workspace.alloc(DType::FP32, {kR, kRows});
    Tensor mixed = workspace.alloc(DType::FP32, {kR + kMh, kRows});
    Tensor none  = workspace.alloc(DType::FP32, {kRows});

    litetree_prep_norm_kernel<<<kRows, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(hidden.data),
        static_cast<__nv_bfloat16*>(norm.data), kRows);
    litetree_none0_kernel<<<kRows, 32, 0, stream>>>(static_cast<const float*>(log_probs.data),
                                                    static_cast<float*>(none.data), kRows);
    litetree_wh_kernel<<<dim3(kRows, (kR + 3) / 4), 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(norm.data),
        static_cast<const __nv_bfloat16*>(weights.hidden_weight.data),
        static_cast<__nv_bfloat16*>(raw.data), kRows);
    litetree_ln_mix_kernel<<<kRows, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(raw.data),
        static_cast<const float*>(weights.mix.data), static_cast<float*>(hp.data),
        static_cast<float*>(mixed.data), kRows);
    litetree_head_kernel<<<dim3(kSlots, kRows), kBlock, 0, stream>>>(
        static_cast<const int*>(ids.data), static_cast<const float*>(log_probs.data),
        static_cast<const float*>(none.data), static_cast<const float*>(weights.row_weight.data),
        static_cast<const float*>(weights.b1.data), static_cast<const float*>(mixed.data),
        static_cast<const float*>(hp.data), static_cast<const float*>(weights.g.data),
        static_cast<const float*>(weights.gh.data),
        static_cast<const float*>(weights.slot_weight.data),
        static_cast<const float*>(weights.parent_log_p.data),
        static_cast<const float*>(weights.parent_rank.data),
        static_cast<const float*>(weights.second_weight.data),
        static_cast<const float*>(weights.b2.data), static_cast<const float*>(weights.q_next.data),
        static_cast<const float*>(weights.q_prev.data),
        static_cast<const float*>(weights.log_a.data), static_cast<const float*>(weights.T.data),
        static_cast<const float*>(weights.unary.data), static_cast<const float*>(weights.eq.data),
        static_cast<const float*>(weights.parent.data),
        static_cast<const float*>(weights.child.data), static_cast<const float*>(weights.bn.data),
        static_cast<float*>(scores.data), static_cast<const int*>(root.data));
    CUDA_CHECK(cudaGetLastError());
}

void litetree_chain(const Tensor& scores, const Tensor& ids, Tensor& chain, cudaStream_t stream) {
    require_litetree(scores.dtype == DType::FP32 && scores.is_contiguous() &&
                         scores.numel() >= static_cast<std::int64_t>(kRows) * kSlots * kK,
                     "invalid scores");
    require_litetree(ids.dtype == DType::I32 && ids.is_contiguous() &&
                         ids.numel() >= static_cast<std::int64_t>(kRows) * kK,
                     "invalid ids");
    require_litetree(chain.dtype == DType::I32 && chain.is_contiguous() &&
                         chain.numel() >= kRows,
                     "invalid chain");
    litetree_chain_kernel<<<1, 1, 0, stream>>>(static_cast<const float*>(scores.data),
                                               static_cast<const int*>(ids.data),
                                               static_cast<int*>(chain.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
