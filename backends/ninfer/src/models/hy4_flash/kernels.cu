#include "models/hy4_flash/kernels.h"

#include "core/device_launch.h"
#include "ops/common/fixed_point.cuh"
#include "ops/common/rope_angle.cuh"
#include "ops/common/silu.h"
#include "ops/linear/gguf/matrix_activation.cuh"

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ninfer::models::hy4_flash::kernels {
namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("hy4_flash: ") + what + ": " + cudaGetErrorString(err));
    }
}

#define NINFER_CUDA_CHECK(call) check_cuda((call), #call)

cublasHandle_t cublas_handle(cudaStream_t stream) {
    static std::mutex mu;
    static std::unordered_map<int, cublasHandle_t> handles;
    int device = 0;
    NINFER_CUDA_CHECK(cudaGetDevice(&device));
    cublasHandle_t handle = nullptr;
    {
        std::lock_guard lock(mu);
        auto it = handles.find(device);
        if (it == handles.end()) {
            if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("hy4_flash: cublasCreate failed");
            }
            handles.emplace(device, handle);
        } else {
            handle = it->second;
        }
    }
    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hy4_flash: cublasSetStream failed");
    }
    return handle;
}

constexpr int kGemvRows  = 8;
constexpr int kIhcSplitK = 4;

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_down_sync(0xffffffffU, v, off); }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) { v = fmaxf(v, __shfl_down_sync(0xffffffffU, v, off)); }
    return v;
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float silu_f(float x) { return x / (1.0F + expf(-x)); }

__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v              = warp_sum(v);
    if (lane == 0) { smem[warp] = v; }
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    float total     = 0.0F;
    if (warp == 0) {
        total = lane < warps ? smem[lane] : 0.0F;
        total = warp_sum(total);
        if (lane == 0) { smem[0] = total; }
    }
    __syncthreads();
    const float result = smem[0];
    __syncthreads();
    return result;
}

__global__ void gemv_f32_kernel(int m, int n, int k, const float* __restrict__ w,
                                const float* __restrict__ x, float* __restrict__ out) {
    const int row = blockIdx.x;
    if (row >= m) { return; }
    const float* wr = w + std::int64_t(row) * k;
    float acc[kGemvRows];
    for (int t = 0; t < n; ++t) { acc[t] = 0.0F; }
    const int k4 = k >> 2;
    const float4* wr4 = reinterpret_cast<const float4*>(wr);
    for (int i = threadIdx.x; i < k4; i += blockDim.x) {
        const float4 wv = wr4[i];
        for (int t = 0; t < n; ++t) {
            const float4 xv = reinterpret_cast<const float4*>(x + std::int64_t(t) * k)[i];
            acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    }
    for (int i = (k4 << 2) + threadIdx.x; i < k; i += blockDim.x) {
        const float wv = wr[i];
        for (int t = 0; t < n; ++t) { acc[t] += wv * x[std::int64_t(t) * k + i]; }
    }
    __shared__ float smem[8];
    for (int t = 0; t < n; ++t) {
        const float s = block_sum(acc[t], smem);
        if (threadIdx.x == 0) { out[std::int64_t(t) * m + row] = s; }
    }
}

__global__ void gather_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ table,
                                          const std::int32_t* __restrict__ tokens, int count,
                                          int hidden, std::int64_t dst_stride,
                                          float* __restrict__ dst) {
    const int t = blockIdx.x;
    if (t >= count) { return; }
    const __nv_bfloat16* src = table + std::int64_t(tokens[t]) * hidden;
    float* row               = dst + std::int64_t(t) * dst_stride;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) { row[i] = __bfloat162float(src[i]); }
}

__global__ void expand_streams_kernel(float* __restrict__ h, int tokens, int streams, int hidden) {
    const std::int64_t idx   = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = std::int64_t(tokens) * hidden;
    if (idx >= total) { return; }
    const int t = int(idx / hidden);
    const int i = int(idx % hidden);
    const float v = h[std::int64_t(t) * streams * hidden + i];
    for (int s = 1; s < streams; ++s) {
        h[(std::int64_t(t) * streams + s) * hidden + i] = v;
    }
}

// Split-K iHC projection kernel: block (row, sp) computes partial dot product for row in [0, M)
// over k slice `sp`; row 0 also accumulates sum(h^2) in the same pass (zero extra DRAM reads).
__global__ void ihc_mix_splitk_kernel(int m, int n, int k, const float* __restrict__ fn,
                                      const float* __restrict__ h, float* __restrict__ partials) {
    const int row = blockIdx.x;
    const int sp  = blockIdx.y;
    const int k4  = k >> 2;
    const int c0  = (k4 * sp) / kIhcSplitK;
    const int c1  = (k4 * (sp + 1)) / kIhcSplitK;
    const float4* wr4 = reinterpret_cast<const float4*>(fn + std::int64_t(row) * k);
    float acc[kGemvRows];
    float sq[kGemvRows];
    for (int t = 0; t < n; ++t) {
        acc[t] = 0.0F;
        sq[t]  = 0.0F;
    }
    for (int i = c0 + threadIdx.x; i < c1; i += blockDim.x) {
        const float4 wv = wr4[i];
        for (int t = 0; t < n; ++t) {
            const float4 xv = reinterpret_cast<const float4*>(h + std::int64_t(t) * k)[i];
            acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            if (row == 0) { sq[t] += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w; }
        }
    }
    __shared__ float smem[8];
    const int slots = m + 1;
    for (int t = 0; t < n; ++t) {
        const float s = block_sum(acc[t], smem);
        if (threadIdx.x == 0) {
            partials[(std::int64_t(t) * slots + row) * kIhcSplitK + sp] = s;
        }
        if (row == 0) {
            const float s2 = block_sum(sq[t], smem);
            if (threadIdx.x == 0) {
                partials[(std::int64_t(t) * slots + m) * kIhcSplitK + sp] = s2;
            }
        }
    }
}

__global__ void ihc_splitk_reduce_kernel(int n, int streams, int hidden,
                                         const float* __restrict__ partials,
                                         const float* __restrict__ scale,
                                         const float* __restrict__ base, float rms_eps,
                                         float hc_eps, float hc_mag, float* __restrict__ pre,
                                         float* __restrict__ post) {
    const int t = blockIdx.x;
    if (t >= n || threadIdx.x >= 2 * streams) { return; }
    const int m     = 2 * streams;
    const int slots = m + 1;
    float sq_sum    = 0.0F;
    for (int sp = 0; sp < kIhcSplitK; ++sp) {
        sq_sum += partials[(std::int64_t(t) * slots + m) * kIhcSplitK + sp];
    }
    const float inv_rms = rsqrtf(sq_sum / float(streams * hidden) + rms_eps);
    const int r         = threadIdx.x;
    float dot           = 0.0F;
    for (int sp = 0; sp < kIhcSplitK; ++sp) {
        dot += partials[(std::int64_t(t) * slots + r) * kIhcSplitK + sp];
    }
    const float mv = dot * inv_rms;
    if (r < streams) {
        pre[t * streams + r] = sigmoid_f(mv * scale[0] + base[r]) + hc_eps;
    } else {
        const int s           = r - streams;
        post[t * streams + s] = hc_mag * sigmoid_f(mv * scale[1] + base[r]) + hc_eps;
    }
}

__global__ void ihc_split_wide_kernel(const float* __restrict__ h, const float* __restrict__ mixes,
                                      int tokens, int streams, int hidden,
                                      const float* __restrict__ scale,
                                      const float* __restrict__ base, float rms_eps, float hc_eps,
                                      float hc_mag, float* __restrict__ pre,
                                      float* __restrict__ post) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    const int k        = streams * hidden;
    const float* row   = h + std::int64_t(t) * k;
    float sq           = 0.0F;
    const int k4       = k >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i = threadIdx.x; i < k4; i += blockDim.x) {
        const float4 v = row4[i];
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(k) + rms_eps);
    const int m         = 2 * streams;
    if (threadIdx.x < m) {
        const int r    = threadIdx.x;
        const float mv = mixes[std::int64_t(t) * m + r] * inv_rms;
        if (r < streams) {
            pre[t * streams + r] = sigmoid_f(mv * scale[0] + base[r]) + hc_eps;
        } else {
            const int s           = r - streams;
            post[t * streams + s] = hc_mag * sigmoid_f(mv * scale[1] + base[r]) + hc_eps;
        }
    }
}

__global__ void ihc_head_pre_kernel(const float* __restrict__ h, const float* __restrict__ mixes,
                                    int tokens, int streams, int hidden,
                                    const float* __restrict__ scale, const float* __restrict__ base,
                                    float rms_eps, float hc_eps, float* __restrict__ pre) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    const int k        = streams * hidden;
    const float4* row4 = reinterpret_cast<const float4*>(h + std::int64_t(t) * k);
    float sq           = 0.0F;
    for (int i = threadIdx.x; i < (k >> 2); i += blockDim.x) {
        const float4 v = row4[i];
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(k) + rms_eps);
    if (threadIdx.x < streams) {
        const int s          = threadIdx.x;
        const float mv       = mixes[std::int64_t(t) * streams + s] * inv_rms;
        pre[t * streams + s] = sigmoid_f(mv * scale[0] + base[s]) + hc_eps;
    }
}

template <bool Guard>
__global__ void ihc_pre_norm_kernel(const float* __restrict__ h, const float* __restrict__ pre,
                                    const float* __restrict__ w, int tokens, int streams,
                                    int hidden, float rms_eps, __nv_bfloat16* __restrict__ out,
                                    float* __restrict__ out_f32, float* __restrict__ guard_scale) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    float pr[4];
    for (int s = 0; s < streams; ++s) { pr[s] = pre[t * streams + s]; }
    const float* ht = h + std::int64_t(t) * streams * hidden;
    float sq        = 0.0F;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float y = 0.0F;
        for (int s = 0; s < streams; ++s) { y += pr[s] * ht[std::int64_t(s) * hidden + i]; }
        sq += y * y;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(hidden) + rms_eps);
    float max_sum       = 0.0F;
    for (int base = (threadIdx.x / 8) * 32; base < hidden; base += (blockDim.x / 8) * 32) {
        const int sub = (threadIdx.x & 7) * 4;
        float gsum    = 0.0F;
        for (int j = 0; j < 4; ++j) {
            const int i = base + sub + j;
            float y     = 0.0F;
            for (int s = 0; s < streams; ++s) { y += pr[s] * ht[std::int64_t(s) * hidden + i]; }
            const float val = y * inv_rms * w[i];
            if (out_f32 != nullptr) { out_f32[std::int64_t(t) * hidden + i] = val; }
            const __nv_bfloat16 b = __float2bfloat16(val);
            if (!Guard) {
                if (out != nullptr) { out[std::int64_t(t) * hidden + i] = b; }
            } else {
                out[std::int64_t(t) * hidden + i] = b;
                gsum += __bfloat162float(b);
            }
        }
        if constexpr (Guard) {
            gsum += __shfl_xor_sync(0xffffffffU, gsum, 1);
            gsum += __shfl_xor_sync(0xffffffffU, gsum, 2);
            gsum += __shfl_xor_sync(0xffffffffU, gsum, 4);
            max_sum = fmaxf(max_sum, fabsf(gsum));
        }
    }
    if constexpr (Guard) {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        max_sum        = warp_max(max_sum);
        if (lane == 0) { smem[warp] = max_sum; }
        __syncthreads();
        const int warps = (blockDim.x + 31) >> 5;
        if (warp == 0) {
            float m = lane < warps ? smem[lane] : 0.0F;
            m       = warp_max(m);
            if (lane == 0) { smem[0] = m; }
        }
        __syncthreads();
        const int k = f16_sum_exponent(smem[0]);
        if (threadIdx.x == 0) { guard_scale[t] = ldexpf(1.0F, k); }
        if (k > 0) {
            const float inv = ldexpf(1.0F, -k);
            __nv_bfloat16* row = out + std::int64_t(t) * hidden;
            for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
                row[i] = __float2bfloat16(__bfloat162float(row[i]) * inv);
            }
        }
    }
}

__global__ void ihc_post_kernel(float* __restrict__ h, const float* __restrict__ y,
                                const float* __restrict__ post, int tokens, int streams,
                                int hidden) {
    const std::int64_t idx   = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = std::int64_t(tokens) * hidden;
    if (idx >= total) { return; }
    const int t    = int(idx / hidden);
    const int i    = int(idx % hidden);
    const float yv = y[idx];
    for (int s = 0; s < streams; ++s) {
        h[(std::int64_t(t) * streams + s) * hidden + i] += post[t * streams + s] * yv;
    }
}

__global__ void rms_rows_kernel(const float* __restrict__ x, std::int64_t x_stride, int n,
                                int tokens, const float* __restrict__ w, float eps,
                                __nv_bfloat16* __restrict__ out, float* __restrict__ out_f32) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    const float* row = x + std::int64_t(t) * x_stride;
    float sq         = 0.0F;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i];
        sq += v * v;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i] * inv_rms * w[i];
        if (out != nullptr) { out[std::int64_t(t) * n + i] = __float2bfloat16(v); }
        if (out_f32 != nullptr) { out_f32[std::int64_t(t) * n + i] = v; }
    }
}

__global__ void rotate_heads_f32_kernel(float* __restrict__ x, int tokens, int heads, int dim,
                                        int rope_dim, const std::int32_t* __restrict__ positions,
                                        const float* __restrict__ freq) {
    const int pairs       = rope_dim >> 1;
    const std::int64_t id = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t n  = std::int64_t(tokens) * heads * pairs;
    if (id >= n) { return; }
    const int p   = int(id % pairs);
    const int th  = int(id / pairs);
    const int t   = th / heads;
    const int off = dim - rope_dim + 2 * p;
    float* ptr    = x + std::int64_t(th) * dim + off;
    float s, c;
    ninfer::ops::rope_sincos(float(positions[t]), freq[p], &s, &c);
    const float x0 = ptr[0];
    const float x1 = ptr[1];
    ptr[0]         = x0 * c - x1 * s;
    ptr[1]         = x0 * s + x1 * c;
}

__global__ void split_rotate_q_kernel(const float* __restrict__ q, int tokens, int heads,
                                      int qk_nope, int qk_rope,
                                      const std::int32_t* __restrict__ positions,
                                      const float* __restrict__ freq,
                                      __nv_bfloat16* __restrict__ q_nope_bf16,
                                      float* __restrict__ q_pe_out) {
    const int th = blockIdx.x;
    if (th >= tokens * heads) { return; }
    const int t          = th / heads;
    const int qk_dim     = qk_nope + qk_rope;
    const float* src     = q + std::int64_t(th) * qk_dim;
    __nv_bfloat16* dst_n = q_nope_bf16 + std::int64_t(th) * qk_nope;
    for (int i = threadIdx.x; i < qk_nope; i += blockDim.x) {
        dst_n[i] = __float2bfloat16(src[i]);
    }
    const int pairs = qk_rope >> 1;
    float* dst_p    = q_pe_out + std::int64_t(th) * qk_rope;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        float s, c;
        ninfer::ops::rope_sincos(float(positions[t]), freq[p], &s, &c);
        const float x0   = src[qk_nope + 2 * p];
        const float x1   = src[qk_nope + 2 * p + 1];
        dst_p[2 * p]     = x0 * c - x1 * s;
        dst_p[2 * p + 1] = x0 * s + x1 * c;
    }
}

__global__ void pack_absorbed_q_kernel(const float* __restrict__ q_abs,
                                       const float* __restrict__ q_pe, int tokens, int heads,
                                       int kv_lora, int qk_rope, __half* __restrict__ out_q) {
    const int th = blockIdx.x;
    if (th >= tokens * heads) { return; }
    const int total  = kv_lora + qk_rope;
    const float* a   = q_abs + std::int64_t(th) * kv_lora;
    const float* pe  = q_pe + std::int64_t(th) * qk_rope;
    __half* dst      = out_q + std::int64_t(th) * total;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        dst[i] = __float2half(i < kv_lora ? a[i] : pe[i - kv_lora]);
    }
}

__global__ void mla_kv_post_kernel(MlaKvPostArgs a) {
    const int t = blockIdx.x;
    if (t >= a.tokens) { return; }
    const int lat_dim  = a.kv_lora + a.qk_rope;
    const float* src   = a.kv_pe + std::int64_t(t) * lat_dim;
    float sq           = 0.0F;
    for (int i = threadIdx.x; i < a.kv_lora; i += blockDim.x) {
        const float v = src[i];
        sq += v * v;
    }
    __shared__ float smem[8];
    const float inv_rms = rsqrtf(block_sum(sq, smem) / float(a.kv_lora) + a.rms_eps);
    const int seq       = a.sequences ? a.sequences[t] : a.sequence;
    const int pos       = a.positions[t];
    const int raw_slot  = a.slots ? a.slots[t] : pos;
    const int slot      = a.ring > 0 ? (raw_slot % a.ring) : raw_slot;
    __half* dst         = a.cache + std::int64_t(seq) * a.seq_stride + std::int64_t(slot) * lat_dim;
    for (int i = threadIdx.x; i < a.kv_lora; i += blockDim.x) {
        dst[i] = __float2half(src[i] * inv_rms * a.kv_norm[i]);
    }
    const int pairs = a.qk_rope >> 1;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        float s, c;
        ninfer::ops::rope_sincos(float(pos), a.freq[p], &s, &c);
        const float x0           = src[a.kv_lora + 2 * p];
        const float x1           = src[a.kv_lora + 2 * p + 1];
        dst[a.kv_lora + 2 * p]     = __float2half(x0 * c - x1 * s);
        dst[a.kv_lora + 2 * p + 1] = __float2half(x0 * s + x1 * c);
    }
}

// Pool update kernel: runs one block per token that completes a pool (pos % kpool == kpool - 1),
// reading earlier pool members from the current call when they precede token `t` in the same
// sequence, otherwise from `tail_iv` / `tail_ig`. A second tiny pass persists the final incomplete
// tail slots for each sequence.
__global__ void indexer_pool_complete_kernel(IndexerPoolArgs a) {
    const int t = blockIdx.x;
    if (t >= a.tokens) { return; }
    const int pos = a.positions[t];
    if ((pos % a.kpool) != a.kpool - 1) { return; }
    const int seq        = a.sequences ? a.sequences[t] : a.sequence;
    const int pool_idx   = pos / a.kpool;
    const int pool_start = pool_idx * a.kpool;
    const int d          = a.index_dim;
    const float* seq_tiv = a.tail_iv + std::int64_t(seq) * a.tail_seq_stride;
    const float* seq_tig = a.tail_ig + std::int64_t(seq) * a.tail_seq_stride;

    extern __shared__ float sh[];
    float* pooled = sh; // [d]
    float* rsmem  = sh + d;

    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float lg[8];
        float vv[8];
        float mx = -1e30F;
        for (int m = 0; m < a.kpool; ++m) {
            const int back = (a.kpool - 1) - m;
            const int src_t = t - back;
            const bool in_call = src_t >= 0 &&
                                 (a.sequences == nullptr || a.sequences[src_t] == seq) &&
                                 a.positions[src_t] == pool_start + m;
            const int tail_slot = (pool_start + m) % a.tail_ring;
            const float gv = in_call ? a.ig[std::int64_t(src_t) * d + c]
                                     : seq_tig[std::int64_t(tail_slot) * d + c];
            const float val = in_call ? a.iv[std::int64_t(src_t) * d + c]
                                      : seq_tiv[std::int64_t(tail_slot) * d + c];
            lg[m] = gv + a.comp_ape[m * d + c];
            vv[m] = val;
            mx    = fmaxf(mx, lg[m]);
        }
        float sum = 0.0F;
        for (int m = 0; m < a.kpool; ++m) {
            lg[m] = expf(lg[m] - mx);
            sum += lg[m];
        }
        float acc = 0.0F;
        for (int m = 0; m < a.kpool; ++m) { acc += (lg[m] / sum) * vv[m]; }
        pooled[c] = acc;
    }
    __syncthreads();
    float sq = 0.0F;
    for (int c = threadIdx.x; c < d; c += blockDim.x) { sq += pooled[c] * pooled[c]; }
    const float inv_rms = rsqrtf(block_sum(sq, rsmem) / float(d) + a.rms_eps);
    for (int c = threadIdx.x; c < d; c += blockDim.x) { pooled[c] = pooled[c] * inv_rms * a.comp_norm[c]; }
    __syncthreads();

    __half* dst   = a.pool_cache + std::int64_t(seq) * a.pool_seq_stride + std::int64_t(pool_idx) * d;
    const int n_nope = d - a.rope_dim;
    for (int c = threadIdx.x; c < n_nope; c += blockDim.x) { dst[c] = __float2half(pooled[c]); }
    const int pairs = a.rope_dim >> 1;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        float s, c;
        ninfer::ops::rope_sincos(float(pool_start), a.freq[p], &s, &c);
        const float x0           = pooled[n_nope + 2 * p];
        const float x1           = pooled[n_nope + 2 * p + 1];
        dst[n_nope + 2 * p]     = __float2half(x0 * c - x1 * s);
        dst[n_nope + 2 * p + 1] = __float2half(x0 * s + x1 * c);
    }
}

__global__ void indexer_tail_store_kernel(IndexerPoolArgs a) {
    // Store every non-completing token into tail_ring (ring >= 32 prevents speculative verify from
    // clobbering slots needed by accepted prefixes on partial acceptance).
    const int t = blockIdx.x;
    if (t >= a.tokens) { return; }
    const int pos = a.positions[t];
    if (pos % a.kpool == a.kpool - 1) { return; }
    const int slot = pos % a.tail_ring;
    const int seq  = a.sequences ? a.sequences[t] : a.sequence;
    if (t + a.tail_ring < a.tokens &&
        (a.sequences == nullptr || a.sequences[t + a.tail_ring] == seq)) {
        return;
    }
    const int d    = a.index_dim;
    float* dst_iv  = a.tail_iv + std::int64_t(seq) * a.tail_seq_stride + std::int64_t(slot) * d;
    float* dst_ig  = a.tail_ig + std::int64_t(seq) * a.tail_seq_stride + std::int64_t(slot) * d;
    const float* si = a.iv + std::int64_t(t) * d;
    const float* sg = a.ig + std::int64_t(t) * d;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        dst_iv[c] = si[c];
        dst_ig[c] = sg[c];
    }
}

__global__ void indexer_scores_kernel(IndexerScoreArgs a) {
    const int t     = blockIdx.y;
    const int pos   = a.positions[t];
    const int group = pos / a.kpool;
    const int g     = blockIdx.x * blockDim.y + threadIdx.y;
    if (t >= a.tokens || g >= group) { return; }
    const int seq         = a.sequences ? a.sequences[t] : a.sequence;
    const __half* pk      = a.pool_cache + std::int64_t(seq) * a.pool_seq_stride +
                            std::int64_t(g) * a.index_dim;
    const float* qt       = a.iq + std::int64_t(t) * a.index_heads * a.index_dim;
    const float* wt       = a.weights + std::int64_t(t) * a.index_heads;
    const int lane        = threadIdx.x; // 0..31
    float kreg[4];
    for (int i = 0; i < 4; ++i) {
        const int c = lane + i * 32;
        kreg[i]     = c < a.index_dim ? __half2float(pk[c]) : 0.0F;
    }
    float total = 0.0F;
    for (int h = 0; h < a.index_heads; ++h) {
        const float* qh = qt + h * a.index_dim;
        float dot       = 0.0F;
        for (int i = 0; i < 4; ++i) {
            const int c = lane + i * 32;
            if (c < a.index_dim) { dot += qh[c] * kreg[i]; }
        }
        dot = warp_sum(dot);
        if (lane == 0) { total += fmaxf(dot, 0.0F) * wt[h]; }
    }
    if (lane == 0) { a.scores[std::int64_t(t) * a.width + g] = total * a.weight_scale; }
}

// Single-block per token top-k pool selector using bit-accurate FP32 radix threshold on IEEE-754
// order-preserving uint32 keys, then expanding selected pools + tail into sorted positions.
__device__ __forceinline__ std::uint32_t float_to_ordered_u32(float f) {
    std::uint32_t u = __float_as_uint(f);
    return (u & 0x80000000U) ? ~u : (u ^ 0x80000000U);
}

__global__ void indexer_select_pools_kernel(const float* __restrict__ scores, int width, int tokens,
                                            const std::int32_t* __restrict__ positions, int kpool,
                                            int top_k, bool select_tail,
                                            std::int32_t* __restrict__ out_pos,
                                            std::int32_t* __restrict__ out_count) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    const int pos        = positions[t];
    const int group      = pos / kpool;
    const int n_top_pool = top_k / kpool - (select_tail ? 1 : 0);
    if (group <= n_top_pool) {
        if (threadIdx.x == 0) { out_count[t] = 0; } // signals dense [0..pos]
        return;
    }
    const float* row = scores + std::int64_t(t) * width;
    __shared__ std::uint32_t s_lo;
    __shared__ int s_cnt;
    if (threadIdx.x == 0) { s_lo = 0U; }
    __syncthreads();
    // 32-step binary search on ordered uint32 to find exact threshold such that count(> thresh) <= n_top_pool <= count(>= thresh).
    for (int bit = 31; bit >= 0; --bit) {
        const std::uint32_t mid = s_lo | (1U << bit);
        int local               = 0;
        for (int g = threadIdx.x; g < group; g += blockDim.x) {
            if (float_to_ordered_u32(row[g]) >= mid) { ++local; }
        }
        if (threadIdx.x == 0) { s_cnt = 0; }
        __syncthreads();
        if (local > 0) { atomicAdd(&s_cnt, local); }
        __syncthreads();
        if (threadIdx.x == 0) {
            if (s_cnt >= n_top_pool) { s_lo = mid; }
        }
        __syncthreads();
    }
    const std::uint32_t thresh = s_lo;
    // Count strictly greater elements to know how many equal-to-thresh ties (lowest g first) to take.
    if (threadIdx.x == 0) { s_cnt = 0; }
    __syncthreads();
    int gt = 0;
    for (int g = threadIdx.x; g < group; g += blockDim.x) {
        if (float_to_ordered_u32(row[g]) > thresh) { ++gt; }
    }
    if (gt > 0) { atomicAdd(&s_cnt, gt); }
    __syncthreads();
    const int need_eq = n_top_pool - s_cnt;
    // Single-warp scan in ascending g order to write sorted positions directly.
    if (threadIdx.x == 0) {
        std::int32_t* dst = out_pos + std::int64_t(t) * top_k;
        int written       = 0;
        int eq_taken      = 0;
        for (int g = 0; g < group; ++g) {
            const std::uint32_t key = float_to_ordered_u32(row[g]);
            if (key > thresh || (key == thresh && eq_taken < need_eq)) {
                if (key == thresh) { ++eq_taken; }
                for (int m = 0; m < kpool; ++m) { dst[written++] = g * kpool + m; }
            }
        }
        if (select_tail) {
            for (int p = group * kpool; p <= pos; ++p) { dst[written++] = p; }
        }
        out_count[t] = written;
    }
}

// Unified absorbed MLA attention kernel: 1 block per (token, head, split), 128 threads (4 warps).
// Each thread holds 4 elements of V (512 / 128 = 4) and 5 elements of Q (576 = 128 * 4 + 64).
__global__ void mla_attention_split_kernel(MlaAttentionArgs a) {
    const int th    = blockIdx.x;
    const int split = blockIdx.y;
    const int t     = th / a.heads;
    const int h     = th % a.heads;
    if (t >= a.tokens) { return; }

    const int seq     = a.sequences ? a.sequences[t] : a.sequence;
    const int pos     = a.positions[t];
    const int lat_dim = a.kv_lora + a.qk_rope;
    const bool swa    = a.window_size > 0;
    const int vis_n   = swa ? min(pos + 1, a.window_size)
                            : (a.vis_count != nullptr && a.vis_count[t] > 0 ? a.vis_count[t]
                                                                             : (pos + 1));
    const int lo      = swa ? max(0, pos - a.window_size + 1) : 0;
    const bool indexed = !swa && a.vis_count != nullptr && a.vis_count[t] > 0;
    const std::int32_t* vpos = indexed ? (a.vis_pos + std::int64_t(t) * a.top_k) : nullptr;

    const int begin = (vis_n * split) / a.splits;
    const int end   = (vis_n * (split + 1)) / a.splits;

    const __half* qh = a.q + std::int64_t(th) * lat_dim;
    const __half* kc = a.cache + std::int64_t(seq) * a.cache_seq_stride;

    // Load Q into registers: each of 128 threads handles 4 dims of kv_lora + optional rope dim.
    const int tid = threadIdx.x;
    float qv[4];
    float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * 128;
        qv[i]       = c < a.kv_lora ? __half2float(qh[c]) : 0.0F;
    }
    const float q_rope = tid < a.qk_rope ? __half2float(qh[a.kv_lora + tid]) : 0.0F;

    float m_val = -1e30F;
    float l_val = 0.0F;
    __shared__ float smem[8];

    for (int idx = begin; idx < end; ++idx) {
        const int kp      = indexed ? vpos[idx] : (lo + idx);
        const int slot    = a.ring > 0 ? (kp % a.ring) : kp;
        const __half* row = kc + std::int64_t(slot) * lat_dim;
        float dot         = 0.0F;
        float vr[4];
        for (int i = 0; i < 4; ++i) {
            const int c = tid + i * 128;
            const float kv = c < a.kv_lora ? __half2float(row[c]) : 0.0F;
            vr[i]          = kv;
            dot += qv[i] * kv;
        }
        if (tid < a.qk_rope) { dot += q_rope * __half2float(row[a.kv_lora + tid]); }
        const float score = block_sum(dot, smem) * a.scale;
        const float m_new = fmaxf(m_val, score);
        const float alpha = expf(m_val - m_new);
        const float w     = expf(score - m_new);
        l_val             = l_val * alpha + w;
        for (int i = 0; i < 4; ++i) { acc[i] = acc[i] * alpha + w * vr[i]; }
        m_val = m_new;
    }

    if (a.splits == 1) {
        const float sink  = a.sinks[h];
        const float m_fin = fmaxf(m_val, sink);
        const float s_old = expf(m_val - m_fin);
        const float denom = l_val * s_old + expf(sink - m_fin);
        const float inv   = s_old / denom;
        __nv_bfloat16* o  = a.out + std::int64_t(th) * a.kv_lora;
        for (int i = 0; i < 4; ++i) {
            const int c = tid + i * 128;
            if (c < a.kv_lora) { o[c] = __float2bfloat16(acc[i] * inv); }
        }
    } else {
        const std::size_t stride = std::size_t(a.kv_lora) + 2;
        float* dst = a.partial + (std::size_t(th) * a.splits + split) * stride;
        if (tid == 0) {
            dst[0] = m_val;
            dst[1] = l_val;
        }
        for (int i = 0; i < 4; ++i) {
            const int c = tid + i * 128;
            if (c < a.kv_lora) { dst[2 + c] = acc[i]; }
        }
    }
}

__global__ void mla_attention_reduce_kernel(MlaAttentionArgs a) {
    const int th = blockIdx.x;
    if (th >= a.tokens * a.heads) { return; }
    const int h              = th % a.heads;
    const std::size_t stride = std::size_t(a.kv_lora) + 2;
    const float* base        = a.partial + std::size_t(th) * a.splits * stride;
    float m_max              = a.sinks[h];
    for (int s = 0; s < a.splits; ++s) { m_max = fmaxf(m_max, base[s * stride]); }
    float denom = expf(a.sinks[h] - m_max);
    for (int s = 0; s < a.splits; ++s) {
        const float ms = base[s * stride];
        const float ls = base[s * stride + 1];
        if (ls > 0.0F) { denom += ls * expf(ms - m_max); }
    }
    __nv_bfloat16* o = a.out + std::int64_t(th) * a.kv_lora;
    for (int c = threadIdx.x; c < a.kv_lora; c += blockDim.x) {
        float sum = 0.0F;
        for (int s = 0; s < a.splits; ++s) {
            const float ms = base[s * stride];
            const float ls = base[s * stride + 1];
            if (ls > 0.0F) { sum += base[s * stride + 2 + c] * expf(ms - m_max); }
        }
        o[c] = __float2bfloat16(sum / denom);
    }
}

__global__ void mla_gate_mul_kernel(const float* __restrict__ attn, const float* __restrict__ gate,
                                    std::int64_t total, __nv_bfloat16* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) { out[i] = __float2bfloat16(attn[i] * sigmoid_f(gate[i])); }
}

__device__ __constant__ std::int8_t kIq4NlTable[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ float decode_engram_elem(QType fmt, const std::uint8_t* row, int elem) {
    const int blk = elem >> 5;
    const int sub = elem & 31;
    if (fmt == QType::GGUF_Q4_0) {
        const std::uint8_t* p = row + blk * 18;
        __half d_h;
        memcpy(&d_h, p, 2);
        const float d   = __half2float(d_h);
        const int byte  = p[2 + (sub & 15)];
        const int nib   = (sub < 16) ? (byte & 0x0F) : (byte >> 4);
        return float(nib - 8) * d;
    }
    if (fmt == QType::GGUF_IQ4_NL) {
        const std::uint8_t* p = row + blk * 18;
        __half d_h;
        memcpy(&d_h, p, 2);
        const float d   = __half2float(d_h);
        const int byte  = p[2 + (sub & 15)];
        const int nib   = (sub < 16) ? (byte & 0x0F) : (byte >> 4);
        return float(kIq4NlTable[nib]) * d;
    }
    // GGUF_Q8_0
    const std::uint8_t* p = row + blk * 34;
    __half d_h;
    memcpy(&d_h, p, 2);
    const float d         = __half2float(d_h);
    const std::int8_t q   = static_cast<std::int8_t>(p[2 + sub]);
    return float(q) * d;
}

__global__ void engram_decode_norm_kernel(QType fmt, const std::uint8_t* __restrict__ raw_rows,
                                          int row_bytes, int tokens, int n_cols, int head_dim,
                                          const float* __restrict__ lookup_norm,
                                          const std::uint8_t* __restrict__ valid,
                                          __nv_bfloat16* __restrict__ out) {
    const int tc = blockIdx.x;
    if (tc >= tokens * n_cols) { return; }
    const int t    = tc / n_cols;
    const int col  = tc % n_cols;
    const bool ok  = valid == nullptr || valid[t] != 0;
    const std::uint8_t* rptr = raw_rows + std::int64_t(tc) * row_bytes;
    __nv_bfloat16* dst       = out + std::int64_t(tc) * head_dim;
    if (!ok) {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) { dst[i] = __float2bfloat16(0.0F); }
        return;
    }
    extern __shared__ float sh[];
    float* vals  = sh;
    float* rsmem = sh + head_dim;
    float sq     = 0.0F;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float v = decode_engram_elem(fmt, rptr, i);
        vals[i]       = v;
        sq += v * v;
    }
    const float inv_rms = rsqrtf(block_sum(sq, rsmem) / float(head_dim) + kEngramEps);
    const float* ln     = lookup_norm + std::int64_t(col) * head_dim;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        dst[i] = __float2bfloat16(vals[i] * inv_rms * ln[i]);
    }
}

__global__ void engram_apply_kernel(EngramApplyArgs a) {
    const int t = blockIdx.x;
    if (t >= a.tokens) { return; }
    if (a.valid != nullptr && a.valid[t] == 0) { return; }
    const int S   = a.streams;
    const int H   = a.hidden;
    float* ht     = a.h + std::int64_t(t) * S * H;
    const float* kvt = a.kv + std::int64_t(t) * (S + 1) * H;
    const float* val_in = kvt + std::int64_t(S) * H;
    const float* val_b  = a.kv_b + std::int64_t(S) * H;
    __shared__ float smem[8];

    // RMS of value + bias
    float vsq = 0.0F;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = val_in[i] + val_b[i];
        vsq += v * v;
    }
    const float v_inv_rms = rsqrtf(block_sum(vsq, smem) / float(H) + kEngramEps);
    const float inv_sqrt_h = rsqrtf(float(H));

    for (int s = 0; s < S; ++s) {
        float* hs        = ht + std::int64_t(s) * H;
        const float* ks  = kvt + std::int64_t(s) * H;
        const float* kb  = a.kv_b + std::int64_t(s) * H;
        const float* gw  = a.gate_w + std::int64_t(s) * H;
        const float* hcs = a.hc_scale + std::int64_t(s) * H;
        float hsq = 0.0F, ksq = 0.0F, dot = 0.0F;
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            const float hv = hs[i];
            const float kv = ks[i] + kb[i];
            hsq += hv * hv;
            ksq += kv * kv;
            dot += hv * kv * gw[i];
        }
        const float h_inv = rsqrtf(block_sum(hsq, smem) / float(H) + kEngramEps);
        const float k_inv = rsqrtf(block_sum(ksq, smem) / float(H) + kEngramEps);
        const float d_val = block_sum(dot, smem) * h_inv * k_inv * inv_sqrt_h;
        const float mag   = sqrtf(fmaxf(fabsf(d_val), 1e-6F));
        const float g     = sigmoid_f(d_val < 0.0F ? -mag : mag);
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            const float sig = (val_in[i] + val_b[i]) * v_inv_rms * a.pre_gamma[i];
            hs[i] += sig * (g + hcs[i]);
        }
    }
}

__global__ void route_sigmoid_bias_kernel(const float* __restrict__ logits,
                                          const float* __restrict__ bias, int tokens, int experts,
                                          int top_k, float scale, std::int32_t* __restrict__ ids,
                                          float* __restrict__ weights, ExpertRouteBias held) {
    const int t = blockIdx.x;
    if (t >= tokens) { return; }
    extern __shared__ float s_scores[];
    float* s_biased = s_scores + experts;
    const float* lg = logits + std::int64_t(t) * experts;
    for (int e = threadIdx.x; e < experts; e += blockDim.x) {
        const float sc = sigmoid_f(lg[e]);
        const float b  = sc + (bias != nullptr ? bias[e] : 0.0F) + expert_route_bonus(held, e);
        s_scores[e] = sc;
        s_biased[e] = b;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0F;
        for (int k = 0; k < top_k; ++k) {
            int best    = -1;
            float bestv = -1e30F;
            for (int e = 0; e < experts; ++e) {
                if (s_biased[e] > bestv) {
                    bestv = s_biased[e];
                    best  = e;
                }
            }
            s_biased[best]               = -1e30F;
            ids[t * top_k + k]           = best;
            const float w                = s_scores[best];
            weights[t * top_k + k]       = w;
            sum += w;
        }
        const float inv = scale / fmaxf(sum, 1e-20F);
        for (int k = 0; k < top_k; ++k) { weights[t * top_k + k] *= inv; }
    }
}

__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              std::int64_t total, __nv_bfloat16* __restrict__ out) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) { out[i] = __float2bfloat16(silu_f(gate[i]) * up[i]); }
}

__global__ void clamped_swiglu_kernel(const float* __restrict__ x, std::int64_t x_stride, int rows,
                                      int width, float limit, const float* __restrict__ scale,
                                      int per_token, __nv_bfloat16* __restrict__ out,
                                      std::int64_t out_stride) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || i >= width) { return; }
    const float sc = scale != nullptr ? scale[r / per_token] : 1.0F;
    const float* p = x + std::int64_t(r) * x_stride;
    const float g  = fminf(p[i] * sc, limit);
    const float u  = fminf(fmaxf(p[width + i] * sc, -limit), limit);
    // silu.h's SiLU, which the CPU's share of the decode misses computes bit for bit
    // (gguf_cpu_clamped_swiglu_bf16 without BF16 inputs).
    out[std::int64_t(r) * out_stride + i] = __float2bfloat16(ops::portable_silu(g) * u);
}

__global__ void moe_combine_replace_kernel(float* __restrict__ y, int tokens, int width,
                                           const float* __restrict__ rows,
                                           const float* __restrict__ weights, int top_k,
                                           const unsigned long long* __restrict__ fixed) {
    const std::int64_t idx   = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = std::int64_t(tokens) * width;
    if (idx >= total) { return; }
    if (fixed != nullptr) {
        y[idx] = static_cast<float>(static_cast<double>(static_cast<long long>(fixed[idx])) *
                                    (1.0 / 4294967296.0));
        return;
    }
    const int t = int(idx / width);
    const int i = int(idx % width);
    float acc   = 0.0F;
    for (int k = 0; k < top_k; ++k) {
        acc += weights[t * top_k + k] * rows[std::int64_t(t * top_k + k) * width + i];
    }
    y[idx] = acc;
}

__global__ void add_fixed_kernel(unsigned long long* __restrict__ sums,
                                 const unsigned long long* __restrict__ products,
                                 const std::int32_t* __restrict__ flag, std::int64_t n) {
    if (*flag == 0) { return; }
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { sums[i] += products[i]; }
}

__global__ void add_f32_kernel(float* __restrict__ dst, const float* __restrict__ src,
                               std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { dst[i] += src[i]; }
}

__global__ void guard_columns_kernel(__nv_bfloat16* __restrict__ x, int rows, int columns,
                                     float* __restrict__ scale) {
    const int c = blockIdx.x;
    if (c >= columns) { return; }
    __nv_bfloat16* col = x + std::int64_t(c) * rows;
    float max_sum      = 0.0F;
    for (int base = (threadIdx.x / 8) * 32; base < rows; base += (blockDim.x / 8) * 32) {
        const int sub = (threadIdx.x & 7) * 4;
        float s       = 0.0F;
        for (int j = 0; j < 4; ++j) { s += __bfloat162float(col[base + sub + j]); }
        s += __shfl_xor_sync(0xffffffffU, s, 1);
        s += __shfl_xor_sync(0xffffffffU, s, 2);
        s += __shfl_xor_sync(0xffffffffU, s, 4);
        max_sum = fmaxf(max_sum, fabsf(s));
    }
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    max_sum        = warp_max(max_sum);
    if (lane == 0) { smem[warp] = max_sum; }
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        float m = lane < warps ? smem[lane] : 0.0F;
        m       = warp_max(m);
        if (lane == 0) { smem[0] = m; }
    }
    __syncthreads();
    const int k = f16_sum_exponent(smem[0]);
    if (threadIdx.x == 0) { scale[c] = ldexpf(1.0F, k); }
    if (k > 0) {
        const float inv = ldexpf(1.0F, -k);
        for (int i = threadIdx.x; i < rows; i += blockDim.x) {
            col[i] = __float2bfloat16(__bfloat162float(col[i]) * inv);
        }
    }
}

__global__ void unscale_columns_kernel(float* __restrict__ out, std::int64_t stride, int rows,
                                       int columns, const float* __restrict__ scale) {
    const int c = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= columns || r >= rows) { return; }
    const float sc = scale[c];
    if (sc != 1.0F) { out[std::int64_t(c) * stride + r] *= sc; }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out,
                                   std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = __float2bfloat16(in[i]); }
}

} // namespace

void gemm_f32(int m, int n, int k, const float* w, const float* x, float* out,
              cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    if (n <= kGemvRows) {
        gemv_f32_kernel<<<m, 256, 0, stream>>>(m, n, k, w, x, out);
        NINFER_CUDA_CHECK(cudaGetLastError());
        return;
    }
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasSgemm(cublas_handle(stream), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w, k, x, k,
                    &beta, out, m) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hy4_flash: cublasSgemm failed");
    }
}

void gemm_bf16_f32(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x, float* out,
                   cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasGemmEx(cublas_handle(stream), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w,
                     CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta, out, CUDA_R_32F, m,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hy4_flash: cublasGemmEx (bf16->f32) failed");
    }
}

void gemm_bf16_bf16(int m, int n, int k, const __nv_bfloat16* w, const __nv_bfloat16* x,
                    __nv_bfloat16* out, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) { return; }
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasGemmEx(cublas_handle(stream), CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w,
                     CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta, out, CUDA_R_16BF, m,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hy4_flash: cublasGemmEx (bf16->bf16) failed");
    }
}

void batched_head_gemm_bf16_f32(int tokens, int heads, int n, int k, const __nv_bfloat16* a,
                                int a_head_stride, int a_token_stride, const __nv_bfloat16* b,
                                float* out, int out_head_stride, int out_token_stride,
                                cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0) { return; }
    // Column-major view: B_h is [k, n] (stored row-major [n, k] => OP_T, lda=k),
    // A_h is [k, tokens] (lda=a_token_stride, strideA=a_head_stride),
    // C_h is [n, tokens] (ldc=out_token_stride, strideC=out_head_stride).
    const float alpha = 1.0F, beta = 0.0F;
    if (cublasGemmStridedBatchedEx(
            cublas_handle(stream), CUBLAS_OP_T, CUBLAS_OP_N, n, tokens, k, &alpha, b, CUDA_R_16BF,
            k, std::int64_t(n) * k, a, CUDA_R_16BF, a_token_stride, a_head_stride, &beta, out,
            CUDA_R_32F, out_token_stride, out_head_stride, heads, CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hy4_flash: cublasGemmStridedBatchedEx failed");
    }
}

void gather_bf16_to_f32(const __nv_bfloat16* table, const std::int32_t* tokens, int count,
                        int hidden, std::int64_t dst_stride, float* dst, cudaStream_t stream) {
    if (count <= 0) { return; }
    gather_bf16_to_f32_kernel<<<count, 256, 0, stream>>>(table, tokens, count, hidden, dst_stride,
                                                         dst);
    check_cuda(cudaGetLastError(), "gather_bf16_to_f32");
}

void expand_streams(float* h, int tokens, int streams, int hidden, cudaStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * hidden;
    expand_streams_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(h, tokens, streams, hidden);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

std::size_t ihc_mix_scratch_floats(int tokens, int streams) {
    return std::size_t(tokens) * (2 * streams + 1) * kIhcSplitK;
}

void ihc_mix_split(const IhcMixArgs& args, cudaStream_t stream) {
    const int m = 2 * args.streams;
    const int k = args.streams * args.hidden;
    if (args.tokens <= kGemvRows) {
        dim3 grid(m, kIhcSplitK);
        ihc_mix_splitk_kernel<<<grid, 256, 0, stream>>>(m, args.tokens, k, args.fn, args.h,
                                                        args.scratch);
        NINFER_CUDA_CHECK(cudaGetLastError());
        ihc_splitk_reduce_kernel<<<args.tokens, 32, 0, stream>>>(
            args.tokens, args.streams, args.hidden, args.scratch, args.scale, args.base,
            args.rms_eps, args.hc_eps, args.hc_mag, args.pre, args.post);
        NINFER_CUDA_CHECK(cudaGetLastError());
        return;
    }
    gemm_f32(m, args.tokens, k, args.fn, args.h, args.scratch, stream);
    ihc_split_wide_kernel<<<args.tokens, 256, 0, stream>>>(
        args.h, args.scratch, args.tokens, args.streams, args.hidden, args.scale, args.base,
        args.rms_eps, args.hc_eps, args.hc_mag, args.pre, args.post);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void ihc_head_norm(const float* h, const float* fn, const float* scale, const float* base,
                   const float* output_norm, float* scratch, int tokens, int streams, int hidden,
                   float rms_eps, float hc_eps, __nv_bfloat16* out, float* out_f32,
                   cudaStream_t stream) {
    float* mixes = scratch;
    float* pre   = scratch + std::size_t(tokens) * streams;
    gemm_f32(streams, tokens, streams * hidden, fn, h, mixes, stream);
    ihc_head_pre_kernel<<<tokens, 256, 0, stream>>>(h, mixes, tokens, streams, hidden, scale, base,
                                                    rms_eps, hc_eps, pre);
    NINFER_CUDA_CHECK(cudaGetLastError());
    ihc_pre_norm(h, pre, output_norm, tokens, streams, hidden, rms_eps, out, out_f32, stream);
}

void ihc_pre_norm(const float* h, const float* pre, const float* w, int tokens, int streams,
                  int hidden, float rms_eps, __nv_bfloat16* out, float* out_f32,
                  cudaStream_t stream, float* guard_scale) {
    if (guard_scale != nullptr) {
        ihc_pre_norm_kernel<true><<<tokens, 256, 0, stream>>>(
            h, pre, w, tokens, streams, hidden, rms_eps, out, out_f32, guard_scale);
    } else {
        ihc_pre_norm_kernel<false><<<tokens, 256, 0, stream>>>(
            h, pre, w, tokens, streams, hidden, rms_eps, out, out_f32, nullptr);
    }
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void ihc_post(float* h, const float* y, const float* post, int tokens, int streams, int hidden,
              cudaStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * hidden;
    ihc_post_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(h, y, post, tokens, streams,
                                                                  hidden);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void rms_rows(const float* x, std::int64_t x_stride, int n, int tokens, const float* w, float eps,
              __nv_bfloat16* out, float* out_f32, cudaStream_t stream) {
    rms_rows_kernel<<<tokens, 256, 0, stream>>>(x, x_stride, n, tokens, w, eps, out, out_f32);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void rotate_heads_f32(float* x, int tokens, int heads, int dim, int rope_dim,
                      const std::int32_t* positions, const float* freq, cudaStream_t stream) {
    const std::int64_t n = std::int64_t(tokens) * heads * (rope_dim >> 1);
    rotate_heads_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(
        x, tokens, heads, dim, rope_dim, positions, freq);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void split_rotate_q(const float* q, int tokens, int heads, int qk_nope, int qk_rope,
                    const std::int32_t* positions, const float* freq, __nv_bfloat16* q_nope_bf16,
                    float* q_pe_out, cudaStream_t stream) {
    split_rotate_q_kernel<<<tokens * heads, 256, 0, stream>>>(
        q, tokens, heads, qk_nope, qk_rope, positions, freq, q_nope_bf16, q_pe_out);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void pack_absorbed_q(const float* q_abs, const float* q_pe, int tokens, int heads, int kv_lora,
                     int qk_rope, __half* out_q, cudaStream_t stream) {
    pack_absorbed_q_kernel<<<tokens * heads, 256, 0, stream>>>(
        q_abs, q_pe, tokens, heads, kv_lora, qk_rope, out_q);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void mla_kv_post(const MlaKvPostArgs& args, cudaStream_t stream) {
    mla_kv_post_kernel<<<args.tokens, 256, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void indexer_pool_update(const IndexerPoolArgs& args, cudaStream_t stream) {
    const std::size_t shmem = (std::size_t(args.index_dim) + 8) * sizeof(float);
    indexer_pool_complete_kernel<<<args.tokens, 128, shmem, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
    indexer_tail_store_kernel<<<args.tokens, 128, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void indexer_scores(const IndexerScoreArgs& args, cudaStream_t stream) {
    if (args.width <= 0 || args.tokens <= 0) { return; }
    dim3 block(32, 4);
    dim3 grid((args.width + 3) / 4, args.tokens);
    indexer_scores_kernel<<<grid, block, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void indexer_select_pools(const float* scores, int width, int tokens, const std::int32_t* positions,
                          int kpool, int top_k, bool select_tail, std::int32_t* out_pos,
                          std::int32_t* out_count, cudaStream_t stream) {
    indexer_select_pools_kernel<<<tokens, 256, 0, stream>>>(
        scores, width, tokens, positions, kpool, top_k, select_tail, out_pos, out_count);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

std::size_t mla_attention_workspace_floats(int tokens, int heads, int kv_lora, int splits) {
    return std::size_t(tokens) * heads * splits * (std::size_t(kv_lora) + 2);
}

void mla_attention(const MlaAttentionArgs& args, cudaStream_t stream) {
    const int th = args.tokens * args.heads;
    dim3 grid(th, args.splits);
    mla_attention_split_kernel<<<grid, 128, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
    if (args.splits > 1) {
        mla_attention_reduce_kernel<<<th, 256, 0, stream>>>(args);
        NINFER_CUDA_CHECK(cudaGetLastError());
    }
}

void mla_gate_mul(const float* attn, const float* gate, int tokens, int width, __nv_bfloat16* out,
                  cudaStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * width;
    mla_gate_mul_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(attn, gate, total, out);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void engram_decode_norm(QType format, const std::uint8_t* raw_rows, int row_bytes, int tokens,
                        int n_cols, int head_dim, const float* lookup_norm,
                        const std::uint8_t* valid, __nv_bfloat16* out, cudaStream_t stream) {
    const std::size_t shmem = (std::size_t(head_dim) + 8) * sizeof(float);
    engram_decode_norm_kernel<<<tokens * n_cols, 128, shmem, stream>>>(
        format, raw_rows, row_bytes, tokens, n_cols, head_dim, lookup_norm, valid, out);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void engram_apply(const EngramApplyArgs& args, cudaStream_t stream) {
    engram_apply_kernel<<<args.tokens, 256, 0, stream>>>(args);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void route_sigmoid_bias(const float* logits, const float* bias, int tokens, int experts, int top_k,
                        float scale, std::int32_t* ids, float* weights, cudaStream_t stream,
                        const ExpertRouteBias& held) {
    const std::size_t shmem = std::size_t(experts) * 2 * sizeof(float);
    route_sigmoid_bias_kernel<<<tokens, 256, shmem, stream>>>(
        logits, bias, tokens, experts, top_k, scale, ids, weights, held);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void swiglu(const float* gate, const float* up, int rows, int width, __nv_bfloat16* out,
            cudaStream_t stream) {
    const std::int64_t total = std::int64_t(rows) * width;
    swiglu_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(gate, up, total, out);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void clamped_swiglu(const float* x, std::int64_t x_stride, int rows, int width, float limit,
                    const float* scale, int per_token, __nv_bfloat16* out, std::int64_t out_stride,
                    cudaStream_t stream) {
    dim3 block(256);
    dim3 grid((width + 255) / 256, rows);
    clamped_swiglu_kernel<<<grid, block, 0, stream>>>(
        x, x_stride, rows, width, limit, scale, per_token, out, out_stride);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

struct ClampedMiddle {
    const float* __restrict__ x;
    int width;
    float limit;
    const float* __restrict__ scale;
    int per_token;

    __device__ __forceinline__ float4 operator()(int pair, int i0) const {
        const float sc   = scale != nullptr ? scale[pair / per_token] : 1.0F;
        const float* p   = x + std::int64_t(pair) * (2 * width);
        const float4 g4  = *reinterpret_cast<const float4*>(p + i0);
        const float4 u4  = *reinterpret_cast<const float4*>(p + width + i0);
        const auto one   = [this, sc](float a, float b) {
            const float g = fminf(a * sc, limit);
            const float u = fminf(fmaxf(b * sc, -limit), limit);
            return __bfloat162float(__float2bfloat16(ops::portable_silu(g) * u));
        };
        return make_float4(one(g4.x, u4.x), one(g4.y, u4.y), one(g4.z, u4.z), one(g4.w, u4.w));
    }
};

void clamped_swiglu_matrix(const float* x, int pairs, int width, float limit, const float* scale,
                           int per_token, const ops::gguf::MoeMatrixActivation& plan,
                           const ops::gguf::MoeRouting& routing, void* out, cudaStream_t stream) {
    ops::gguf::quantize_moe_glu_activation(
        plan, routing, pairs, ClampedMiddle{x, width, limit, scale, std::max(per_token, 1)}, out,
        stream);
}

void moe_combine_replace(float* y, int tokens, int width, const float* rows, const float* weights,
                         int top_k, const unsigned long long* fixed, cudaStream_t stream) {
    const std::int64_t total = std::int64_t(tokens) * width;
    moe_combine_replace_kernel<<<int((total + 255) / 256), 256, 0, stream>>>(
        y, tokens, width, rows, weights, top_k, fixed);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void add_fixed(unsigned long long* sums, const void* products, const std::int32_t* flag,
               std::int64_t n, cudaStream_t stream) {
    add_fixed_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(
        sums, static_cast<const unsigned long long*>(products), flag, n);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void add_f32(float* dst, const float* src, std::int64_t n, cudaStream_t stream) {
    add_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void guard_columns(__nv_bfloat16* x, int rows, int columns, float* scale, cudaStream_t stream) {
    guard_columns_kernel<<<columns, 256, 0, stream>>>(x, rows, columns, scale);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void unscale_columns(float* out, std::int64_t out_stride, int out_rows, int columns,
                     const float* scale, cudaStream_t stream) {
    dim3 block(256);
    dim3 grid((out_rows + 255) / 256, columns);
    unscale_columns_kernel<<<grid, block, 0, stream>>>(out, out_stride, out_rows, columns, scale);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream) {
    f32_to_bf16_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(in, out, n);
    NINFER_CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::hy4_flash::kernels
