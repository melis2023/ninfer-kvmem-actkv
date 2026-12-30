// The DSpine2 drafter's private kernels (models/dspine/dspine2_kernels.h): the entry and slot
// initialization of the reference Qwen4DSpine2DraftModel forward, transcribed stage by stage.
#include "models/dspine/dspine2_kernels.h"

#include "ops/kernel/sampling_device.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cub/block/block_radix_sort.cuh>

#include <cstdint>

namespace ninfer::models::dspine::detail {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps   = kThreads / 32;

using Bf16 = __nv_bfloat16;

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float warp_max(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return value;
}

// The block's sum of `value`; `partials` holds one word a warp. Every thread of the block must
// call it, and the result is valid until the next call.
__device__ __forceinline__ float block_sum(float value, float* partials) {
    value          = warp_sum(value);
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    if (lane == 0) { partials[warp] = value; }
    __syncthreads();
    float total = 0.0F;
    for (int w = 0; w < blockDim.x / 32; ++w) { total += partials[w]; }
    __syncthreads();
    return total;
}

__device__ __forceinline__ Bf16 round_bf16(float value) { return __float2bfloat16_rn(value); }

__global__ void __launch_bounds__(kThreads)
    aux5_rmsnorm_kernel(const Bf16* __restrict__ aux, const std::uint8_t* __restrict__ valid,
                        const Bf16* __restrict__ norm, float eps, Bf16* __restrict__ out,
                        int hidden) {
    __shared__ float partials[kWarps];
    const int row = blockIdx.x, tap = blockIdx.y;
    const std::int64_t base = (std::int64_t(row) * 5 + tap) * hidden;
    if (valid[row] == 0) {
        for (int d = threadIdx.x; d < hidden; d += kThreads) { out[base + d] = round_bf16(0.0F); }
        return;
    }
    float squares = 0.0F;
    for (int d = threadIdx.x; d < hidden; d += kThreads) {
        const float x = float(aux[base + d]);
        squares       = fmaf(x, x, squares);
    }
    const float total   = block_sum(squares, partials);
    const float inverse = rsqrtf(total / float(hidden) + eps);
    for (int d = threadIdx.x; d < hidden; d += kThreads) {
        out[base + d] = round_bf16(float(aux[base + d]) * inverse * float(norm[tap * hidden + d]));
    }
}

__global__ void __launch_bounds__(kThreads)
    entry_dual_eh_norm_kernel(const Bf16* __restrict__ token_rows,
                              const Bf16* __restrict__ hidden_rows,
                              const std::uint8_t* __restrict__ valid,
                              const Bf16* __restrict__ mtp_ew, const Bf16* __restrict__ mtp_hw,
                              const Bf16* __restrict__ si_ew, const Bf16* __restrict__ si_hw,
                              float eps, Bf16* __restrict__ mtp_cat, Bf16* __restrict__ si_cat,
                              float* __restrict__ anc_rms, int hidden) {
    __shared__ float partials[kWarps];
    const int row = blockIdx.x;
    const Bf16* e = token_rows + std::int64_t(row) * hidden;
    const Bf16* h = hidden_rows + std::int64_t(row) * hidden;
    Bf16* mtp     = mtp_cat + std::int64_t(row) * 2 * hidden;
    Bf16* si      = si_cat + std::int64_t(row) * 2 * hidden;
    float squares = 0.0F;
    for (int d = threadIdx.x; d < hidden; d += kThreads) {
        const float x = float(e[d]);
        squares       = fmaf(x, x, squares);
    }
    const float e_sq = block_sum(squares, partials) / float(hidden);
    __syncthreads();
    if (threadIdx.x == 0) { anc_rms[row] = sqrtf(fmaxf(e_sq, 1.0e-6F)); }
    const float e_inv = rsqrtf(e_sq + eps);
    const bool live   = valid[row] != 0;
    squares           = 0.0F;
    if (live) {
        for (int d = threadIdx.x; d < hidden; d += kThreads) {
            const float x = float(h[d]);
            squares       = fmaf(x, x, squares);
        }
    }
    const float h_sq  = live ? block_sum(squares, partials) / float(hidden) : 0.0F;
    const float h_inv = live ? rsqrtf(h_sq + eps) : 0.0F;
    for (int d = threadIdx.x; d < hidden; d += kThreads) {
        const float en  = float(e[d]) * e_inv;
        mtp[d]          = round_bf16(en * float(mtp_ew[d]));
        si[d]           = round_bf16(en * float(si_ew[d]));
        const float hn  = live ? float(h[d]) * h_inv : 0.0F;
        mtp[hidden + d] = live ? round_bf16(hn * float(mtp_hw[d])) : round_bf16(0.0F);
        si[hidden + d]  = live ? round_bf16(hn * float(si_hw[d])) : round_bf16(0.0F);
    }
}

__global__ void __launch_bounds__(kThreads)
    slot_init_kernel(const Bf16* __restrict__ e, const Bf16* __restrict__ mtp_delta,
                     const Bf16* __restrict__ tail_delta, const Bf16* __restrict__ si_embed,
                     const float* __restrict__ anc_rms, const std::uint8_t* __restrict__ valid,
                     const Bf16* __restrict__ ctx0, const Bf16* __restrict__ in_norm, float eps,
                     Bf16* __restrict__ h, Bf16* __restrict__ hn, int hidden, int slots) {
    __shared__ float partials[kWarps];
    const int row = blockIdx.x, slot = blockIdx.y;
    const bool live   = valid[row] != 0;
    const float arms  = anc_rms[row];
    const Bf16* e_row = e + std::int64_t(row) * hidden;
    const Bf16* td    = tail_delta + (std::int64_t(row) * 6 + max(slot - 1, 0)) * hidden;
    const Bf16* se    = si_embed + std::int64_t(max(slot - 1, 0)) * hidden;
    const Bf16* c0    = ctx0 + std::int64_t(row) * hidden;
    Bf16* out         = h + (std::int64_t(row) * slots + slot) * hidden;
    Bf16* normed      = hn + (std::int64_t(row) * slots + slot) * hidden;
    float squares     = 0.0F;
    for (int d = threadIdx.x; d < hidden; d += kThreads) {
        float value = 0.0F;
        if (slot == 0) {
            value =
                float(e_row[d]) + (live ? float(mtp_delta[std::int64_t(row) * hidden + d]) : 0.0F);
        } else {
            value = arms * (float(se[d]) + (live ? float(td[d]) : 0.0F));
        }
        Bf16 stored = round_bf16(value);
        if (live) { stored = round_bf16(float(stored) + float(c0[d])); }
        out[d]  = stored;
        squares = fmaf(float(stored), float(stored), squares);
    }
    const float inverse = rsqrtf(block_sum(squares, partials) / float(hidden) + eps);
    __syncthreads();
    for (int d = threadIdx.x; d < hidden; d += kThreads) {
        normed[d] = round_bf16(float(out[d]) * inverse * float(in_norm[d]));
    }
}

__global__ void entry_stage_kernel(const std::int32_t* __restrict__ lanes,
                                   const std::int32_t* __restrict__ frontiers,
                                   const Bf16* __restrict__ h_pool,
                                   const Bf16* __restrict__ aux_pool, Bf16* __restrict__ h_rows,
                                   Bf16* __restrict__ aux_rows, std::uint8_t* __restrict__ valid,
                                   int max_requests, int hidden, int rows) {
    const int b    = blockIdx.x;
    const int lane = lanes[b];
    const bool ok  = lane >= 0 && lane < max_requests && frontiers[b] > 0;
    if (threadIdx.x == 0) { valid[b] = ok ? 1 : 0; }
    for (int d = threadIdx.x; d < hidden; d += kThreads) {
        h_rows[std::int64_t(d) + std::int64_t(hidden) * b] =
            ok ? h_pool[std::int64_t(lane) * hidden + d] : round_bf16(0.0F);
        for (int t = 0; t < 5; ++t) {
            aux_rows[(std::int64_t(t) * hidden) + std::int64_t(d) + std::int64_t(hidden) * 5 * b] =
                ok ? aux_pool[(std::int64_t(lane) * 5 + t) * hidden + d] : round_bf16(0.0F);
        }
    }
}

__global__ void silu_kernel(Bf16* x, std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    const float v = float(x[i]);
    x[i]          = round_bf16(v / (1.0F + expf(-v)));
}

__global__ void add_one_kernel(const Bf16* in, float* out, std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    out[i] = 1.0F + float(in[i]);
}

__global__ void taps6_fusion_kernel(const Bf16* taps6, const float* probs, const Bf16* base,
                                    Bf16* out, int hidden, int rows) {
    const int row = blockIdx.x, tap = blockIdx.y;
    for (int d = threadIdx.x; d < hidden; d += kThreads) {
        float acc = 0.0F;
        for (int s = 0; s < 6; ++s) {
            acc += float(taps6[(std::int64_t(row) * 6 + s) * hidden + d]) *
                   float(round_bf16(probs[s * 5 + tap]));
        }
        out[(std::int64_t(tap) * rows + row) * hidden + d] =
            round_bf16(float(round_bf16(acc)) + float(base[row * hidden + d]));
    }
}

__global__ void softmax_transpose_kernel(const float* fusion, float* out) {
    const int i = threadIdx.x; // t * 5 + r
    if (i >= 30) { return; }
    const int t = i / 5, r = i - t * 5;
    float max = -1.0e30F;
    for (int s = 0; s < 6; ++s) { max = fmaxf(max, fusion[r * 6 + s]); }
    float sum = 0.0F;
    for (int s = 0; s < 6; ++s) { sum += expf(fusion[r * 6 + s] - max); }
    out[t * 5 + r] = expf(fusion[r * 6 + t] - max) / sum;
}

__global__ void clsm_latent_kernel(const float* stats, const float* down, const float* bias,
                                   const Bf16* h_proj, Bf16* lat, int rows) {
    const int row = blockIdx.x, r = threadIdx.x;
    float acc = bias[r];
    for (int k = 0; k < 32; ++k) { acc = fmaf(stats[k + 32 * row], down[k + 32 * r], acc); }
    const float x      = float(h_proj[r + 128 * row]) + acc;
    lat[r + 128 * row] = round_bf16(x / (1.0F + expf(-x)));
}

__global__ void clsm_gate_kernel(Bf16* out, const Bf16* gate, const Bf16* dynamic,
                                 const float* base, int width, std::int64_t n) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    const float th    = 2.0F / (1.0F + expf(-2.0F * float(dynamic[i]))) - 1.0F;
    const float gated = round_bf16(float(gate[i]) * (base[i % width] + 0.5F * th));
    out[i]            = round_bf16(float(out[i]) + gated);
}

__device__ __forceinline__ float block_max(float value, float* partials) {
    value          = warp_max(value);
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    if (lane == 0) { partials[warp] = value; }
    __syncthreads();
    float best = -3.402823466e+38F;
    for (int w = 0; w < kWarps; ++w) { best = fmaxf(best, partials[w]); }
    __syncthreads();
    return best;
}

__global__ void qsp_core_dyn_softmax_kernel(const float* __restrict__ core,
                                            const float* __restrict__ dyn, float beta,
                                            Bf16* __restrict__ p_core, Bf16* __restrict__ p_dyn,
                                            int core_k, int dyn_k) {
    __shared__ float partials[kWarps];
    __shared__ float shared_max, shared_sum;
    const int row     = blockIdx.x;
    const float scale = beta;
    if (core_k == 8192 && dyn_k == 512) {
        // One expf per element: keep the scaled logits in registers through the max and sum passes.
        float vc[32];
        float vd[2] = {0.0F, 0.0F};
        float m     = -3.402823466e+38F;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int k = static_cast<int>(threadIdx.x) + i * kThreads;
            vc[i] = core[k + 8192 * row] * scale;
            m     = fmaxf(m, vc[i]);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int k = static_cast<int>(threadIdx.x) + i * kThreads;
            if (k < 512) {
                vd[i] = dyn[k + 512 * row] * scale;
                m     = fmaxf(m, vd[i]);
            }
        }
        m = block_max(m, partials);
        if (threadIdx.x == 0) { shared_max = m; }
        __syncthreads();
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            vc[i] = expf(vc[i] - shared_max);
            sum += vc[i];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int k = static_cast<int>(threadIdx.x) + i * kThreads;
            if (k < 512) {
                vd[i] = expf(vd[i] - shared_max);
                sum += vd[i];
            }
        }
        sum = block_sum(sum, partials);
        if (threadIdx.x == 0) { shared_sum = sum; }
        __syncthreads();
        const float inv = 1.0F / shared_sum;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int k = static_cast<int>(threadIdx.x) + i * kThreads;
            p_core[k + 8192 * row] = round_bf16(vc[i] * inv);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int k = static_cast<int>(threadIdx.x) + i * kThreads;
            if (k < 512) { p_dyn[k + 512 * row] = round_bf16(vd[i] * inv); }
        }
        return;
    }
    float m           = -3.402823466e+38F;
    for (int k = threadIdx.x; k < core_k; k += kThreads) {
        m = fmaxf(m, core[k + core_k * row] * scale);
    }
    for (int k = threadIdx.x; k < dyn_k; k += kThreads) {
        m = fmaxf(m, dyn[k + dyn_k * row] * scale);
    }
    m = block_max(m, partials);
    if (threadIdx.x == 0) { shared_max = m; }
    __syncthreads();
    float sum = 0.0F;
    for (int k = threadIdx.x; k < core_k; k += kThreads) {
        sum += expf(core[k + core_k * row] * scale - shared_max);
    }
    for (int k = threadIdx.x; k < dyn_k; k += kThreads) {
        sum += expf(dyn[k + dyn_k * row] * scale - shared_max);
    }
    sum = block_sum(sum, partials);
    if (threadIdx.x == 0) { shared_sum = sum; }
    __syncthreads();
    for (int k = threadIdx.x; k < core_k; k += kThreads) {
        p_core[k + core_k * row] =
            round_bf16(expf(core[k + core_k * row] * scale - shared_max) / shared_sum);
    }
    for (int k = threadIdx.x; k < dyn_k; k += kThreads) {
        p_dyn[k + dyn_k * row] =
            round_bf16(expf(dyn[k + dyn_k * row] * scale - shared_max) / shared_sum);
    }
}

__global__ void weighted_gather_acc_kernel(const Bf16* __restrict__ p,
                                           const Bf16* __restrict__ embed,
                                           const std::int32_t* __restrict__ ids,
                                           Bf16* __restrict__ out, int hidden, int k) {
    const int row = blockIdx.x, tile = blockIdx.y;
    const int d = tile * kThreads + threadIdx.x;
    if (d >= hidden) { return; }
    float acc = float(out[d + hidden * row]);
    for (int start = 0; start < k; start += 64) {
        if (k == 512) {
            float best = 0.f;
            for (int i = start; i < start + 64; ++i) best = fmaxf(best, float(p[i + k * row]));
            if (best <= 1.e-5f) continue;
        }
        for (int i = start; i < start + 64; ++i) {
            const int id = min(max(ids[i + (k == 8192 ? 0 : k * row)], 0), 248319);
            acc          = fmaf(float(p[i + k * row]), float(embed[d + hidden * id]), acc);
        }
    }
    out[d + hidden * row] = round_bf16(acc);
}

// A stable key makes equal logits prefer lower token IDs. The first pass uses
// Tencent's four-adjacent-token interleave; only eight survive each 1024-token tile.
template <int Items, bool First>
__global__ void shortlist(const Bf16* logits, int domain, int tiles, unsigned long long* scratch,
                          int* ids) {
    using Sort = cub::BlockRadixSort<unsigned long long, 256, Items>;
    __shared__ typename Sort::TempStorage tmp;
    unsigned long long keys[Items];
    auto* partial = scratch + blockIdx.y * tiles * 8;
    for (int i = 0; i < Items; ++i) {
        const int at = threadIdx.x * Items + i;
        if constexpr (First) {
            const int v = (threadIdx.x * tiles + blockIdx.x) * 4 + i;
            keys[i]     = 0;
            if (v < domain) {
                const float score      = float(logits[blockIdx.y * 248320 + v]);
                const unsigned bits    = __float_as_uint(score == 0.f ? 0.f : score);
                const unsigned ordered = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
                keys[i] = (static_cast<unsigned long long>(ordered) << 32) | ~unsigned(v);
            }
        } else
            keys[i] = at < tiles * 8 ? partial[at] : 0;
    }
    Sort(tmp).SortDescending(keys);
    for (int i = 0; i < Items; ++i) {
        const int at = threadIdx.x * Items + i;
        if constexpr (First) {
            if (at < 8) partial[blockIdx.x * 8 + at] = keys[i];
        } else if (at < 1024)
            ids[blockIdx.y * 1024 + at] = int(~unsigned(keys[i]));
    }
}

__global__ void innovation_kernel(const Bf16* embedding, const Bf16* predicted, const float* spine,
                                  const Bf16* ew, const Bf16* sw, Bf16* out) {
    __shared__ float partials[kWarps];
    const bool second = blockIdx.x != 0;
    const int n       = second ? 512 : 2048;
    float sum         = 0;
    for (int d = threadIdx.x; d < n; d += blockDim.x) {
        const float x =
            float(round_bf16(second ? spine[d] : float(embedding[d]) - float(predicted[d])));
        out[second * 2048 + d] = round_bf16(x);
        sum += x * x;
    }
    const float inv = rsqrtf(block_sum(sum, partials) / n + 1.e-6f);
    for (int d = threadIdx.x; d < n; d += blockDim.x) {
        auto& v = out[second * 2048 + d];
        v       = round_bf16(float(v) * inv * float(second ? sw[d] : ew[d]));
    }
}

__global__ void fold_kernel(const Bf16* w, const Bf16* gate, const float* scalar, int k,
                            Bf16* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i]      = round_bf16(float(w[i]) * (gate ? float(gate[i / k]) : *scalar));
}

__device__ __forceinline__ int warp_min(int value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = min(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return value;
}

__device__ __forceinline__ int block_min(int value, int* partials) {
    value          = warp_min(value);
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    if (lane == 0) { partials[warp] = value; }
    __syncthreads();
    int best = 0x7fffffff;
    for (int w = 0; w < kWarps; ++w) { best = min(best, partials[w]); }
    __syncthreads();
    return best;
}

constexpr int kMaxCandidates = 1024;

__global__ void
cand_sample_kernel(const float* __restrict__ scores, const std::int32_t* __restrict__ ids,
                   const float* __restrict__ temps, const std::int32_t* __restrict__ top_ks,
                   const float* __restrict__ top_ps, const float* __restrict__ min_ps,
                   const std::uint8_t* __restrict__ greedy, const ops::SamplingConfig* configs,
                   const int* positions, int step, float* __restrict__ probs,
                   std::int32_t* __restrict__ out_tokens, int k, float* confidence) {
    __shared__ float partials[kWarps];
    __shared__ float p[kMaxCandidates];
    __shared__ std::uint8_t keep[kMaxCandidates];
    __shared__ float shared_best;
    __shared__ int shared_best_index;
    __shared__ float shared_sum;
    const int row        = blockIdx.x;
    const float temp     = temps[row];
    const int tk         = top_ks[row];
    const float tp       = top_ps[row];
    const float mp       = min_ps[row];
    const bool is_greedy = greedy[row] != 0 || temp <= 1.0e-5F;
    float best           = -3.402823466e+38F;
    int best_index       = 0;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const float v = scores[i + k * row];
        if (v > best) {
            best       = v;
            best_index = i;
        }
    }
    if (threadIdx.x == 0) { shared_best = -3.402823466e+38F; }
    __syncthreads();
    // A serial reduction of the 256 per-thread winners.
    __shared__ float thread_best[kThreads];
    __shared__ int thread_index[kThreads];
    thread_best[threadIdx.x]  = best;
    thread_index[threadIdx.x] = best_index;
    __syncthreads();
    if (threadIdx.x == 0) {
        shared_best_index = 0;
        for (int t = 0; t < kThreads; ++t) {
            if (thread_best[t] > shared_best ||
                (thread_best[t] == shared_best && thread_index[t] < shared_best_index)) {
                shared_best       = thread_best[t];
                shared_best_index = thread_index[t];
            }
        }
    }
    __syncthreads();
    float total = 0.f;
    for (int i = threadIdx.x; i < k; i += blockDim.x)
        total += expf(scores[i + k * row] - shared_best);
    total = block_sum(total, partials);
    if (is_greedy) {
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            probs[i + k * row] = i == shared_best_index ? 1.0F : 0.0F;
        }
        if (threadIdx.x == 0) {
            out_tokens[row] = ids[shared_best_index + k * row];
            *confidence     = 1.f / total;
        }
        return;
    }
    float sum = 0.0F;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const float v = expf((scores[i + k * row] - shared_best) / temp);
        p[i]          = v;
        sum += v;
    }
    sum = block_sum(sum, partials);
    if (threadIdx.x == 0) { shared_sum = sum; }
    __syncthreads();
    const float pmax   = expf(0.0F) / shared_sum;
    const float tk_eff = tk > 0 && tk < k ? float(tk) : float(k);
    const float tp_eff = tp < 0.999999F ? tp : 1.0F;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        const float pi    = p[i] / shared_sum;
        float greater_sum = 0.0F;
        int greater_count = 0;
        for (int j = 0; j < k; ++j) {
            const float pj = p[j] / shared_sum;
            if (pj > pi || (pj == pi && j < i)) {
                greater_sum += pj;
                ++greater_count;
            }
        }
        const bool kept = (i == shared_best_index) || (float(greater_count) < tk_eff &&
                                                       greater_sum < tp_eff && pi >= mp * pmax);
        keep[i]         = kept ? 1 : 0;
    }
    __syncthreads();
    float kept_sum = 0.0F;
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        if (keep[i] != 0) { kept_sum += p[i] / shared_sum; }
    }
    kept_sum = block_sum(kept_sum, partials);
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        probs[i + k * row] = keep[i] != 0 ? (p[i] / shared_sum) / kept_sum : 0.0F;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const auto cfg = configs[row];
        const int key  = positions[row] + step + 1;
        const float u  = ops::sampling_uniform(cfg.seed, key, ops::kSamplePurposeDecode, 0);
        float cdf = 0.f, best_draw = -CUDART_INF_F;
        int chosen = shared_best_index;
        for (int i = 0; i < k; ++i) {
            const float pi = probs[i + k * row];
            if (pi <= 0.f) continue;
            if (cfg.draw == ops::kSampleDrawGumbel) {
                const float coin = ops::sampling_uniform_open(
                    cfg.seed, key, ops::kSamplePurposeDecode, ids[i + k * row] + 1);
                const float draw = logf(pi) - logf(-logf(coin));
                if (draw > best_draw) {
                    chosen    = i;
                    best_draw = draw;
                }
            } else {
                cdf += pi;
                if (cdf > u) {
                    chosen = i;
                    break;
                }
            }
        }
        out_tokens[row] = ids[chosen + k * row];
        *confidence     = expf(scores[chosen + k * row] - shared_best) / total;
    }
}

// Each QSA list stores logical positions. The reader translates through the current
// page table, which may change when a prefix snapshot is restored.
__global__ void commit_target_kernel(const Bf16* features, const int* pos, const int* counts,
                                     const int* selected, Bf16* hidden, Bf16* aux, Bf16* b34,
                                     Bf16* b38, int* valid, int* slots, int* lengths) {
    constexpr int H = 2048;
    const int count = counts[0];
    if (count <= 0) return;
    const int last = count - 1, length = pos[last] + 1;
    const int layer = blockIdx.x;
    if (layer < 5) {
        int* out = slots + layer * H;
        if (length <= H) {
            for (int i = threadIdx.x; i < length; i += blockDim.x) out[i] = i;
            if (!threadIdx.x) lengths[layer] = length;
        } else if (!threadIdx.x) {
            const int* blocks = selected + (last * 5 + layer) * 512;
            int n             = 0;
            for (int i = 0; i < 512 && n < 1536; ++i) {
                const int block = blocks[i];
                if (block < 0 || block >= length / 4) continue;
                for (int j = 0; j < 4 && n < 1536; ++j) {
                    const int p = block * 4 + j;
                    if (p < length - 512) out[n++] = p;
                }
            }
            for (int j = length - 512; j < length; ++j) out[n++] = j;
            lengths[layer] = n;
        }
        return;
    }
    const Bf16* end = features + last * 8 * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        hidden[d] = end[7 * H + d];
        for (int i = 0; i < 5; ++i) aux[i * H + d] = end[i * H + d];
        for (int i = 0; i < 3; ++i) {
            const int src = count + i - 3;
            for (int j = 0; j < 2; ++j) {
                Bf16* boundary      = j ? b38 : b34;
                boundary[i * H + d] = length + i < 3 ? round_bf16(0.f)
                                      : src < 0      ? boundary[(src + 3) * H + d]
                                                     : features[(8 * src + 5 + j) * H + d];
            }
        }
    }
    if (threadIdx.x < 3) valid[threadIdx.x] = length + threadIdx.x >= 3;
}

__global__ void take_column_kernel(const Bf16* __restrict__ src, Bf16* __restrict__ dst, int hidden,
                                   int cols, int index) {
    const int row = blockIdx.x;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        dst[d + hidden * row] = src[d + hidden * (index + cols * row)];
    }
}

__global__ void sampling_params_kernel(const ops::SamplingConfig* __restrict__ configs,
                                       float* __restrict__ temps, std::int32_t* __restrict__ top_ks,
                                       float* __restrict__ top_ps, float* __restrict__ min_ps,
                                       std::uint8_t* __restrict__ greedy, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) { return; }
    const ops::SamplingConfig& c = configs[row];
    temps[row]                   = c.temperature;
    top_ks[row]                  = c.top_k;
    top_ps[row]                  = c.top_p;
    min_ps[row]                  = c.min_p;
    greedy[row]                  = c.temperature <= 0.0F ? 1 : 0;
}

__global__ void assemble_anchor_columns_kernel(const Bf16* __restrict__ anchor,
                                               const Bf16* __restrict__ proposals,
                                               Bf16* __restrict__ out, int hidden) {
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < hidden * 7; i += blockDim.x) {
        const int s = i / hidden, d = i - s * hidden;
        out[i + hidden * 7 * row] =
            s == 0 ? anchor[d + hidden * row] : proposals[d + hidden * ((s - 1) + 6 * row)];
    }
}

__global__ void qsp_write_back_kernel(const Bf16* h_rows, const Bf16* __restrict__ projected,
                                      const Bf16* __restrict__ ctx_next,
                                      const std::uint8_t* __restrict__ valid,
                                      const Bf16* __restrict__ next_norm, float write_scale,
                                      float eps, Bf16* h_out, Bf16* __restrict__ hn_out,
                                      bool has_ctx, bool do_norm, int hidden) {
    __shared__ float partials[kWarps];
    const int column        = blockIdx.x;
    const int request       = column / 7;
    const std::int64_t base = std::int64_t(column) * hidden;
    float squares           = 0.0F;
    for (int d = threadIdx.x; d < hidden; d += kThreads) {
        const float x = float(h_rows[base + d]);
        squares       = fmaf(x, x, squares);
    }
    const float rms = sqrtf(fmaxf(block_sum(squares, partials) / float(hidden), 1.0e-30F));
    for (int d = threadIdx.x; d < hidden; d += kThreads) {
        float value = float(h_rows[base + d]) + rms * write_scale * float(projected[base + d]);
        Bf16 stored = round_bf16(value);
        if (has_ctx && valid[request] != 0) {
            stored =
                round_bf16(float(stored) + float(ctx_next[std::int64_t(request) * hidden + d]));
        }
        h_out[base + d] = stored;
    }
    if (!do_norm) { return; }
    __syncthreads();
    squares = 0.0F;
    for (int d = threadIdx.x; d < hidden; d += kThreads) {
        const float x = float(h_out[base + d]);
        squares       = fmaf(x, x, squares);
    }
    const float inverse = rsqrtf(block_sum(squares, partials) / float(hidden) + eps);
    for (int d = threadIdx.x; d < hidden; d += kThreads) {
        hn_out[base + d] = round_bf16(float(h_out[base + d]) * inverse * float(next_norm[d]));
    }
}

__global__ void tail_norm_cat_kernel(const Bf16* __restrict__ h, const Bf16* __restrict__ e,
                                     const Bf16* __restrict__ w, const Bf16* __restrict__ hn_w,
                                     const Bf16* __restrict__ en_w, const Bf16* __restrict__ ln_w,
                                     Bf16* __restrict__ cat, float eps, int hidden) {
    __shared__ float partials[kWarps];
    const int row = blockIdx.x;
    float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F;
    for (int d = threadIdx.x; d < hidden; d += kThreads) {
        const float x0 = float(h[d + hidden * row]);
        const float x1 = float(e[d + hidden * row]);
        const float x2 = float(w[d + hidden * row]);
        s0             = fmaf(x0, x0, s0);
        s1             = fmaf(x1, x1, s1);
        s2             = fmaf(x2, x2, s2);
    }
    const float inv0 = rsqrtf(block_sum(s0, partials) / float(hidden) + eps);
    __syncthreads();
    const float inv1 = rsqrtf(block_sum(s1, partials) / float(hidden) + eps);
    __syncthreads();
    const float inv2 = rsqrtf(block_sum(s2, partials) / float(hidden) + eps);
    __syncthreads();
    for (int d = threadIdx.x; d < hidden; d += kThreads) {
        cat[d + 3 * hidden * row] = round_bf16(float(h[d + hidden * row]) * inv0 * float(hn_w[d]));
        cat[hidden + d + 3 * hidden * row] =
            round_bf16(float(e[d + hidden * row]) * inv1 * float(en_w[d]));
        cat[2 * hidden + d + 3 * hidden * row] =
            round_bf16(float(w[d + hidden * row]) * inv2 * float(ln_w[d]));
    }
}

__global__ void add_and_rmsnorm_kernel(const Bf16* __restrict__ a, const Bf16* __restrict__ b,
                                       const Bf16* __restrict__ w, Bf16* __restrict__ sum,
                                       Bf16* __restrict__ normed, float eps, int width) {
    __shared__ float partials[kWarps];
    const int row = blockIdx.x;
    float squares = 0.0F;
    for (int d = threadIdx.x; d < width; d += kThreads) {
        const Bf16 v         = round_bf16(float(a[d + width * row]) + float(b[d + width * row]));
        sum[d + width * row] = v;
        squares              = fmaf(float(v), float(v), squares);
    }
    const float inverse = rsqrtf(block_sum(squares, partials) / float(width) + eps);
    for (int d = threadIdx.x; d < width; d += kThreads) {
        normed[d + width * row] = round_bf16(float(sum[d + width * row]) * inverse * float(w[d]));
    }
}

__global__ void pfx7_kernel(const Bf16* __restrict__ qkv, float* __restrict__ k_plane,
                            float* __restrict__ v_plane, const float* __restrict__ alibi,
                            Bf16* __restrict__ ao, int step, int heads) {
    __shared__ float partials[kWarps];
    const int row = blockIdx.x, head = blockIdx.y;
    const int d           = threadIdx.x; // 0..127
    constexpr int kWidth  = 2048;
    const Bf16* q         = qkv + std::int64_t(row) * 3 * kWidth + head * 128 + d;
    const Bf16* k         = q + kWidth;
    const Bf16* v         = q + 2 * kWidth;
    const std::int64_t at = ((std::int64_t(row) * heads + head) * 7 + step) * 128 + d;
    k_plane[at]           = float(*k);
    v_plane[at]           = float(*v);
    if (step == 0) {
        ao[std::int64_t(row) * (heads * 128) + head * 128 + d] = *v;
        return;
    }
    const float qf = float(*q);
    float m = -1.0e30F, l = 0.0F, acc = 0.0F;
    for (int j = 0; j <= step; ++j) {
        const std::int64_t src = ((std::int64_t(row) * heads + head) * 7 + j) * 128 + d;
        const float score      = block_sum(qf * k_plane[src], partials) * 0.08838834764831845F +
                            alibi[head * 49 + step * 7 + j];
        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float pj    = expf(score - m_new);
        acc               = acc * alpha + pj * v_plane[src];
        l                 = l * alpha + pj;
        m                 = m_new;
    }
    ao[std::int64_t(row) * (heads * 128) + head * 128 + d] = round_bf16(acc / l);
}

__global__ void take_columns_kernel(const Bf16* __restrict__ src, Bf16* __restrict__ dst,
                                    int hidden, int src_cols, int dst_cols) {
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < hidden * dst_cols; i += blockDim.x) {
        const int s = i / hidden, d = i - s * hidden;
        dst[i + hidden * dst_cols * row] = src[d + hidden * (s + src_cols * row)];
    }
}

__global__ void dyn_cluster_ids_kernel(const std::int32_t* __restrict__ cluster,
                                       const std::int32_t* __restrict__ tokens,
                                       const int* __restrict__ novel,
                                       std::int32_t* __restrict__ ids,
                                       std::uint8_t* __restrict__ out_novel, int cap) {
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < 2 * cap; i += blockDim.x) {
        const int t = i / cap, j = i - t * cap;
        const int c                  = min(max(cluster[t + 2 * row], 0), 1023);
        ids[i + 2 * cap * row]       = min(max(tokens[j + cap * c], 0), 248319);
        out_novel[i + 2 * cap * row] = novel[j + cap * c] != 0;
    }
}

__global__ void topk2_kernel(const Bf16* __restrict__ logits, std::int32_t* __restrict__ out, int n,
                             int rows) {
    __shared__ float partials[kWarps];
    __shared__ int index_partials[kWarps];
    const int row = blockIdx.x;
    float best    = -3.402823466e+38F;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        best = fmaxf(best, float(logits[i + n * row]));
    }
    const float first_max = block_max(best, partials);
    int first             = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        if (float(logits[i + n * row]) == first_max) { first = min(first, i); }
    }
    first        = block_min(first, index_partials);
    float second = -3.402823466e+38F;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        if (i != first) { second = fmaxf(second, float(logits[i + n * row])); }
    }
    const float second_max = block_max(second, partials);
    int second_index       = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        if (i != first && float(logits[i + n * row]) == second_max) {
            second_index = min(second_index, i);
        }
    }
    second_index = block_min(second_index, index_partials);
    if (threadIdx.x == 0) {
        out[2 * row]     = first;
        out[2 * row + 1] = second_index;
    }
}

__global__ void gather_dot_2d_kernel(const Bf16* __restrict__ x, const Bf16* __restrict__ w,
                                     const void* __restrict__ ids, bool ids64,
                                     const std::uint8_t* __restrict__ mask, float* __restrict__ out,
                                     int width, int rows, int candidates, bool has_mask,
                                     float neg_fill) {
    __shared__ float partials[kWarps];
    const int cand = blockIdx.x, row = blockIdx.y;
    const std::int32_t id = ids64 ? static_cast<std::int32_t>(static_cast<const std::int64_t*>(
                                        ids)[cand + candidates * row])
                                  : static_cast<const std::int32_t*>(
                                        ids)[cand + (candidates == 8192 ? 0 : candidates * row)];
    float acc             = 0.0F;
    for (int d = threadIdx.x; d < width; d += kThreads) {
        acc = fmaf(float(x[d + width * row]), float(w[d + width * min(max(id, 0), 248319)]), acc);
    }
    acc = block_sum(acc, partials);
    if (threadIdx.x == 0) {
        out[cand + candidates * row] = has_mask && mask[cand + candidates * row] == 0
                                           ? neg_fill
                                           : (candidates == 8192 ? float(round_bf16(acc)) : acc);
    }
}

__global__ void slot_bmm_kernel(const Bf16* lat, const Bf16* up, Bf16* out, int hidden, int k) {
    const int row = blockIdx.x, slot = blockIdx.y;
    const int d = blockIdx.z * blockDim.x + threadIdx.x;
    if (d >= hidden) { return; }
    float acc     = 0.0F;
    const Bf16* l = lat + (std::int64_t(row) * 6 + slot) * k;
    const Bf16* u = up + std::int64_t(slot) * k * hidden;
    for (int i = 0; i < k; ++i) {
        acc = fmaf(float(l[i]), float(u[std::int64_t(i) * hidden + d]), acc);
    }
    out[(std::int64_t(row) * 6 + slot) * hidden + d] = round_bf16(acc);
}

__global__ void __launch_bounds__(kThreads)
    conv2_prep_kernel(const Bf16* __restrict__ x, const Bf16* __restrict__ projection,
                      const Bf16* __restrict__ base, const Bf16* __restrict__ steer, bool has_steer,
                      Bf16* __restrict__ out, Bf16* __restrict__ query,
                      Bf16* __restrict__ key_value, int hidden, int width, int batch) {
    const int row     = blockIdx.x;
    const int request = row / width, step = row - request * width;
    for (int at = threadIdx.x * 8; at < hidden; at += kThreads * 8) {
        for (int i = 0; i < 8; ++i) {
            const int d = at + i, g = d / 16;
            const std::int64_t idx =
                std::int64_t(d) + std::int64_t(hidden) * (step + std::int64_t(width) * request);
            float acc =
                (float(base[d]) + float(projection[std::int64_t(row) * 512 + g])) * float(x[idx]);
            if (step > 0) {
                acc += (float(base[hidden + d]) +
                        float(projection[std::int64_t(row) * 512 + 128 + g])) *
                       float(x[idx - hidden]);
            }
            const Bf16 hc = round_bf16(acc);
            out[idx]      = hc;
            if (has_steer) {
                const float st = float(steer[idx]);
                query[idx]     = round_bf16(float(hc) + st);
                key_value[idx] = round_bf16(float(hc) + 0.5F * st);
            }
        }
    }
}

__global__ void __launch_bounds__(kThreads)
    conv2_finish_kernel(const Bf16* __restrict__ sub, const Bf16* __restrict__ projection,
                        const Bf16* __restrict__ base, const Bf16* residual,
                        const Bf16* __restrict__ extra, bool has_extra,
                        const Bf16* __restrict__ norm_weight, bool do_norm, float eps, Bf16* out,
                        Bf16* __restrict__ normed, int hidden, int width, int batch) {
    __shared__ float partials[kWarps];
    const int row     = blockIdx.x;
    const int request = row / width, step = row - request * width;
    float squares = 0.0F;
    for (int at = threadIdx.x * 8; at < hidden; at += kThreads * 8) {
        for (int i = 0; i < 8; ++i) {
            const int d = at + i, g = d / 16;
            const std::int64_t idx =
                std::int64_t(d) + std::int64_t(hidden) * (step + std::int64_t(width) * request);
            float acc = (float(base[2 * hidden + d]) +
                         float(projection[std::int64_t(row) * 512 + 256 + g])) *
                        float(sub[idx]);
            if (step > 0) {
                acc += (float(base[3 * hidden + d]) +
                        float(projection[std::int64_t(row) * 512 + 384 + g])) *
                       float(sub[idx - hidden]);
            }
            Bf16 sum = round_bf16(float(residual[idx]) + float(round_bf16(acc)));
            if (has_extra) {
                sum = round_bf16(float(sum) + float(extra[std::int64_t(request) * hidden + d]));
            }
            out[idx] = sum;
            squares  = fmaf(float(sum), float(sum), squares);
        }
    }
    if (!do_norm) { return; }
    const float inverse = rsqrtf(block_sum(squares, partials) / float(hidden) + eps);
    for (int at = threadIdx.x * 8; at < hidden; at += kThreads * 8) {
        for (int i = 0; i < 8; ++i) {
            const int d = at + i;
            const std::int64_t idx =
                std::int64_t(d) + std::int64_t(hidden) * (step + std::int64_t(width) * request);
            normed[idx] = round_bf16(float(out[idx]) * inverse * float(norm_weight[d]));
        }
    }
}

} // namespace

void entry_stage(const Tensor& lanes, const Tensor& frontiers, const Tensor& h_pool,
                 const Tensor& aux_pool, Tensor& h_rows, Tensor& aux_rows, Tensor& valid,
                 std::int32_t max_requests, cudaStream_t stream) {
    const int rows   = lanes.ne[0];
    const int hidden = h_rows.ne[0];
    entry_stage_kernel<<<rows, kThreads, 0, stream>>>(
        static_cast<const std::int32_t*>(lanes.data),
        static_cast<const std::int32_t*>(frontiers.data), static_cast<const Bf16*>(h_pool.data),
        static_cast<const Bf16*>(aux_pool.data), static_cast<Bf16*>(h_rows.data),
        static_cast<Bf16*>(aux_rows.data), static_cast<std::uint8_t*>(valid.data), max_requests,
        hidden, rows);
}

void silu_inplace(Tensor& x, cudaStream_t stream) {
    const std::int64_t n = x.numel();
    silu_kernel<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        static_cast<Bf16*>(x.data), n);
}

void add_one_fp32(const Tensor& in, Tensor& out, cudaStream_t stream) {
    const std::int64_t n = in.numel();
    add_one_kernel<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(in.data), static_cast<float*>(out.data), n);
}

void clsm_gate_apply_add(Tensor& out, const Tensor& gate, const Tensor& dynamic,
                         const Tensor& base_scale, cudaStream_t stream) {
    const std::int32_t width = out.ne[0];
    const std::int64_t n     = out.numel();
    clsm_gate_kernel<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        static_cast<Bf16*>(out.data), static_cast<const Bf16*>(gate.data),
        static_cast<const Bf16*>(dynamic.data), static_cast<const float*>(base_scale.data), width,
        n);
}

void clsm_latent(const Tensor& stats, const Tensor& down, const Tensor& bias, const Tensor& h_proj,
                 Tensor& lat, cudaStream_t stream) {
    const int rows = stats.ne[1];
    clsm_latent_kernel<<<rows, 128, 0, stream>>>(
        static_cast<const float*>(stats.data), static_cast<const float*>(down.data),
        static_cast<const float*>(bias.data), static_cast<const Bf16*>(h_proj.data),
        static_cast<Bf16*>(lat.data), rows);
}

__device__ __forceinline__ float2 bf16x2_to_float2(std::uint32_t raw) {
    const __nv_bfloat162 pair = *reinterpret_cast<const __nv_bfloat162*>(&raw);
    return __bfloat1622float2(pair);
}

__device__ __forceinline__ void unpack8(const uint4 raw, float* out) {
    const float2 a = bf16x2_to_float2(raw.x);
    const float2 b = bf16x2_to_float2(raw.y);
    const float2 c = bf16x2_to_float2(raw.z);
    const float2 d = bf16x2_to_float2(raw.w);
    out[0] = a.x; out[1] = a.y; out[2] = b.x; out[3] = b.y;
    out[4] = c.x; out[5] = c.y; out[6] = d.x; out[7] = d.y;
}

// One block per candidate over every query row: the candidate's weight row is read once even
// when the rows share it (the bridge's six queries over the 8192 core tokens), or each row reads
// its own row (the dynamic cluster's 512 rows carry one candidate id per row). 128-bit loads
// (eight BF16 values) keep each thread at one vector per width tile.
template <int Rows, bool SharedIds>
__global__ void gather_dot_rows_kernel(const Bf16* __restrict__ x, const Bf16* __restrict__ w,
                                       const void* __restrict__ ids, bool ids64,
                                       const std::uint8_t* __restrict__ mask,
                                       float* __restrict__ out, int width, int candidates,
                                       bool has_mask, float neg_fill, bool round_out) {
    __shared__ float warp_sums[kWarps][Rows];
    const int cand = blockIdx.x;
    auto id_at = [&](int r) -> int {
        const std::int64_t at =
            cand + (SharedIds ? 0 : static_cast<std::int64_t>(candidates) * r);
        return ids64 ? static_cast<int>(static_cast<const std::int64_t*>(ids)[at])
                     : static_cast<int>(static_cast<const std::int32_t*>(ids)[at]);
    };
    float acc[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) { acc[r] = 0.0F; }
    if constexpr (SharedIds) {
        const Bf16* wrow =
            w + static_cast<std::int64_t>(width) * min(max(id_at(0), 0), 248319);
        for (int d = static_cast<int>(threadIdx.x) * 8; d < width; d += kThreads * 8) {
            float wf[8];
            unpack8(*reinterpret_cast<const uint4*>(wrow + d), wf);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float xf[8];
                unpack8(*reinterpret_cast<const uint4*>(
                            x + d + static_cast<std::int64_t>(width) * r),
                        xf);
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[r] = fmaf(xf[k], wf[k], acc[r]);
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const Bf16* wrow =
                w + static_cast<std::int64_t>(width) * min(max(id_at(r), 0), 248319);
            for (int d = static_cast<int>(threadIdx.x) * 8; d < width; d += kThreads * 8) {
                float wf[8], xf[8];
                unpack8(*reinterpret_cast<const uint4*>(wrow + d), wf);
                unpack8(*reinterpret_cast<const uint4*>(
                            x + d + static_cast<std::int64_t>(width) * r),
                        xf);
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[r] = fmaf(xf[k], wf[k], acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        acc[r] = warp_sum(acc[r]);
        if ((threadIdx.x & 31) == 0) { warp_sums[threadIdx.x >> 5][r] = acc[r]; }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float v = threadIdx.x < kWarps ? warp_sums[threadIdx.x][r] : 0.0F;
            v       = warp_sum(v);
            if (threadIdx.x == 0) {
                const int at        = cand + candidates * r;
                const bool masked   = has_mask && mask[at] == 0;
                out[at] = masked ? neg_fill : (round_out ? float(round_bf16(v)) : v);
            }
        }
    }
}

template <int Rows, bool SharedIds>
void launch_gather_rows(const Tensor& x, const Tensor& w, const Tensor& ids,
                        const std::uint8_t* mask, Tensor& out, bool has_mask, float neg_fill,
                        cudaStream_t stream) {
    const int width      = x.ne[0];
    const int candidates = out.ne[0];
    gather_dot_rows_kernel<Rows, SharedIds><<<candidates, kThreads, 0, stream>>>(
        static_cast<const Bf16*>(x.data), static_cast<const Bf16*>(w.data), ids.data,
        ids.dtype == DType::I64, mask, static_cast<float*>(out.data), width, candidates, has_mask,
        neg_fill, candidates == 8192);
}

namespace {
__global__ void quantize_q8_g32_kernel(const Bf16* __restrict__ w, std::int8_t* __restrict__ codes,
                                       __half* __restrict__ scales, long long rows, int k) {
    const int groups          = k / 32;
    const int warps_per_block = static_cast<int>(blockDim.x) / 32;
    const long long blocks_per_row = (groups + warps_per_block - 1) / warps_per_block;
    const long long row            = blockIdx.x / blocks_per_row;
    if (row >= rows) { return; }
    const int group = static_cast<int>(blockIdx.x % blocks_per_row) * warps_per_block +
                      static_cast<int>(threadIdx.x >> 5);
    if (group >= groups) { return; }
    const int lane  = static_cast<int>(threadIdx.x & 31);
    const float v   = float(w[row * k + group * 32 + lane]);
    float amax      = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const __half hs    = __float2half_rn(amax / 127.0F);
    const float scale  = __half2float(hs);
    int q              = scale > 0.0F ? __float2int_rn(v / scale) : 0;
    q                  = max(-127, min(127, q));
    codes[row * k + group * 32 + lane] = static_cast<std::int8_t>(q);
    if (lane == 0) { scales[row * groups + group] = hs; }
}
} // namespace

void quantize_q8_g32(const void* w, void* codes, void* scales, long long rows, int k,
                     cudaStream_t stream) {
    const int groups = k / 32;
    constexpr int kWarpsPerBlock = 8;
    const long long blocks = rows * ((groups + kWarpsPerBlock - 1) / kWarpsPerBlock);
    quantize_q8_g32_kernel<<<static_cast<unsigned>(blocks), kWarpsPerBlock * 32, 0, stream>>>(
        static_cast<const Bf16*>(w), static_cast<std::int8_t*>(codes),
        static_cast<__half*>(scales), rows, k);
}

namespace {
__global__ void quantize_q4_g64_kernel(const Bf16* __restrict__ w, std::uint8_t* __restrict__ codes,
                                       __half* __restrict__ scales, long long rows, int k) {
    const int groups          = k / 64;
    const int warps_per_block = static_cast<int>(blockDim.x) / 32;
    const long long blocks_per_row = (groups + warps_per_block - 1) / warps_per_block;
    const long long row            = blockIdx.x / blocks_per_row;
    if (row >= rows) { return; }
    const int group = static_cast<int>(blockIdx.x % blocks_per_row) * warps_per_block +
                      static_cast<int>(threadIdx.x >> 5);
    if (group >= groups) { return; }
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int base = group * 64 + lane * 2;
    const float v0 = float(w[row * k + base]);
    const float v1 = float(w[row * k + base + 1]);
    float amax     = fmaxf(fabsf(v0), fabsf(v1));
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const __half hs   = __float2half_rn(amax / 7.0F);
    const float scale = __half2float(hs);
    int q0            = scale > 0.0F ? __float2int_rn(v0 / scale) : 0;
    int q1            = scale > 0.0F ? __float2int_rn(v1 / scale) : 0;
    q0                = max(-8, min(7, q0));
    q1                = max(-8, min(7, q1));
    codes[row * (k / 2) + group * 32 + lane] =
        static_cast<std::uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    if (lane == 0) { scales[row * groups + group] = hs; }
}
} // namespace

void quantize_q4_g64(const void* w, void* codes, void* scales, long long rows, int k,
                     cudaStream_t stream) {
    const int groups = k / 64;
    constexpr int kWarpsPerBlock = 8;
    const long long blocks = rows * ((groups + kWarpsPerBlock - 1) / kWarpsPerBlock);
    quantize_q4_g64_kernel<<<static_cast<unsigned>(blocks), kWarpsPerBlock * 32, 0, stream>>>(
        static_cast<const Bf16*>(w), static_cast<std::uint8_t*>(codes),
        static_cast<__half*>(scales), rows, k);
}

// Q8_G32_FP16 head rows (codes [n, k] int8, scales [n, k / 32] FP16): same gather-dot over the
// target head's vocabulary with half the weight bytes and no BF16 head copy.
template <int Rows, bool SharedIds>
__global__ void gather_dot_q8_rows_kernel(const Bf16* __restrict__ x,
                                          const std::int8_t* __restrict__ codes,
                                          const __half* __restrict__ scales,
                                          const void* __restrict__ ids, bool ids64,
                                          const std::uint8_t* __restrict__ mask,
                                          float* __restrict__ out, int width, int candidates,
                                          bool has_mask, float neg_fill, bool round_out) {
    __shared__ float warp_sums[kWarps][Rows];
    const int cand   = blockIdx.x;
    const int groups = width / 32;
    auto id_at = [&](int r) -> int {
        const std::int64_t at =
            cand + (SharedIds ? 0 : static_cast<std::int64_t>(candidates) * r);
        return ids64 ? static_cast<int>(static_cast<const std::int64_t*>(ids)[at])
                     : static_cast<int>(static_cast<const std::int32_t*>(ids)[at]);
    };
    auto unpack_q8 = [&](const std::int8_t* row, const __half* srow, int d, float* wf) {
        const float sc = __half2float(srow[d >> 5]);
        const std::uint64_t q8 = *reinterpret_cast<const std::uint64_t*>(row + d);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wf[i] = static_cast<float>(static_cast<std::int8_t>(q8 >> (8 * i))) * sc;
        }
    };
    float acc[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) { acc[r] = 0.0F; }
    if constexpr (SharedIds) {
        const int id = min(max(id_at(0), 0), 248319);
        const std::int8_t* crow = codes + static_cast<std::int64_t>(width) * id;
        const __half* srow      = scales + static_cast<std::int64_t>(groups) * id;
        for (int d = static_cast<int>(threadIdx.x) * 8; d < width; d += kThreads * 8) {
            float wf[8];
            unpack_q8(crow, srow, d, wf);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float xf[8];
                unpack8(*reinterpret_cast<const uint4*>(
                            x + d + static_cast<std::int64_t>(width) * r),
                        xf);
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[r] = fmaf(xf[k], wf[k], acc[r]);
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int id = min(max(id_at(r), 0), 248319);
            const std::int8_t* crow = codes + static_cast<std::int64_t>(width) * id;
            const __half* srow      = scales + static_cast<std::int64_t>(groups) * id;
            for (int d = static_cast<int>(threadIdx.x) * 8; d < width; d += kThreads * 8) {
                float wf[8], xf[8];
                unpack_q8(crow, srow, d, wf);
                unpack8(*reinterpret_cast<const uint4*>(
                            x + d + static_cast<std::int64_t>(width) * r),
                        xf);
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[r] = fmaf(xf[k], wf[k], acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        acc[r] = warp_sum(acc[r]);
        if ((threadIdx.x & 31) == 0) { warp_sums[threadIdx.x >> 5][r] = acc[r]; }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float v = threadIdx.x < kWarps ? warp_sums[threadIdx.x][r] : 0.0F;
            v       = warp_sum(v);
            if (threadIdx.x == 0) {
                const int at      = cand + candidates * r;
                const bool masked = has_mask && mask[at] == 0;
                out[at] = masked ? neg_fill : (round_out ? float(round_bf16(v)) : v);
            }
        }
    }
}

void gather_dot_2d_q8(const Tensor& x, const void* codes, const void* scales, int n,
                      const Tensor& ids, Tensor& out, cudaStream_t stream) {
    (void)n;
    const int width      = x.ne[0];
    const int rows       = x.ne[1];
    const int candidates = out.ne[0];
    const bool ids64     = ids.dtype == DType::I64;
    const bool round_out = candidates == 8192;
    if (width % 8 != 0) { throw std::invalid_argument("gather_dot_2d_q8 needs width % 8 == 0"); }
    if (rows == 6 && candidates == 8192) {
        gather_dot_q8_rows_kernel<6, true><<<candidates, kThreads, 0, stream>>>(
            static_cast<const Bf16*>(x.data), static_cast<const std::int8_t*>(codes),
            static_cast<const __half*>(scales), ids.data, ids64, nullptr,
            static_cast<float*>(out.data), width, candidates, false, 0.0F, round_out);
    } else if (rows == 1) {
        gather_dot_q8_rows_kernel<1, true><<<candidates, kThreads, 0, stream>>>(
            static_cast<const Bf16*>(x.data), static_cast<const std::int8_t*>(codes),
            static_cast<const __half*>(scales), ids.data, ids64, nullptr,
            static_cast<float*>(out.data), width, candidates, false, 0.0F, round_out);
    } else {
        throw std::invalid_argument("gather_dot_2d_q8: unsupported rows");
    }
}

namespace {
__global__ void embedding_q8_g32_kernel(const std::int32_t* __restrict__ ids,
                                        const std::int8_t* __restrict__ codes,
                                        const __half* __restrict__ scales, Bf16* __restrict__ out,
                                        int hidden, int groups, int batch) {
    const int bi = blockIdx.x;
    const int id = min(max(ids[bi], 0), 248319);
    const std::int8_t* crow = codes + static_cast<std::int64_t>(hidden) * id;
    const __half* srow      = scales + static_cast<std::int64_t>(groups) * id;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += kThreads) {
        const float v = static_cast<float>(crow[d]) * __half2float(srow[d >> 5]);
        out[d + hidden * bi] = round_bf16(v);
    }
}
} // namespace

void embedding_q8_g32(const Tensor& ids, const void* codes, const void* scales, int n, int hidden,
                      Tensor& out, cudaStream_t stream) {
    (void)n;
    const int batch = ids.ne[0];
    embedding_q8_g32_kernel<<<batch, kThreads, 0, stream>>>(
        static_cast<const std::int32_t*>(ids.data), static_cast<const std::int8_t*>(codes),
        static_cast<const __half*>(scales), static_cast<Bf16*>(out.data), hidden, hidden / 32,
        batch);
}

namespace {
__device__ __forceinline__ void unpack_q4_8(const std::uint8_t* row, const __half* srow, int d,
                                            float* wf) {
    const float sc = __half2float(srow[d >> 6]);
    const std::uint32_t word = *reinterpret_cast<const std::uint32_t*>(row + (d >> 1));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int nibble = static_cast<int>((word >> (4 * i)) & 0x0Fu);
        wf[i]            = static_cast<float>((nibble ^ 8) - 8) * sc;
    }
}

template <int Rows, bool SharedIds>
__global__ void gather_dot_q4_rows_kernel(const Bf16* __restrict__ x,
                                          const std::uint8_t* __restrict__ codes,
                                          const __half* __restrict__ scales,
                                          const void* __restrict__ ids, bool ids64,
                                          const std::uint8_t* __restrict__ mask,
                                          float* __restrict__ out, int width, int candidates,
                                          bool has_mask, float neg_fill, bool round_out) {
    __shared__ float warp_sums[kWarps][Rows];
    const int cand   = blockIdx.x;
    const int groups = width / 64;
    auto id_at = [&](int r) -> int {
        const std::int64_t at =
            cand + (SharedIds ? 0 : static_cast<std::int64_t>(candidates) * r);
        return ids64 ? static_cast<int>(static_cast<const std::int64_t*>(ids)[at])
                     : static_cast<int>(static_cast<const std::int32_t*>(ids)[at]);
    };
    float acc[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) { acc[r] = 0.0F; }
    if constexpr (SharedIds) {
        const int id            = min(max(id_at(0), 0), 248319);
        const std::uint8_t* row = codes + static_cast<std::int64_t>(width / 2) * id;
        const __half* srow      = scales + static_cast<std::int64_t>(groups) * id;
        for (int d = static_cast<int>(threadIdx.x) * 8; d < width; d += kThreads * 8) {
            float wf[8];
            unpack_q4_8(row, srow, d, wf);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float xf[8];
                unpack8(*reinterpret_cast<const uint4*>(
                            x + d + static_cast<std::int64_t>(width) * r),
                        xf);
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[r] = fmaf(xf[k], wf[k], acc[r]);
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int id            = min(max(id_at(r), 0), 248319);
            const std::uint8_t* row = codes + static_cast<std::int64_t>(width / 2) * id;
            const __half* srow      = scales + static_cast<std::int64_t>(groups) * id;
            for (int d = static_cast<int>(threadIdx.x) * 8; d < width; d += kThreads * 8) {
                float wf[8], xf[8];
                unpack_q4_8(row, srow, d, wf);
                unpack8(*reinterpret_cast<const uint4*>(
                            x + d + static_cast<std::int64_t>(width) * r),
                        xf);
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[r] = fmaf(xf[k], wf[k], acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        acc[r] = warp_sum(acc[r]);
        if ((threadIdx.x & 31) == 0) { warp_sums[threadIdx.x >> 5][r] = acc[r]; }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float v = threadIdx.x < kWarps ? warp_sums[threadIdx.x][r] : 0.0F;
            v       = warp_sum(v);
            if (threadIdx.x == 0) {
                const int at      = cand + candidates * r;
                const bool masked = has_mask && mask[at] == 0;
                out[at] = masked ? neg_fill : (round_out ? float(round_bf16(v)) : v);
            }
        }
    }
}

__global__ void embedding_q4_g64_kernel(const std::int32_t* __restrict__ ids,
                                        const std::uint8_t* __restrict__ codes,
                                        const __half* __restrict__ scales, Bf16* __restrict__ out,
                                        int hidden, int groups, int batch) {
    const int bi = blockIdx.x;
    const int id = min(max(ids[bi], 0), 248319);
    const std::uint8_t* crow = codes + static_cast<std::int64_t>(hidden / 2) * id;
    const __half* srow       = scales + static_cast<std::int64_t>(groups) * id;
    for (int d = static_cast<int>(threadIdx.x) * 2; d < hidden; d += kThreads * 2) {
        const std::uint8_t packed = crow[d >> 1];
        const float sc            = __half2float(srow[d >> 6]);
        const int q0              = ((packed & 0x0Fu) ^ 8u) - 8;
        const int q1              = (((packed >> 4) & 0x0Fu) ^ 8u) - 8;
        out[d + hidden * bi]          = round_bf16(static_cast<float>(q0) * sc);
        out[d + 1 + hidden * bi]      = round_bf16(static_cast<float>(q1) * sc);
    }
}
} // namespace

void embedding_q4_g64(const Tensor& ids, const void* codes, const void* scales, int n, int hidden,
                      Tensor& out, cudaStream_t stream) {
    (void)n;
    const int batch = ids.ne[0];
    embedding_q4_g64_kernel<<<batch, kThreads, 0, stream>>>(
        static_cast<const std::int32_t*>(ids.data), static_cast<const std::uint8_t*>(codes),
        static_cast<const __half*>(scales), static_cast<Bf16*>(out.data), hidden, hidden / 64,
        batch);
}

namespace {
// One warp per candidate: the 32 lanes sweep a row in 8-element vectors, so no block barrier is
// needed and every candidate's six (or one) dot products reduce inside its warp.
template <int Rows, bool SharedIds>
__global__ void gather_q4_warp_kernel(const Bf16* __restrict__ x, const Bf16* __restrict__ add,
                                      const std::uint8_t* __restrict__ codes,
                                      const __half* __restrict__ scales,
                                      const void* __restrict__ ids, bool ids64,
                                      const std::uint8_t* __restrict__ mask,
                                      float* __restrict__ out, int width, int candidates,
                                      bool has_mask, float neg_fill, bool round_out) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int cand = warp;
    if (cand >= candidates) { return; }
    auto id_at = [&](int r) -> int {
        const std::int64_t at =
            cand + (SharedIds ? 0 : static_cast<std::int64_t>(candidates) * r);
        return ids64 ? static_cast<int>(static_cast<const std::int64_t*>(ids)[at])
                     : static_cast<int>(static_cast<const std::int32_t*>(ids)[at]);
    };
    float acc[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) { acc[r] = 0.0F; }
    if constexpr (SharedIds) {
        const int id            = min(max(id_at(0), 0), 248319);
        const std::uint8_t* row = codes + static_cast<std::int64_t>(width / 2) * id;
        const __half* srow      = scales + static_cast<std::int64_t>(width / 64) * id;
        for (int d = lane * 8; d < width; d += 32 * 8) {
            float wf[8];
            unpack_q4_8(row, srow, d, wf);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float xf[8];
                unpack8(*reinterpret_cast<const uint4*>(
                            x + d + static_cast<std::int64_t>(width) * r),
                        xf);
                if (add != nullptr) {
                    float af[8];
                    unpack8(*reinterpret_cast<const uint4*>(
                                add + d + static_cast<std::int64_t>(width) * r),
                            af);
#pragma unroll
                    for (int k = 0; k < 8; ++k) xf[k] += af[k];
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[r] = fmaf(xf[k], wf[k], acc[r]);
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int id            = min(max(id_at(r), 0), 248319);
            const std::uint8_t* row = codes + static_cast<std::int64_t>(width / 2) * id;
            const __half* srow      = scales + static_cast<std::int64_t>(width / 64) * id;
            for (int d = lane * 8; d < width; d += 32 * 8) {
                float wf[8], xf[8];
                unpack_q4_8(row, srow, d, wf);
                unpack8(*reinterpret_cast<const uint4*>(
                            x + d + static_cast<std::int64_t>(width) * r),
                        xf);
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[r] = fmaf(xf[k], wf[k], acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
        if (lane == 0) {
            const int at      = cand + candidates * r;
            const bool masked = has_mask && mask[at] == 0;
            out[at] = masked ? neg_fill : (round_out ? float(round_bf16(acc[r])) : acc[r]);
        }
    }
}
} // namespace

void gather_dot_2d_q4(const Tensor& x, const void* codes, const void* scales, int n,
                      const Tensor& ids, Tensor& out, cudaStream_t stream) {
    (void)n;
    const int width      = x.ne[0];
    const int rows       = x.ne[1];
    const int candidates = out.ne[0];
    const bool ids64     = ids.dtype == DType::I64;
    const bool round_out = candidates == 8192;
    const unsigned blocks = static_cast<unsigned>((candidates + 7) / 8);
    if (width % 8 != 0) { throw std::invalid_argument("gather_dot_2d_q4 needs width % 8 == 0"); }
    if (rows == 6 && candidates == 8192) {
        gather_q4_warp_kernel<6, true><<<blocks, kThreads, 0, stream>>>(
            static_cast<const Bf16*>(x.data), nullptr, static_cast<const std::uint8_t*>(codes),
            static_cast<const __half*>(scales), ids.data, ids64, nullptr,
            static_cast<float*>(out.data), width, candidates, false, 0.0F, round_out);
    } else if (rows == 1) {
        gather_q4_warp_kernel<1, true><<<blocks, kThreads, 0, stream>>>(
            static_cast<const Bf16*>(x.data), nullptr, static_cast<const std::uint8_t*>(codes),
            static_cast<const __half*>(scales), ids.data, ids64, nullptr,
            static_cast<float*>(out.data), width, candidates, false, 0.0F, round_out);
    } else {
        throw std::invalid_argument("gather_dot_2d_q4: unsupported rows");
    }
}

void gather_dot_2d_q4_add(const Tensor& x, const Tensor& add, const void* codes,
                          const void* scales, int n, const Tensor& ids, Tensor& out,
                          cudaStream_t stream) {
    (void)n;
    const int width      = x.ne[0];
    const int candidates = out.ne[0];
    if (width % 8 != 0 || x.ne[1] != 1 || out.ne[1] != 1) {
        throw std::invalid_argument("gather_dot_2d_q4_add expects one row and width % 8 == 0");
    }
    const unsigned blocks = static_cast<unsigned>((candidates + 7) / 8);
    gather_q4_warp_kernel<1, true><<<blocks, kThreads, 0, stream>>>(
        static_cast<const Bf16*>(x.data), static_cast<const Bf16*>(add.data),
        static_cast<const std::uint8_t*>(codes), static_cast<const __half*>(scales), ids.data,
        ids.dtype == DType::I64, nullptr, static_cast<float*>(out.data), width, candidates, false,
        0.0F, false);
}

void gather_dot_2d_q4_masked(const Tensor& x, const void* codes, const void* scales, int n,
                             const Tensor& ids, const Tensor& mask, float neg_fill, Tensor& out,
                             cudaStream_t stream) {
    (void)n;
    const int width      = x.ne[0];
    const int rows       = x.ne[1];
    const int candidates = out.ne[0];
    const bool ids64     = ids.dtype == DType::I64;
    if (width % 8 != 0) {
        throw std::invalid_argument("gather_dot_2d_q4_masked needs width % 8 == 0");
    }
    if (rows == 6 && candidates == 512) {
        const unsigned blocks = static_cast<unsigned>((candidates + 7) / 8);
        gather_q4_warp_kernel<6, false><<<blocks, kThreads, 0, stream>>>(
            static_cast<const Bf16*>(x.data), nullptr, static_cast<const std::uint8_t*>(codes),
            static_cast<const __half*>(scales), ids.data, ids64,
            static_cast<const std::uint8_t*>(mask.data), static_cast<float*>(out.data), width,
            candidates, true, neg_fill, false);
    } else {
        throw std::invalid_argument("gather_dot_2d_q4_masked: unsupported rows");
    }
}

void gather_dot_2d_q8_masked(const Tensor& x, const void* codes, const void* scales, int n,
                             const Tensor& ids, const Tensor& mask, float neg_fill, Tensor& out,
                             cudaStream_t stream) {
    (void)n;
    const int width      = x.ne[0];
    const int rows       = x.ne[1];
    const int candidates = out.ne[0];
    const bool ids64     = ids.dtype == DType::I64;
    if (width % 8 != 0) { throw std::invalid_argument("gather_dot_2d_q8_masked needs width % 8 == 0"); }
    if (rows == 6 && candidates == 512) {
        gather_dot_q8_rows_kernel<6, false><<<candidates, kThreads, 0, stream>>>(
            static_cast<const Bf16*>(x.data), static_cast<const std::int8_t*>(codes),
            static_cast<const __half*>(scales), ids.data, ids64,
            static_cast<const std::uint8_t*>(mask.data), static_cast<float*>(out.data), width,
            candidates, true, neg_fill, false);
    } else {
        throw std::invalid_argument("gather_dot_2d_q8_masked: unsupported rows");
    }
}

void gather_dot_2d(const Tensor& x, const Tensor& w, const Tensor& ids, Tensor& out,
                   cudaStream_t stream) {
    const int width      = x.ne[0];
    const int rows       = x.ne[1];
    const int candidates = out.ne[0];
    if (rows == 6 && candidates == 8192) {
        launch_gather_rows<6, true>(x, w, ids, nullptr, out, false, 0.0F, stream);
    } else if (rows == 1 && width % 8 == 0) {
        launch_gather_rows<1, true>(x, w, ids, nullptr, out, false, 0.0F, stream);
    } else {
        gather_dot_2d_kernel<<<dim3(candidates, rows), kThreads, 0, stream>>>(
            static_cast<const Bf16*>(x.data), static_cast<const Bf16*>(w.data), ids.data,
            ids.dtype == DType::I64, nullptr, static_cast<float*>(out.data), width, rows,
            candidates, false, 0.0F);
    }
}

void qsp_core_dyn_softmax(const Tensor& core, const Tensor& dyn, float beta, Tensor& p_core,
                          Tensor& p_dyn, cudaStream_t stream) {
    const int rows = core.ne[1];
    qsp_core_dyn_softmax_kernel<<<rows, kThreads, 0, stream>>>(
        static_cast<const float*>(core.data), static_cast<const float*>(dyn.data), beta,
        static_cast<Bf16*>(p_core.data), static_cast<Bf16*>(p_dyn.data), core.ne[0], dyn.ne[0]);
}

// Split over the token axis so the core's six rows share one read of each embedding row: the
// original kernel walked all 8192 rows once per row (six times the bandwidth for the same result).
// Each thread accumulates four consecutive hidden elements from an 8-byte (4 x BF16) load.
template <int Rows>
__global__ void weighted_gather_acc_split_kernel(const Bf16* __restrict__ p,
                                                 const Bf16* __restrict__ embed,
                                                 const std::int32_t* __restrict__ ids,
                                                 float* __restrict__ partial, int hidden, int k,
                                                 int chunk) {
    const int d     = (blockIdx.x * kThreads + threadIdx.x) * 4;
    const int split = blockIdx.y;
    if (d >= hidden) { return; }
    float acc[Rows][4];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[r][j] = 0.0F;
    }
    const int begin = split * chunk;
    const int end   = min(k, begin + chunk);
    if (k == 8192) {
        for (int i = begin; i < end; ++i) {
            const int id = min(max(ids[i], 0), 248319);
            const uint2 raw =
                *reinterpret_cast<const uint2*>(embed + d + hidden * id);
            const float2 a = bf16x2_to_float2(raw.x);
            const float2 b = bf16x2_to_float2(raw.y);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float pv = float(p[i + k * r]);
                acc[r][0] = fmaf(pv, a.x, acc[r][0]);
                acc[r][1] = fmaf(pv, a.y, acc[r][1]);
                acc[r][2] = fmaf(pv, b.x, acc[r][2]);
                acc[r][3] = fmaf(pv, b.y, acc[r][3]);
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            for (int i = begin; i < end; ++i) {
                const int id = min(max(ids[i + k * r], 0), 248319);
                const uint2 raw =
                    *reinterpret_cast<const uint2*>(embed + d + hidden * id);
                const float2 a = bf16x2_to_float2(raw.x);
                const float2 b = bf16x2_to_float2(raw.y);
                const float pv = float(p[i + k * r]);
                acc[r][0] = fmaf(pv, a.x, acc[r][0]);
                acc[r][1] = fmaf(pv, a.y, acc[r][1]);
                acc[r][2] = fmaf(pv, b.x, acc[r][2]);
                acc[r][3] = fmaf(pv, b.y, acc[r][3]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float* dst = partial + (split * Rows + r) * hidden + d;
        dst[0] = acc[r][0]; dst[1] = acc[r][1]; dst[2] = acc[r][2]; dst[3] = acc[r][3];
    }
}

// The dynamic cluster's 512 candidates carry one id per row, so one block covers a row's
// four-element hidden tile and one token split (blockIdx.z selects the row): 6 x splits blocks
// instead of one block walking all six rows in sequence.
__global__ void weighted_gather_acc_dyn_kernel(const Bf16* __restrict__ p,
                                               const Bf16* __restrict__ embed,
                                               const std::int32_t* __restrict__ ids,
                                               float* __restrict__ partial, int hidden, int k,
                                               int chunk, int rows) {
    const int d     = (blockIdx.x * kThreads + threadIdx.x) * 4;
    const int split = blockIdx.y;
    const int row   = blockIdx.z;
    if (d >= hidden) { return; }
    float acc0 = 0.0F, acc1 = 0.0F, acc2 = 0.0F, acc3 = 0.0F;
    const int begin = split * chunk;
    const int end   = min(k, begin + chunk);
    for (int i = begin; i < end; ++i) {
        const int id = min(max(ids[i + k * row], 0), 248319);
        const uint2 raw = *reinterpret_cast<const uint2*>(embed + d + hidden * id);
        const float2 a  = bf16x2_to_float2(raw.x);
        const float2 b  = bf16x2_to_float2(raw.y);
        const float pv  = float(p[i + k * row]);
        acc0            = fmaf(pv, a.x, acc0);
        acc1            = fmaf(pv, a.y, acc1);
        acc2            = fmaf(pv, b.x, acc2);
        acc3            = fmaf(pv, b.y, acc3);
    }
    float* dst = partial + (split * rows + row) * hidden + d;
    dst[0] = acc0; dst[1] = acc1; dst[2] = acc2; dst[3] = acc3;
}

__global__ void weighted_gather_acc_finalize_kernel(const float* __restrict__ partial,
                                                    Bf16* __restrict__ out, int rows, int hidden,
                                                    int splits, bool accumulate) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * hidden) { return; }
    const int row = idx / hidden;
    const int d   = idx % hidden;
    float s       = accumulate ? float(out[idx]) : 0.0F;
    for (int sp = 0; sp < splits; ++sp) s += partial[(sp * rows + row) * hidden + d];
    out[idx] = round_bf16(s);
}

void weighted_gather_acc(const Tensor& p, const Tensor& embed, const Tensor& ids, Tensor& out,
                         Tensor& scratch, bool accumulate, cudaStream_t stream) {
    const int hidden = out.ne[0];
    const int rows   = out.ne[1];
    const int k      = p.ne[0];
    if (rows == 6 && (k == 8192 || k == 512) && hidden % 4 == 0) {
        const int splits = k == 8192 ? 32 : 8;
        const int chunk  = (k + splits - 1) / splits;
        const int tiles  = (hidden + kThreads * 4 - 1) / (kThreads * 4);
        if (k == 8192) {
            const dim3 grid(tiles, splits);
            weighted_gather_acc_split_kernel<6><<<grid, kThreads, 0, stream>>>(
                static_cast<const Bf16*>(p.data), static_cast<const Bf16*>(embed.data),
                static_cast<const std::int32_t*>(ids.data), static_cast<float*>(scratch.data),
                hidden, k, chunk);
        } else {
            const dim3 grid(tiles, splits, rows);
            weighted_gather_acc_dyn_kernel<<<grid, kThreads, 0, stream>>>(
                static_cast<const Bf16*>(p.data), static_cast<const Bf16*>(embed.data),
                static_cast<const std::int32_t*>(ids.data), static_cast<float*>(scratch.data),
                hidden, k, chunk, rows);
        }
        const int total = rows * hidden;
        weighted_gather_acc_finalize_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0,
                                              stream>>>(
            static_cast<const float*>(scratch.data), static_cast<Bf16*>(out.data), rows, hidden,
            splits, accumulate);
        return;
    }
    weighted_gather_acc_kernel<<<dim3(rows, (hidden + kThreads - 1) / kThreads), kThreads, 0,
                                 stream>>>(
        static_cast<const Bf16*>(p.data), static_cast<const Bf16*>(embed.data),
        static_cast<const std::int32_t*>(ids.data), static_cast<Bf16*>(out.data), hidden, k);
}

namespace {
__device__ __forceinline__ void unpack_i8x4(const std::int32_t q4, const float sc, float* v) {
    v[0] = static_cast<float>(static_cast<std::int8_t>(q4 & 0xff)) * sc;
    v[1] = static_cast<float>(static_cast<std::int8_t>((q4 >> 8) & 0xff)) * sc;
    v[2] = static_cast<float>(static_cast<std::int8_t>((q4 >> 16) & 0xff)) * sc;
    v[3] = static_cast<float>(static_cast<std::int8_t>((q4 >> 24) & 0xff)) * sc;
}

template <int Rows>
__global__ void weighted_gather_acc_q8_core_kernel(const Bf16* __restrict__ p,
                                                   const std::int8_t* __restrict__ codes,
                                                   const __half* __restrict__ scales,
                                                   const std::int32_t* __restrict__ ids,
                                                   float* __restrict__ partial, int hidden, int k,
                                                   int chunk) {
    const int d     = (blockIdx.x * kThreads + threadIdx.x) * 4;
    const int split = blockIdx.y;
    if (d >= hidden) { return; }
    const int groups = hidden / 32;
    float acc[Rows][4];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[r][j] = 0.0F;
    }
    const int begin = split * chunk;
    const int end   = min(k, begin + chunk);
    for (int i = begin; i < end; ++i) {
        const int id        = min(max(ids[i], 0), 248319);
        const std::int32_t q4 =
            *reinterpret_cast<const std::int32_t*>(codes + static_cast<std::int64_t>(hidden) * id + d);
        const float sc = __half2float(scales[static_cast<std::int64_t>(groups) * id + (d >> 5)]);
        float v[4];
        unpack_i8x4(q4, sc, v);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float pv = float(p[i + k * r]);
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[r][j] = fmaf(pv, v[j], acc[r][j]);
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float* dst = partial + (split * Rows + r) * hidden + d;
        dst[0] = acc[r][0]; dst[1] = acc[r][1]; dst[2] = acc[r][2]; dst[3] = acc[r][3];
    }
}

__global__ void weighted_gather_acc_q8_dyn_kernel(const Bf16* __restrict__ p,
                                                  const std::int8_t* __restrict__ codes,
                                                  const __half* __restrict__ scales,
                                                  const std::int32_t* __restrict__ ids,
                                                  float* __restrict__ partial, int hidden, int k,
                                                  int chunk, int rows) {
    const int d     = (blockIdx.x * kThreads + threadIdx.x) * 4;
    const int split = blockIdx.y;
    const int row   = blockIdx.z;
    if (d >= hidden) { return; }
    const int groups = hidden / 32;
    float acc0 = 0.0F, acc1 = 0.0F, acc2 = 0.0F, acc3 = 0.0F;
    const int begin = split * chunk;
    const int end   = min(k, begin + chunk);
    for (int i = begin; i < end; ++i) {
        const int at        = i + k * row;
        const int id        = min(max(ids[at], 0), 248319);
        const std::int32_t q4 =
            *reinterpret_cast<const std::int32_t*>(codes + static_cast<std::int64_t>(hidden) * id + d);
        const float sc = __half2float(scales[static_cast<std::int64_t>(groups) * id + (d >> 5)]);
        float v[4];
        unpack_i8x4(q4, sc, v);
        const float pv = float(p[at]);
        acc0           = fmaf(pv, v[0], acc0);
        acc1           = fmaf(pv, v[1], acc1);
        acc2           = fmaf(pv, v[2], acc2);
        acc3           = fmaf(pv, v[3], acc3);
    }
    float* dst = partial + (split * rows + row) * hidden + d;
    dst[0] = acc0; dst[1] = acc1; dst[2] = acc2; dst[3] = acc3;
}
} // namespace

void weighted_gather_acc_q8(const Tensor& p, const void* codes, const void* scales,
                            const Tensor& ids, Tensor& out, Tensor& scratch, bool accumulate,
                            cudaStream_t stream) {
    const int hidden = out.ne[0];
    const int rows   = out.ne[1];
    const int k      = p.ne[0];
    if (rows != 6 || (k != 8192 && k != 512) || hidden % 4 != 0) {
        throw std::invalid_argument("weighted_gather_acc_q8: unsupported geometry");
    }
    const int splits = k == 8192 ? 32 : 8;
    const int chunk  = (k + splits - 1) / splits;
    const int tiles  = (hidden + kThreads * 4 - 1) / (kThreads * 4);
    if (k == 8192) {
        const dim3 grid(tiles, splits);
        weighted_gather_acc_q8_core_kernel<6><<<grid, kThreads, 0, stream>>>(
            static_cast<const Bf16*>(p.data), static_cast<const std::int8_t*>(codes),
            static_cast<const __half*>(scales), static_cast<const std::int32_t*>(ids.data),
            static_cast<float*>(scratch.data), hidden, k, chunk);
    } else {
        const dim3 grid(tiles, splits, rows);
        weighted_gather_acc_q8_dyn_kernel<<<grid, kThreads, 0, stream>>>(
            static_cast<const Bf16*>(p.data), static_cast<const std::int8_t*>(codes),
            static_cast<const __half*>(scales), static_cast<const std::int32_t*>(ids.data),
            static_cast<float*>(scratch.data), hidden, k, chunk, rows);
    }
    const int total = rows * hidden;
    weighted_gather_acc_finalize_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<const float*>(scratch.data), static_cast<Bf16*>(out.data), rows, hidden,
        splits, accumulate);
}

namespace {
__device__ __forceinline__ void unpack_q4x4(const std::uint16_t packed, const float sc,
                                            float* v) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int nibble = static_cast<int>((packed >> (4 * i)) & 0x0Fu);
        v[i]             = static_cast<float>((nibble ^ 8) - 8) * sc;
    }
}

template <int Rows>
__global__ void weighted_gather_acc_q4_core_kernel(const Bf16* __restrict__ p,
                                                   const std::uint8_t* __restrict__ codes,
                                                   const __half* __restrict__ scales,
                                                   const std::int32_t* __restrict__ ids,
                                                   float* __restrict__ partial, int hidden, int k,
                                                   int chunk) {
    extern __shared__ float sp[];
    const int d     = (blockIdx.x * kThreads + threadIdx.x) * 4;
    const int split = blockIdx.y;
    const int begin = split * chunk;
    const int end   = min(k, begin + chunk);
    for (int idx = static_cast<int>(threadIdx.x); idx < Rows * chunk; idx += kThreads) {
        const int r = idx / chunk;
        const int i = idx - r * chunk;
        sp[idx]     = begin + i < k ? float(p[begin + i + k * r]) : 0.0F;
    }
    __syncthreads();
    if (d >= hidden) { return; }
    const int groups = hidden / 64;
    float acc[Rows][4];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[r][j] = 0.0F;
    }
    for (int i = begin; i < end; ++i) {
        const int id               = min(max(ids[i], 0), 248319);
        const std::uint16_t packed = *reinterpret_cast<const std::uint16_t*>(
            codes + static_cast<std::int64_t>(hidden / 2) * id + (d >> 1));
        const float sc = __half2float(scales[static_cast<std::int64_t>(groups) * id + (d >> 6)]);
        float v[4];
        unpack_q4x4(packed, sc, v);
        const int li = i - begin;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float pv = sp[r * chunk + li];
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[r][j] = fmaf(pv, v[j], acc[r][j]);
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float* dst = partial + (split * Rows + r) * hidden + d;
        dst[0] = acc[r][0]; dst[1] = acc[r][1]; dst[2] = acc[r][2]; dst[3] = acc[r][3];
    }
}

__global__ void weighted_gather_acc_q4_dyn_kernel(const Bf16* __restrict__ p,
                                                  const std::uint8_t* __restrict__ codes,
                                                  const __half* __restrict__ scales,
                                                  const std::int32_t* __restrict__ ids,
                                                  float* __restrict__ partial, int hidden, int k,
                                                  int chunk, int rows) {
    extern __shared__ float sp[];
    const int d     = (blockIdx.x * kThreads + threadIdx.x) * 4;
    const int split = blockIdx.y;
    const int row   = blockIdx.z;
    const int begin = split * chunk;
    const int end   = min(k, begin + chunk);
    for (int idx = static_cast<int>(threadIdx.x); idx < chunk; idx += kThreads) {
        sp[idx] = begin + idx < k ? float(p[begin + idx + k * row]) : 0.0F;
    }
    __syncthreads();
    if (d >= hidden) { return; }
    const int groups = hidden / 64;
    float acc0 = 0.0F, acc1 = 0.0F, acc2 = 0.0F, acc3 = 0.0F;
    for (int i = begin; i < end; ++i) {
        const int at               = i + k * row;
        const int id               = min(max(ids[at], 0), 248319);
        const std::uint16_t packed = *reinterpret_cast<const std::uint16_t*>(
            codes + static_cast<std::int64_t>(hidden / 2) * id + (d >> 1));
        const float sc = __half2float(scales[static_cast<std::int64_t>(groups) * id + (d >> 6)]);
        float v[4];
        unpack_q4x4(packed, sc, v);
        const float pv = sp[i - begin];
        acc0           = fmaf(pv, v[0], acc0);
        acc1           = fmaf(pv, v[1], acc1);
        acc2           = fmaf(pv, v[2], acc2);
        acc3           = fmaf(pv, v[3], acc3);
    }
    float* dst = partial + (split * rows + row) * hidden + d;
    dst[0] = acc0; dst[1] = acc1; dst[2] = acc2; dst[3] = acc3;
}
} // namespace

void weighted_gather_acc_q4(const Tensor& p, const void* codes, const void* scales,
                            const Tensor& ids, Tensor& out, Tensor& scratch, bool accumulate,
                            cudaStream_t stream) {
    const int hidden = out.ne[0];
    const int rows   = out.ne[1];
    const int k      = p.ne[0];
    if (rows != 6 || (k != 8192 && k != 512) || hidden % 4 != 0) {
        throw std::invalid_argument("weighted_gather_acc_q4: unsupported geometry");
    }
    const int splits = k == 8192 ? 32 : 8;
    const int chunk  = (k + splits - 1) / splits;
    const int tiles  = (hidden + kThreads * 4 - 1) / (kThreads * 4);
    if (k == 8192) {
        const dim3 grid(tiles, splits);
        const std::size_t sp_bytes = std::size_t(rows) * chunk * sizeof(float);
        weighted_gather_acc_q4_core_kernel<6><<<grid, kThreads, sp_bytes, stream>>>(
            static_cast<const Bf16*>(p.data), static_cast<const std::uint8_t*>(codes),
            static_cast<const __half*>(scales), static_cast<const std::int32_t*>(ids.data),
            static_cast<float*>(scratch.data), hidden, k, chunk);
    } else {
        const dim3 grid(tiles, splits, rows);
        const std::size_t sp_bytes = std::size_t(chunk) * sizeof(float);
        weighted_gather_acc_q4_dyn_kernel<<<grid, kThreads, sp_bytes, stream>>>(
            static_cast<const Bf16*>(p.data), static_cast<const std::uint8_t*>(codes),
            static_cast<const __half*>(scales), static_cast<const std::int32_t*>(ids.data),
            static_cast<float*>(scratch.data), hidden, k, chunk, rows);
    }
    const int total = rows * hidden;
    weighted_gather_acc_finalize_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<const float*>(scratch.data), static_cast<Bf16*>(out.data), rows, hidden,
        splits, accumulate);
}

namespace {
// The first shortlist pass: each block scans 1,024 consecutive vocabulary rows (four adjacent
// values a thread, coalesced) and emits its top eight keys by eight block-wide maxima. The keys
// are (ordered score << 32) | ~token, the same order the radix sort below uses.
__global__ void shortlist_first(const Bf16* __restrict__ logits, int domain, int tiles,
                                unsigned long long* __restrict__ partial) {
    __shared__ unsigned long long warp_best[kWarps];
    __shared__ unsigned long long block_best;
    const int tid  = static_cast<int>(threadIdx.x);
    const int base = static_cast<int>(blockIdx.x) * 1024;
    unsigned long long mine[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v  = base + tid * 4 + i;
        mine[i]      = 0ULL;
        if (v < domain) {
            const float score = float(logits[blockIdx.y * 248320 + v]);
            const unsigned bits = __float_as_uint(score == 0.0F ? 0.0F : score);
            const unsigned ordered = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
            mine[i] = (static_cast<unsigned long long>(ordered) << 32) | ~static_cast<unsigned>(v);
        }
    }
#pragma unroll
    for (int round = 0; round < 8; ++round) {
        unsigned long long best = mine[0];
#pragma unroll
        for (int i = 1; i < 4; ++i) best = max(best, mine[i]);
        for (int off = 16; off > 0; off >>= 1) {
            const unsigned long long other = __shfl_xor_sync(0xffffffffu, best, off);
            if (other > best) best = other;
        }
        if ((tid & 31) == 0) warp_best[tid >> 5] = best;
        __syncthreads();
        if (tid < 32) {
            unsigned long long v = tid < kWarps ? warp_best[tid] : 0ULL;
            for (int off = 16; off > 0; off >>= 1) {
                const unsigned long long other = __shfl_xor_sync(0xffffffffu, v, off);
                if (other > v) v = other;
            }
            if (tid == 0) block_best = v;
        }
        __syncthreads();
        const unsigned long long top = block_best;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (mine[i] == top) mine[i] = 0ULL;
        }
        if (tid == 0) {
            partial[blockIdx.y * tiles * 8 + blockIdx.x * 8 + round] = top;
        }
    }
}
} // namespace

void fast_vocab_topk(const Tensor& logits, Tensor& ids, Tensor& scratch, int domain,
                     cudaStream_t stream) {
    constexpr int tiles = (248320 + 1023) / 1024;
    auto* partial       = static_cast<unsigned long long*>(scratch.data);
    shortlist_first<<<dim3(tiles, logits.ne[1]), 256, 0, stream>>>(
        static_cast<const Bf16*>(logits.data), domain, tiles, partial);
    shortlist<8, false><<<dim3(1, logits.ne[1]), 256, 0, stream>>>(nullptr, domain, tiles, partial,
                                                                   static_cast<int*>(ids.data));
}

void innovation(const Tensor& e, const Tensor& predicted, const Tensor& spine, int step,
                const Tensor& ew, const Tensor& sw, Tensor& out, cudaStream_t stream) {
    innovation_kernel<<<2, 256, 0, stream>>>(
        static_cast<const Bf16*>(e.data), static_cast<const Bf16*>(predicted.data) + step * 2048,
        static_cast<const float*>(spine.data) + step * 512, static_cast<const Bf16*>(ew.data),
        static_cast<const Bf16*>(sw.data), static_cast<Bf16*>(out.data));
}

void fold_weight(const Tensor& w, const Tensor& scale, int hop, Tensor& out) {
    fold_kernel<<<w.numel() / 256, 256>>>(
        static_cast<const Bf16*>(w.data), hop < 0 ? static_cast<const Bf16*>(scale.data) : nullptr,
        hop < 0 ? nullptr : static_cast<const float*>(scale.data) + hop, w.ne[0],
        static_cast<Bf16*>(out.data));
}

void dyn_cluster_ids(const Tensor& cluster, const Tensor& tokens, const Tensor& novel, Tensor& ids,
                     Tensor& out_novel, cudaStream_t stream) {
    const int cap  = tokens.ne[0];
    const int rows = cluster.ne[1];
    dyn_cluster_ids_kernel<<<rows, kThreads, 0, stream>>>(
        static_cast<const std::int32_t*>(cluster.data),
        static_cast<const std::int32_t*>(tokens.data), static_cast<const int*>(novel.data),
        static_cast<std::int32_t*>(ids.data), static_cast<std::uint8_t*>(out_novel.data), cap);
}

void take_columns(const Tensor& src, Tensor& dst, std::int32_t dst_columns, cudaStream_t stream) {
    const int hidden   = src.ne[0];
    const int src_cols = src.ne[1];
    const int rows     = src.ne[2];
    take_columns_kernel<<<rows, kThreads, 0, stream>>>(static_cast<const Bf16*>(src.data),
                                                       static_cast<Bf16*>(dst.data), hidden,
                                                       src_cols, dst_columns);
}

void take_column(const Tensor& src, Tensor& dst, std::int32_t index, cudaStream_t stream) {
    const int hidden = src.ne[0];
    const int cols   = src.ne[1];
    const int rows   = src.ne[2];
    take_column_kernel<<<rows, kThreads, 0, stream>>>(
        static_cast<const Bf16*>(src.data), static_cast<Bf16*>(dst.data), hidden, cols, index);
}

void sampling_params(const ops::SamplingConfig* configs, Tensor& temps, Tensor& top_ks,
                     Tensor& top_ps, Tensor& min_ps, Tensor& greedy, cudaStream_t stream) {
    const int rows   = temps.ne[0];
    const int blocks = (rows + 255) / 256;
    sampling_params_kernel<<<blocks, 256, 0, stream>>>(
        configs, static_cast<float*>(temps.data), static_cast<std::int32_t*>(top_ks.data),
        static_cast<float*>(top_ps.data), static_cast<float*>(min_ps.data),
        static_cast<std::uint8_t*>(greedy.data), rows);
}

void commit_target(const Tensor& features, const Tensor& positions, const Tensor& counts,
                   const Tensor& selected, Tensor hidden, Tensor aux, Tensor b34, Tensor b38,
                   Tensor valid, Tensor slots, Tensor lengths, cudaStream_t stream) {
    commit_target_kernel<<<6, 256, 0, stream>>>(
        static_cast<const Bf16*>(features.data), static_cast<const int*>(positions.data),
        static_cast<const int*>(counts.data), static_cast<const int*>(selected.data),
        static_cast<Bf16*>(hidden.data), static_cast<Bf16*>(aux.data), static_cast<Bf16*>(b34.data),
        static_cast<Bf16*>(b38.data), static_cast<int*>(valid.data), static_cast<int*>(slots.data),
        static_cast<int*>(lengths.data));
}

void assemble_anchor_columns(const Tensor& anchor, const Tensor& proposals, Tensor& out,
                             cudaStream_t stream) {
    const int hidden = anchor.ne[0];
    const int rows   = anchor.ne[1];
    assemble_anchor_columns_kernel<<<rows, kThreads, 0, stream>>>(
        static_cast<const Bf16*>(anchor.data), static_cast<const Bf16*>(proposals.data),
        static_cast<Bf16*>(out.data), hidden);
}

void qsp_write_back(const Tensor& h_rows, const Tensor& projected, const Tensor& ctx_next,
                    const Tensor& valid, const Tensor& next_norm, float write_scale, float eps,
                    Tensor& h_out, Tensor& hn_out, bool has_ctx, bool do_norm,
                    cudaStream_t stream) {
    const int hidden  = h_rows.ne[0];
    const int columns = h_rows.ne[1] / h_rows.ne[2] * h_rows.ne[2];
    (void)columns;
    qsp_write_back_kernel<<<h_rows.ne[1] * h_rows.ne[2], kThreads, 0, stream>>>(
        static_cast<const Bf16*>(h_rows.data), static_cast<const Bf16*>(projected.data),
        has_ctx ? static_cast<const Bf16*>(ctx_next.data) : nullptr,
        static_cast<const std::uint8_t*>(valid.data), static_cast<const Bf16*>(next_norm.data),
        write_scale, eps, static_cast<Bf16*>(h_out.data), static_cast<Bf16*>(hn_out.data), has_ctx,
        do_norm, hidden);
}

void gather_dot_2d_masked(const Tensor& x, const Tensor& w, const Tensor& ids, const Tensor& mask,
                          float neg_fill, Tensor& out, cudaStream_t stream) {
    const int width      = x.ne[0];
    const int rows       = x.ne[1];
    const int candidates = out.ne[0];
    if (rows == 6 && candidates == 512 && width % 8 == 0) {
        launch_gather_rows<6, false>(x, w, ids, static_cast<const std::uint8_t*>(mask.data), out,
                                     true, neg_fill, stream);
    } else if (rows == 1 && width % 8 == 0) {
        launch_gather_rows<1, true>(x, w, ids, static_cast<const std::uint8_t*>(mask.data), out,
                                    true, neg_fill, stream);
    } else {
        gather_dot_2d_kernel<<<dim3(candidates, rows), kThreads, 0, stream>>>(
            static_cast<const Bf16*>(x.data), static_cast<const Bf16*>(w.data), ids.data,
            ids.dtype == DType::I64, static_cast<const std::uint8_t*>(mask.data),
            static_cast<float*>(out.data), width, rows, candidates, true, neg_fill);
    }
}

void topk2(const Tensor& logits, Tensor& out, cudaStream_t stream) {
    const int n    = logits.ne[0];
    const int rows = logits.ne[1];
    topk2_kernel<<<rows, kThreads, 0, stream>>>(static_cast<const Bf16*>(logits.data),
                                                static_cast<std::int32_t*>(out.data), n, rows);
}

void pfx7_kv_store_and_attn(const Tensor& qkv, Tensor& k_plane, Tensor& v_plane,
                            const Tensor& alibi, Tensor& ao, std::int32_t step,
                            cudaStream_t stream) {
    const int rows  = qkv.ne[1];
    const int heads = ao.ne[0] / 128;
    pfx7_kernel<<<dim3(rows, heads), 128, 0, stream>>>(
        static_cast<const Bf16*>(qkv.data), static_cast<float*>(k_plane.data),
        static_cast<float*>(v_plane.data), static_cast<const float*>(alibi.data),
        static_cast<Bf16*>(ao.data), step, heads);
}

void add_and_rmsnorm(const Tensor& a, const Tensor& b, const Tensor& w, float eps, Tensor& sum,
                     Tensor& normed, cudaStream_t stream) {
    const int width = a.ne[0];
    const int rows  = a.ne[1];
    add_and_rmsnorm_kernel<<<rows, kThreads, 0, stream>>>(
        static_cast<const Bf16*>(a.data), static_cast<const Bf16*>(b.data),
        static_cast<const Bf16*>(w.data), static_cast<Bf16*>(sum.data),
        static_cast<Bf16*>(normed.data), eps, width);
}

void cand_topk_topp_sample(const Tensor& scores, const Tensor& ids, const Tensor& temps,
                           const Tensor& top_ks, const Tensor& top_ps, const Tensor& min_ps,
                           const Tensor& greedy, const ops::SamplingConfig* configs,
                           const Tensor& positions, int step, Tensor& probs, Tensor& out_tokens,
                           float* confidence, cudaStream_t stream) {
    const int k    = scores.ne[0];
    const int rows = scores.ne[1];
    cand_sample_kernel<<<rows, kThreads, 0, stream>>>(
        static_cast<const float*>(scores.data), static_cast<const std::int32_t*>(ids.data),
        static_cast<const float*>(temps.data), static_cast<const std::int32_t*>(top_ks.data),
        static_cast<const float*>(top_ps.data), static_cast<const float*>(min_ps.data),
        static_cast<const std::uint8_t*>(greedy.data), configs,
        static_cast<const int*>(positions.data), step, static_cast<float*>(probs.data),
        static_cast<std::int32_t*>(out_tokens.data), k, confidence);
}

void tail_norm_cat(const Tensor& h, const Tensor& e, const Tensor& w, const Tensor& hn_w,
                   const Tensor& en_w, const Tensor& ln_w, float eps, Tensor& cat,
                   cudaStream_t stream) {
    const int hidden = h.ne[0];
    const int rows   = h.ne[1];
    tail_norm_cat_kernel<<<rows, kThreads, 0, stream>>>(
        static_cast<const Bf16*>(h.data), static_cast<const Bf16*>(e.data),
        static_cast<const Bf16*>(w.data), static_cast<const Bf16*>(hn_w.data),
        static_cast<const Bf16*>(en_w.data), static_cast<const Bf16*>(ln_w.data),
        static_cast<Bf16*>(cat.data), eps, hidden);
}

void taps6_fusion(const Tensor& taps6, const Tensor& probs, const Tensor* base, Tensor& out,
                  cudaStream_t stream) {
    const std::int32_t hidden = taps6.ne[0];
    const std::int32_t rows   = taps6.ne[2];
    taps6_fusion_kernel<<<dim3(rows, 5), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(taps6.data), static_cast<const float*>(probs.data),
        base != nullptr ? static_cast<const Bf16*>(base->data) : nullptr,
        static_cast<Bf16*>(out.data), hidden, rows);
}

void softmax_transpose(const Tensor& fusion, Tensor& out, cudaStream_t stream) {
    softmax_transpose_kernel<<<1, 32, 0, stream>>>(static_cast<const float*>(fusion.data),
                                                   static_cast<float*>(out.data));
}

void slot_bmm(const Tensor& lat, const Tensor& up, Tensor& out, cudaStream_t stream) {
    const std::int32_t hidden = up.ne[0];
    const std::int32_t rows   = lat.ne[2];
    slot_bmm_kernel<<<dim3(rows, 6, (hidden + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(lat.data), static_cast<const Bf16*>(up.data),
        static_cast<Bf16*>(out.data), hidden, lat.ne[0]);
}

void aux5_rmsnorm(const Tensor& aux_prev, const Tensor& valid, const Tensor& aux_norm, float eps,
                  Tensor& out, cudaStream_t stream) {
    const int hidden = aux_prev.ne[0];
    const int rows   = aux_prev.ne[2];
    aux5_rmsnorm_kernel<<<dim3(rows, 5), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(aux_prev.data), static_cast<const std::uint8_t*>(valid.data),
        static_cast<const Bf16*>(aux_norm.data), eps, static_cast<Bf16*>(out.data), hidden);
}

void entry_dual_eh_norm(const Tensor& token_rows, const Tensor& hidden, const Tensor& valid,
                        const Tensor& mtp_ew, const Tensor& mtp_hw, const Tensor& si_ew,
                        const Tensor& si_hw, float eps, Tensor& mtp_cat, Tensor& si_cat,
                        Tensor& anc_rms, cudaStream_t stream) {
    const int rows  = token_rows.ne[1];
    const int width = token_rows.ne[0];
    entry_dual_eh_norm_kernel<<<rows, kThreads, 0, stream>>>(
        static_cast<const Bf16*>(token_rows.data), static_cast<const Bf16*>(hidden.data),
        static_cast<const std::uint8_t*>(valid.data), static_cast<const Bf16*>(mtp_ew.data),
        static_cast<const Bf16*>(mtp_hw.data), static_cast<const Bf16*>(si_ew.data),
        static_cast<const Bf16*>(si_hw.data), eps, static_cast<Bf16*>(mtp_cat.data),
        static_cast<Bf16*>(si_cat.data), static_cast<float*>(anc_rms.data), width);
}

void slot_init_assemble(const Tensor& e, const Tensor& mtp_delta, const Tensor& tail_delta,
                        const Tensor& si_embed, const Tensor& anc_rms, const Tensor& valid,
                        const Tensor& ctx0, const Tensor& in_norm, float eps, Tensor& h, Tensor& hn,
                        cudaStream_t stream) {
    const int rows  = e.ne[1];
    const int width = e.ne[0];
    const int slots = h.ne[1];
    slot_init_kernel<<<dim3(rows, slots), kThreads, 0, stream>>>(
        static_cast<const Bf16*>(e.data), static_cast<const Bf16*>(mtp_delta.data),
        static_cast<const Bf16*>(tail_delta.data), static_cast<const Bf16*>(si_embed.data),
        static_cast<const float*>(anc_rms.data), static_cast<const std::uint8_t*>(valid.data),
        static_cast<const Bf16*>(ctx0.data), static_cast<const Bf16*>(in_norm.data), eps,
        static_cast<Bf16*>(h.data), static_cast<Bf16*>(hn.data), width, slots);
}

void conv2_prep(const Tensor& x, const Tensor& projection, const Tensor& base, const Tensor& steer,
                bool has_steer, Tensor& out, Tensor& query, Tensor& key_value,
                cudaStream_t stream) {
    const int hidden = x.ne[0], width = x.ne[1], batch = x.ne[2];
    conv2_prep_kernel<<<width * batch, kThreads, 0, stream>>>(
        static_cast<const Bf16*>(x.data), static_cast<const Bf16*>(projection.data),
        static_cast<const Bf16*>(base.data),
        has_steer ? static_cast<const Bf16*>(steer.data) : nullptr, has_steer,
        static_cast<Bf16*>(out.data), static_cast<Bf16*>(query.data),
        static_cast<Bf16*>(key_value.data), hidden, width, batch);
}

void conv2_finish(const Tensor& sub, const Tensor& projection, const Tensor& base,
                  const Tensor& residual, const Tensor& extra, bool has_extra,
                  const Tensor& norm_weight, bool do_norm, float eps, Tensor& out, Tensor& normed,
                  cudaStream_t stream) {
    const int hidden = sub.ne[0], width = sub.ne[1], batch = sub.ne[2];
    conv2_finish_kernel<<<width * batch, kThreads, 0, stream>>>(
        static_cast<const Bf16*>(sub.data), static_cast<const Bf16*>(projection.data),
        static_cast<const Bf16*>(base.data), static_cast<const Bf16*>(residual.data),
        has_extra ? static_cast<const Bf16*>(extra.data) : nullptr, has_extra,
        static_cast<const Bf16*>(norm_weight.data), do_norm, eps, static_cast<Bf16*>(out.data),
        static_cast<Bf16*>(normed.data), hidden, width, batch);
}

} // namespace ninfer::models::dspine::detail
