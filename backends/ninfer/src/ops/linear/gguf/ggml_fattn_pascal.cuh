#pragma once

// NInfer-native SIMT tiled FlashAttention for Pascal (sm_60, sm_61): FP32 queries against an FP16
// key/value cache under an FP16 additive mask, with optional per-head sink logits and optional
// ring-ordered key-block windows. Serves Gemma 4 (head widths 256 and 512) and Flint (head width
// 128) within Pascal's 48 KiB per-block shared-memory limit and with zero external workspace.
//
// Each CTA of 256 threads (8 warps) owns TileRows query tokens across GroupHeads query heads of
// one KV head (Bq = TileRows * GroupHeads rows total), stages Q in FP32 once for the CTA, and
// streams 32-key blocks through a 128-element padded half2 staging tile (stride 65 half2s, 8.125
// KiB) in chunks of 128 head dimensions. QK^T broadcasts Q uniformly across lanes while lane ck
// reads key ck conflict-free; online softmax updates in FP32 with -inf guards; PV broadcasts P
// uniformly while lane l reads dims (2*l, 2*l+1) and (2*l+64, 2*l+65) conflict-free and writes
// coalesced float2 outputs.

#include "ggml_bridge_internal.cuh"
#include "ggml_fattn.h"
#include "ggml-cuda/fattn-common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::gguf::pascal {

inline constexpr int kThreads  = 256;
inline constexpr int kWarps    = kThreads / 32;
inline constexpr int kKeyBlock = 32;
inline constexpr int kSubD     = 128;

template <int D>
struct TileShape;

template <>
struct TileShape<128> {
    static constexpr int kTileRows   = 4;
    static constexpr int kGroupHeads = 8;
};

template <>
struct TileShape<256> {
    static constexpr int kTileRows   = 8;
    static constexpr int kGroupHeads = 2;
};

template <>
struct TileShape<512> {
    static constexpr int kTileRows   = 2;
    static constexpr int kGroupHeads = 8;
};

template <int D, int TileRows, int GroupHeads>
__launch_bounds__(kThreads) __global__
    void flash_attention_kernel(const float* __restrict__ q, std::int64_t q_token_stride,
                                const char* __restrict__ k_ptr, const char* __restrict__ v_ptr,
                                std::int64_t row_bytes, std::int64_t head_bytes,
                                const half* __restrict__ mask, std::int64_t mask_row_halves,
                                const float* __restrict__ sinks, const int* __restrict__ windows,
                                float* __restrict__ out, float scale, int tokens, int query_heads,
                                int kv_heads, int slots, ggml_cuda_fattn_kv_span span) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    constexpr int kBq          = TileRows * GroupHeads;
    constexpr int kRowsPerWarp = kBq / kWarps;
    constexpr int kChunks      = D / kSubD;
    constexpr int kSubD2       = kSubD / 2;
    constexpr int kKvStride2   = kSubD2 + 1; // 65 uint32_t (half2) words: zero bank conflicts
    static_assert(D % kSubD == 0, "head_dim must be a multiple of 128");
    static_assert(kBq % kWarps == 0, "CTA query rows must divide evenly across 8 warps");
    static_assert(sizeof(float2) * kBq * (D / 2) + sizeof(std::uint32_t) * kKeyBlock * kKvStride2 +
                          sizeof(float) * kBq * kKeyBlock <=
                      48 * 1024,
                  "Pascal FlashAttention shared memory must fit within 48 KiB");

    __shared__ float2 q_s[kBq][D / 2];
    __shared__ std::uint32_t kv_s[kKeyBlock][kKvStride2];
    __shared__ float p_s[kBq][kKeyBlock];

    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int t_base    = static_cast<int>(blockIdx.x) * TileRows;
    const int gqa_ratio = query_heads / kv_heads;
    const int z_gqa     = gqa_ratio / GroupHeads;
    const int kv_head   = static_cast<int>(blockIdx.y) / z_gqa;
    const int gqa_group = static_cast<int>(blockIdx.y) - kv_head * z_gqa;
    const int h_base    = kv_head * gqa_ratio + gqa_group * GroupHeads;

    // Stage the CTA's Q rows once in FP32.
    constexpr int kQPairs = kBq * (D / 2);
    for (int idx = tid; idx < kQPairs; idx += kThreads) {
        const int qr = idx / (D / 2);
        const int d2 = idx - qr * (D / 2);
        const int tr = qr / GroupHeads;
        const int gh = qr - tr * GroupHeads;
        const int t  = t_base + tr;
        const int h  = h_base + gh;
        if (t < tokens) {
            q_s[qr][d2] = *reinterpret_cast<const float2*>(
                q + std::int64_t(t) * q_token_stride + std::int64_t(h) * D + 2 * d2);
        } else {
            q_s[qr][d2] = make_float2(0.0f, 0.0f);
        }
    }
    __syncthreads();

    const char* const k_head = k_ptr + std::int64_t(kv_head) * head_bytes;
    const char* const v_head = v_ptr + std::int64_t(kv_head) * head_bytes;

    const int total_blocks = slots / kKeyBlock;
    int first_block        = 0;
    int block_count        = total_blocks;
    if (windows != nullptr) {
        first_block = windows[2 * static_cast<int>(blockIdx.x)];
        block_count = windows[2 * static_cast<int>(blockIdx.x) + 1];
    }

    const int qr0 = warp * kRowsPerWarp;
    float m[kRowsPerWarp];
    float l[kRowsPerWarp];
    float out_acc[kRowsPerWarp][kChunks][4];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        m[r] = -INFINITY;
        l[r] = 0.0f;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            out_acc[r][c][0] = 0.0f;
            out_acc[r][c][1] = 0.0f;
            out_acc[r][c][2] = 0.0f;
            out_acc[r][c][3] = 0.0f;
        }
    }

    const auto stage_kv_chunk = [&](const char* head_ptr, int s_base, int chunk) {
        const std::int64_t d_byte_off = std::int64_t(chunk) * (kSubD * 2);
        // 32 key rows * 16 uint4s (128 halves) = 512 uint4s -> 2 iterations per thread.
#pragma unroll
        for (int i = tid; i < kKeyBlock * (kSubD / 8); i += kThreads) {
            const int s      = i >> 4;
            const int v4     = i & 15;
            const auto* src = head_ptr + std::int64_t(s_base + s) * row_bytes + d_byte_off + v4 * 16;
            const uint4 word = span.contains(s_base + s) ? *reinterpret_cast<const uint4*>(src)
                                                        : make_uint4(0, 0, 0, 0);
            kv_s[s][4 * v4 + 0] = word.x;
            kv_s[s][4 * v4 + 1] = word.y;
            kv_s[s][4 * v4 + 2] = word.z;
            kv_s[s][4 * v4 + 3] = word.w;
        }
    };

    for (int bi = 0; bi < block_count; ++bi) {
        int kb = first_block + bi;
        if (kb >= total_blocks) { kb -= total_blocks; }
        const int s_base = kb * kKeyBlock;

        float score[kRowsPerWarp];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) { score[r] = 0.0f; }

        // QK^T over D in 128-element chunks.
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            stage_kv_chunk(k_head, s_base, c);
            __syncthreads();
#pragma unroll 4
            for (int d2 = 0; d2 < kSubD2; ++d2) {
                half2 kh;
                *reinterpret_cast<std::uint32_t*>(&kh) = kv_s[lane][d2];
                const float2 kf                        = __half22float2(kh);
#pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    const float2 qf = q_s[qr0 + r][c * kSubD2 + d2];
                    score[r]        = fmaf(qf.y, kf.y, fmaf(qf.x, kf.x, score[r]));
                }
            }
            __syncthreads();
        }

        // Online softmax update per warp row; store probabilities into p_s.
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const int qr = qr0 + r;
            const int tr = qr / GroupHeads;
            const int t  = t_base + tr;
            float s      = -INFINITY;
            if (t < tokens) {
                const float mv =
                    __half2float(mask[std::int64_t(t) * mask_row_halves + s_base + lane]);
                if (!(isinf(mv) && mv < 0.0f)) { s = fmaf(score[r], scale, mv); }
            }
            float block_max = s;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                block_max = fmaxf(block_max, __shfl_xor_sync(0xffffffffu, block_max, off));
            }
            const float new_m = fmaxf(m[r], block_max);
            float p           = 0.0f;
            if (!(isinf(new_m) && new_m < 0.0f)) {
                const float alpha = (isinf(m[r]) && m[r] < 0.0f) ? 0.0f : expf(m[r] - new_m);
                p                 = (isinf(s) && s < 0.0f) ? 0.0f : expf(s - new_m);
                float block_l     = p;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    block_l += __shfl_xor_sync(0xffffffffu, block_l, off);
                }
                l[r] = fmaf(l[r], alpha, block_l);
                m[r] = new_m;
#pragma unroll
                for (int c = 0; c < kChunks; ++c) {
                    out_acc[r][c][0] *= alpha;
                    out_acc[r][c][1] *= alpha;
                    out_acc[r][c][2] *= alpha;
                    out_acc[r][c][3] *= alpha;
                }
            }
            p_s[qr][lane] = p;
        }

        // PV over D in 128-element chunks. Lane l owns half2 indices l and l + 32 of each chunk.
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            stage_kv_chunk(v_head, s_base, c);
            __syncthreads();
#pragma unroll 4
            for (int ck = 0; ck < kKeyBlock; ++ck) {
                half2 vh0, vh1;
                *reinterpret_cast<std::uint32_t*>(&vh0) = kv_s[ck][lane];
                *reinterpret_cast<std::uint32_t*>(&vh1) = kv_s[ck][lane + 32];
                const float2 vf0                        = __half22float2(vh0);
                const float2 vf1                        = __half22float2(vh1);
#pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    const float p    = p_s[qr0 + r][ck];
                    out_acc[r][c][0] = fmaf(p, vf0.x, out_acc[r][c][0]);
                    out_acc[r][c][1] = fmaf(p, vf0.y, out_acc[r][c][1]);
                    out_acc[r][c][2] = fmaf(p, vf1.x, out_acc[r][c][2]);
                    out_acc[r][c][3] = fmaf(p, vf1.y, out_acc[r][c][3]);
                }
            }
            __syncthreads();
        }
    }

    // Apply optional sink logit, normalize, and store coalesced float2 outputs.
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        const int qr = qr0 + r;
        const int tr = qr / GroupHeads;
        const int gh = qr - tr * GroupHeads;
        const int t  = t_base + tr;
        if (t >= tokens) { continue; }
        const int h = h_base + gh;
        float inv_l = 0.0f;
        if (sinks != nullptr) {
            const float sink    = sinks[h];
            const float final_m = fmaxf(m[r], sink);
            const float o_scale = (isinf(m[r]) && m[r] < 0.0f) ? 0.0f : expf(m[r] - final_m);
            const float final_l = fmaf(l[r], o_scale, expf(sink - final_m));
            inv_l               = final_l > 0.0f ? (o_scale / final_l) : 0.0f;
        } else {
            inv_l = l[r] > 0.0f ? (1.0f / l[r]) : 0.0f;
        }
        float* const dst = out + (std::int64_t(t) * query_heads + h) * D;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            *reinterpret_cast<float2*>(dst + c * kSubD + 2 * lane) =
                make_float2(out_acc[r][c][0] * inv_l, out_acc[r][c][1] * inv_l);
            *reinterpret_cast<float2*>(dst + c * kSubD + 64 + 2 * lane) =
                make_float2(out_acc[r][c][2] * inv_l, out_acc[r][c][3] * inv_l);
        }
    }
#else
    (void)q;
    (void)q_token_stride;
    (void)k_ptr;
    (void)v_ptr;
    (void)row_bytes;
    (void)head_bytes;
    (void)mask;
    (void)mask_row_halves;
    (void)sinks;
    (void)windows;
    (void)out;
    (void)scale;
    (void)tokens;
    (void)query_heads;
    (void)kv_heads;
    (void)slots;
    (void)span;
    NO_DEVICE_CODE;
#endif
}

template <int D>
void launch_flash_attention(const FlashAttentionArgs& a, ggml_cuda_fattn_kv_span span,
                            cudaStream_t stream) {
    constexpr int kTileRows   = TileShape<D>::kTileRows;
    constexpr int kGroupHeads = TileShape<D>::kGroupHeads;
    if (a.query_heads % (a.kv_heads * kGroupHeads) != 0) {
        throw std::invalid_argument("gguf flash attention: unsupported grouping for this width");
    }
    const int z_gqa    = a.query_heads / (a.kv_heads * kGroupHeads);
    const int ntiles_x = (a.tokens + kTileRows - 1) / kTileRows;
    const dim3 grid(static_cast<unsigned>(ntiles_x), static_cast<unsigned>(a.kv_heads * z_gqa), 1);
    flash_attention_kernel<D, kTileRows, kGroupHeads><<<grid, kThreads, 0, stream>>>(
        a.q, a.q_token_stride, static_cast<const char*>(a.k), static_cast<const char*>(a.v),
        a.row_bytes, a.head_bytes, static_cast<const half*>(a.mask), a.mask_row_halves, a.sinks,
        a.windows, a.out, a.scale, a.tokens, a.query_heads, a.kv_heads, a.slots, span);
    detail::check(cudaGetLastError(), "pascal flash attention launch");
}

} // namespace ninfer::ops::gguf::pascal
