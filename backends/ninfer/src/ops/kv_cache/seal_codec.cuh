#pragma once

// Device side of the SealKV seal3/seal4 codec (seal_layout.h): the CPTC L=10 codebook, the
// tail-biting Viterbi a warp runs over one 256-value row, and the bitstream packer.
//
// This header is for nvcc translation units only.

#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/kv_cache/seal_layout.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::seal_detail {

// Same magnitudes as ops::kSealTab64, in constant memory for the codebook fill.
__device__ __constant__ static std::uint16_t kSealTab64Dev[64] = {
    0x46C0, 0x4600, 0x45A0, 0x4560, 0x4520, 0x44E0, 0x44C0, 0x44A0, //
    0x4480, 0x4460, 0x4440, 0x4420, 0x43E0, 0x43A0, 0x4380, 0x4340, //
    0x4300, 0x42E0, 0x42A0, 0x4280, 0x4260, 0x4220, 0x4200, 0x41C0, //
    0x41A0, 0x4180, 0x4160, 0x4140, 0x4100, 0x40E0, 0x40C0, 0x40A0, //
    0x4080, 0x4040, 0x4020, 0x4000, 0x3FA0, 0x3F60, 0x3F20, 0x3EC0, //
    0x3E80, 0x3E40, 0x3DE0, 0x3DA0, 0x3D60, 0x3D20, 0x3CE0, 0x3C80, //
    0x3C40, 0x3C00, 0x3B80, 0x3B00, 0x3A40, 0x39C0, 0x3940, 0x38C0, //
    0x3800, 0x3700, 0x3600, 0x3500, 0x3300, 0x3100, 0x2C00, 0x0000, //
};

__device__ __forceinline__ float level(std::uint32_t w) {
    const std::uint32_t x0   = ((0x39C0U * w) & 0xFFFFU) >> 10;
    const std::uint32_t x1   = ((0x4E00U * w) & 0xFFFFU) >> 10;
    const std::uint32_t h    = x0 + x1;
    const std::uint16_t bits = h < 64U ? kSealTab64Dev[h]
                                       : static_cast<std::uint16_t>(kSealTab64Dev[126U - h] | 0x8000U);
    return __half2float(__ushort_as_half(bits));
}

// Fills the shared 1024-level codebook.
__device__ __forceinline__ void fill_codebook(float* __restrict__ cb, int tid, int stride) {
    for (int w = tid; w < 1024; w += stride) { cb[w] = level(static_cast<std::uint32_t>(w)); }
}

__device__ __forceinline__ float bf16_value(std::uint16_t bits) {
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

__device__ __forceinline__ std::uint16_t bf16_bits(float value) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(value));
}

// The code of row `t`, B bits at bit t*B of the little-endian bitstream. The 64-bit window may
// read four bytes past the row's codes; the layout keeps those bytes inside the block.
template <int Bits>
__device__ __forceinline__ unsigned unpack(const std::uint8_t* __restrict__ codes, int t) {
    const int bit = t * Bits;
    const auto* p = reinterpret_cast<const std::uint32_t*>(codes + (bit >> 5) * 4);
    const std::uint64_t w =
        static_cast<std::uint64_t>(p[0]) | (static_cast<std::uint64_t>(p[1]) << 32);
    return static_cast<unsigned>((w >> (bit & 31)) & ((1U << Bits) - 1));
}

// One warp, one row: the 12-step boundary warmup then the full 256-step Viterbi. Lane 0 writes the
// packed codes and the row's initial state; every lane returns through `__syncwarp`.
template <int Bits>
__device__ __forceinline__ void viterbi_row(const float* __restrict__ z,
                                            const float* __restrict__ cb, int lane,
                                            float* __restrict__ cost_a, float* __restrict__ cost_b,
                                            std::uint16_t* __restrict__ bp,
                                            std::uint8_t* __restrict__ codes,
                                            std::uint8_t* __restrict__ init_state) {
    constexpr int S     = SealBlockLayout<Bits>::kStates;
    constexpr int K     = SealBlockLayout<Bits>::kSymbols;
    constexpr int J     = S / 32;
    constexpr float kInf = 1.0e30f;

    auto step = [&](const float* __restrict__ cur, float* __restrict__ nxt, int t, bool record) {
        const float zt = z[t];
        unsigned word  = 0;
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const int ns    = lane + 32 * j;
            float best      = kInf;
            unsigned best_k = 0;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const int w     = k * S + ns;
                const float d   = zt - cb[w];
                const float c   = cur[w >> Bits] + d * d;
                if (c < best) {
                    best   = c;
                    best_k = static_cast<unsigned>(k);
                }
            }
            nxt[ns] = best;
            word |= best_k << (Bits * j);
        }
        if (record) { bp[t * 32 + lane] = static_cast<std::uint16_t>(word); }
        __syncwarp();
    };

    auto argmin = [&](const float* __restrict__ cost) {
        float best = kInf;
        int best_s = 0;
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const int s   = lane + 32 * j;
            const float c = cost[s];
            if (c < best) {
                best   = c;
                best_s = s;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float oc = __shfl_xor_sync(0xffffffffU, best, o);
            const int os   = __shfl_xor_sync(0xffffffffU, best_s, o);
            if (oc < best || (oc == best && os < best_s)) {
                best   = oc;
                best_s = os;
            }
        }
        return best_s;
    };

#pragma unroll
    for (int j = 0; j < J; ++j) { cost_a[lane + 32 * j] = 0.0f; }
    __syncwarp();

    float* cur = cost_a;
    float* nxt = cost_b;
    for (int t = kSealDim - 12; t < kSealDim; ++t) {
        step(cur, nxt, t, false);
        float* swap = cur;
        cur         = nxt;
        nxt         = swap;
    }

    const int s_init = argmin(cur);
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int s = lane + 32 * j;
        cur[s]      = s == s_init ? 0.0f : kInf;
    }
    __syncwarp();

    cur = cost_a;
    nxt = cost_b;
    for (int t = 0; t < kSealDim; ++t) {
        step(cur, nxt, t, true);
        float* swap = cur;
        cur         = nxt;
        nxt         = swap;
    }
    const int s_end = argmin(cur);

    if (lane == 0) {
        std::uint8_t cbuf[kSealDim];
        int ns = s_end;
#pragma unroll 1
        for (int t = kSealDim - 1; t >= 0; --t) {
            cbuf[t]             = static_cast<std::uint8_t>(ns & (K - 1));
            const unsigned word = bp[t * 32 + (ns & 31)];
            const unsigned k    = (word >> (Bits * (ns >> 5))) & (K - 1);
            ns                  = static_cast<int>((k * S + ns) >> Bits);
        }
        std::uint64_t acc = 0;
        int nbits         = 0;
        int word_index    = 0;
#pragma unroll 1
        for (int t = 0; t < kSealDim; ++t) {
            acc |= static_cast<std::uint64_t>(cbuf[t]) << nbits;
            nbits += Bits;
            while (nbits >= 32) {
                reinterpret_cast<std::uint32_t*>(codes)[word_index] =
                    static_cast<std::uint32_t>(acc);
                acc >>= 32;
                nbits -= 32;
                ++word_index;
            }
        }
        *init_state = static_cast<std::uint8_t>(s_init);
    }
}

// One row of a block: reconstruct the rotated values. `codes`, `scale`, `init` and `mean` come from
// the block; `cb` is the shared codebook and `out` receives 256 values.
template <int Bits>
__device__ __forceinline__ void decode_row(const std::uint8_t* __restrict__ codes,
                                           std::uint16_t scale_bits,
                                           std::uint8_t init_state,
                                           const float* __restrict__ mean,
                                           const float* __restrict__ cb,
                                           float* __restrict__ out) {
    constexpr int S = SealBlockLayout<Bits>::kStates;
    const float a   = bf16_value(scale_bits);
    int state       = init_state;
    for (int t = 0; t < kSealDim; ++t) {
        const unsigned code = unpack<Bits>(codes, t);
        const int w         = (state << Bits) | static_cast<int>(code);
        out[t]              = cb[w] * a + mean[t];
        state               = w & (S - 1);
    }
}

} // namespace ninfer::ops::seal_detail
