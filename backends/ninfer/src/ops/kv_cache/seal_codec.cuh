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

__device__ __forceinline__ std::uint16_t level_bits(std::uint32_t w) {
    const std::uint32_t x0   = ((0x39C0U * w) & 0xFFFFU) >> 10;
    const std::uint32_t x1   = ((0x4E00U * w) & 0xFFFFU) >> 10;
    const std::uint32_t h    = x0 + x1;
    return h < 64U ? kSealTab64Dev[h]
                   : static_cast<std::uint16_t>(kSealTab64Dev[126U - h] | 0x8000U);
}

__device__ __forceinline__ float level(std::uint32_t w) {
    return __half2float(__ushort_as_half(level_bits(w)));
}

// Fills the shared 1024-level codebook.
__device__ __forceinline__ void fill_codebook(float* __restrict__ cb, int tid, int stride) {
    for (int w = tid; w < 1024; w += stride) { cb[w] = level(static_cast<std::uint32_t>(w)); }
}

// The decode-side codebook, held as the binary16 words seppia uses so the shared table is 2 KiB
// instead of 4 KiB and the lookup is a direct half read.
__device__ __forceinline__ void fill_codebook_half(std::uint16_t* __restrict__ cb, int tid,
                                                   int stride) {
    for (int w = tid; w < 1024; w += stride) {
        cb[w] = level_bits(static_cast<std::uint32_t>(w));
    }
}

// seal2's codebook with each 10-bit window's five 2-bit groups reversed: a lane that slides the
// bitstream oldest first indexes this table directly instead of rebuilding the newest-first
// window one symbol at a time.
__device__ __forceinline__ void fill_codebook_half_rev(std::uint16_t* __restrict__ cb, int tid,
                                                       int stride) {
    for (int w = tid; w < 1024; w += stride) {
        unsigned reversed = 0;
        unsigned rest     = static_cast<unsigned>(w);
#pragma unroll
        for (int g = 0; g < 5; ++g) {
            reversed = (reversed << 2) | (rest & 3U);
            rest >>= 2;
        }
        cb[w] = level_bits(reversed);
    }
}

__device__ __forceinline__ float bf16_value(std::uint16_t bits) {
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

__device__ __forceinline__ std::uint16_t bf16_bits(float value) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(value));
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffU, value, offset);
    }
    return value;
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
    for (int t = kSealCodecDim - 12; t < kSealCodecDim; ++t) {
        step(cur, nxt, t, false);
        float* swap = cur;
        cur         = nxt;
        nxt         = swap;
    }
    for (int t = 0; t < 12; ++t) {
        step(cur, nxt, t, true);
        float* swap = cur;
        cur         = nxt;
        nxt         = swap;
    }
    int s_init = argmin(cur);
    if (lane == 0) {
        for (int t = 11; t >= 0; --t) {
            const unsigned word = bp[t * 32 + (s_init & 31)];
            const unsigned k    = (word >> (Bits * (s_init >> 5))) & (K - 1);
            s_init              = static_cast<int>((k * S + static_cast<unsigned>(s_init)) >> Bits);
        }
    }
    s_init = __shfl_sync(0xffffffffU, s_init, 0);
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int s = lane + 32 * j;
        cur[s]      = s == s_init ? 0.0f : kInf;
    }
    __syncwarp();

    cur = cost_a;
    nxt = cost_b;
    for (int t = 0; t < kSealCodecDim; ++t) {
        step(cur, nxt, t, true);
        float* swap = cur;
        cur         = nxt;
        nxt         = swap;
    }
    const int s_end = argmin(cur);

    if (lane == 0) {
        std::uint8_t cbuf[kSealCodecDim];
        int ns = s_end;
#pragma unroll 1
        for (int t = kSealCodecDim - 1; t >= 0; --t) {
            cbuf[t]             = static_cast<std::uint8_t>(ns & (K - 1));
            const unsigned word = bp[t * 32 + (ns & 31)];
            const unsigned k    = (word >> (Bits * (ns >> 5))) & (K - 1);
            ns                  = static_cast<int>((k * S + ns) >> Bits);
        }
        std::uint64_t acc = 0;
        int nbits         = 0;
        int word_index    = 0;
#pragma unroll 1
        for (int t = 0; t < kSealCodecDim; ++t) {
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
    for (int t = 0; t < kSealCodecDim; ++t) {
        const unsigned code = unpack<Bits>(codes, t);
        const int w         = (state << Bits) | static_cast<int>(code);
        out[t]              = cb[w] * a + mean[t];
        state               = w & (S - 1);
    }
}

template <int Bits>
__device__ __forceinline__ void decode_row_half(const std::uint8_t* __restrict__ codes,
                                                std::uint16_t scale_bits,
                                                std::uint8_t init_state,
                                                const float* __restrict__ mean,
                                                const std::uint16_t* __restrict__ cb,
                                                float* __restrict__ out) {
    constexpr int S = SealBlockLayout<Bits>::kStates;
    const float a   = bf16_value(scale_bits);
    int state       = init_state;
    for (int t = 0; t < kSealCodecDim; ++t) {
        const unsigned code = unpack<Bits>(codes, t);
        const int w         = (state << Bits) | static_cast<int>(code);
        const float level   = __half2float(__ushort_as_half(cb[w]));
        out[t]              = level * a + mean[t];
        state               = w & (S - 1);
    }
}

// One position, self-contained: rotate, scale, code, and store the row the paged cache addresses.
// `src` holds the row's 256 raw values; `out` is the position's SealRowLayout row.
template <int Bits>
__device__ __forceinline__ void encode_and_store_row(const __nv_bfloat16* __restrict__ src,
                                                     std::uint8_t* __restrict__ out, int lane,
                                                     const float* __restrict__ cb,
                                                     float* __restrict__ cost_a,
                                                     float* __restrict__ cost_b,
                                                     std::uint16_t* __restrict__ bp,
                                                     float* __restrict__ zrow) {
    float values[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { values[j] = __bfloat162float(src[lane + 32 * j]); }
    normalized_hadamard_d256_inplace(values, lane);

    float sum = 0.0f;
    float squares = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sum += values[j];
        squares += values[j] * values[j];
    }
    const float total  = warp_sum(sum);
    const float energy = warp_sum(squares);
    const float mean   = total * (1.0f / static_cast<float>(kSealCodecDim));
    const float variance =
        fmaxf(energy * (1.0f / static_cast<float>(kSealCodecDim)) - mean * mean, 1e-12f);
    const float rho = sqrtf(variance);
    const float a   = bf16_value(bf16_bits(rho / kSealSigmaC));
    const float inv = kSealSigmaC / rho;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        zrow[lane + 32 * j] = __half2float(__float2half_rn(values[j] * inv));
    }
    __syncwarp();
    viterbi_row<Bits>(zrow, cb, lane, cost_a, cost_b, bp, out, out + SealRowLayout<Bits>::kInitOffset);
    __syncwarp();
    if (lane == 0) {
        *reinterpret_cast<std::uint16_t*>(out + SealRowLayout<Bits>::kScaleOffset) = bf16_bits(a);
    }
}

// One row of the paged cache: the rotated values as FP16 halves, the tile's element type. Lane
// `lane` takes every 32nd value; after the first ceil((10-B)/B) values a value's level depends
// only on the 10-bit window the bitstream already holds, so the whole row decodes in parallel.
// The 10-bit window at symbol `t`: the previous `Prev` symbols newest first, then symbol `t`.
// After the first `Prev` symbols the window needs no state beyond the bitstream, so it reads the
// (Prev + 1) * Bits <= 15 bits it needs with one 64-bit load instead of one per symbol.
template <int Bits>
__device__ __forceinline__ unsigned window(const std::uint8_t* __restrict__ codes, int t,
                                           unsigned init) {
    constexpr int Lead = 10 - Bits;
    constexpr int Prev = (Lead + Bits - 1) / Bits;
    constexpr unsigned kSymbol = (1U << Bits) - 1;
    if (t >= Prev) {
        // `bits` holds code(t - Prev) ... code(t) oldest first; the window packs them newest first.
        const int bit0          = (t - Prev) * Bits;
        const auto* p           = reinterpret_cast<const std::uint32_t*>(codes + (bit0 >> 5) * 4);
        const std::uint64_t raw = static_cast<std::uint64_t>(p[0]) |
                                  (static_cast<std::uint64_t>(p[1]) << 32);
        const std::uint64_t bits = raw >> (bit0 & 31);
        unsigned out             = 0;
#pragma unroll
        for (int j = 0; j <= Prev; ++j) {
            out |= static_cast<unsigned>((bits >> (j * Bits)) & kSymbol) << ((Prev - j) * Bits);
        }
        return out & 0x3FFU;
    }
    // The encoder's shift register puts the newest symbol in the low bits, so the state before
    // symbol t is the previous codes packed newest first; the bitstream stores them oldest first.
    unsigned state = 0;
    for (int i = 1; i <= Prev && i <= t; ++i) {
        state |= unpack<Bits>(codes, t - i) << (Bits * (i - 1));
    }
    if (t * Bits < Lead) { state |= init << (t * Bits); }
    state &= (1U << Lead) - 1;
    return (state << Bits) | unpack<Bits>(codes, t);
}

template <int Bits>
__device__ __forceinline__ void decode_row_into(const std::uint8_t* __restrict__ row,
                                                const float* __restrict__ cb,
                                                __half* __restrict__ out, int lane) {
    const float a = bf16_value(
        *reinterpret_cast<const std::uint16_t*>(row + SealRowLayout<Bits>::kScaleOffset));
    const unsigned init = row[SealRowLayout<Bits>::kInitOffset];
    for (int t = lane; t < kSealCodecDim; t += 32) {
        out[t] = __float2half_rn(cb[window<Bits>(row, t, init)] * a);
    }
}

template <int Bits>
__device__ __forceinline__ void decode_row_into_half(const std::uint8_t* __restrict__ row,
                                                     const std::uint16_t* __restrict__ cb,
                                                     __half* __restrict__ out, int lane) {
    const float a = bf16_value(
        *reinterpret_cast<const std::uint16_t*>(row + SealRowLayout<Bits>::kScaleOffset));
    const unsigned init = row[SealRowLayout<Bits>::kInitOffset];
    for (int t = lane; t < kSealCodecDim; t += 32) {
        const float value = __half2float(__ushort_as_half(cb[window<Bits>(row, t, init)]));
        out[t]            = __float2half_rn(value * a);
    }
}

// One row of a 16-token sealed block: the block mean and its scale come from the block record,
// the row scale and trellis state from the row's own slot. The decoder rebuilds the row in the
// rotated domain the attention kernel consumes.
template <int Bits>
__device__ __forceinline__ void decode_block_row_into(const std::uint8_t* __restrict__ block,
                                                      int row, const float* __restrict__ cb,
                                                      __half* __restrict__ out, int lane) {
    using L = SealBlockLayout<Bits>;
    const auto* nibbles = block + L::kMeanOffset;
    const float mean_scale =
        bf16_value(*reinterpret_cast<const std::uint16_t*>(block + L::kMeanScaleOffset));
    const float a =
        bf16_value(*reinterpret_cast<const std::uint16_t*>(block + L::scale_offset(row)));
    const unsigned init = block[L::init_offset(row)];
    const auto* codes   = block + L::code_offset(row);
    for (int t = lane; t < kSealCodecDim; t += 32) {
        const int byte = nibbles[t >> 1];
        const int u    = (t & 1) != 0 ? (byte >> 4) : (byte & 0xF);
        const float mean = static_cast<float>(u - 8) * mean_scale;
        out[t] = __float2half_rn(cb[window<Bits>(codes, t, init)] * a + mean);
    }
}

template <int Bits>
__device__ __forceinline__ void decode_block_row_into_half(
    const std::uint8_t* __restrict__ block, int row, const std::uint16_t* __restrict__ cb,
    __half* __restrict__ out, int lane, const std::uint16_t* __restrict__ cb_rev = nullptr) {
    using L = SealBlockLayout<Bits>;
    const auto* nibbles = block + L::kMeanOffset;
    const float mean_scale =
        bf16_value(*reinterpret_cast<const std::uint16_t*>(block + L::kMeanScaleOffset));
    const float a =
        bf16_value(*reinterpret_cast<const std::uint16_t*>(block + L::scale_offset(row)));
    const unsigned init = block[L::init_offset(row)];
    const auto* codes   = block + L::code_offset(row);
    if constexpr (Bits == 2) {
        if (cb_rev != nullptr) {
            // One lane a contiguous run of eight values: after a single 64-bit load the 10-bit
            // window slides two bits a value and the group-reversed codebook turns the
            // oldest-first bitstream into the level directly.
            constexpr int kPerLane = kSealCodecDim / 32;
            constexpr int kPrev    = (10 - Bits + Bits - 1) / Bits;
            const int t0           = lane * kPerLane;
            int t                  = t0;
            if (t0 == 0) {
                // The first symbols depend on the row's initial trellis state.
                for (int u = 0; u < kPrev; ++u) {
                    const int byte = nibbles[u >> 1];
                    const int m    = (u & 1) != 0 ? (byte >> 4) : (byte & 0xF);
                    const float mean = static_cast<float>(m - 8) * mean_scale;
                    const float value =
                        __half2float(__ushort_as_half(cb[window<Bits>(codes, u, init)]));
                    out[u] = __float2half_rn(value * a + mean);
                }
                t = kPrev;
            }
            const int bit0 = (t - kPrev) * Bits;
            const auto* p  = reinterpret_cast<const std::uint32_t*>(codes + (bit0 >> 5) * 4);
            std::uint64_t bits = (static_cast<std::uint64_t>(p[0]) |
                                  (static_cast<std::uint64_t>(p[1]) << 32)) >>
                                 (bit0 & 31);
            if (t0 == 0) {
                for (; t < kPerLane; ++t) {
                    const int byte = nibbles[t >> 1];
                    const int m    = (t & 1) != 0 ? (byte >> 4) : (byte & 0xF);
                    const float mean = static_cast<float>(m - 8) * mean_scale;
                    const float value = __half2float(
                        __ushort_as_half(cb_rev[static_cast<unsigned>(bits) & 0x3FFU]));
                    out[t] = __float2half_rn(value * a + mean);
                    bits >>= Bits;
                }
                return;
            }
            // A run's eight mean nibbles are one aligned 32-bit word, and the run writes as
            // four half2 stores.
            const std::uint32_t mean_word =
                *reinterpret_cast<const std::uint32_t*>(nibbles + (t0 >> 1));
#pragma unroll
            for (int j = 0; j < kPerLane; j += 2) {
                const unsigned w0 = static_cast<unsigned>(bits) & 0x3FFU;
                bits >>= Bits;
                const unsigned w1 = static_cast<unsigned>(bits) & 0x3FFU;
                bits >>= Bits;
                const float m0 = static_cast<float>(
                                     static_cast<int>((mean_word >> (4 * j)) & 0xFU) - 8) *
                                 mean_scale;
                const float m1 = static_cast<float>(
                                     static_cast<int>((mean_word >> (4 * j + 4)) & 0xFU) - 8) *
                                 mean_scale;
                const float v0 = __half2float(__ushort_as_half(cb_rev[w0]));
                const float v1 = __half2float(__ushort_as_half(cb_rev[w1]));
                *reinterpret_cast<__half2*>(out + t0 + j) =
                    __floats2half2_rn(v0 * a + m0, v1 * a + m1);
            }
            return;
        }
    }
    for (int t = lane; t < kSealCodecDim; t += 32) {
        const int byte = nibbles[t >> 1];
        const int u    = (t & 1) != 0 ? (byte >> 4) : (byte & 0xF);
        const float mean = static_cast<float>(u - 8) * mean_scale;
        const float value =
            __half2float(__ushort_as_half(cb[window<Bits>(codes, t, init)]));
        out[t] = __float2half_rn(value * a + mean);
    }
}

// Per-warp scratch for the host-resident decode path. seppia loads a block's code words once and
// slides the 10-bit window in registers; here the same words are staged in shared memory so the
// per-symbol window and mean lookups do not issue one dependent host-memory load per symbol.
inline constexpr int kSealMaxRowCodeBytes = 4 * kSealCodecDim / 8; // 128: seal4's 16 rows of 4 bits
inline constexpr int kSealDecodeScratchBytes =
    (((kSealMaxRowCodeBytes + 4) + kSealCodecDim / 2) + 15) & ~15;

template <int Bits>
__device__ __forceinline__ void decode_block_row_into_half_smem(
    const std::uint8_t* __restrict__ block, int row, const std::uint16_t* __restrict__ cb,
    std::uint8_t* __restrict__ scratch, __half* __restrict__ out, int lane) {
    using L = SealBlockLayout<Bits>;
    constexpr int kMeanBase = kSealMaxRowCodeBytes + 4;
    const int code_bytes    = L::kCodeBytesPerRow;
    const auto* codes       = block + L::code_offset(row);
    const auto* nibbles     = block + L::kMeanOffset;
    for (int i = lane; i < code_bytes; i += 32) { scratch[i] = codes[i]; }
    for (int i = code_bytes + lane; i < kSealMaxRowCodeBytes + 4; i += 32) {
        scratch[i] = 0;
    }
    for (int i = lane; i < kSealCodecDim / 2; i += 32) { scratch[kMeanBase + i] = nibbles[i]; }
    __syncwarp();

    const float mean_scale =
        bf16_value(*reinterpret_cast<const std::uint16_t*>(block + L::kMeanScaleOffset));
    const float a =
        bf16_value(*reinterpret_cast<const std::uint16_t*>(block + L::scale_offset(row)));
    const unsigned init = block[L::init_offset(row)];
    for (int t = lane; t < kSealCodecDim; t += 32) {
        const int byte = scratch[kMeanBase + (t >> 1)];
        const int u    = (t & 1) != 0 ? (byte >> 4) : (byte & 0xF);
        const float mean = static_cast<float>(u - 8) * mean_scale;
        const float value =
            __half2float(__ushort_as_half(cb[window<Bits>(scratch, t, init)]));
        out[t] = __float2half_rn(value * a + mean);
    }
}

} // namespace ninfer::ops::seal_detail
