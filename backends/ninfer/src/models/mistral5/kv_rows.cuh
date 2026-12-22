#pragma once

// Device side of Nano's cache rows (kv_rows.h): a 128's encoding into a row, and the reads of the
// attention kernels, 16 values (a piece) or 8 (a chunk) at a time.

#include "models/mistral5/device_math.cuh"
#include "models/mistral5/kv_rows.h"
#include "ops/kv_cache/kv_row_codec.cuh"

namespace ninfer::models::mistral5::kernels {

template <Coding C>
using ChunkOf = ops::kv_row::Chunk<engine_coding(C)>;

// Piece j (values 16 j .. 16 j + 15) of 256 values' codes, as stored: 16, 8 or 4 bytes.
template <Coding C>
__device__ __forceinline__ uint4 piece_bits(const unsigned char* codes, int j) {
    constexpr int bytes = 2 * code_bytes(C) / 32;
    if constexpr (bytes == 16) {
        return __ldcg(reinterpret_cast<const uint4*>(codes + 16 * j));
    } else if constexpr (bytes == 8) {
        const uint2 w = __ldcg(reinterpret_cast<const uint2*>(codes + 8 * j));
        return make_uint4(w.x, w.y, 0U, 0U);
    } else {
        return make_uint4(__ldcg(reinterpret_cast<const unsigned*>(codes + 4 * j)), 0U, 0U, 0U);
    }
}

// The scale of piece j, whose two chunks share it: an exponent byte, an E4M3 byte or an FP16's
// bits.
template <Coding C>
__device__ __forceinline__ unsigned piece_scale(const unsigned char* scales, int j) {
    if constexpr (C == Coding::Exact) {
        return scales[j / 8];
    } else {
        using K = ChunkOf<C>;
        if constexpr (sizeof(typename K::Scale) == 1) {
            return scales[2 * j / K::kPerGroup];
        } else {
            return reinterpret_cast<const unsigned short*>(scales)[2 * j / K::kPerGroup];
        }
    }
}

template <Coding C>
__device__ __forceinline__ typename ChunkOf<C>::Scale scale_of(unsigned bits) {
    using S = typename ChunkOf<C>::Scale;
    if constexpr (sizeof(S) == 1) {
        return static_cast<S>(bits);
    } else {
        return __ushort_as_half(static_cast<unsigned short>(bits));
    }
}

// Chunk h (0 or 1) of a piece's bits.
template <Coding C>
__device__ __forceinline__ typename ChunkOf<C>::Raw chunk_of(uint4 bits, int h) {
    using R = typename ChunkOf<C>::Raw;
    if constexpr (sizeof(R) == 8) {
        return h ? make_uint2(bits.z, bits.w) : make_uint2(bits.x, bits.y);
    } else if constexpr (sizeof(R) == 4) {
        return h ? bits.y : bits.x;
    } else {
        return static_cast<R>(h ? bits.x >> 16 : bits.x & 0xffffU);
    }
}

// A piece's 16 values as BF16 pairs, lo the first eight. Exact pieces widen without rounding; the
// other codings' values are rounded to BF16, as the tensor cores take them.
template <Coding C>
__device__ __forceinline__ void widen_piece(uint4 bits, unsigned scale, uint4& lo, uint4& hi) {
    if constexpr (C == Coding::Exact) {
        widen16(bits, scale, lo, hi);
    } else {
        unsigned out[8];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float f[8];
            ChunkOf<C>::decode(chunk_of<C>(bits, h), scale_of<C>(scale), f);
#pragma unroll
            for (int j = 0; j < 4; ++j) { out[4 * h + j] = pack(f[2 * j], f[2 * j + 1]); }
        }
        lo = make_uint4(out[0], out[1], out[2], out[3]);
        hi = make_uint4(out[4], out[5], out[6], out[7]);
    }
}

// Chunk c (values 8 c .. 8 c + 7) of 256 values whose codes and scales begin at `codes` and
// `scales`, in FP32.
template <Coding C>
__device__ __forceinline__ void chunk_values(const unsigned char* codes,
                                             const unsigned char* scales, int c, float (&f)[8]) {
    if constexpr (C == Coding::Exact) {
        // Integer widening (fp8_bits): the cards that read chunks have no FP8 conversion.
        const uint2 w    = *reinterpret_cast<const uint2*>(codes + 8 * c);
        const unsigned e = scales[c / 16];
        if (fp8_plain(e)) {
            const float s = fp8_scale120(e);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                f[i] = fp8_bits(((i < 4 ? w.x : w.y) >> (8 * (i % 4))) & 0xffU) * s;
            }
        } else {
            const float s = fp8_scale(e);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                f[i] = fp8_times(((i < 4 ? w.x : w.y) >> (8 * (i % 4))) & 0xffU, s);
            }
        }
    } else {
        using K = ChunkOf<C>;
        K::decode(K::load(codes, c), K::scale(scales, c), f);
    }
}

} // namespace ninfer::models::mistral5::kernels
