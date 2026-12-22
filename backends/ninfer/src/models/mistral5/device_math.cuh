#pragma once

// Device helpers the Mistral 5 kernels share.

#include "models/mistral5/activation.h"
#include "models/mistral5/kernels.h"
#include "ops/common/pre_sm80.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cfloat>

namespace ninfer::models::mistral5::kernels {

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ __forceinline__ float get(Weight w, int i) {
    return __bfloat162float(static_cast<const B*>(w)[i]);
}

__device__ __forceinline__ float2 pair_of(unsigned bits) {
    return {__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000u)};
}

__device__ __forceinline__ unsigned pack(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&v);
}

// A cache code (fp8_row) times its 128's power of two, as the BF16 cache held it.
__device__ __forceinline__ float fp8_scale(unsigned exponent) { return __uint_as_float(exponent << 23); }

__device__ __forceinline__ float2 fp8_pair(unsigned codes) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(codes), __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

// A cache code's value without the FP8 conversion, which the cards before Ada run as a software
// routine: its sign and seven other bits moved into a float make the value times 2^-120 (E4M3's
// subnormals the float's), and 2^120 makes it exact.
__device__ __forceinline__ float fp8_bits(unsigned code) {
    return __uint_as_float((code & 0x80U) << 24 | (code & 0x7fU) << 20);
}
__device__ __forceinline__ float fp8_code(unsigned code) { return fp8_bits(code) * 0x1p120f; }

// A code times its 128's power of two (fp8_scale), as the BF16 cache held it.
__device__ __forceinline__ float fp8_times(unsigned code, float scale) {
    return __bfloat162float(__float2bfloat16_rn(fp8_code(code) * scale));
}

// Whether a code times the power of two of exponent byte `e` is a BF16 value as it stands, with
// nothing for fp8_times' rounding to do: the codes are multiples of 2^-9 with four significant
// bits, so a power of 2^-124 or more (e >= 3) keeps the product on BF16's grid, and e == 0 is a
// zero 128.
__device__ __forceinline__ bool fp8_plain(unsigned e) { return e == 0 || (e >= 3 && e < 135); }
// For such an exponent byte: its power of two times 2^120, which turns fp8_bits into the value with
// one exact multiplication (below 2^135 no product reaches infinity).
__device__ __forceinline__ float fp8_scale120(unsigned e) {
    return e ? __uint_as_float((e + 120) << 23) : 0.f;
}
// Value i of an exact row (kv_rows.h).
__device__ __forceinline__ float fp8_value(const unsigned char* row, int i) {
    return fp8_times(row[i], fp8_scale(row[640 + i / 128]));
}

// Value d of position p's cache row: keys from 0, values from 256, index keys from 512.
template <bool Fp8>
__device__ __forceinline__ float cached(const void* cache, int p, int d) {
    if constexpr (Fp8) {
        return fp8_value(static_cast<const unsigned char*>(cache) + std::int64_t(p) * fp8_row, d);
    } else {
        return __bfloat162float(static_cast<const B*>(cache)[std::int64_t(p) * cache_width + d]);
    }
}

struct Widened {
    uint4 lo, hi;
};

// widen16's 128s of another power of two, out of line: the FP32 products, as the BF16 cache
// rounded them.
static __device__ __noinline__ Widened widen16_rare(uint4 codes, unsigned e) {
    const unsigned w[4] = {codes.x, codes.y, codes.z, codes.w};
    const float s       = fp8_scale(e);
    unsigned out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 f = fp8_pair(w[j / 2] >> (16 * (j % 2)) & 0xffffU);
        out[j]         = pack(f.x * s, f.y * s);
    }
    return {make_uint4(out[0], out[1], out[2], out[3]), make_uint4(out[4], out[5], out[6], out[7])};
}

// Sixteen codes of one 128 times its power of two, whose exponent byte is `e` (fp8_row), as BF16
// pairs: lo the first eight values. A code's sign and seven other bits moved into a BF16 make its
// value times 2^-120 (E4M3's subnormals BF16 ones), and one BF16 product by 2^(e - 7) makes that the
// code times 2^(e - 127) without rounding while the product is a normal BF16 (10 <= e <= 134). A
// 128 of another power of two takes widen16_rare.
__device__ __forceinline__ void widen16(uint4 codes, unsigned e, uint4& lo, uint4& hi) {
    if (e - 10U > 124U) {
        const Widened r = widen16_rare(codes, e);
        lo = r.lo, hi = r.hi;
        return;
    }
    const unsigned w[4] = {codes.x, codes.y, codes.z, codes.w};
    const unsigned f = (e + 120U) << 7, pair = f | f << 16;
    const __nv_bfloat162 factor = *reinterpret_cast<const __nv_bfloat162*>(&pair);
    unsigned out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned l    = __byte_perm(w[j / 2], 0U, j % 2 ? 0x3424U : 0x1404U); // codes << 8
        const unsigned bits = (l & 0x80008000U) | (l >> 4 & 0x07f007f0U);
        const __nv_bfloat162 v = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&bits), factor);
        out[j] = *reinterpret_cast<const unsigned*>(&v);
    }
    lo = make_uint4(out[0], out[1], out[2], out[3]);
    hi = make_uint4(out[4], out[5], out[6], out[7]);
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) { x += __shfl_xor_sync(0xffffffff, x, i); }
    return x;
}

// The decay of one head for one token, from its gate and the layer's two values a head: the
// exponential of -exp(a_log) softplus(gate + dt), or of G's floor where that is higher.
template <class G>
__device__ __forceinline__ float decay_of(float gate, float a_log, float dt) {
    const float a = gate + dt, x = -expf(a_log) * (a > 20.f ? a : log1pf(expf(a)));
    if constexpr (G::decay_floor != 0.f) { return expf(fmaxf(x, G::decay_floor)); }
    return expf(x);
}

} // namespace ninfer::models::mistral5::kernels
