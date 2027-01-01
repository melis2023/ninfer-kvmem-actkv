#pragma once

// The vector kernel: products of a GGUF matrix with one to eight q8 activation columns. A warp owns
// two rows (four in some launches of several products at three columns, jobs_launch); lane l takes
// the 32-value slices l, l + 32, ... of each. Every slice of a row is decoded once into eight
// int8x4 words in value order (word i holds values 4i..4i+3) plus the factors of its type, then
// dotted with that slice of every column. The activation is planar: int8 values [columns][K] and
// one (d, sum of x) half2 per 32 values [columns][K / 32], ggml's q8_1 numbers.
//
// The decoders follow ggml-quants.c's dequantize_row_* exactly, with float slice factors where
// llama.cpp's vector kernels round integer scales (the 2- and 3-bit i-quants).

#include "ggml_bridge_vec_launch.cuh"
#include "ggml_bridge_tq1_g.cuh"
#include "projection_shapes.h"
#include "../../../core/pdl_arch.cuh"
#include "../../common/fixed_point.cuh"
#include "../../common/device_route_lookup.h"
#include "../../common/device_multiprocessors.h"

#include <algorithm>
#include <array>
#include <mutex>
#include <string_view>
#include <type_traits>

// core/device_launch.h, whose CUDA_CHECK ggml's headers also define.
namespace ninfer {
void raise_dynamic_shared_memory(const void* kernel, int bytes);
}

namespace ninfer::ops::gguf::detail {

// Types whose vector kernels are also built for the static K of the 27B text matrices.
template <ggml_type type>
inline constexpr bool kVecStaticK =
    type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ4_XS ||
    type == GGML_TYPE_Q4_K || type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ2_XS ||
    type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_Q2_K;

// Whether this architecture never launches those kernels at K = KS, so that its build leaves their
// bodies out: from sm_90 on every product takes the runtime K (static_k). The unrolled bodies take
// most of a unit's compile time.
template <ggml_type type, int KS>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
inline constexpr bool kVecStaticUnused = KS != 0 && kVecStaticK<type>;
#else
inline constexpr bool kVecStaticUnused = false;
#endif

inline constexpr int kVecWarps = 4;

namespace vec {

// Asynchronous global-to-shared copies (cp.async, sm_80+); older cards copy synchronously.
template <int Bytes>
__device__ __forceinline__ void stage_copy(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    if constexpr (Bytes == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src) : "memory");
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(src) : "memory");
    }
#else
    if constexpr (Bytes == 16) {
        *static_cast<int4*>(dst) = *static_cast<const int4*>(src);
    } else {
        *static_cast<int*>(dst) = *static_cast<const int*>(src);
    }
#endif
}
__device__ __forceinline__ void stage_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void stage_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

enum class VectorFamily { Dense, MoeUp };

template <ggml_type type, VectorFamily Family = VectorFamily::Dense>
bool cooperative_loads(int width) {
    if (width < 1 || width > 8) { return false; }
    if constexpr (Family == VectorFamily::MoeUp) {
        if (width != 1 && width != 2 && width != 4) { return false; }
    }
    if constexpr (type == GGML_TYPE_Q5_K && Family == VectorFamily::Dense) {
        return device_route_schedule("gguf_vector/q5_k", width) == "cooperative";
    }
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) {
        constexpr bool q4 = type == GGML_TYPE_Q4_K;
        constexpr std::string_view key = Family == VectorFamily::Dense
                                             ? (q4 ? "gguf_vector/q4_k" : "gguf_vector/q6_k")
                                             : (q4 ? "gguf_moe_up/q4_k" : "gguf_moe_up/q6_k");
        return device_route_schedule(key, width) == "cooperative";
    }
    return false;
}

// The three products over routed experts that moe_launch runs, each with route keys of its own: a
// call of two to eight tokens shares the rows of an Up or a Down product evenly over the card
// (moe_shares), and a Fused one keeps a block per expert, so the same columns and loads need not
// suit both.
enum class MoeProduct {
    Up,    // every pair's rows: a [gate; up] matrix, or gate and up apart
    Fused, // every pair's act(gate) * up
    Down,  // every pair's rows, weighted and summed into the tokens' outputs
};

// KEY with the name of `product`.
#define NINFER_MOE_PRODUCT_KEY(KEY)                                                                \
    (product == MoeProduct::Up      ? std::string_view(KEY "/up")                                  \
     : product == MoeProduct::Fused ? std::string_view(KEY "/fused")                               \
                                    : std::string_view(KEY "/down"))

// The route key of the loads of `type`'s products over routed experts; empty for the types without
// cooperative loads.
template <ggml_type type>
constexpr std::string_view moe_loads_key([[maybe_unused]] MoeProduct product) {
    if constexpr (type == GGML_TYPE_Q4_K) {
        return NINFER_MOE_PRODUCT_KEY("gguf_moe_vector/q4_k");
    } else if constexpr (type == GGML_TYPE_Q6_K) {
        return NINFER_MOE_PRODUCT_KEY("gguf_moe_vector/q6_k");
    } else {
        return {};
    }
}

// The route key of the columns a pass of `type`'s products over routed experts, for rows whose K
// leaves a remainder of 32-value slices past whole warps (`spread`, kSpreadForm) or not: a device
// profile that names "one" at a requested chunk runs that chunk one column a pass, which computes
// the same bits.
#define NINFER_MOE_COLUMNS_KEY(TYPE, NAME)                                                         \
    case TYPE:                                                                                     \
        return spread ? NINFER_MOE_PRODUCT_KEY("gguf_moe_columns/" NAME "/spread")                 \
                      : NINFER_MOE_PRODUCT_KEY("gguf_moe_columns/" NAME "/whole")

template <ggml_type type>
constexpr std::string_view moe_columns_key(bool spread, MoeProduct product) {
    switch (type) {
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_Q8_0, "q8_0");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_Q4_0, "q4_0");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_Q5_0, "q5_0");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_Q1_0, "q1_0");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_Q4_1, "q4_1");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_Q5_1, "q5_1");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_Q2_0, "q2_0");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_Q2_K, "q2_k");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_Q3_K, "q3_k");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_Q4_K, "q4_k");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_Q5_K, "q5_k");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_Q6_K, "q6_k");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_IQ2_XXS, "iq2_xxs");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_IQ2_XS, "iq2_xs");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_IQ2_S, "iq2_s");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_IQ3_XXS, "iq3_xxs");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_IQ3_S, "iq3_s");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_IQ1_S, "iq1_s");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_IQ1_M, "iq1_m");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_IQ4_NL, "iq4_nl");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_IQ4_XS, "iq4_xs");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_MXFP4, "mxfp4");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_NVFP4, "nvfp4");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_TQ2_T, "tq2_t");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_TQK6, "tqk6");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_TQK7, "tqk7");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_TQP5, "tqp5");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_TQP6, "tqp6");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_TQP7, "tqp7");
        NINFER_MOE_COLUMNS_KEY(GGML_TYPE_T3_2, "t3_2");
    default: return {};
    }
}
#undef NINFER_MOE_COLUMNS_KEY
#undef NINFER_MOE_PRODUCT_KEY

struct Slice {
    int w[8];
    float f[6];
    int h[8]; // a second word set (Q3_K's high bits)
};

__device__ __forceinline__ std::uint32_t u32_a2(const std::uint8_t* p) {
    const auto* h = reinterpret_cast<const std::uint16_t*>(p);
    return std::uint32_t(h[0]) | (std::uint32_t(h[1]) << 16);
}

__device__ __forceinline__ std::uint32_t u32_a4(const std::uint8_t* p) {
    return *reinterpret_cast<const std::uint32_t*>(p);
}

__device__ __forceinline__ float half_at(const std::uint8_t* p) {
    return __half2float(*reinterpret_cast<const half*>(p));
}

// Negates the bytes of `g` whose bit is set in the low nibble of `bits`. Every grid this serves has
// no zero byte, so the per-byte two's-complement increment cannot carry.
__device__ __forceinline__ int negate_bytes(std::uint32_t g, std::uint32_t bits) {
    const std::uint32_t ones = ((bits & 0xF) * 0x00204081u) & 0x01010101u;
    return int((g ^ (ones * 0xFFu)) + ones);
}

// ksigns_iq2xs: seven stored sign bits and an eighth that makes the parity even.
__device__ __forceinline__ std::uint32_t ksigns(std::uint32_t v) {
    return v ^ ((__popc(v) & 1) << 7);
}

__device__ __forceinline__ int dot4(const int* w, const int* a, int acc) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc = ggml_cuda_dp4a(w[i], a[i], acc); }
    return acc;
}

__device__ __forceinline__ int sum4(const int* a) {
    int acc = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc = ggml_cuda_dp4a(a[i], 0x01010101, acc); }
    return acc;
}

__device__ __forceinline__ int sum2(const int* a) {
    return ggml_cuda_dp4a(a[1], 0x01010101, ggml_cuda_dp4a(a[0], 0x01010101, 0));
}

// The 6-bit scale and min of sub-block j of a Q4_K / Q5_K block (ggml's get_scale_min_k4).
__device__ __forceinline__ void scale_min_k4(const std::uint8_t* s, int j, int& sc, int& m) {
    if (j < 4) {
        sc = s[j] & 63;
        m  = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        m  = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// The product of one slice of a type the CPU also computes (Q2_0, Q4_0, Q5_0, Q8_0, IQ4_NL,
// IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, T3_2, P5_1; IQ2_S, IQ2_XS, IQ1_S, IQ1_M, NVFP4 and the K-quants
// spell out their forms): the slice factor times the activation scale, rounded, times the integer
// dot, rounded, never fused with the sum it joins, so that gguf_expert_cpu reproduces every bit.
__device__ __forceinline__ float cpu_product(float factor, float d, int dot) {
    return __fmul_rn(__fmul_rn(factor, d), float(dot));
}

// Q4_K and Q5_K: the scaled dot less the minimum times the activation's sum, each step rounded.
__device__ __forceinline__ float cpu_product_min(float factor, float d, int dot, float minimum,
                                                 float sum) {
    return __fsub_rn(cpu_product(factor, d, dot), __fmul_rn(minimum, sum));
}

// prmt.b32: byte i of the result is byte c_i of b:a, c_i the low three bits of nibble i of `pick`,
// or eight copies of that byte's sign bit when the nibble's bit 3 is set (which __byte_perm masks).
__device__ __forceinline__ std::uint32_t prmt(std::uint32_t a, std::uint32_t b, std::uint32_t pick) {
    std::uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(pick));
    return r;
}

// The eight IQ4 codes of a word as products' terms, two words for its low 16 bits and two for its
// high ones, whose dots with the same four inputs add up to the dot with the codes' values. A code
// c < 8 selects its value v (all negative) from the first table, and a code c >= 8 there copies a
// sign: -1. The second table, picked with bit 3 inverted, gives v + 1 (all positive) for c >= 8 and
// 0 for c < 8. The terms follow the codes' order, so the inputs do too: iq4_inputs.
__device__ __forceinline__ void iq4_terms(std::uint32_t q, int* w, int* h) {
    const std::uint32_t n = q ^ 0x88888888u;
    w[0] = int(prmt(0xBFAD9881u, 0xF6EADDCFu, q));
    h[0] = int(prmt(0x271A0E02u, 0x725A4636u, n));
    w[1] = int(prmt(0xBFAD9881u, 0xF6EADDCFu, q >> 16));
    h[1] = int(prmt(0x271A0E02u, 0x725A4636u, n >> 16));
}

// Byte j of a slice's codes holds value j in its low nibble and value j + 16 in its high one.
__device__ __forceinline__ void iq4_inputs(int* a) {
    int r[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        r[2 * j]     = int(prmt(a[j], a[j + 4], 0x5140));
        r[2 * j + 1] = int(prmt(a[j], a[j + 4], 0x7362));
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) { a[j] = r[j]; }
}

__device__ __forceinline__ int iq4_dot(const int* w, const int* h, const int* a) {
    return dot4(h + 4, a + 4, dot4(w + 4, a + 4, dot4(h, a, dot4(w, a, 0))));
}

// The eight E2M1 codes of a word (MXFP4, NVFP4) in the same way, in halves: a code c < 8 selects
// its magnitude in w and 0 in h (the sign copies of a positive byte), a code c >= 8 the reverse, so
// a dot is the difference of two.
__device__ __forceinline__ void e2m1_terms(std::uint32_t q, int* w, int* h) {
    const std::uint32_t n = q ^ 0x88888888u;
    w[0]                  = int(prmt(0x03020100u, 0x0C080604u, q));
    h[0]                  = int(prmt(0x03020100u, 0x0C080604u, n));
    w[1]                  = int(prmt(0x03020100u, 0x0C080604u, q >> 16));
    h[1]                  = int(prmt(0x03020100u, 0x0C080604u, n >> 16));
}

// dot() is the contribution of one slice to one column: d and sum are the column's slice scale and
// the sum of its unquantized values.
template <ggml_type type>
struct Decoder;

template <>
struct Decoder<GGML_TYPE_Q8_0> {
    static constexpr int kBlockElems = 32, kBlockBytes = 34, kTableWords = 0;
    __device__ static const std::uint32_t* table() { return nullptr; }
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int, const std::uint32_t*,
                                                  Slice& s) {
        s.f[0] = half_at(b);
#pragma unroll
        for (int i = 0; i < 8; ++i) { s.w[i] = int(u32_a2(b + 2 + 4 * i)); }
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return cpu_product(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)));
    }
};

// A Q8_0 block has 32 code bytes after its half scale. Adjacent blocks alternate between
// the two halfword alignments. Read the last halfword separately to stay inside the block.
struct AlignedQ8 : Decoder<GGML_TYPE_Q8_0> {
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int, const std::uint32_t*,
                                                  Slice& s) {
        const auto address   = reinterpret_cast<std::uintptr_t>(b + 2);
        const auto* words    = reinterpret_cast<const std::uint32_t*>(address & ~std::uintptr_t(3));
        const unsigned shift = unsigned(address & 2) * 8;
        std::uint32_t raw[9];
#pragma unroll
        for (int i = 0; i < 8; ++i) { raw[i] = words[i]; }
        raw[8] = *reinterpret_cast<const std::uint16_t*>(b + 32);
        s.f[0] = half_at(b);
#pragma unroll
        for (int i = 0; i < 8; ++i) { s.w[i] = int(__funnelshift_r(raw[i], raw[i + 1], shift)); }
    }
};

// Q4_0: codes c in 0..15, value d * (c - 8); value j < 16 is the low nibble of byte j, value
// j + 16 its high nibble.
template <>
struct Decoder<GGML_TYPE_Q4_0> {
    static constexpr int kBlockElems = 32, kBlockBytes = 18, kTableWords = 0;

    __device__ static const std::uint32_t* table() { return nullptr; }

    // The 18-byte block starts 2-byte aligned: five aligned words cover it (the last one may reach
    // two bytes past it, never past a 4-byte boundary of the allocation), against nine 2-byte loads.
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int, const std::uint32_t*,
                                                  Slice& s) {
        const auto at       = reinterpret_cast<std::uintptr_t>(b);
        const auto* w       = reinterpret_cast<const std::uint32_t*>(at & ~std::uintptr_t(3));
        const unsigned skew = unsigned(at & 2) * 8; // 0 or 16
        std::uint32_t word[5];
#pragma unroll
        for (int i = 0; i < 5; ++i) { word[i] = w[i]; }
        const std::uint32_t d = __funnelshift_rc(word[0], word[1], skew) & 0xFFFFu;
        s.f[0]                = __half2float(__ushort_as_half(static_cast<unsigned short>(d)));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t q = __funnelshift_rc(word[j], word[j + 1], 16 + skew);
            s.w[j]                = int(__vsubss4(q & 0x0F0F0F0Fu, 0x08080808u));
            s.w[j + 4]            = int(__vsubss4((q >> 4) & 0x0F0F0F0Fu, 0x08080808u));
        }
    }

    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return cpu_product(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)));
    }
};

// Q5_0: Q4_0's nibbles with a fifth bit per value in qh (bit j for value j), value d * (c - 16).
template <>
struct Decoder<GGML_TYPE_Q5_0> {
    static constexpr int kBlockElems = 32, kBlockBytes = 22, kTableWords = 0;

    __device__ static const std::uint32_t* table() { return nullptr; }

    // The four bits of `h` as bit 4 of four bytes.
    __device__ __forceinline__ static std::uint32_t high_bits(std::uint32_t h) {
        return ((h << 4) & 0x00000010u) | ((h << 11) & 0x00001000u) | ((h << 18) & 0x00100000u) |
               ((h << 25) & 0x10000000u);
    }

    __device__ __forceinline__ static void decode(const std::uint8_t* b, int, const std::uint32_t*,
                                                  Slice& s) {
        s.f[0]                 = half_at(b);
        const std::uint32_t qh = u32_a2(b + 2);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t q  = u32_a2(b + 6 + 4 * j);
            const std::uint32_t lo = (q & 0x0F0F0F0Fu) | high_bits(qh >> (4 * j));
            const std::uint32_t hi = ((q >> 4) & 0x0F0F0F0Fu) | high_bits(qh >> (16 + 4 * j));
            s.w[j]                 = int(__vsubss4(lo, 0x10101010u));
            s.w[j + 4]             = int(__vsubss4(hi, 0x10101010u));
        }
    }

    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return cpu_product(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)));
    }
};

// Q4_1 and Q5_1: unsigned codes c (Q4_0's and Q5_0's places), value c * d + m. The dot takes m as
// the K-quants' minimum, with the opposite sign.
template <>
struct Decoder<GGML_TYPE_Q4_1> {
    static constexpr int kBlockElems = 32, kBlockBytes = 20, kTableWords = 0;

    __device__ static const std::uint32_t* table() { return nullptr; }

    __device__ __forceinline__ static void decode(const std::uint8_t* b, int, const std::uint32_t*,
                                                  Slice& s) {
        const auto* w   = reinterpret_cast<const std::uint32_t*>(b); // blocks of whole words
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(w));
        s.f[0]          = dm.x;
        s.f[1]          = -dm.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t q = w[1 + j];
            s.w[j]                = int(q & 0x0F0F0F0Fu);
            s.w[j + 4]            = int((q >> 4) & 0x0F0F0F0Fu);
        }
    }

    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float sum) {
        return cpu_product_min(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)), s.f[1], sum);
    }
};

template <>
struct Decoder<GGML_TYPE_Q5_1> {
    static constexpr int kBlockElems = 32, kBlockBytes = 24, kTableWords = 0;

    __device__ static const std::uint32_t* table() { return nullptr; }

    __device__ __forceinline__ static void decode(const std::uint8_t* b, int, const std::uint32_t*,
                                                  Slice& s) {
        const auto* w          = reinterpret_cast<const std::uint32_t*>(b);
        const float2 dm        = __half22float2(*reinterpret_cast<const half2*>(w));
        const std::uint32_t qh = w[1];
        s.f[0]                 = dm.x;
        s.f[1]                 = -dm.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t q = w[2 + j];
            s.w[j]     = int((q & 0x0F0F0F0Fu) | Decoder<GGML_TYPE_Q5_0>::high_bits(qh >> (4 * j)));
            s.w[j + 4] = int(((q >> 4) & 0x0F0F0F0Fu) |
                             Decoder<GGML_TYPE_Q5_0>::high_bits(qh >> (16 + 4 * j)));
        }
    }

    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float sum) {
        return cpu_product_min(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)), s.f[1], sum);
    }
};

// Loyal Puli TQ1_G: 256 values in 58 bytes; eight 32-value slices, slice u covering chunks 2u and
// 2u+1 with factors f0 and f1 (gain * log scale). Blocks are only 2-byte aligned.
template <>
struct Decoder<GGML_TYPE_TQ1_G> {
    static constexpr int kBlockElems = 256, kBlockBytes = 58, kTableWords = 0;

    __device__ static const std::uint32_t* table() { return nullptr; }

    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t*, Slice& s) {
        std::uint32_t w[8];
        tq1g::slice(b, u, w, s.f[0], s.f[1]);
#pragma unroll
        for (int i = 0; i < 8; ++i) { s.w[i] = int(w[i]); }
    }

    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return __fmul_rn(d, __fadd_rn(__fmul_rn(s.f[0], float(dot4(s.w, a, 0))),
                                      __fmul_rn(s.f[1], float(dot4(s.w + 4, a + 4, 0)))));
    }
};

// Q1_0: 128 bits, value +d where bit j % 8 of byte j / 8 is set and -d where it is not. A block is
// four 32-value slices.
template <>
struct Decoder<GGML_TYPE_Q1_0> {
    static constexpr int kBlockElems = 128, kBlockBytes = 18, kTableWords = 0;

    __device__ static const std::uint32_t* table() { return nullptr; }

    // Four bits as four bytes of 1 (set) or -1.
    __device__ __forceinline__ static int signs(std::uint32_t bits) {
        const std::uint32_t ones = ((bits & 0xFu) * 0x00204081u) & 0x01010101u;
        return int(~(ones * 0xFFu) | 0x01010101u);
    }

    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u, const std::uint32_t*,
                                                  Slice& s) {
        s.f[0]                = half_at(b);
        const std::uint32_t q = u32_a2(b + 2 + 4 * u);
#pragma unroll
        for (int j = 0; j < 8; ++j) { s.w[j] = signs(q >> (4 * j)); }
    }

    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return cpu_product(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)));
    }
};

// Q2_0: 64 two-bit codes c, value d * (c - 1); value j is bits 2(j % 4) of byte j / 4. A block is
// two 32-value slices.
template <>
struct Decoder<GGML_TYPE_Q2_0> {
    static constexpr int kBlockElems = 64, kBlockBytes = 18, kTableWords = 0;

    __device__ static const std::uint32_t* table() { return nullptr; }

    // The four codes of byte `x` as four bytes, minus one each.
    __device__ __forceinline__ static int spread(std::uint32_t x) {
        x &= 0xFFu;
        return int(__vsubss4((x | (x << 6) | (x << 12) | (x << 18)) & 0x03030303u, 0x01010101u));
    }

    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t*, Slice& s) {
        s.f[0] = half_at(b);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const std::uint32_t q = u32_a2(b + 2 + 8 * u + 4 * h);
#pragma unroll
            for (int byte = 0; byte < 4; ++byte) { s.w[4 * h + byte] = spread(q >> (8 * byte)); }
        }
    }

    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return cpu_product(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)));
    }

    // The transposed form for activations stored by decode_quantize<true>: word 4h + k holds the
    // raw codes of values 16h + k, 16h + 4 + k, 16h + 8 + k and 16h + 12 + k, two operations per
    // word instead of a spread per byte, and the codes' offset of one comes off as the slice's sum
    // of quantized activations. The integer dot is the same, so the product is dot()'s bit for bit.
    static constexpr bool kTransposed = true;

    // `b` is global memory (device or mapped host): read-only loads.
    __device__ __forceinline__ static void decode_t(const std::uint8_t* b, int u, Slice& s) {
        const auto* h16 = reinterpret_cast<const unsigned short*>(b);
        s.f[0]          = __half2float(__ushort_as_half(__ldg(h16)));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const std::uint32_t q = std::uint32_t(__ldg(h16 + 1 + 4 * u + 2 * h)) |
                                    (std::uint32_t(__ldg(h16 + 2 + 4 * u + 2 * h)) << 16);
#pragma unroll
            for (int k = 0; k < 4; ++k) { s.w[4 * h + k] = int((q >> (2 * k)) & 0x03030303u); }
        }
    }

    __device__ __forceinline__ static float dot_t(const Slice& s, const int* a, float d, int qsum) {
        return cpu_product(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)) - qsum);
    }
};

// Decoders with a transposed form (decode_t / dot_t over decode_quantize<true> activations).
template <class D, class = void>
struct transposed : std::false_type {};
template <class D>
struct transposed<D, std::void_t<decltype(D::kTransposed)>> : std::bool_constant<D::kTransposed> {};

// Decoders with a code-order form (decode_o / dot_o over inputs_o activations). sm_60 has no byte
// dot instruction and the form takes two dots a word, so the E2M1 types keep value order there.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
template <class D>
inline constexpr bool kSlowPairedDots =
    std::is_same_v<D, Decoder<GGML_TYPE_MXFP4>> || std::is_same_v<D, Decoder<GGML_TYPE_NVFP4>>;
#else
template <class D>
inline constexpr bool kSlowPairedDots = false;
#endif
// A decoder whose products keep value order.
template <class D>
struct ValueOrder : D {
    static constexpr bool kValueOrder = true;
};
template <class D>
concept code_ordered =
    requires(int* a) { D::inputs_o(a); } && !kSlowPairedDots<D> && !requires { D::kValueOrder; };

// Puts a slice's eight input words, loaded in value order, into the order dot_slice reads them.
template <class D>
__device__ __forceinline__ void order_inputs(int* a) {
    if constexpr (code_ordered<D>) { D::inputs_o(a); }
}

// Where a slice lies. Most decoders take the slice's block and its place there; one with row
// strides of its own (T3_2) takes the row and the slice's number in it.
template <class D>
concept row_addressed = requires(const std::uint8_t* base) { D::row_stride(base, 0, 0); };

template <class D>
__device__ __forceinline__ std::int64_t row_offset(const std::uint8_t* base, int row,
                                                   std::int64_t row_bytes, int k) {
    if constexpr (row_addressed<D>) { row_bytes = D::row_stride(base, row_bytes, k); }
    return std::int64_t(row) * row_bytes;
}

template <class D>
__device__ __forceinline__ std::int64_t block_offset(int s) {
    if constexpr (row_addressed<D>) { return 0; }
    return std::int64_t(s / (D::kBlockElems / 32)) * D::kBlockBytes;
}

template <class D>
__device__ __forceinline__ int slice_place(int s) {
    return row_addressed<D> ? s : s % (D::kBlockElems / 32);
}

// The same for slice lane + 32 it, whose lane's offset and place are known.
template <class D>
__device__ __forceinline__ std::int64_t pass_offset(int it) {
    if constexpr (row_addressed<D>) { return 0; }
    return std::int64_t(32 / (D::kBlockElems / 32)) * it * D::kBlockBytes;
}

template <class D>
__device__ __forceinline__ int pass_place(int place, int it) {
    return row_addressed<D> ? place + 32 * it : place;
}

// A slice and its product in a decoder's transposed or code-order form when it has one; `sum` serves
// the plain form and `qsum` the transposed one.
template <class D, bool Cooperative = false>
__device__ __forceinline__ void decode_words(const std::uint8_t* b, int sub,
                                             const std::uint32_t* table, Slice& s) {
    if constexpr (Cooperative && (std::is_same_v<D, Decoder<GGML_TYPE_Q4_K>> ||
                                  std::is_same_v<D, Decoder<GGML_TYPE_Q5_K>> ||
                                  std::is_same_v<D, Decoder<GGML_TYPE_Q6_K>>)) {
        D::template decode<true>(b, sub, table, s);
    } else {
        D::decode(b, sub, table, s);
    }
}

template <class D, bool Cooperative = false>
__device__ __forceinline__ void decode_slice(const std::uint8_t* b, int sub,
                                             const std::uint32_t* table, Slice& s) {
    if constexpr (transposed<D>::value) {
        D::decode_t(b, sub, s);
    } else if constexpr (code_ordered<D>) {
        D::decode_o(b, sub, s);
    } else {
        decode_words<D, Cooperative>(b, sub, table, s);
    }
}
template <class D>
__device__ __forceinline__ float dot_slice(const Slice& s, const int* a, float d, float sum,
                                           int qsum) {
    if constexpr (transposed<D>::value) {
        return D::dot_t(s, a, d, qsum);
    } else if constexpr (code_ordered<D>) {
        return D::dot_o(s, a, d);
    } else {
        return D::dot(s, a, d, sum);
    }
}

template <>
struct Decoder<GGML_TYPE_IQ4_NL> {
    static constexpr int kBlockElems = 32, kBlockBytes = 18, kTableWords = 0;
    __device__ static const std::uint32_t* table() { return nullptr; }
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int, const std::uint32_t*,
                                                  Slice& s) {
        s.f[0] = half_at(b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = get_int_from_table_16(int(u32_a2(b + 2 + 4 * j)), kvalues_iq4nl);
            s.w[j]       = v.x;
            s.w[j + 4]   = v.y;
        }
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return cpu_product(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)));
    }

    // The code-order form (iq4_terms) over iq4_inputs activations: the same integer dot.
    __device__ __forceinline__ static void decode_o(const std::uint8_t* b, int, Slice& s) {
        s.f[0] = half_at(b);
#pragma unroll
        for (int j = 0; j < 4; ++j) { iq4_terms(u32_a2(b + 2 + 4 * j), s.w + 2 * j, s.h + 2 * j); }
    }
    __device__ __forceinline__ static void inputs_o(int* a) { iq4_inputs(a); }
    __device__ __forceinline__ static float dot_o(const Slice& s, const int* a, float d) {
        return cpu_product(s.f[0], d, iq4_dot(s.w, s.h, a));
    }
};

// MXFP4: an E8M0 exponent byte e, then value j < 16 the low nibble of byte j + 1 and value j + 16
// its high nibble, each an E2M1 code's value (kvalues_mxfp4 holds them doubled) times 2^(e - 127).
// The 17-byte block starts at any byte: five aligned words cover its codes, the last reaching at
// most three bytes past the block (into the next block or the bound device tail).
template <>
struct Decoder<GGML_TYPE_MXFP4> {
    static constexpr int kBlockElems = 32, kBlockBytes = 17, kTableWords = 0;
    __device__ static const std::uint32_t* table() { return nullptr; }
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int, const std::uint32_t*,
                                                  Slice& s) {
        s.f[0]              = ggml_cuda_e8m0_to_fp32(b[0]) * 0.5f;
        const auto at       = reinterpret_cast<std::uintptr_t>(b + 1);
        const auto* w       = reinterpret_cast<const std::uint32_t*>(at & ~std::uintptr_t(3));
        const unsigned skew = unsigned(at & 3) * 8;
        std::uint32_t word[5];
#pragma unroll
        for (int i = 0; i < 5; ++i) { word[i] = w[i]; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = get_int_from_table_16(int(__funnelshift_r(word[j], word[j + 1], skew)),
                                                 kvalues_mxfp4);
            s.w[j]       = v.x;
            s.w[j + 4]   = v.y;
        }
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return cpu_product(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)));
    }

    // The code-order form (e2m1_terms) over iq4_inputs activations: the same integer dot.
    __device__ __forceinline__ static void decode_o(const std::uint8_t* b, int, Slice& s) {
        s.f[0]              = ggml_cuda_e8m0_to_fp32(b[0]) * 0.5f;
        const auto at       = reinterpret_cast<std::uintptr_t>(b + 1);
        const auto* w       = reinterpret_cast<const std::uint32_t*>(at & ~std::uintptr_t(3));
        const unsigned skew = unsigned(at & 3) * 8;
        std::uint32_t word[5];
#pragma unroll
        for (int i = 0; i < 5; ++i) { word[i] = w[i]; }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            e2m1_terms(__funnelshift_r(word[j], word[j + 1], skew), s.w + 2 * j, s.h + 2 * j);
        }
    }

    __device__ __forceinline__ static void inputs_o(int* a) { iq4_inputs(a); }

    __device__ __forceinline__ static float dot_o(const Slice& s, const int* a, float d) {
        return cpu_product(s.f[0], d,
                           dot4(s.w + 4, a + 4, dot4(s.w, a, 0)) -
                               dot4(s.h + 4, a + 4, dot4(s.h, a, 0)));
    }
};

// NVFP4: four UE4M3 scale bytes (one per 16 values) and 32 bytes of E2M1 codes; value j of
// sub-block s is the low nibble of code byte 8 s + j for j < 8 and the high nibble of code byte
// 8 s + j - 8 otherwise. A 64-value block is two slices of two sub-blocks each. Blocks of 36 bytes
// in rows of whole blocks start 4-byte aligned. The product is Q6_K's form over the two halves.
template <>
struct Decoder<GGML_TYPE_NVFP4> {
    static constexpr int kBlockElems = 64, kBlockBytes = 36, kTableWords = 0;
    __device__ static const std::uint32_t* table() { return nullptr; }
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u, const std::uint32_t*,
                                                  Slice& s) {
        const std::uint32_t d = u32_a4(b);
        s.f[0]                = ue4m3_half(d >> (16 * u));
        s.f[1]                = ue4m3_half(d >> (16 * u + 8));
        // Code word k holds bytes 4k..4k+3 of the slice's 16: low nibbles are values 4k..4k+3 of
        // its sub-block (k < 2) or of the second (k >= 2, values 16 + 4(k - 2) ...), high nibbles
        // the same eight positions later.
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = get_int_from_table_16(int(u32_a4(b + 4 + 16 * u + 4 * k)), kvalues_mxfp4);
            s.w[4 * (k / 2) + k % 2]     = v.x;
            s.w[4 * (k / 2) + 2 + k % 2] = v.y;
        }
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return __fmul_rn(d, __fadd_rn(__fmul_rn(s.f[0], float(dot4(s.w, a, 0))),
                                      __fmul_rn(s.f[1], float(dot4(s.w + 4, a + 4, 0)))));
    }

    // The code-order form (e2m1_terms): the same two integer dots. A code byte holds values j and
    // j + 8 of its sub-block, so the inputs interleave the words of each eight.
    __device__ __forceinline__ static void decode_o(const std::uint8_t* b, int u, Slice& s) {
        const std::uint32_t d = u32_a4(b);
        s.f[0]                = ue4m3_half(d >> (16 * u));
        s.f[1]                = ue4m3_half(d >> (16 * u + 8));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            e2m1_terms(u32_a4(b + 4 + 16 * u + 4 * k), s.w + 2 * k, s.h + 2 * k);
        }
    }

    __device__ __forceinline__ static void inputs_o(int* a) {
        int r[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k  = 4 * (j / 2) + j % 2;
            r[2 * j]     = int(prmt(a[k], a[k + 2], 0x5140));
            r[2 * j + 1] = int(prmt(a[k], a[k + 2], 0x7362));
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) { a[j] = r[j]; }
    }

    __device__ __forceinline__ static float dot_o(const Slice& s, const int* a, float d) {
        return __fmul_rn(d, __fadd_rn(__fmul_rn(s.f[0], float(dot4(s.w, a, 0) - dot4(s.h, a, 0))),
                                      __fmul_rn(s.f[1], float(dot4(s.w + 4, a + 4, 0) -
                                                              dot4(s.h + 4, a + 4, 0)))));
    }
};

template <>
struct Decoder<GGML_TYPE_IQ4_XS> {
    static constexpr int kBlockElems = 256, kBlockBytes = 136, kTableWords = 0;
    __device__ static const std::uint32_t* table() { return nullptr; }
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t*, Slice& s) {
        const std::uint32_t sh = *reinterpret_cast<const std::uint16_t*>(b + 2);
        const int ls           = ((b[4 + u / 2] >> (4 * (u & 1))) & 0xF) | (((sh >> (2 * u)) & 3) << 4);
        s.f[0]                 = half_at(b) * float(ls - 32);
        const uint2 lo         = *reinterpret_cast<const uint2*>(b + 8 + 16 * u);
        const uint2 hi         = *reinterpret_cast<const uint2*>(b + 16 + 16 * u);
        const std::uint32_t q[4] = {lo.x, lo.y, hi.x, hi.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = get_int_from_table_16(int(q[j]), kvalues_iq4nl);
            s.w[j]       = v.x;
            s.w[j + 4]   = v.y;
        }
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return cpu_product(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)));
    }

    // The code-order form (iq4_terms) over iq4_inputs activations: the same integer dot.
    __device__ __forceinline__ static void decode_o(const std::uint8_t* b, int u, Slice& s) {
        const uint2 head = *reinterpret_cast<const uint2*>(b); // d, the scales' high bits, low bits
        const int ls = ((head.y >> (4 * u)) & 0xF) | (((head.x >> (16 + 2 * u)) & 3) << 4);
        s.f[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(head.x))) * float(ls - 32);
        const uint2 lo = *reinterpret_cast<const uint2*>(b + 8 + 16 * u);
        const uint2 hi = *reinterpret_cast<const uint2*>(b + 16 + 16 * u);
        iq4_terms(lo.x, s.w, s.h);
        iq4_terms(lo.y, s.w + 2, s.h + 2);
        iq4_terms(hi.x, s.w + 4, s.h + 4);
        iq4_terms(hi.y, s.w + 6, s.h + 6);
    }
    __device__ __forceinline__ static void inputs_o(int* a) { iq4_inputs(a); }
    __device__ __forceinline__ static float dot_o(const Slice& s, const int* a, float d) {
        return cpu_product(s.f[0], d, iq4_dot(s.w, s.h, a));
    }
};

template <>
struct Decoder<GGML_TYPE_Q4_K> {
    static constexpr int kBlockElems = 256, kBlockBytes = 144, kTableWords = 0;
    __device__ static const std::uint32_t* table() { return nullptr; }
    template <bool Cooperative = false>
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t*, Slice& s) {
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
        int sc, m;
        scale_min_k4(b + 4, u, sc, m);
        s.f[0]              = dm.x * float(sc);
        s.f[1]              = dm.y * float(m);
        const uint4* qs     = reinterpret_cast<const uint4*>(b + 16 + 32 * (u / 2));
        uint4 a0, a1;
        if constexpr (Cooperative) {
            const unsigned mask = 0xFFu << (threadIdx.x & 24);
            const uint4 own = qs[u & 1];
            const uint4 peer = make_uint4(__shfl_xor_sync(mask, own.x, 1, 8),
                                          __shfl_xor_sync(mask, own.y, 1, 8),
                                          __shfl_xor_sync(mask, own.z, 1, 8),
                                          __shfl_xor_sync(mask, own.w, 1, 8));
            a0 = (u & 1) ? peer : own;
            a1 = (u & 1) ? own : peer;
        } else {
            a0 = qs[0];
            a1 = qs[1];
        }
        const int shift     = 4 * (u & 1);
        const std::uint32_t v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) { s.w[i] = int((v[i] >> shift) & 0x0F0F0F0Fu); }
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float sum) {
        return cpu_product_min(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)), s.f[1], sum);
    }
};

template <>
struct Decoder<GGML_TYPE_Q5_K> {
    static constexpr int kBlockElems = 256, kBlockBytes = 176, kTableWords = 0;
    __device__ static const std::uint32_t* table() { return nullptr; }
    template <bool Cooperative = false>
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t*, Slice& s) {
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
        int sc, m;
        scale_min_k4(b + 4, u, sc, m);
        s.f[0]          = dm.x * float(sc);
        s.f[1]          = dm.y * float(m);
        const uint4* ql = reinterpret_cast<const uint4*>(b + 48 + 32 * (u / 2));
        const int shift = 4 * (u & 1);
        if constexpr (Cooperative) {
            const unsigned mask      = 0xFFu << (threadIdx.x & 24);
            const std::uint32_t my_h = reinterpret_cast<const std::uint32_t*>(b + 16)[u];
            const uint4 own          = ql[u & 1];
            const std::uint32_t own_v[4] = {own.x, own.y, own.z, own.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const std::uint32_t p  = __shfl_xor_sync(mask, own_v[i], 1, 8);
                const std::uint32_t w0 = (u & 1) ? p : own_v[i];
                const std::uint32_t w1 = (u & 1) ? own_v[i] : p;
                const std::uint32_t h0 = __shfl_sync(mask, my_h, i, 8);
                const std::uint32_t h1 = __shfl_sync(mask, my_h, i + 4, 8);
                s.w[i]     = int(((w0 >> shift) & 0x0F0F0F0Fu) | (((h0 >> u) << 4) & 0x10101010u));
                s.w[i + 4] = int(((w1 >> shift) & 0x0F0F0F0Fu) | (((h1 >> u) << 4) & 0x10101010u));
            }
        } else {
            const uint4* qh           = reinterpret_cast<const uint4*>(b + 16);
            const uint4 h0 = qh[0], h1 = qh[1], l0 = ql[0], l1 = ql[1];
            const std::uint32_t hv[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
            const std::uint32_t lv[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s.w[i] = int(((lv[i] >> shift) & 0x0F0F0F0Fu) | (((hv[i] >> u) << 4) & 0x10101010u));
            }
        }
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float sum) {
        return cpu_product_min(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)), s.f[1], sum);
    }
};

template <>
struct Decoder<GGML_TYPE_Q6_K> {
    static constexpr int kBlockElems = 256, kBlockBytes = 210, kTableWords = 0;
    __device__ static const std::uint32_t* table() { return nullptr; }
    template <bool Cooperative = false>
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t*, Slice& s) {
        const int h = u / 4, q = u % 4;
        const float d        = half_at(b + 208);
        const auto* sc       = reinterpret_cast<const std::int8_t*>(b + 192 + 8 * h);
        s.f[0]               = d * float(sc[2 * q]);
        s.f[1]               = d * float(sc[2 * q + 1]);
        const std::uint8_t* ql = b + 64 * h + 32 * (q & 1);
        const std::uint8_t* qh = b + 128 + 32 * h;
        if constexpr (Cooperative) {
            const unsigned mask = 0xFu << (threadIdx.x & 28);
#pragma unroll
            for (int base = 0; base < 8; base += 4) {
                const std::uint32_t hi = u32_a2(qh + 4 * (base + q));
                const std::uint32_t lo0 = u32_a2(ql + 4 * (base + (q >> 1)));
                const std::uint32_t lo1 = u32_a2(ql + 4 * (base + 2 + (q >> 1)));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const std::uint32_t high = __shfl_sync(mask, hi, j, 4);
                    const std::uint32_t low = __shfl_sync(mask, j < 2 ? lo0 : lo1,
                                                         (q & 1) + 2 * (j & 1), 4);
                    const std::uint32_t v = ((low >> (4 * (q >> 1))) & 0x0F0F0F0Fu) |
                                            (((high >> (2 * q)) << 4) & 0x30303030u);
                    s.w[base + j] = int(v ^ 0xE0E0E0E0u ^ ((v & 0x20202020u) * 6u));
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const std::uint32_t v = ((u32_a2(ql + 4 * i) >> (4 * (q >> 1))) & 0x0F0F0F0Fu) |
                                        (((u32_a2(qh + 4 * i) >> (2 * q)) << 4) & 0x30303030u);
                // v - 32 per byte, v in [0, 64): flip the high bits by whether v is below 32.
                s.w[i] = int(v ^ 0xE0E0E0E0u ^ ((v & 0x20202020u) * 6u));
            }
        }
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return __fmul_rn(d, __fadd_rn(__fmul_rn(s.f[0], float(dot4(s.w, a, 0))),
                                      __fmul_rn(s.f[1], float(dot4(s.w + 4, a + 4, 0)))));
    }
};

template <>
struct Decoder<GGML_TYPE_Q2_K> {
    static constexpr int kBlockElems = 256, kBlockBytes = 84, kTableWords = 0;
    __device__ static const std::uint32_t* table() { return nullptr; }
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t*, Slice& s) {
        const int h = u / 4, j = u % 4;
        const float2 dm      = __half22float2(*reinterpret_cast<const half2*>(b + 80));
        const std::uint32_t lo = b[8 * h + 2 * j], hi = b[8 * h + 2 * j + 1];
        s.f[0]               = dm.x * float(lo & 0xF);
        s.f[1]               = dm.x * float(hi & 0xF);
        s.f[2]               = dm.y * float(lo >> 4);
        s.f[3]               = dm.y * float(hi >> 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s.w[i] = int((u32_a4(b + 16 + 32 * h + 4 * i) >> (2 * j)) & 0x03030303u);
        }
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        // Spelled out as the CPU's product computes it (gguf_expert_cpu): each half's scaled dot,
        // then each half's minimum times its codes' sum off it.
        float v = __fmul_rn(s.f[1], float(dot4(s.w + 4, a + 4, 0)));
        v       = __fmaf_rn(s.f[0], float(dot4(s.w, a, 0)), v);
        v       = __fmaf_rn(-s.f[2], float(sum4(a)), v);
        v       = __fmaf_rn(-s.f[3], float(sum4(a + 4)), v);
        return __fmul_rn(d, v);
    }
};

template <>
struct Decoder<GGML_TYPE_Q3_K> {
    static constexpr int kBlockElems = 256, kBlockBytes = 110, kTableWords = 0;
    __device__ static const std::uint32_t* table() { return nullptr; }
    __device__ __forceinline__ static int scale(const std::uint8_t* b, int k) {
        return (((b[96 + k % 8] >> (4 * (k / 8))) & 0xF) | (((b[104 + k % 4] >> (2 * (k / 4))) & 3) << 4)) - 32;
    }
    // A value is (low two bits) + 4 (high bit) - 4. The slice keeps the low bits (w) and four
    // times the high bit (h) apart, two operations a word each, and the product subtracts four
    // times the activations' sum: the same integers as the value bytes'. A block is only 2-byte
    // aligned, so its words come from aligned loads shifted into place.
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t*, Slice& s) {
        const int h = u / 4, j = u % 4;
        const float d = half_at(b + 108);
        s.f[0]        = d * float(scale(b, 8 * h + 2 * j));
        s.f[1]        = d * float(scale(b, 8 * h + 2 * j + 1));
        const auto at        = reinterpret_cast<std::uintptr_t>(b);
        const auto* words    = reinterpret_cast<const std::uint32_t*>(at & ~std::uintptr_t(3));
        const unsigned shift = unsigned(at & 3) * 8;
        std::uint32_t hm[9], qs[9];
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            hm[i] = words[i];
            qs[i] = words[8 + 8 * h + i];
        }
        // The high bit of value 4i + k sits at bit 4h + j of byte k of hmask word i; rotated to
        // bit 2 of its byte.
        const unsigned hshift = unsigned(4 * h + j + 30) & 31;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t q  = __funnelshift_r(qs[i], qs[i + 1], shift);
            const std::uint32_t hb = __funnelshift_r(hm[i], hm[i + 1], shift);
            s.w[i]                 = int((q >> (2 * j)) & 0x03030303u);
            s.h[i]                 = int(__funnelshift_r(hb, hb, hshift) & 0x04040404u);
        }
    }
    // Q6_K's form, each step rounded, as gguf_expert_cpu computes it.
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        const int lo = dot4(s.h, a, dot4(s.w, a, 0)) - 4 * sum4(a);
        const int hi = dot4(s.h + 4, a + 4, dot4(s.w + 4, a + 4, 0)) - 4 * sum4(a + 4);
        return __fmul_rn(d, __fadd_rn(__fmul_rn(s.f[0], float(lo)), __fmul_rn(s.f[1], float(hi))));
    }
};

template <>
struct Decoder<GGML_TYPE_IQ2_XXS> {
    static constexpr int kBlockElems = 256, kBlockBytes = 66, kTableWords = 512;
    __device__ static const std::uint32_t* table() {
        return reinterpret_cast<const std::uint32_t*>(iq2xxs_grid);
    }
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t* tab, Slice& s) {
        const std::uint32_t idx = u32_a2(b + 2 + 8 * u);
        const std::uint32_t aux = u32_a2(b + 6 + 8 * u);
        s.f[0]                  = half_at(b) * (0.5f + float(aux >> 28)) * 0.25f;
        const auto* grid        = reinterpret_cast<const uint2*>(tab);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 g          = grid[(idx >> (8 * l)) & 0xFF];
            const std::uint32_t sg = ksigns((aux >> (7 * l)) & 0x7F);
            s.w[2 * l]             = negate_bytes(g.x, sg);
            s.w[2 * l + 1]         = negate_bytes(g.y, sg >> 4);
        }
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return cpu_product(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)));
    }
};

// Agention's trellis types: a block is four 32-value slices, each two lanes of eight codebook pairs
// (tq.cuh); the value is d * TQ_LUT_I8_SCALE times the pair's int8.
template <ggml_type type>
struct TrellisDecoder {
    static constexpr int kBlockElems = 128, kBlockBytes = sizeof(typename tq_block_info<type>::block_t),
                         kTableWords = TQ_LUT_POINTS / 2;
    __device__ static const std::uint32_t* table() {
        return reinterpret_cast<const std::uint32_t*>(tq_lut_i8);
    }
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t* tab, Slice& s) {
        const auto* lut = reinterpret_cast<const std::uint16_t*>(tab);
        s.f[0]          = half_at(b) * TQ_LUT_I8_SCALE;
        tq_lane_codes<type>(b + 2, 2 * u, lut, s.w);
        tq_lane_codes<type>(b + 2, 2 * u + 1, lut, s.w + 4);
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return cpu_product(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)));
    }
};
template <>
struct Decoder<GGML_TYPE_TQ2_T> : TrellisDecoder<GGML_TYPE_TQ2_T> {};
template <>
struct Decoder<GGML_TYPE_TQK6> : TrellisDecoder<GGML_TYPE_TQK6> {};
template <>
struct Decoder<GGML_TYPE_TQK7> : TrellisDecoder<GGML_TYPE_TQK7> {};
template <>
struct Decoder<GGML_TYPE_TQP5> : TrellisDecoder<GGML_TYPE_TQP5> {};
template <>
struct Decoder<GGML_TYPE_TQP6> : TrellisDecoder<GGML_TYPE_TQP6> {};
template <>
struct Decoder<GGML_TYPE_TQP7> : TrellisDecoder<GGML_TYPE_TQP7> {};

// A table of TernaryNet's T3_2 experts, among them P5_1 ones marked by bit 0 of their base pointers
// (ternary.cuh). A row keeps its expert's mark, and the decoder finds the slice's block itself.
template <>
struct Decoder<GGML_TYPE_T3_2> {
    static constexpr int kBlockElems = QK_T3_2, kBlockBytes = sizeof(block_t3_2), kTableWords = 256;

    __device__ static const std::uint32_t* table() {
        return reinterpret_cast<const std::uint32_t*>(t3_2_grid);
    }

    __device__ __forceinline__ static bool five_levels(const std::uint8_t* p) {
        return (reinterpret_cast<std::uintptr_t>(p) & T3_2_FIVE_LEVELS) != 0;
    }

    // The bytes of a row of k values of the expert at `base`.
    __device__ __forceinline__ static std::int64_t row_stride(const std::uint8_t* base,
                                                              std::int64_t row_bytes, int k) {
        return five_levels(base) ? std::int64_t(k / QK_P5_1 * int(sizeof(block_p5_1))) : row_bytes;
    }

    // Slice s of the row at `row`.
    __device__ __forceinline__ static void decode(const std::uint8_t* row, int s,
                                                  const std::uint32_t* tab, Slice& out) {
        const bool five = five_levels(row);
        ggml_cuda_t3_2_slice(row - (five ? 1 : 0), s, five, reinterpret_cast<const float*>(tab),
                             out.w, out.f[0]);
    }

    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return cpu_product(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)));
    }
};

template <>
struct Decoder<GGML_TYPE_IQ2_XS> {
    static constexpr int kBlockElems = 256, kBlockBytes = 74, kTableWords = 1024;
    __device__ static const std::uint32_t* table() {
        return reinterpret_cast<const std::uint32_t*>(iq2xs_grid);
    }
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t* tab, Slice& s) {
        const float d          = half_at(b);
        const std::uint32_t sc = b[66 + u];
        s.f[0]                 = d * (0.5f + float(sc & 0xF)) * 0.25f;
        s.f[1]                 = d * (0.5f + float(sc >> 4)) * 0.25f;
        const std::uint32_t q01 = u32_a2(b + 2 + 8 * u), q23 = u32_a2(b + 6 + 8 * u);
        const auto* grid        = reinterpret_cast<const uint2*>(tab);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t q  = ((l < 2 ? q01 : q23) >> (16 * (l & 1))) & 0xFFFF;
            const uint2 g          = grid[q & 511];
            const std::uint32_t sg = ksigns(q >> 9);
            s.w[2 * l]             = negate_bytes(g.x, sg);
            s.w[2 * l + 1]         = negate_bytes(g.y, sg >> 4);
        }
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        // Spelled out as the CPU's product computes it (gguf_expert_cpu), as IQ2_S's.
        return __fmul_rn(d, __fmaf_rn(s.f[0], float(dot4(s.w, a, 0)),
                                      __fmul_rn(s.f[1], float(dot4(s.w + 4, a + 4, 0)))));
    }
};

template <>
struct Decoder<GGML_TYPE_IQ2_S> {
    static constexpr int kBlockElems = 256, kBlockBytes = 82, kTableWords = 2048;
    __device__ static const std::uint32_t* table() {
        return reinterpret_cast<const std::uint32_t*>(iq2s_grid);
    }
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t* tab, Slice& s) {
        const float d          = half_at(b);
        const std::uint32_t sc = b[74 + u];
        s.f[0]                 = d * (0.5f + float(sc & 0xF)) * 0.25f;
        s.f[1]                 = d * (0.5f + float(sc >> 4)) * 0.25f;
        const std::uint32_t qs = u32_a2(b + 2 + 4 * u);
        const std::uint32_t sg = u32_a2(b + 34 + 4 * u);
        const std::uint32_t qh = b[66 + u];
        const auto* grid       = reinterpret_cast<const uint2*>(tab);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 g = grid[((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300)];
            s.w[2 * l]     = negate_bytes(g.x, sg >> (8 * l));
            s.w[2 * l + 1] = negate_bytes(g.y, sg >> (8 * l + 4));
        }
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        // Spelled out as the CPU's product computes it (gguf_expert_cpu).
        return __fmul_rn(d, __fmaf_rn(s.f[0], float(dot4(s.w, a, 0)),
                                      __fmul_rn(s.f[1], float(dot4(s.w + 4, a + 4, 0)))));
    }
};

template <>
struct Decoder<GGML_TYPE_IQ3_XXS> {
    static constexpr int kBlockElems = 256, kBlockBytes = 98, kTableWords = 256;
    __device__ static const std::uint32_t* table() { return iq3xxs_grid; }
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t* grid, Slice& s) {
        const std::uint32_t q0  = u32_a2(b + 2 + 8 * u);
        const std::uint32_t q1  = u32_a2(b + 6 + 8 * u);
        const std::uint32_t aux = u32_a2(b + 66 + 4 * u);
        s.f[0]                  = half_at(b) * (0.5f + float(aux >> 28)) * 0.5f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const std::uint32_t q  = p < 2 ? q0 : q1;
            const std::uint32_t sg = ksigns((aux >> (7 * p)) & 0x7F);
            s.w[2 * p]     = negate_bytes(grid[(q >> (16 * (p & 1))) & 0xFF], sg);
            s.w[2 * p + 1] = negate_bytes(grid[(q >> (16 * (p & 1) + 8)) & 0xFF], sg >> 4);
        }
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return cpu_product(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)));
    }
};

template <>
struct Decoder<GGML_TYPE_IQ3_S> {
    static constexpr int kBlockElems = 256, kBlockBytes = 110, kTableWords = 512;
    __device__ static const std::uint32_t* table() { return iq3s_grid; }
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t* grid, Slice& s) {
        const std::uint32_t q0 = u32_a2(b + 2 + 8 * u);
        const std::uint32_t q1 = u32_a2(b + 6 + 8 * u);
        const std::uint32_t qh = b[66 + u];
        const std::uint32_t sg = u32_a2(b + 74 + 4 * u);
        const int sc           = (b[106 + u / 2] >> (4 * (u & 1))) & 0xF;
        s.f[0]                 = half_at(b) * float(1 + 2 * sc);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const std::uint32_t idx = (((e < 4 ? q0 : q1) >> (8 * (e & 3))) & 0xFF) | ((qh << (8 - e)) & 0x100);
            s.w[e]                  = negate_bytes(grid[idx], sg >> (4 * e));
        }
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        return cpu_product(s.f[0], d, dot4(s.w + 4, a + 4, dot4(s.w, a, 0)));
    }
};

template <>
struct Decoder<GGML_TYPE_IQ1_S> {
    static constexpr int kBlockElems = 256, kBlockBytes = 50, kTableWords = 2048;
    __device__ static const std::uint32_t* table() { return iq1s_grid_gpu; }
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t* grid, Slice& s) {
        const std::uint32_t qs = u32_a2(b + 2 + 4 * u);
        const std::uint32_t qh = *reinterpret_cast<const std::uint16_t*>(b + 34 + 2 * u);
        s.f[0] = half_at(b) * float(((qh >> 11) & 0x0E) + 1);
        s.f[1] = -1.0f + IQ1S_DELTA - float(qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t g = grid[((qs >> (8 * l)) & 0xFF) | (((qh >> (3 * l)) & 7) << 8)];
            s.w[2 * l]            = int(g & 0x0F0F0F0Fu);
            s.w[2 * l + 1]        = int((g >> 4) & 0x0F0F0F0Fu);
        }
    }
    // Spelled out as the CPU's product computes it (gguf_expert_cpu).
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float sum) {
        return __fmul_rn(s.f[0], __fmaf_rn(d, float(dot4(s.w + 4, a + 4, dot4(s.w, a, 0))),
                                           __fmul_rn(s.f[1], sum)));
    }
};

template <>
struct Decoder<GGML_TYPE_IQ1_M> {
    static constexpr int kBlockElems = 256, kBlockBytes = 56, kTableWords = 2048;
    __device__ static const std::uint32_t* table() { return iq1s_grid_gpu; }
    // A value is d (2 s + 1) (g + delta) with g in -1..1 and delta +-1/8 per eight values. Eight
    // times g + delta is the integer 8 c - 7 (delta 1/8) or 8 c - 9 (delta -1/8) for the grid's
    // code c = g + 1, so the words hold those integers and the factors d (2 s + 1) / 8, both exact:
    // each half's dot is ggml's exactly, and the product is IQ2_S's.
    __device__ __forceinline__ static void decode(const std::uint8_t* b, int u,
                                                  const std::uint32_t* grid, Slice& s) {
        const auto* sc = reinterpret_cast<const std::uint16_t*>(b + 48);
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        const float d          = __half2float(scale.f16);
        const int tmp          = sc[u / 2] >> (6 * (u % 2));
        s.f[0]                 = d * float(2 * (tmp & 7) + 1) * 0.125f;
        s.f[1]                 = d * float(2 * ((tmp >> 3) & 7) + 1) * 0.125f;
        const std::uint32_t qs = u32_a4(b + 4 * u);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const std::uint32_t qhl    = b[32 + 2 * u + l / 2] >> (4 * (l % 2));
            const std::uint32_t g      = grid[((qs >> (8 * l)) & 0xFF) | ((qhl & 7) << 8)];
            const std::uint32_t offset = (qhl & 0x08) ? 0x09090909u : 0x07070707u;
            s.w[2 * l]                 = int(__vsub4((g & 0x0F0F0F0Fu) << 3, offset));
            s.w[2 * l + 1]             = int(__vsub4(((g >> 4) & 0x0F0F0F0Fu) << 3, offset));
        }
    }
    __device__ __forceinline__ static float dot(const Slice& s, const int* a, float d, float) {
        // Spelled out as the CPU's product computes it (gguf_expert_cpu).
        return __fmul_rn(d, __fmaf_rn(s.f[0], float(dot4(s.w, a, 0)),
                                      __fmul_rn(s.f[1], float(dot4(s.w + 4, a + 4, 0)))));
    }
};

// Q2_K and IQ2_XS keep every slice of a lane in one loop, the form the device profiles calibrate
// (no `spread` route keys); the others' kernels spread a row's last slices over the lanes
// (vec_rows, moe_rows_kernel).
template <ggml_type type>
inline constexpr bool kSpreadForm = type != GGML_TYPE_Q2_K && type != GGML_TYPE_IQ2_XS;

// The dense products of T columns that read 4-bit codes in their own order (decode_o, dot_o), the
// same integer dots. It takes two dots a word instead of a reordering, so it wins where few columns
// share a decoded slice. Measured at one to eight columns of 17408 x 5120 to 2048 x 4096 on an
// RTX 2060 SUPER, an RTX 3090 and an RTX 5070 Ti, IQ4_NL also on an RTX 3060: IQ4_XS gains up to
// three columns (at eight the RTX 3090 loses up to 79%), IQ4_NL from two on before Blackwell, NVFP4
// at one, and MXFP4 below eight. Before Ampere the fused pairs of IQ4_NL and MXFP4 lose from three
// columns on, by up to 13%, and so does a large IQ4_XS matrix at one.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
inline constexpr bool kBeforeAmpere = true;
#else
inline constexpr bool kBeforeAmpere = false;
#endif
template <class D, int T, bool Fused>
inline constexpr bool kOrderedRows = false;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 610 // sm_60 has no byte dot instruction
template <int T, bool Fused>
inline constexpr bool kOrderedRows<Decoder<GGML_TYPE_IQ4_XS>, T, Fused> =
    T <= 3 && (!kBeforeAmpere || Fused || T > 1);
template <int T, bool Fused>
inline constexpr bool kOrderedRows<Decoder<GGML_TYPE_NVFP4>, T, Fused> = T == 1;
template <int T, bool Fused>
inline constexpr bool kOrderedRows<Decoder<GGML_TYPE_MXFP4>, T, Fused> =
    T < (kBeforeAmpere && Fused ? 3 : 8);
#endif
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 1200)
template <int T, bool Fused>
inline constexpr bool kOrderedRows<Decoder<GGML_TYPE_IQ4_NL>, T, Fused> =
    T >= 2 && !(kBeforeAmpere && Fused && T > 2);
#endif

// The rows of one product that block `block` of `blocks` takes: each warp kRows of them (one
// fused pair) at a time. KS: the static K the slice loop unrolls over, or 0 for the runtime K.
// Fused: the weight is one [gate; up] parent and each output row is silu(gate row) * up row.
// Lane l reads slices l, l + 32, ... of each of the warp's rows. At a runtime K the rem slices of a
// row past its `full` whole 32s are spread over all lanes (kSpreadForm): item i is row i / rem's
// slice 32 full + i % rem, which lane i % 32 computes and hands to lane i % rem, the lane that
// reads that slice in the plain loop, after its whole 32s. A lane's sum adds the same products in
// the same order, so every row's sum keeps its bits.
// Wide: the product has p.columns columns, more than T; a warp takes its rows' columns T at a time,
// each group as a launch of T columns takes it (the last group's missing columns read the last
// column and store nothing), so every column keeps the bits of a call of up to T columns and the
// weight rows come from memory once.
// Gather: output row r reads stored row p.row_map[r] (VecArgs::row_map). Only the gathering
// kernels (launch_gathered) read the map: in the others it would cost registers (the static-K
// IQ3_S kernel at K = 17408 and eight columns went from 183 to 250 a thread and ran 65% longer on
// an RTX 3090).
template <ggml_type type, int T, bool Fused, int KS, bool Cooperative, int Rows = 2,
          class D = Decoder<type>, bool Wide = false, int Warps = kVecWarps, bool Gather = false>
__device__ __forceinline__ void vec_rows(const VecArgs& p, int block, int blocks,
                                         const std::uint32_t* table) {
    static_assert(!(Gather && Fused), "a fused product takes no row map");
    constexpr int kPerBlock = D::kBlockElems / 32;
    constexpr int kRows     = Fused ? 2 : Rows;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int k      = KS != 0 ? KS : p.k;
    const int slices = k / 32;
    const int step   = Fused ? 1 : kRows;
    const std::int64_t lane_offset = std::int64_t(lane / kPerBlock) * D::kBlockBytes;
    const int sub                  = lane % kPerBlock;
    constexpr bool kOrdered        = kOrderedRows<D, T, Fused>;
    const auto product             = [](const Slice& s, const int* a, float d, float sum) {
        if constexpr (kOrdered) {
            return D::dot_o(s, a, d);
        } else {
            return D::dot(s, a, d, sum);
        }
    };

    for (int row0 = (block * Warps + warp) * step; row0 < p.rows; row0 += blocks * Warps * step) {
        const std::uint8_t* rowb[kRows];
        if constexpr (Fused) {
            rowb[0] = p.weight + std::int64_t(row0) * p.row_bytes;
            rowb[1] = p.weight + std::int64_t(p.rows + row0) * p.row_bytes;
        } else {
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const int row = min(row0 + r, p.rows - 1);
                if constexpr (Gather) {
                    rowb[r] = p.weight + std::int64_t(p.row_map[row]) * p.row_bytes;
                } else {
                    rowb[r] = p.weight + std::int64_t(row) * p.row_bytes;
                }
            }
        }
        const int width = Wide ? p.columns : T;
        for (int col0 = 0; col0 < width; col0 += T) {
        float acc[kRows][T];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
            for (int j = 0; j < T; ++j) { acc[r][j] = 0.0f; }
        }
        // Slice s of every column.
        const auto activations = [&](int s, int (&a)[T][8], float (&d)[T], float (&sum)[T]) {
#pragma unroll
            for (int j = 0; j < T; ++j) {
                const std::int64_t c = Wide ? min(col0 + j, width - 1) : j;
                const float2 ds = __half22float2(p.ds[c * slices + s]);
                d[j]            = ds.x;
                sum[j]          = ds.y;
                const auto* q   = reinterpret_cast<const int4*>(p.qs + c * k + 32 * s);
                const int4 v0 = q[0], v1 = q[1];
                a[j][0] = v0.x; a[j][1] = v0.y; a[j][2] = v0.z; a[j][3] = v0.w;
                a[j][4] = v1.x; a[j][5] = v1.y; a[j][6] = v1.z; a[j][7] = v1.w;
                if constexpr (kOrdered) { D::inputs_o(a[j]); }
            }
        };
        const auto slice = [&](int it) {
            int a[T][8];
            float d[T], sum[T];
            activations(lane + 32 * it, a, d, sum);
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                Slice sl;
                const auto* block =
                    rowb[r] + lane_offset + std::int64_t(32 / kPerBlock) * it * D::kBlockBytes;
                if constexpr (kOrdered) {
                    D::decode_o(block, sub, sl);
                } else {
                    decode_words<D, Cooperative>(block, sub, table, sl);
                }
#pragma unroll
                for (int j = 0; j < T; ++j) { acc[r][j] += product(sl, a[j], d[j], sum[j]); }
            }
        };
        if constexpr (KS != 0) {
            static_assert(KS % 1024 == 0);
#pragma unroll
            for (int it = 0; it < KS / 1024; ++it) { slice(it); }
        } else if constexpr (kSpreadForm<type>) {
            const int full = slices / 32, rem = slices % 32, items = kRows * rem;
            for (int it = 0; it < full; ++it) { slice(it); }
            // At most kRows rounds: kRows * rem < 32 kRows.
            for (int round = 0; 32 * round < items; ++round) {
                const int item = lane + 32 * round;
                float tail[T];
#pragma unroll
                for (int j = 0; j < T; ++j) { tail[j] = 0.0f; }
                if (item < items) {
                    const int s = 32 * full + item % rem;
                    int a[T][8];
                    float d[T], sum[T];
                    activations(s, a, d, sum);
                    // Lanes decode different rows here, so no lane shares a load with another.
                    Slice sl;
                    const std::uint8_t* tail_row = rowb[0];
#pragma unroll
                    for (int r = 1; r < kRows; ++r) {
                        if (item >= r * rem) { tail_row = rowb[r]; }
                    }
                    const auto* tail_block =
                        tail_row + std::int64_t(s / kPerBlock) * D::kBlockBytes;
                    if constexpr (kOrdered) {
                        D::decode_o(tail_block, s % kPerBlock, sl);
                    } else {
                        decode_words<D, false>(tail_block, s % kPerBlock, table, sl);
                    }
#pragma unroll
                    for (int j = 0; j < T; ++j) { tail[j] = product(sl, a[j], d[j], sum[j]); }
                }
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    const int wanted = r * rem + lane;
#pragma unroll
                    for (int j = 0; j < T; ++j) {
                        const float v = __shfl_sync(0xFFFFFFFFu, tail[j], wanted & 31);
                        if (lane < rem && (wanted >> 5) == round) { acc[r][j] += v; }
                    }
                }
            }
        } else {
            for (int it = 0; lane + 32 * it < slices; ++it) { slice(it); }
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
            for (int j = 0; j < T; ++j) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    acc[r][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][j], o);
                }
            }
        }
        if constexpr (kMultiplied<type>) {
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
#pragma unroll
                for (int j = 0; j < T; ++j) { acc[r][j] *= p.out.scale; }
            }
        }
        if (lane == 0) {
            if constexpr (Fused) {
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    if (!Wide || col0 + j < width) {
                        vec_store(p.out, row0, col0 + j,
                                  vec_gate(acc[0][j], p.out.activation) * acc[1][j]);
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    if (row0 + r < p.rows) {
#pragma unroll
                        for (int j = 0; j < T; ++j) {
                            if (!Wide || col0 + j < width) {
                                vec_store(p.out, row0 + r, col0 + j, acc[r][j]);
                            }
                        }
                    }
                }
            }
        }
        }
    }
}

// Whether a launch's blocks read their first weight lines before they wait: a programmatic
// dependent. Behind a short kernel that releases it early this measured +1.8% decode on Gemma 4
// 26B-A4B and +4.6% on Flint (RTX 5090).
inline bool prefetch_dependent(cudaStream_t stream) { return ninfer::pdl::arch_dependent(stream); }

// A dependent launch's weight lines before it waits (sm_90+): the rows the warp takes first, read
// into L2 while the kernel before it finishes. The weight is immutable; the reads change nothing.
template <bool Fused, int Rows, int Warps = kVecWarps, bool Gather = false>
__device__ __forceinline__ void prefetch_first_rows(const VecArgs& p, int block) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (block * Warps + warp) * (Fused ? 1 : Rows);
    if (row0 >= p.rows) { return; }
#    pragma unroll
    for (int r = 0; r < (Fused ? 2 : Rows); ++r) {
        int row = Fused ? (r == 0 ? row0 : p.rows + row0) : min(row0 + r, p.rows - 1);
        if constexpr (Gather) { row = p.row_map[row]; }
        const std::uint8_t* base = p.weight + std::int64_t(row) * p.row_bytes;
        for (std::int64_t o = std::int64_t(lane) * 128; o < p.row_bytes; o += 32 * 128) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(base + o));
        }
    }
#endif
}

template <ggml_type type, int T, bool Fused, int KS, bool Cooperative = false, int Rows = 2,
          class D = Decoder<type>, bool Wide = false, int Warps = kVecWarps, bool Gather = false>
__launch_bounds__(Warps * 32) __global__ void kernel(VecArgs p) {
    if (kVecStaticUnused<type, KS>) { return; }
    if (p.prefetch) { prefetch_first_rows<Fused, Rows, Warps, Gather>(p, int(blockIdx.x)); }
    ninfer::pdl::arch_enter();
    constexpr int kTable = D::kTableWords > 0 ? D::kTableWords : 4;
    __shared__ __align__(16) std::uint32_t table[kTable];
    if constexpr (D::kTableWords > 0) {
        const std::uint32_t* src = D::table();
        for (int i = threadIdx.x; i < D::kTableWords; i += Warps * 32) { table[i] = src[i]; }
        __syncthreads();
    }
    vec_rows<type, T, Fused, KS, Cooperative, Rows, D, Wide, Warps, Gather>(p, blockIdx.x,
                                                                            gridDim.x, table);
}

// Up to kMaxVecJobs products of one K (KS, or the runtime K when KS is 0) in one launch: blocks
// [p.first[j], p.first[j + 1]) take product j's rows as kernel() takes a product's.
template <ggml_type type, int T, int KS, bool Cooperative, int Rows, bool Wide = false>
__launch_bounds__(kVecWarps * 32) __global__ void jobs_kernel(VecJobs p) {
    if (kVecStaticUnused<type, KS>) { return; }
    using D              = Decoder<type>;
    constexpr int kTable = D::kTableWords > 0 ? D::kTableWords : 4;
    __shared__ __align__(16) std::uint32_t table[kTable];
    if constexpr (D::kTableWords > 0) {
        const std::uint32_t* src = D::table();
        for (int i = threadIdx.x; i < D::kTableWords; i += kVecWarps * 32) { table[i] = src[i]; }
        __syncthreads();
    }
    const int b = blockIdx.x;
    int j       = 0;
#pragma unroll
    for (int i = 1; i < kMaxVecJobs; ++i) {
        if (i < p.count && b >= p.first[i]) { j = i; }
    }
    VecArgs job = p.job[0];
    int first = p.first[0], last = p.first[1];
#pragma unroll
    for (int i = 1; i < kMaxVecJobs; ++i) {
        if (i == j) {
            job   = p.job[i];
            first = p.first[i];
            last  = p.first[i + 1];
        }
    }
    if (job.prefetch) { prefetch_first_rows<false, Rows>(job, b - first); }
    ninfer::pdl::arch_enter();
    vec_rows<type, T, false, KS, Cooperative, Rows, Decoder<type>, Wide>(job, b - first,
                                                                        last - first, table);
}

template <ggml_type type, int T, bool Fused, int KS, bool Cooperative = false, int Rows = 2,
          class D = Decoder<type>, bool Wide = false, int Warps = kVecWarps, bool Gather = false>
void launch(const VecArgs& args, cudaStream_t stream) {
    static VectorOccupancy occupancy;
    const auto& device = device_facts();
    const int resident = occupancy.blocks_per_sm(
        device, reinterpret_cast<const void*>(&kernel<type, T, Fused, KS, Cooperative, Rows, D, Wide, Warps, Gather>), Warps * 32);
    const int per_block = Warps * (Fused ? 1 : Rows);
    const int groups    = (args.rows + per_block - 1) / per_block;
    int blocks = std::min(groups, resident * device.sm_count);
    if constexpr (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q6_K) {
        // vec_rows strides by gridDim.x. A shorter grid reuses each block's
        // decoder tables across more rows with the same per-row arithmetic.
        if (args.schedule == 1) { blocks = (blocks + 1) / 2; }
    }
    VecArgs a = args;
    a.prefetch          = prefetch_dependent(stream);
    ninfer::pdl::launch_arch(
        blocks, Warps * 32, 0, stream,
        kernel<type, T, Fused, KS, Cooperative, Rows, D, Wide, Warps, Gather>, a);
    check(cudaGetLastError(), "vector product launch");
}

// A product with an output-row gather (VecArgs::row_map): the runtime-K kernel of the call's
// columns up to eight, and the wide form of eight columns at a time for more, which leaves a short
// group's missing columns out; each column keeps the bits of a call of that column alone. The wide
// form computes the missing columns of a shorter call: Qwen4-35B-A3B's DFlash2 drafts read four
// columns of a Q5_K head's 131,072 rows in 289.5 us a call that way on an RTX 3090, in 229.5 us with
// the four-column kernel, and in 221.6 us from a contiguous copy of the rows.
template <ggml_type type, bool Cooperative>
void launch_gathered(const VecArgs& args, int columns, cudaStream_t stream) {
    using D          = Decoder<type>;
    const auto exact = [&]<int T>() {
        launch<type, T, false, 0, Cooperative, 2, D, false, kVecWarps, true>(args, stream);
    };
    switch (columns) {
    case 1: return exact.template operator()<1>();
    case 2: return exact.template operator()<2>();
    case 3: return exact.template operator()<3>();
    case 4: return exact.template operator()<4>();
    case 5: return exact.template operator()<5>();
    case 6: return exact.template operator()<6>();
    case 7: return exact.template operator()<7>();
    case 8: return exact.template operator()<8>();
    default: break;
    }
    if (columns < 1 || columns > kWideVectorColumns) {
        throw std::invalid_argument("gguf vector product: columns must be 1..64");
    }
    VecArgs wide = args;
    wide.columns = columns;
    launch<type, 8, false, 0, Cooperative, 2, D, true, kVecWarps, true>(wide, stream);
}

// Whether a product of width k takes its static-K kernel on the current device: below sm_90 the
// static-K kernels pay (Qwen3.8-27B IQ3_S decode, all four K at the runtime K: an RTX A5000 45.1
// tok/s against 46.3-46.5, an RTX 4090 68.4-68.8 against 69.4); on sm_90+ the runtime-K kernel is
// faster (an RTX 5090: 109.3-109.4 against 108.3), where the static IQ3_XXS kernel at K = 17408
// holds 248 registers a thread.
inline bool static_k(int k) {
    switch (k) {
    case 5120:
    case 6144:
    case 10240:
    case 17408: return ops::detail::current_device_compute_capability(0) < 90;
    default: return false;
    }
}

template <int T, int K, bool Wide = false>
bool launch_q8_projection(const VecArgs& args, std::string_view schedule, cudaStream_t stream) {
    if (schedule == "static_k") {
        launch<GGML_TYPE_Q8_0, T, false, K, false, 2, Decoder<GGML_TYPE_Q8_0>, Wide>(args, stream);
    } else if (schedule == "aligned_r2") {
        launch<GGML_TYPE_Q8_0, T, false, K, false, 2, AlignedQ8, Wide>(args, stream);
    } else if (schedule == "aligned_r4") {
        launch<GGML_TYPE_Q8_0, T, false, K, false, 4, AlignedQ8, Wide>(args, stream);
    } else {
        return false;
    }
    return true;
}

template <ggml_type type, int T, bool Fused, bool Cooperative = false, bool Wide = false>
void launch_k(const VecArgs& args, cudaStream_t stream) {
    using D = Decoder<type>;
    if constexpr (!Fused && T >= 3 && type == GGML_TYPE_Q5_K) {
        if (args.k == 2048 && args.rows == 12288 &&
            device_route_schedule("gguf_projection/q5_k/12288x2048", T) == "static_k") {
            return launch<type, T, false, 2048, Cooperative, 2, D, Wide>(args, stream);
        }
    }
    if constexpr (!Fused && T >= 3 && type == GGML_TYPE_Q8_0) {
        for (const auto& shape : kQ8Projections) {
            if (shape.rows != args.rows || shape.k != args.k) { continue; }
            const auto route = device_route_schedule(shape.key, T);
            if (route.empty()) { break; }
            switch (args.k) {
            case 2048:
                if (launch_q8_projection<T, 2048, Wide>(args, route, stream)) { return; }
                break;
            case 4096:
                if (launch_q8_projection<T, 4096, Wide>(args, route, stream)) { return; }
                break;
            case 6144:
                if (launch_q8_projection<T, 6144, Wide>(args, route, stream)) { return; }
                break;
            case 10240:
                if (launch_q8_projection<T, 10240, Wide>(args, route, stream)) { return; }
                break;
            }
            break;
        }
    }
    // The format schedules cover single products of up to eight columns (unfused and fused).
    if constexpr (type == GGML_TYPE_Q8_0 && !Wide) {
        if (device_facts().cc < 900) {
            const auto schedule = device_route_schedule(
                Fused ? "gguf_vector_fused/q8_0" : "gguf_vector/q8_0", T);
            if (schedule == "w1") {
                return launch<type, T, Fused, 0, Cooperative, 2, D, false, 1>(args, stream);
            }
            if (schedule == "aligned_w1" &&
                (reinterpret_cast<std::uintptr_t>(args.weight) & 1) == 0 &&
                (args.row_bytes & 1) == 0) {
                return launch<type, T, Fused, 0, Cooperative, 2, AlignedQ8, false, 1>(args, stream);
            }
        }
    }
    if constexpr ((type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 ||
                   type == GGML_TYPE_Q5_1) &&
                  !Wide) {
        if (device_facts().cc < 900) {
            constexpr std::string_view key = type == GGML_TYPE_Q4_0   ? "gguf_vector/q4_0"
                                             : type == GGML_TYPE_Q4_1 ? "gguf_vector/q4_1"
                                             : type == GGML_TYPE_Q5_0 ? "gguf_vector/q5_0"
                                                                      : "gguf_vector/q5_1";
            if (device_route_schedule(key, T) == "w1") {
                return launch<type, T, Fused, 0, Cooperative, 2, D, false, 1>(args, stream);
            }
        }
    }
    if constexpr (kVecStaticK<type>) {
        switch (static_k(args.k) ? args.k : 0) {
        case 5120: return launch<type, T, Fused, 5120, Cooperative, 2, D, Wide>(args, stream);
        case 6144: return launch<type, T, Fused, 6144, Cooperative, 2, D, Wide>(args, stream);
        case 10240: return launch<type, T, Fused, 10240, Cooperative, 2, D, Wide>(args, stream);
        case 17408: return launch<type, T, Fused, 17408, Cooperative, 2, D, Wide>(args, stream);
        default: break;
        }
    }
    launch<type, T, Fused, 0, Cooperative, 2, D, Wide>(args, stream);
}

template <ggml_type type, bool Fused, bool Cooperative = false>
void launch_columns(const VecArgs& args, int columns, cudaStream_t stream) {
    switch (columns) {
    case 1: return launch_k<type, 1, Fused, Cooperative>(args, stream);
    case 2: return launch_k<type, 2, Fused, Cooperative>(args, stream);
    case 3: return launch_k<type, 3, Fused, Cooperative>(args, stream);
    case 4: return launch_k<type, 4, Fused, Cooperative>(args, stream);
    case 5: return launch_k<type, 5, Fused, Cooperative>(args, stream);
    case 6: return launch_k<type, 6, Fused, Cooperative>(args, stream);
    case 7: return launch_k<type, 7, Fused, Cooperative>(args, stream);
    case 8: return launch_k<type, 8, Fused, Cooperative>(args, stream);
    default: break;
    }
    if (columns > 8 && columns <= kWideVectorColumns) {
        VecArgs wide = args;
        wide.columns = columns;
        return launch_k<type, 8, Fused, Cooperative, true>(wide, stream);
    }
    throw std::invalid_argument("gguf vector product: columns must be 1..64");
}

// Blocks per SM that one launch of several products may hold. More of them at once stream slower:
// replayed in a graph at one column, Inkling's query, gate, relative and key rows (944 blocks, 11.5
// per SM) took 32.17 us in one launch on an RTX 3090 against 30.26 us apart, and 28.62 us in
// launches within 10 per SM (an RTX PRO 4500 Blackwell: 24.36, 31.84 and 26.86 us). Within 10 per
// SM, the layer shapes measured (Inkling's, Gemma 4 26B's, a Q4_K q/k/v) at 1-8 columns ran 5-32%
// faster than apart on both cards.
inline constexpr int kVecJobsBlocksPerSm = 10;

// One launch of products [begin, end) of `args`, each warp `Rows` rows: past the resident blocks
// each keeps its share of them, at least one block.
template <ggml_type type, int T, int KS, bool Cooperative, int Rows, bool Wide = false>
void jobs_launch_range(const VecJobs& args, int begin, int end, cudaStream_t stream) {
    static VectorOccupancy occupancy;
    const auto& device = device_facts();
    const int resident = occupancy.blocks_per_sm(
        device, reinterpret_cast<const void*>(&jobs_kernel<type, T, KS, Cooperative, Rows, Wide>), kVecWarps * 32);
    constexpr int per_block = kVecWarps * Rows;
    const int cap           = resident * device.sm_count;
    VecJobs part{};
    part.count = end - begin;
    int want[kMaxVecJobs] = {}, total = 0;
    const bool prefetch = prefetch_dependent(stream);
    for (int i = 0; i < part.count; ++i) {
        part.job[i]          = args.job[begin + i];
        part.job[i].prefetch = prefetch;
        want[i]     = (part.job[i].rows + per_block - 1) / per_block;
        total += want[i];
    }
    part.first[0] = 0;
    for (int i = 0; i < part.count; ++i) {
        const int blocks = total <= cap ? want[i]
                                        : std::max(1, int(std::int64_t(want[i]) * cap / total));
        part.first[i + 1] = part.first[i] + blocks;
    }
    ninfer::pdl::launch_arch(part.first[part.count], kVecWarps * 32, 0, stream,
                             jobs_kernel<type, T, KS, Cooperative, Rows, Wide>, part);
    check(cudaGetLastError(), "vector products launch");
}

// Consecutive products share a launch while their blocks fit kVecJobsBlocksPerSm per SM; a
// product left alone takes the one-product kernel. At three columns a launch takes four rows a warp
// where that takes in products that two rows would leave out and the products then need fewer
// launches: products that share a launch ran faster than apart, and four rows a little slower than
// two (Qwen4-35B-A3B's automatic MTP, Q5_K q/k/v beside z: on an RTX 3090 grouped, on an RTX 5090
// grouped already). Every row's sum keeps its bits at any count.
template <ggml_type type, int T, int KS, bool Cooperative, bool Wide = false>
void jobs_launch(const VecJobs& args, cudaStream_t stream) {
    const int budget = kVecJobsBlocksPerSm * device_facts().sm_count;
    // The end of the launch from `begin` at `rows` rows a warp.
    const auto group_end = [&](int begin, int rows) {
        const int per_block = kVecWarps * rows;
        int end             = begin + 1;
        int blocks          = (args.job[begin].rows + per_block - 1) / per_block;
        while (end < args.count) {
            const int more = (args.job[end].rows + per_block - 1) / per_block;
            if (blocks + more > budget) { break; }
            blocks += more;
            ++end;
        }
        return end;
    };
    // The launches of two rows a warp from `begin` on.
    const auto launches = [&](int begin) {
        int count = 0;
        for (; begin < args.count; begin = group_end(begin, 2)) { ++count; }
        return count;
    };
    for (int begin = 0; begin < args.count;) {
        const int end = group_end(begin, 2);
        if constexpr (T == 3 && !Wide) {
            const int wide = end < args.count ? group_end(begin, 4) : end;
            if (wide > end && launches(wide) < launches(end)) {
                jobs_launch_range<type, T, KS, Cooperative, 4>(args, begin, wide, stream);
                begin = wide;
                continue;
            }
        }
        if (end - begin == 1) {
            launch<type, T, false, KS, Cooperative, 2, Decoder<type>, Wide>(args.job[begin], stream);
        } else {
            jobs_launch_range<type, T, KS, Cooperative, 2, Wide>(args, begin, end, stream);
        }
        begin = end;
    }
}

// A static K (the 27B text matrices') keeps the unrolled kernel: the 5120-wide inputs, which feed
// several products of a layer, share launches as a runtime K does; the others launch per product.
template <ggml_type type, int T, bool Cooperative, bool Wide = false>
void jobs_k(const VecJobs& args, cudaStream_t stream) {
    if constexpr (kVecStaticK<type>) {
        switch (static_k(args.job[0].k) ? args.job[0].k : 0) {
        case 5120: return jobs_launch<type, T, 5120, Cooperative, Wide>(args, stream);
        case 6144:
        case 10240:
        case 17408:
            for (int i = 0; i < args.count; ++i) {
                launch_k<type, T, false, Cooperative, Wide>(args.job[i], stream);
            }
            return;
        default: break;
        }
    }
    jobs_launch<type, T, 0, Cooperative, Wide>(args, stream);
}

template <ggml_type type, bool Cooperative>
void jobs_columns(const VecJobs& args, int columns, cudaStream_t stream) {
    switch (columns) {
    case 1: return jobs_k<type, 1, Cooperative>(args, stream);
    case 2: return jobs_k<type, 2, Cooperative>(args, stream);
    case 3: return jobs_k<type, 3, Cooperative>(args, stream);
    case 4: return jobs_k<type, 4, Cooperative>(args, stream);
    case 5: return jobs_k<type, 5, Cooperative>(args, stream);
    case 6: return jobs_k<type, 6, Cooperative>(args, stream);
    case 7: return jobs_k<type, 7, Cooperative>(args, stream);
    case 8: return jobs_k<type, 8, Cooperative>(args, stream);
    default: break;
    }
    if (columns > 8 && columns <= kWideVectorColumns) {
        VecJobs wide = args;
        for (int i = 0; i < wide.count; ++i) { wide.job[i].columns = columns; }
        return jobs_k<type, 8, Cooperative, true>(wide, stream);
    }
    throw std::invalid_argument("gguf vector product: columns must be 1..64");
}


// The middle act(gate) * up of a routed expert's sums, each first multiplied by the expert's factor
// where the call has them.
template <ggml_type type>
__device__ __forceinline__ __nv_bfloat16 moe_middle(const MoeVecArgs& p, int expert, float gate,
                                                    float up) {
    if constexpr (kMultiplied<type>) {
        if (p.scales != nullptr) {
            gate *= p.scales[3 * expert];
            up *= p.scales[3 * expert + 1];
        }
    }
    return __float2bfloat16(vec_gate(gate, p.activation) * up);
}

// The MoE form: block (x, y) takes rows of the y-th active expert for every pair routed to it, up
// to T of them per pass over the rows; a pass over fewer skips the missing columns, and every
// column's arithmetic is the same at any T. A pair's activation column is pair / column_group.
// Fused: the first table holds the gate rows and the second the up rows, and each output row is
// silu(gate) * up.
template <ggml_type type, int T, bool Fused, bool Cooperative = false>
__launch_bounds__(kVecWarps * 32) __global__ void moe_kernel(MoeVecArgs p) {
    ninfer::pdl::arch_enter();
    using D                 = Decoder<type>;
    constexpr int kTable    = D::kTableWords > 0 ? D::kTableWords : 4;
    constexpr int kRows     = 2;
    // Uniform per block, so it may leave before the barrier below.
    if (int(blockIdx.y) >= *p.active_count) { return; }
    __shared__ __align__(16) std::uint32_t table[kTable];
    if constexpr (D::kTableWords > 0) {
        const std::uint32_t* src = D::table();
        for (int i = threadIdx.x; i < D::kTableWords; i += kVecWarps * 32) { table[i] = src[i]; }
        __syncthreads();
    }
    const int expert               = p.active[blockIdx.y];
    const int begin                = p.bounds[expert];
    const int end                  = p.bounds[expert + 1];
    const std::uint8_t* first      = p.first[expert];
    const std::uint8_t* second     = Fused ? p.second[expert] : nullptr;
    const int warp                 = threadIdx.x >> 5;
    const int lane                 = threadIdx.x & 31;
    const int k                    = p.k;
    const int slices               = k / 32;
    const int step                 = Fused ? 1 : kRows;
    const std::int64_t lane_offset = block_offset<D>(lane);
    const int sub                  = slice_place<D>(lane);

    for (int row0 = (blockIdx.x * kVecWarps + warp) * step; row0 < p.rows;
         row0 += gridDim.x * kVecWarps * step) {
        const std::uint8_t* rowp[kRows];
        if constexpr (Fused) {
            rowp[0] = first + row_offset<D>(first, row0, p.row_bytes, k) + lane_offset;
            rowp[1] = second + row_offset<D>(second, row0, p.row_bytes, k) + lane_offset;
        } else {
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                rowp[r] = first + row_offset<D>(first, min(row0 + r, p.rows - 1), p.row_bytes, k) +
                          lane_offset;
            }
        }
        for (int c0 = begin; c0 < end; c0 += T) {
            const int n = min(T, end - c0);
            int pair[T], column[T];
#pragma unroll
            for (int j = 0; j < T; ++j) {
                pair[j]   = p.sorted[c0 + min(j, n - 1)];
                column[j] = pair[j] / p.column_group;
            }
            float acc[kRows][T];
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
#pragma unroll
                for (int j = 0; j < T; ++j) { acc[r][j] = 0.0f; }
            }
            for (int it = 0; lane + 32 * it < slices; ++it) {
                const int s = lane + 32 * it;
                int a[T][8];
                float d[T], sum[T];
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    if (j >= n) { break; }
                    const float2 ds = __half22float2(p.ds[std::int64_t(column[j]) * slices + s]);
                    d[j]            = ds.x;
                    sum[j]          = ds.y;
                    const auto* q =
                        reinterpret_cast<const int4*>(p.qs + std::int64_t(column[j]) * k + 32 * s);
                    const int4 v0 = q[0], v1 = q[1];
                    a[j][0] = v0.x;
                    a[j][1] = v0.y;
                    a[j][2] = v0.z;
                    a[j][3] = v0.w;
                    a[j][4] = v1.x;
                    a[j][5] = v1.y;
                    a[j][6] = v1.z;
                    a[j][7] = v1.w;
                }
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    Slice sl;
                    decode_words<D, Cooperative>(rowp[r] + pass_offset<D>(it),
                                                 pass_place<D>(sub, it), table, sl);
#pragma unroll
                    for (int j = 0; j < T; ++j) {
                        if (j >= n) { break; }
                        acc[r][j] += D::dot(sl, a[j], d[j], sum[j]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    if (j >= n) { break; }
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        acc[r][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][j], o);
                    }
                }
            }
            if (lane != 0) { continue; }
#pragma unroll
            for (int j = 0; j < T; ++j) {
                if (j >= n) { break; }
                if constexpr (Fused) {
                    p.out_bf16[std::int64_t(pair[j]) * p.rows + row0] =
                        moe_middle<type>(p, expert, acc[0][j], acc[1][j]);
                } else {
#pragma unroll
                    for (int r = 0; r < kRows; ++r) {
                        const int row = row0 + r;
                        if (row >= p.rows) { break; }
                        const std::int64_t at = std::int64_t(pair[j]) * p.rows + row;
                        float value           = acc[r][j];
                        if (p.gate != nullptr) { value *= vec_gate(p.gate[at], p.activation); }
                        if (p.weighted != nullptr) {
                            // 2^-32 fixed point, saturated far beyond any real activation.
                            atomicAdd(p.weighted + std::int64_t(pair[j] / p.per_token) * p.rows +
                                          row,
                                      static_cast<unsigned long long>(
                                          fixed_product(value, p.weights[pair[j]])));
                        } else if (p.out_f32 != nullptr) {
                            p.out_f32[at] = value;
                        } else {
                            p.out_bf16[at] = __float2bfloat16(value);
                        }
                    }
                }
            }
        }
    }
}

// The MoE form when K is not a whole number of 32 slices a lane: kMoeRows weight rows a warp (the
// fused form's gate and up rows of kMoeRows / 2 outputs), up to T columns of an expert at a time,
// and the slices past each row's last whole 32 (rem of them, those of moe_kernel's last pass,
// where its lanes past rem idle) spread over the lanes as items i = row * rem + slice. Lane i % 32
// of round i / 32 takes item i, decodes its slice once for the T columns, and each column's
// product goes back to lane i % rem of its row, the lane that takes that slice in moe_kernel,
// before the same butterfly: every (row, column) sum, and so every output, is moe_kernel's bit for
// bit, whatever T. Not for the decoders kSpreadForm leaves out.
inline constexpr int kMoeRows = 4;

template <ggml_type type, int T, bool Fused, bool Cooperative = false>
__launch_bounds__(kVecWarps * 32) __global__ void moe_rows_kernel(MoeVecArgs p) {
    ninfer::pdl::arch_enter();
    using D                 = Decoder<type>;
    constexpr int kTable    = D::kTableWords > 0 ? D::kTableWords : 4;
    constexpr int R         = kMoeRows;
    // Uniform per block, so it may leave before the barrier below.
    if (int(blockIdx.y) >= *p.active_count) { return; }
    __shared__ __align__(16) std::uint32_t table[kTable];
    if constexpr (D::kTableWords > 0) {
        const std::uint32_t* src = D::table();
        for (int i = threadIdx.x; i < D::kTableWords; i += kVecWarps * 32) { table[i] = src[i]; }
        __syncthreads();
    }
    const int expert               = p.active[blockIdx.y];
    const int begin                = p.bounds[expert];
    const int end                  = p.bounds[expert + 1];
    const std::uint8_t* first      = p.first[expert];
    const std::uint8_t* second     = Fused ? p.second[expert] : nullptr;
    const int warp                 = threadIdx.x >> 5;
    const int lane                 = threadIdx.x & 31;
    const int k                    = p.k;
    const int slices               = k / 32;
    const int full                 = slices / 32;
    const int rem                  = slices % 32;
    const int items                = R * rem;
    const std::int64_t lane_offset = block_offset<D>(lane);
    const int sub                  = slice_place<D>(lane);
    constexpr int kOut             = Fused ? R / 2 : R; // output rows a warp
    // Weight row r of the warp whose first output row is row0: the fused form's gate rows are the
    // even ones, its up rows the odd ones.
    const auto weight_row = [&](int row0, int r) {
        if constexpr (Fused) {
            const std::uint8_t* base = r % 2 == 0 ? first : second;
            return base + row_offset<D>(base, min(row0 + r / 2, p.rows - 1), p.row_bytes, k);
        } else {
            return first + row_offset<D>(first, min(row0 + r, p.rows - 1), p.row_bytes, k);
        }
    };

    for (int row0 = (blockIdx.x * kVecWarps + warp) * kOut; row0 < p.rows;
         row0 += gridDim.x * kVecWarps * kOut) {
        const std::uint8_t* rowp[R];
#pragma unroll
        for (int r = 0; r < R; ++r) { rowp[r] = weight_row(row0, r); }
        for (int c0 = begin; c0 < end; c0 += T) {
            const int n = min(T, end - c0);
            int pair[T], column[T];
#pragma unroll
            for (int j = 0; j < T; ++j) {
                pair[j]   = p.sorted[c0 + min(j, n - 1)];
                column[j] = pair[j] / p.column_group;
            }
            float acc[R][T];
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int j = 0; j < T; ++j) { acc[r][j] = 0.0f; }
            }
            const auto activation = [&](int j, int s, int (&a)[8]) {
                const auto* v =
                    reinterpret_cast<const int4*>(p.qs + std::int64_t(column[j]) * k + 32 * s);
                const int4 v0 = v[0], v1 = v[1];
                a[0]           = v0.x;
                a[1]           = v0.y;
                a[2]           = v0.z;
                a[3]           = v0.w;
                a[4]           = v1.x;
                a[5]           = v1.y;
                a[6]           = v1.z;
                a[7]           = v1.w;
                return __half22float2(p.ds[std::int64_t(column[j]) * slices + s]);
            };
            for (int it = 0; it < full; ++it) {
                // One column: its slice loaded once for the R rows (reloading it per row cost an
                // RTX 3090 3% of these products' time).
                [[maybe_unused]] int a1[8];
                [[maybe_unused]] float2 f1{};
                if constexpr (T == 1) { f1 = activation(0, lane + 32 * it, a1); }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    Slice sl;
                    decode_words<D, Cooperative>(rowp[r] + lane_offset + pass_offset<D>(it),
                                                 pass_place<D>(sub, it), table, sl);
                    if constexpr (T == 1) {
                        acc[r][0] += D::dot(sl, a1, f1.x, f1.y);
                    } else {
#pragma unroll
                        for (int j = 0; j < T; ++j) {
                            if (j >= n) { break; }
                            int a[8];
                            const float2 f = activation(j, lane + 32 * it, a);
                            acc[r][j] += D::dot(sl, a, f.x, f.y);
                        }
                    }
                }
            }
            for (int round = 0; 32 * round < items; ++round) {
                const int item = lane + 32 * round;
                float tail[T];
#pragma unroll
                for (int j = 0; j < T; ++j) { tail[j] = 0.0f; }
                if (item < items) {
                    // Lanes decode different rows here, so no lane shares a load with another.
                    const int s = 32 * full + item % rem;
                    Slice sl;
                    const std::uint8_t* row = weight_row(row0, item / rem);
                    decode_words<D, false>(row + block_offset<D>(s), slice_place<D>(s), table, sl);
#pragma unroll
                    for (int j = 0; j < T; ++j) {
                        if (j >= n) { break; }
                        int a[8];
                        const float2 f = activation(j, s, a);
                        tail[j]        = D::dot(sl, a, f.x, f.y);
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int wanted = r * rem + lane;
#pragma unroll
                    for (int j = 0; j < T; ++j) {
                        if (j >= n) { break; }
                        const float t = __shfl_sync(0xFFFFFFFFu, tail[j], wanted & 31);
                        if (lane < rem && (wanted >> 5) == round) { acc[r][j] += t; }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    if (j >= n) { break; }
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        acc[r][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][j], o);
                    }
                }
            }
            if (lane != 0) { continue; }
            if constexpr (Fused) {
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    if (j >= n) { break; }
#pragma unroll
                    for (int o = 0; o < kOut; ++o) {
                        if (row0 + o >= p.rows) { break; }
                        p.out_bf16[std::int64_t(pair[j]) * p.rows + row0 + o] =
                            moe_middle<type>(p, expert, acc[2 * o][j], acc[2 * o + 1][j]);
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    if (j >= n) { break; }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int row = row0 + r;
                        if (row >= p.rows) { break; }
                        const std::int64_t at = std::int64_t(pair[j]) * p.rows + row;
                        float value           = acc[r][j];
                        if (p.gate != nullptr) { value *= vec_gate(p.gate[at], p.activation); }
                        if (p.weighted != nullptr) {
                            // 2^-32 fixed point, saturated far beyond any real activation.
                            atomicAdd(p.weighted + std::int64_t(pair[j] / p.per_token) * p.rows +
                                          row,
                                      static_cast<unsigned long long>(
                                          fixed_product(value, p.weights[pair[j]])));
                        } else if (p.out_f32 != nullptr) {
                            p.out_f32[at] = value;
                        } else {
                            p.out_bf16[at] = __float2bfloat16(value);
                        }
                    }
                }
            }
        }
    }
}

// One column a pass, unfused: the form above at T = 1 with each pair's activation pointers taken
// once. It keeps its own kernel: moe_rows_kernel<1> ran an RTX 3090's Inkling 2 decode products
// 2.4% slower with the same instructions bar a few.
template <ggml_type type, bool Cooperative = false>
__launch_bounds__(kVecWarps * 32) __global__ void moe_rows1_kernel(MoeVecArgs p) {
    ninfer::pdl::arch_enter();
    using D                 = Decoder<type>;
    constexpr int kTable    = D::kTableWords > 0 ? D::kTableWords : 4;
    constexpr int R         = kMoeRows;
    // Uniform per block, so it may leave before the barrier below.
    if (int(blockIdx.y) >= *p.active_count) { return; }
    __shared__ __align__(16) std::uint32_t table[kTable];
    if constexpr (D::kTableWords > 0) {
        const std::uint32_t* src = D::table();
        for (int i = threadIdx.x; i < D::kTableWords; i += kVecWarps * 32) { table[i] = src[i]; }
        __syncthreads();
    }
    const int expert               = p.active[blockIdx.y];
    const int begin                = p.bounds[expert];
    const int end                  = p.bounds[expert + 1];
    const std::uint8_t* first      = p.first[expert];
    const int warp                 = threadIdx.x >> 5;
    const int lane                 = threadIdx.x & 31;
    const int k                    = p.k;
    const int slices               = k / 32;
    const int full                 = slices / 32;
    const int rem                  = slices % 32;
    const int items                = R * rem;
    const std::int64_t lane_offset = block_offset<D>(lane);
    const int sub                  = slice_place<D>(lane);

    for (int row0 = (blockIdx.x * kVecWarps + warp) * R; row0 < p.rows;
         row0 += gridDim.x * kVecWarps * R) {
        const std::uint8_t* rowp[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            rowp[r] = first + row_offset<D>(first, min(row0 + r, p.rows - 1), p.row_bytes, k);
        }
        for (int c0 = begin; c0 < end; ++c0) {
            const int pair       = p.sorted[c0];
            const int column     = pair / p.column_group;
            const std::int8_t* q = p.qs + std::int64_t(column) * k;
            const half2* ds      = p.ds + std::int64_t(column) * slices;
            float acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) { acc[r] = 0.0f; }
            const auto activation = [&](int s, int (&a)[8]) {
                const auto* v = reinterpret_cast<const int4*>(q + 32 * s);
                const int4 v0 = v[0], v1 = v[1];
                a[0] = v0.x;
                a[1] = v0.y;
                a[2] = v0.z;
                a[3] = v0.w;
                a[4] = v1.x;
                a[5] = v1.y;
                a[6] = v1.z;
                a[7] = v1.w;
                return __half22float2(ds[s]);
            };
            for (int it = 0; it < full; ++it) {
                int a[8];
                const float2 f = activation(lane + 32 * it, a);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    Slice sl;
                    decode_words<D, Cooperative>(rowp[r] + lane_offset + pass_offset<D>(it),
                                                 pass_place<D>(sub, it), table, sl);
                    acc[r] += D::dot(sl, a, f.x, f.y);
                }
            }
            for (int round = 0; 32 * round < items; ++round) {
                const int item = lane + 32 * round;
                float tail     = 0.0f;
                if (item < items) {
                    // Lanes decode different rows here, so no lane shares a load with another.
                    const int s = 32 * full + item % rem;
                    int a[8];
                    const float2 f = activation(s, a);
                    Slice sl;
                    const std::uint8_t* row =
                        first +
                        row_offset<D>(first, min(row0 + item / rem, p.rows - 1), p.row_bytes, k);
                    decode_words<D, false>(row + block_offset<D>(s), slice_place<D>(s), table, sl);
                    tail = D::dot(sl, a, f.x, f.y);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int wanted = r * rem + lane;
                    const float t    = __shfl_sync(0xFFFFFFFFu, tail, wanted & 31);
                    if (lane < rem && (wanted >> 5) == round) { acc[r] += t; }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    acc[r] += __shfl_xor_sync(0xFFFFFFFFu, acc[r], o);
                }
            }
            if (lane != 0) { continue; }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = row0 + r;
                if (row >= p.rows) { break; }
                const std::int64_t at = std::int64_t(pair) * p.rows + row;
                float value           = acc[r];
                if (p.gate != nullptr) { value *= vec_gate(p.gate[at], p.activation); }
                if (p.weighted != nullptr) {
                    // 2^-32 fixed point, saturated far beyond any real activation.
                    atomicAdd(
                        p.weighted + std::int64_t(pair / p.per_token) * p.rows + row,
                        static_cast<unsigned long long>(fixed_product(value, p.weights[pair])));
                } else if (p.out_f32 != nullptr) {
                    p.out_f32[at] = value;
                } else {
                    p.out_bf16[at] = __float2bfloat16(value);
                }
            }
        }
    }
}

// The butterfly's sums (offsets Lanes / 2 .. 1) of N values a lane, N a power of two: while a lane
// holds several, it passes half of them to its partner, so N - 1 + log2(Lanes / N) exchanges give
// every sum, the same additions as N butterflies. Lane l of the Lanes ends with value
// l / (Lanes / N).
template <int Lanes, int N>
__device__ __forceinline__ float butterfly(float (&v)[N], int lane) {
    int count = N;
#pragma unroll
    for (int o = Lanes / 2; o > 0; o >>= 1) {
        if (count > 1) {
            count >>= 1;
            const bool upper = (lane & o) != 0;
#pragma unroll
            for (int i = 0; i < N / 2; ++i) {
                if (i < count) {
                    const float keep = upper ? v[i + count] : v[i];
                    const float send = upper ? v[i] : v[i + count];
                    v[i]             = keep + __shfl_xor_sync(0xFFFFFFFFu, send, o);
                }
            }
        } else {
            v[0] += __shfl_xor_sync(0xFFFFFFFFu, v[0], o);
        }
    }
    return v[0];
}

// The unfused products of a decode or verification call, one block a multiprocessor: the warps of
// the grid share the call's experts and rows evenly, whatever the number of experts. A warp takes
// kMoeRows rows of one expert at a time, decoded once for all its pairs, as moe_rows_kernel takes
// them (its sums bit for bit); weighted products are summed in fixed point in shared memory over a
// row group's experts and join the call's sum once.
inline constexpr int kShareWarps  = 16;
inline constexpr int kSharePairs  = 128; // a call's most routed pairs
inline constexpr int kShareTokens = 8;   // and tokens

struct MoeShare {
    const std::uint8_t* rows;
    int begin, n; // the expert's pairs: sorted[begin .. begin + n)
};

template <ggml_type type, int T, bool Staged = false>
__launch_bounds__(kShareWarps * 32) __global__ void moe_shares_kernel(MoeVecArgs p) {
    ninfer::pdl::arch_enter();
    using D                 = Decoder<type>;
    constexpr int kTable    = D::kTableWords > 0 ? D::kTableWords : 4;
    constexpr int R         = kMoeRows;
    extern __shared__ __align__(16) std::uint8_t stage_mem[];
    __shared__ MoeShare shares[kSharePairs];
    __shared__ int pairs[kSharePairs];
    __shared__ unsigned long long totals[kShareWarps][R][kShareTokens];
    __shared__ __align__(16) std::uint32_t table[kTable];
    if constexpr (D::kTableWords > 0) {
        const std::uint32_t* src = D::table();
        for (int i = threadIdx.x; i < D::kTableWords; i += blockDim.x) { table[i] = src[i]; }
    }
    const int experts = *p.active_count;
    if (experts == 0) { return; }
    if (threadIdx.x < unsigned(experts)) {
        const int expert = p.active[threadIdx.x], begin = p.bounds[expert];
        shares[threadIdx.x] = {p.first[expert], begin, p.bounds[expert + 1] - begin};
    }
    if (threadIdx.x < unsigned(p.pairs)) { pairs[threadIdx.x] = p.sorted[threadIdx.x]; }
    for (int i = threadIdx.x; i < kShareWarps * R * kShareTokens; i += blockDim.x) {
        totals[i / (R * kShareTokens)][i / kShareTokens % R][i % kShareTokens] = 0;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k = p.k, slices = k / 32, full = slices / 32, rem = slices % 32, items = R * rem;
    const std::int64_t lane_offset = block_offset<D>(lane);
    const int sub                  = slice_place<D>(lane);
    // Warp w of the grid's W takes units [w U / W, (w + 1) U / W) of the U, a unit one expert's R
    // rows: the rows' groups in turn, every expert of a group before the next.
    const int units   = experts * ((p.rows + R - 1) / R);
    const int workers = gridDim.x * kShareWarps, worker = blockIdx.x * kShareWarps + warp;
    const int begin = int(std::int64_t(units) * worker / workers);
    const int end   = int(std::int64_t(units) * (worker + 1) / workers);
    const auto add  = [&](int group) {
        __syncwarp();
#pragma unroll
        for (int c = lane; c < R * kShareTokens; c += 32) {
            const int row = group * R + c / kShareTokens, t = c % kShareTokens;
            const unsigned long long value = totals[warp][c / kShareTokens][t];
            if (value != 0 && row < p.rows) {
                atomicAdd(p.weighted + std::int64_t(t) * p.rows + row, value);
            }
            totals[warp][c / kShareTokens][t] = 0;
        }
        __syncwarp();
    };
    // Staged: a unit's R rows (contiguous, R * row_bytes a multiple of 16, rows a multiple of R) go
    // to this warp's half of a two-slot ring by cp.async while the warp decodes the unit before.
    [[maybe_unused]] const int span      = R * int(p.row_bytes);
    [[maybe_unused]] std::uint8_t* stage = stage_mem + std::int64_t(warp) * 2 * span;
    [[maybe_unused]] const auto fetch    = [&](int unit, int slot) {
        const std::uint8_t* src =
            shares[unit % experts].rows + std::int64_t(unit / experts * R) * p.row_bytes;
        std::uint8_t* dst = stage + slot * span;
        if ((reinterpret_cast<std::uintptr_t>(src) & 15) == 0) {
            for (int c = lane * 16; c < span; c += 32 * 16) { stage_copy<16>(dst + c, src + c); }
        } else {
            for (int c = lane * 4; c < span; c += 32 * 4) { stage_copy<4>(dst + c, src + c); }
        }
        stage_commit();
    };
    if constexpr (Staged) {
        if (begin < end) { fetch(begin, 0); }
    }
#pragma unroll 1
    for (int unit = begin; unit < end; ++unit) {
        const int i = unit % experts, row0 = unit / experts * R;
        if (i == 0 && unit > begin && p.weighted != nullptr) { add(unit / experts - 1); }
        const MoeShare share = shares[i];
        const std::uint8_t* staged = nullptr;
        if constexpr (Staged) {
            __syncwarp();
            if (unit + 1 < end) {
                fetch(unit + 1, (unit + 1 - begin) & 1);
                stage_wait<1>();
            } else {
                stage_wait<0>();
            }
            __syncwarp();
            staged = stage + ((unit - begin) & 1) * span;
        }
        // Row r of the unit: in the ring when staged (whole units), else in place, clamped to the
        // last row.
        const auto row_at = [&](int r) -> const std::uint8_t* {
            if constexpr (Staged) {
                return staged + std::int64_t(r) * p.row_bytes;
            } else {
                return share.rows +
                       row_offset<D>(share.rows, min(row0 + r, p.rows - 1), p.row_bytes, k);
            }
        };
        const auto run       = [&]<int C>(int c0, int n) {
            int column[C];
#pragma unroll
            for (int j = 0; j < C; ++j) { column[j] = pairs[c0 + min(j, n - 1)] / p.column_group; }
            const auto activation = [&](int j, int s, int (&a)[8]) {
                const auto* v =
                    reinterpret_cast<const int4*>(p.qs + std::int64_t(column[j]) * k + 32 * s);
                const int4 v0 = v[0], v1 = v[1];
                a[0] = v0.x;
                a[1] = v0.y;
                a[2] = v0.z;
                a[3] = v0.w;
                a[4] = v1.x;
                a[5] = v1.y;
                a[6] = v1.z;
                a[7] = v1.w;
                return __half22float2(p.ds[std::int64_t(column[j]) * slices + s]);
            };
            float acc[R * C];
#pragma unroll
            for (int v = 0; v < R * C; ++v) { acc[v] = 0.0f; }
            const auto weights = [&](int r, int it, Slice& sl) {
                decode_words<D, false>(row_at(r) + lane_offset + pass_offset<D>(it),
                                       pass_place<D>(sub, it), table, sl);
            };
            for (int it = 0; it < full; ++it) {
                // One or two columns: the R rows' slices at once, each column's activation loaded
                // once. More columns hold one row's slice at a time, which needs fewer registers.
                if constexpr (T <= 2) {
                    Slice sl[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) { weights(r, it, sl[r]); }
#pragma unroll
                    for (int j = 0; j < C; ++j) {
                        int a[8];
                        const float2 f = activation(j, lane + 32 * it, a);
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            acc[r * C + j] += D::dot(sl[r], a, f.x, f.y);
                        }
                    }
                } else {
                    [[maybe_unused]] int a1[8];
                    [[maybe_unused]] float2 f1{};
                    if constexpr (C == 1) { f1 = activation(0, lane + 32 * it, a1); }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        Slice sl;
                        weights(r, it, sl);
                        if constexpr (C == 1) {
                            acc[r] += D::dot(sl, a1, f1.x, f1.y);
                        } else {
#pragma unroll
                            for (int j = 0; j < C; ++j) {
                                if (j >= n) { break; }
                                int a[8];
                                const float2 f = activation(j, lane + 32 * it, a);
                                acc[r * C + j] += D::dot(sl, a, f.x, f.y);
                            }
                        }
                    }
                }
            }
            for (int round = 0; 32 * round < items; ++round) {
                const int item = lane + 32 * round;
                float tail[C];
#pragma unroll
                for (int j = 0; j < C; ++j) { tail[j] = 0.0f; }
                if (item < items) {
                    const int s = 32 * full + item % rem;
                    Slice sl;
                    decode_words<D, false>(row_at(item / rem) + block_offset<D>(s),
                                           slice_place<D>(s), table, sl);
#pragma unroll
                    for (int j = 0; j < C; ++j) {
                        if (j >= n) { break; }
                        int a[8];
                        const float2 f = activation(j, s, a);
                        tail[j]        = D::dot(sl, a, f.x, f.y);
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int wanted = r * rem + lane;
#pragma unroll
                    for (int j = 0; j < C; ++j) {
                        if (j >= n) { break; }
                        const float v = __shfl_sync(0xFFFFFFFFu, tail[j], wanted & 31);
                        if (lane < rem && (wanted >> 5) == round) { acc[r * C + j] += v; }
                    }
                }
            }
            const float value   = butterfly<32, R * C>(acc, lane);
            constexpr int kEach = 32 / (R * C);
            const int own = lane / kEach, j = own % C, row = row0 + own / C;
            if (lane % kEach != 0 || j >= n || row >= p.rows) { return; }
            const int pair = pairs[c0 + j];
            if (p.weighted != nullptr) {
                atomicAdd(&totals[warp][own / C][pair / p.per_token],
                          static_cast<unsigned long long>(fixed_product(value, p.weights[pair])));
            } else if (p.out_f32 != nullptr) {
                p.out_f32[std::int64_t(pair) * p.rows + row] = value;
            } else {
                p.out_bf16[std::int64_t(pair) * p.rows + row] = __float2bfloat16(value);
            }
        };
        // Four pairs at a time at most: eight accumulators a row cost more than decoding the rows
        // again. A column's sum is the same in each unrolling.
        const auto piece = [&](int c0, int n) {
            if (n == 1) {
                run.template operator()<1>(c0, 1);
            } else if (T == 2 || n == 2) {
                run.template operator()<2>(c0, 2);
            } else {
                run.template operator()<4>(c0, n);
            }
        };
        constexpr int kPiece = T < 4 ? T : 4;
#pragma unroll 1
        for (int c = 0; c < share.n; c += kPiece) {
            piece(share.begin + c, min(share.n - c, kPiece));
        }
    }
    if (p.weighted != nullptr && begin < end) { add((end - 1) / experts); }
}

// A call of two to kShareTokens tokens and at most kSharePairs pairs takes moe_shares_kernel for
// its weighted (down) products, and for its gate and up products but Q8_0's, which memory bounds
// (466 us before, 483 after at eight tokens on an A40), and IQ4_NL's past four tokens (249 and 257
// us). One token's products keep a block per expert (Gemma 4 26B decoded 457.9 tok/s instead of
// 451.6 and Flint 451.6 instead of 444.7 on an RTX 5090; with staged rows Gemma 4 26B 210.1
// instead of 207.7 on an RTX 3090), but NVFP4's weighted ones where the ring fits (below).
template <ggml_type type, int T>
bool moe_shares(const MoeVecArgs& args) {
    constexpr bool kRows = type != GGML_TYPE_Q8_0 && (T <= 4 || type != GGML_TYPE_IQ4_NL);
    return (kSpreadForm<type> || (args.k / 32) % 32 == 0) && args.gate == nullptr &&
           args.pairs <= kSharePairs && args.pairs <= kShareTokens * args.per_token &&
           (kRows || args.weighted != nullptr);
}

// The dynamic shared memory that a device leaves one kernel's blocks beside the kernel's own shared
// variables, whose size only the compiled kernel tells: read once a device.
class SharedRoom {
public:
    std::size_t of(const void* kernel) {
        int device = 0;
        check(cudaGetDevice(&device), "device");
        std::call_once(once_.at(std::size_t(device)), [&] {
            cudaFuncAttributes attributes{};
            check(cudaFuncGetAttributes(&attributes, kernel), "kernel attributes");
            const std::size_t limit = device_facts().shared_per_block_optin,
                              own   = std::size_t(attributes.sharedSizeBytes);
            room_[std::size_t(device)] = limit > own ? limit - own : 0;
        });
        return room_[std::size_t(device)];
    }

private:
    std::array<std::size_t, 16> room_{};
    std::array<std::once_flag, 16> once_;
};

// NVFP4's rows go through the ring of moe_shares_kernel (Staged): its 36-byte blocks leave a lane's
// words unaligned for wide loads, and 16-byte cp.async copies of whole units are not. On an RTX 3090
// Inkling 2's down products took 22.4 us instead of 24.4 at one token (moe_rows1_kernel before),
// 31.2 instead of 34.5 at two and 46.5 instead of 50.2 at four; without drafts it decoded 119.4
// tok/s instead of 118.2, with DSpark 170.2 instead of 169.3. IQ4_NL's products at four tokens kept
// their time (48.9 us and 48.8), so the other formats load in place. The ring's bytes for a call
// when the device can stage its rows, else 0: cp.async (sm_80 and later), whole units of kMoeRows
// rows of 16-byte multiples, and two of them a warp within the block's shared memory beside the
// kernel's own.
template <ggml_type type, int T>
std::size_t moe_shares_ring(const MoeVecArgs& args) {
    static_assert(type == GGML_TYPE_NVFP4);
    const DeviceFacts& facts = device_facts();
    const std::size_t span   = std::size_t(kMoeRows) * args.row_bytes;
    if (facts.cc < 800 || args.rows % kMoeRows != 0 || span % 16 != 0) { return 0; }
    static SharedRoom room;
    const auto kernel       = reinterpret_cast<const void*>(moe_shares_kernel<type, T, true>);
    const std::size_t bytes = std::size_t(kShareWarps) * 2 * span;
    if (bytes > room.of(kernel)) { return 0; }
    ninfer::raise_dynamic_shared_memory(kernel, int(bytes));
    return bytes;
}

template <ggml_type type, int T>
void moe_shares_launch(const MoeVecArgs& args, cudaStream_t stream) {
    if constexpr (type == GGML_TYPE_NVFP4) {
        if (const std::size_t ring = moe_shares_ring<type, T>(args); ring != 0) {
            ninfer::pdl::launch_arch(device_facts().sm_count, kShareWarps * 32, ring, stream,
                                     moe_shares_kernel<type, T, true>, args);
            check(cudaGetLastError(), "moe product launch");
            return;
        }
    }
    ninfer::pdl::launch_arch(device_facts().sm_count, kShareWarps * 32, 0, stream,
                             moe_shares_kernel<type, T>, args);
    check(cudaGetLastError(), "moe product launch");
}

template <ggml_type type, int T, bool Fused, bool Cooperative = false>
void moe_launch_chunk(const MoeVecArgs& args, int max_active, cudaStream_t stream) {
    if constexpr (!Fused && !Cooperative && T > 1) {
        if (moe_shares<type, T>(args)) { return moe_shares_launch<type, T>(args, stream); }
    }
    if constexpr (!Fused && !Cooperative && T == 1 && type == GGML_TYPE_NVFP4) {
        if (args.weighted != nullptr && moe_shares<type, T>(args) &&
            moe_shares_ring<type, T>(args) != 0) {
            return moe_shares_launch<type, T>(args, stream);
        }
    }
    // Where K leaves a remainder of slices, moe_rows_kernel keeps every lane busy on it, T columns
    // a pass: Inkling 2's DSpark decode with the same tokens went from 131.1 to 140.2 tok/s on an
    // RTX 3090 and from 165.1 to 171.2 on an RTX 4090. One column a pass at chunks 2-8 measured
    // 128.5 and 164.5.
    if constexpr (kSpreadForm<type>) {
        if ((args.k / 32) % 32 != 0) {
            const int per_block = kVecWarps * (Fused ? kMoeRows / 2 : kMoeRows);
            const int groups    = (args.rows + per_block - 1) / per_block;
            if constexpr (T == 1 && !Fused) {
                ninfer::pdl::launch_arch(dim3(groups, max_active, 1), kVecWarps * 32, 0, stream,
                                         moe_rows1_kernel<type, Cooperative>, args);
            } else {
                ninfer::pdl::launch_arch(dim3(groups, max_active, 1), kVecWarps * 32, 0, stream,
                                         moe_rows_kernel<type, T, Fused, Cooperative>, args);
            }
            check(cudaGetLastError(), "moe product launch");
            return;
        }
    }
    const int per_block = kVecWarps * (Fused ? 1 : 2);
    const int groups    = (args.rows + per_block - 1) / per_block;
    ninfer::pdl::launch_arch(dim3(groups, max_active, 1), kVecWarps * 32, 0, stream,
                             moe_kernel<type, T, Fused, Cooperative>, args);
    check(cudaGetLastError(), "moe product launch");
}

template <ggml_type type, bool Fused, bool Cooperative = false>
void moe_launch_fused(const MoeVecArgs& args, int max_active, int chunk, cudaStream_t stream) {
    switch (chunk) {
    case 1:
        return moe_launch_chunk<type, 1, Fused, Cooperative>(args, max_active, stream);
    case 2:
        return moe_launch_chunk<type, 2, Fused, Cooperative>(args, max_active, stream);
    case 4:
        return moe_launch_chunk<type, 4, Fused, Cooperative>(args, max_active, stream);
    case 8:
        return moe_launch_chunk<type, 8, Fused, Cooperative>(args, max_active, stream);
    default:
        break;
    }
    throw std::invalid_argument("gguf moe product: chunk must be 1, 2, 4 or 8");
}

// How moe_launch runs a product over routed experts whose call asks for `chunk` columns a pass over
// an expert's rows: at once or, where the device's profile measured it faster at this chunk, one a
// pass; then with the loads the profile names for that many columns.
struct MoeSchedule {
    int columns      = 1;
    bool cooperative = false;
};

// The columns' routes are measured on calls of up to kShareTokens tokens in which few pairs share an
// expert, and serve such calls alone: a token routes to fewer experts than it may reach
// (`max_active`). Where every token runs the same ones, as a shared expert's or a grouped
// projection's do (whose calls name one pair a token), one column a pass reads and decodes a row
// once a pair: eight groups of 1024 Q5_K rows over 4096 values took a Quadro
// RTX 6000 159 us instead of 60 at four tokens. A wider call keeps the columns its caller asks
// for.
template <ggml_type type>
MoeSchedule moe_schedule(const MoeVecArgs& args, int max_active, bool fused, int chunk) {
    // `gate`: the up launch of a pair of two block types, which keeps a block per expert as the
    // fused launch does.
    const MoeProduct product = fused || args.gate != nullptr ? MoeProduct::Fused
                               : args.weighted != nullptr    ? MoeProduct::Down
                                                             : MoeProduct::Up;
    const int slices         = args.k / 32;
    MoeSchedule schedule{chunk, false};
    if (chunk > 1 && args.pairs <= kShareTokens * args.per_token && args.per_token < max_active) {
        const bool spread = kSpreadForm<type> && slices % 32 != 0;
        if (device_route_schedule(moe_columns_key<type>(spread, product), chunk) == "one") {
            schedule.columns = 1;
        }
    }
    // Lanes share the loads of whole passes over 32 slices alone, which shorter rows lack.
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) {
        schedule.cooperative =
            slices >= 32 &&
            device_route_schedule(moe_loads_key<type>(product), schedule.columns) == "cooperative";
    }
    return schedule;
}

// --- The MoE of one decode or verification call in few launches --------------------------------
// moe_decode_up computes silu(gate . x) * (up . x) of every pair of an expert in one block row;
// moe_decode_down runs the down rows, adds each weighted pair into the 2^-32 fixed-point sum and,
// when asked, in its last block adds external products and stores y. The pairs of an expert are
// found by scanning the call's ids, or listed once for the call by moe_decode_prep, which also
// quantizes the tokens' inputs once (else every block quantizes its own); prepared up blocks
// quantize their middles for the down kernel. No kernel needs a sort or a memset. 2-bit decoding is
// integer-throughput bound, so a decoder with a transposed form (Q2_0) takes its activations
// transposed. Every row's arithmetic is moe_kernel's, so the sums are bit for bit those of the
// separate kernels.

inline constexpr int kDecodeTokens = 8;
// A wide call (MoeDecodePlace): up to this many tokens of up to ten experts each. One up and one
// down launch serve all of them, so an expert's rows are read once for each eight of its pairs,
// where calls of eight tokens read them once a call.
inline constexpr int kDecodeWideTokens = kMoeDecodeWideTokens;
inline constexpr int kDecodeWideSlots  = kDecodeWideTokens * 10;
// The implemented geometries: the tokens' inputs of kDecodeHidden values and expert middles of
// kDecodeWidth values, hidden 2560 with experts 640 wide (Qwen3.8-Flash-Next) or 2048 with 512
// (Qwen4-35B-A3B, Flint). The kernels unroll over both, so each geometry is its own instantiation.
inline constexpr int kDecodeHidden[3] = {2560, 2048, 2816};
inline constexpr int kDecodeWidth[3]  = {640, 512, 704};
// The geometries a format has kernels for: the third is Gemma 4 26B's, whose experts are Q4_0.
template <ggml_type type>
inline constexpr int kDecodeGeometries = type == GGML_TYPE_Q4_0 ? 3 : 2;

template <ggml_type type>
bool decode_geometry(const int (&values)[3], int k) {
    return std::find(values, values + kDecodeGeometries<type>, k) !=
           values + kDecodeGeometries<type>;
}

// The gate's activation belongs to the geometry: Gemma 4's GELU, SiLU elsewhere.
template <int K>
inline constexpr int kDecodeActivation =
    static_cast<int>(K == kDecodeHidden[2] ? GateActivation::GeluTanh : GateActivation::Silu);

// q8_1 of n columns of k BF16 values (16-byte aligned) into shared planes: quantize_vector_kernel's
// numbers, bit for bit. A thread takes eight consecutive values, four threads a 32-value group, and
// up to four rounds of loads are in flight at once. The group sum is the warp butterfly's (offsets
// 16, 8, 4, 2, 1 over the group's 32 values): its two cross-thread levels pair thread q with q ^ 2
// and q ^ 1 value by value, the other three are within the thread.
template <bool Transposed = false>
__device__ __forceinline__ void decode_quantize(const __nv_bfloat16* x, std::int64_t stride,
                                                const int* columns, int n, int k, std::int8_t* qs,
                                                half2* ds, int* qsum = nullptr) {
    constexpr int kRounds = 4;
    const int chunks      = k / 8;   // per column
    const int total       = n * chunks;
    const int groups      = k / QK8_1;
    for (int base = 0; base < total; base += kRounds * int(blockDim.x)) {
        uint4 raw[kRounds];
#pragma unroll
        for (int r = 0; r < kRounds; ++r) {
            const int c = base + r * int(blockDim.x) + int(threadIdx.x);
            raw[r]      = make_uint4(0, 0, 0, 0);
            if (c < total) {
                const int j = c / chunks, i = c % chunks;
                // Through L2: a middle was written by other blocks of this launch.
                raw[r] = __ldcg(reinterpret_cast<const uint4*>(x + std::int64_t(columns[j]) * stride + 8 * i));
            }
        }
#pragma unroll
        for (int r = 0; r < kRounds; ++r) {
            // Whole quads are valid or not (k is a multiple of 32), and every lane shuffles.
            const int c = base + r * int(blockDim.x) + int(threadIdx.x);
            float v[8];
            const auto* pairs2 = reinterpret_cast<const __nv_bfloat162*>(&raw[r]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __bfloat1622float2(pairs2[e]);
                v[2 * e]       = f.x;
                v[2 * e + 1]   = f.y;
            }
            float amax = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) { amax = fmaxf(amax, fabsf(v[e])); }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            float t[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) { t[e] = v[e] + __shfl_xor_sync(0xFFFFFFFFu, v[e], 2); }
#pragma unroll
            for (int e = 0; e < 8; ++e) { t[e] += __shfl_xor_sync(0xFFFFFFFFu, t[e], 1); }
            const float s4[4] = {t[0] + t[4], t[1] + t[5], t[2] + t[6], t[3] + t[7]};
            const float s2[2] = {s4[0] + s4[2], s4[1] + s4[3]};
            const float sum   = s2[0] + s2[1];
            const float d = amax / 127.0f;
            std::uint32_t lo = 0, hi = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const auto q = std::uint32_t(std::uint8_t(
                    amax == 0.0f ? std::int8_t(0) : static_cast<std::int8_t>(roundf(v[e] / d))));
                if (e < 4) {
                    lo |= q << (8 * e);
                } else {
                    hi |= q << (8 * (e - 4));
                }
            }
            int words[2] = {int(lo), int(hi)};
            int total_q  = 0;
            if constexpr (Transposed) {
                // The 16 values of a half slice are this thread's two words and its partner's
                // (lane ^ 1): A0..A3 in value order. Word k of the half becomes byte k of each.
                const std::uint32_t plo = __shfl_xor_sync(0xFFFFFFFFu, lo, 1);
                const std::uint32_t phi = __shfl_xor_sync(0xFFFFFFFFu, hi, 1);
                const bool odd          = (threadIdx.x & 1) != 0;
                const std::uint32_t a0 = odd ? plo : lo, a1 = odd ? phi : hi;
                const std::uint32_t a2 = odd ? lo : plo, a3 = odd ? hi : phi;
                const std::uint32_t t01 = __byte_perm(a0, a1, odd ? 0x7362 : 0x5140);
                const std::uint32_t t23 = __byte_perm(a2, a3, odd ? 0x7362 : 0x5140);
                words[0] = int(__byte_perm(t01, t23, 0x5410));
                words[1] = int(__byte_perm(t01, t23, 0x7632));
                total_q  = ggml_cuda_dp4a(int(lo), 0x01010101,
                                          ggml_cuda_dp4a(int(hi), 0x01010101, 0));
                total_q += __shfl_xor_sync(0xFFFFFFFFu, total_q, 1);
                total_q += __shfl_xor_sync(0xFFFFFFFFu, total_q, 2);
            }
            if (c >= total) { continue; }
            const int j = c / chunks, i = c % chunks;
            *reinterpret_cast<uint2*>(qs + j * k + 8 * i) =
                make_uint2(std::uint32_t(words[0]), std::uint32_t(words[1]));
            if (i % 4 == 0) {
                ds[j * groups + i / 4] = make_half2(d, sum);
                if constexpr (Transposed) { qsum[j * groups + i / 4] = total_q; }
            }
        }
    }
}

// The pairs block row `slot` serves, found by one whole warp (lane `lane`): none when its id is
// negative or an earlier slot of the same source holds the same expert, else the slots holding it
// in ascending order. ids == nullptr: every slot is expert 0 (the shared expert). A single thread
// scanning made a verification's blocks quadratic in its slots.
__device__ __forceinline__ int decode_pairs(const std::int32_t* ids, int slots, int slot,
                                            int per_token, int* pairs, int* columns, int& expert,
                                            int lane) {
    const int e = ids != nullptr ? ids[slot] : 0;
    expert      = e;
    if (e < 0) { return 0; }
    for (int base = 0; base < slot; base += 32) {
        const int q = base + lane;
        if (__any_sync(0xFFFFFFFFu, q < slot && (ids != nullptr ? ids[q] : 0) == e)) { return 0; }
    }
    int n = 0;
    for (int base = slot; base < slots; base += 32) {
        const int q          = base + lane;
        const bool mine      = q < slots && (ids != nullptr ? ids[q] : 0) == e;
        const unsigned found = __ballot_sync(0xFFFFFFFFu, mine);
        const int at         = n + __popc(found & ((1u << lane) - 1u));
        if (mine && at < kDecodeTokens) {
            pairs[at]   = q;
            columns[at] = q / per_token;
        }
        n += __popc(found);
    }
    return min(n, kDecodeTokens);
}

// Each expert-major down block takes four passes of row pairs, so its inputs are quantized once per
// 32 down rows rather than per pass. A call of one live slot (the shared expert's) takes one pass a
// block: its grid would otherwise hold a few dozen long blocks, which wait for room beside the
// routed launches and then run on a fraction of the multiprocessors.
inline constexpr int kDecodeRowPasses = 4;

// The up kernel's blocks: four warps over 8 consecutive rows, two rows each, so a lane's unrolled
// loads fit its registers with four blocks on a multiprocessor: a call's blocks stream through the
// multiprocessors instead of running in whole waves of one block each. Four blocks make a
// quantization group of the middle (32 rows).
inline constexpr int kUpWarps       = 4;
inline constexpr int kUpPasses      = 2;
inline constexpr int kUpRows        = kUpWarps * kUpPasses;
inline constexpr int kUpGroupBlocks = QK8_1 / kUpRows;

// Block (x, y) takes rows [8 x, 8 x + 8) of slot y's gate and up, warp w rows 4 pass + w;
// every pass's rows and every slice are unrolled with unconditional loads, so a lane's weight
// loads are all issued before its products. Lane l accumulates slices l, l + 32, ... in that
// order, so every row's sums are moe_kernel's. The block stores the middles; with quantized
// middles the last of a group's four blocks to finish then quantizes the group's 32 values of
// every pair (one warp per pair, quantize_vector_kernel's arithmetic).
template <ggml_type type, int T, bool Cooperative, int K>
__launch_bounds__(kUpWarps * 32, 4) __global__ void moe_decode_up_kernel(MoeDecodeUpArgs p) {
    ninfer::pdl::arch_enter();
    using D                   = Decoder<type>;
    constexpr int kTable      = D::kTableWords > 0 ? D::kTableWords : 4;
    constexpr int k           = K; // the launch checks p.k
    constexpr int slices      = k / 32;
    constexpr int kSliceIters = (slices + 31) / 32;
    constexpr bool kT         = transposed<D>::value;
    // Unprepared: the call's columns (slots / per_token), quantized, and their slice sums, sized
    // at launch.
    extern __shared__ __align__(16) std::int8_t decode_shared[];
    const int all_columns = p.slots / p.per_token;
    std::int8_t* qs       = decode_shared;
    auto* ds              = reinterpret_cast<half2*>(decode_shared + all_columns * k);
    auto* qsum            = reinterpret_cast<int*>(ds + all_columns * slices);
    __shared__ __align__(16) std::uint32_t table[kTable];
    __shared__ int pairs[kDecodeTokens], columns[kDecodeTokens], count, expert_shared, place;
    __shared__ bool last;
    if (p.zero != nullptr && blockIdx.y == 0) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < p.zero_count;
             i += gridDim.x * blockDim.x) {
            p.zero[i] = 0;
        }
    }
    if (threadIdx.x < 32) {
        const int lane = int(threadIdx.x);
        int expert = -1, c = 0;
        if (p.records != nullptr) {
            const MoeDecodeRecord& record = p.records[blockIdx.y];
            c      = record.n;
            expert = record.expert;
            if (lane < c) {
                pairs[lane]   = record.pairs[lane];
                columns[lane] = record.columns[lane];
            }
            if (lane == 0) { place = record.first; }
        } else if (p.routed.active != nullptr) {
            if (int(blockIdx.y) < *p.routed.active_count) {
                expert          = p.routed.active[blockIdx.y];
                const int begin = p.routed.bounds[expert];
                c               = min(p.routed.bounds[expert + 1] - begin, kDecodeTokens);
                if (lane < c) {
                    pairs[lane]   = p.routed.sorted[begin + lane];
                    columns[lane] = pairs[lane] / p.per_token;
                }
            }
        } else {
            c = decode_pairs(p.ids, p.slots, blockIdx.y, p.per_token, pairs, columns, expert, lane);
        }
        if (lane == 0) {
            count         = c;
            expert_shared = expert;
        }
    }
    __syncthreads();
    const int n      = count;
    const int expert = expert_shared;
    // Scanning ids or grouped, block row y lists slot y for the down kernel: every slot in the
    // first stage, the slots it serves in the second (whose others keep the first stage's records).
    if (p.write_records != nullptr && blockIdx.x == 0 && threadIdx.x < 32 &&
        (n > 0 || p.record_source == 0)) {
        MoeDecodeRecord& record = p.write_records[blockIdx.y];
        if (int(threadIdx.x) < n) {
            record.pairs[threadIdx.x]   = pairs[threadIdx.x];
            record.columns[threadIdx.x] = columns[threadIdx.x];
        }
        if (threadIdx.x == 0) {
            record.expert = expert;
            record.n      = n;
            record.source = p.record_source;
        }
    }
    if (n == 0) { return; }
    if constexpr (D::kTableWords > 0) {
        const std::uint32_t* src = D::table();
        for (int i = threadIdx.x; i < D::kTableWords; i += blockDim.x) { table[i] = src[i]; }
    }
    // Prepared inputs are read where moe_decode_prep left them, by token; else this block
    // quantizes its pairs' tokens into shared memory, by pair.
    const bool prepared = p.qs != nullptr;
    if (!prepared) { decode_quantize<kT>(p.m, p.k, columns, n, k, qs, ds, qsum); }
    __syncthreads();
    const std::int8_t* q_base  = prepared ? p.qs : qs;
    const half2* d_base        = prepared ? p.ds : ds;
    const int* s_base          = prepared ? p.qsum : qsum;
    const std::uint8_t* first  = p.gate[expert];
    const std::uint8_t* second = p.up[expert];
    const int warp             = threadIdx.x >> 5;
    const int lane             = threadIdx.x & 31;
    const int row_begin        = blockIdx.x * kUpRows;
    const bool scaled          = kMultiplied<type> && p.scales != nullptr;
    const float gate_scale     = scaled ? p.scales[3 * expert] : 1.0f;
    const float up_scale       = scaled ? p.scales[3 * expert + 1] : 1.0f;
    // An expert serves n of the call's columns; a chunk of fewer than T runs the narrower unrolling
    // (1, 2, 3 or 4 columns), so a verification's single-pair experts do the products of one column.
    // Each column's sums are the same whatever the unrolling.
    const auto up_columns = [&]<int C>(int c0) {
        const int m_cols = min(C, n - c0);
        float acc[kUpPasses][2][C];
#pragma unroll
        for (int pass = 0; pass < kUpPasses; ++pass) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int j = 0; j < C; ++j) { acc[pass][r][j] = 0.0f; }
            }
        }
        // Every load is unconditional (rows and slices clamped into range) and only the sums
        // are predicated, so nothing orders one pass's loads after another's products.
#pragma unroll
        for (int it = 0; it < kSliceIters; ++it) {
            const bool live = lane + 32 * it < slices;
            const int s     = min(lane + 32 * it, slices - 1);
            int a[C][8], qs_sum[C];
            float d[C], sum[C];
#pragma unroll
            for (int j = 0; j < C; ++j) {
                const int c     = c0 + min(j, m_cols - 1);
                const int col   = prepared ? columns[c] : c;
                const float2 dv = __half22float2(d_base[col * slices + s]);
                d[j]            = dv.x;
                sum[j]          = dv.y;
                qs_sum[j]       = kT ? s_base[col * slices + s] : 0;
                const auto* q   = reinterpret_cast<const int4*>(q_base + col * k + 32 * s);
                const int4 v0 = q[0], v1 = q[1];
                a[j][0] = v0.x; a[j][1] = v0.y; a[j][2] = v0.z; a[j][3] = v0.w;
                a[j][4] = v1.x; a[j][5] = v1.y; a[j][6] = v1.z; a[j][7] = v1.w;
                order_inputs<D>(a[j]);
            }
#pragma unroll
            for (int pass = 0; pass < kUpPasses; ++pass) {
                const int row = min(row_begin + kUpWarps * pass + warp, p.rows - 1);
                // Slice s of the row (a dead lane reads the last one).
                const std::int64_t gate_at =
                    row_offset<D>(first, row, p.row_bytes, k) + block_offset<D>(s);
                const std::int64_t up_at =
                    row_offset<D>(second, row, p.row_bytes, k) + block_offset<D>(s);
                Slice gate_slice, up_slice;
                decode_slice<D, Cooperative>(first + gate_at, slice_place<D>(s), table, gate_slice);
                decode_slice<D, Cooperative>(second + up_at, slice_place<D>(s), table, up_slice);
#pragma unroll
                for (int j = 0; j < C; ++j) {
                    const float g = dot_slice<D>(gate_slice, a[j], d[j], sum[j], qs_sum[j]);
                    const float u = dot_slice<D>(up_slice, a[j], d[j], sum[j], qs_sum[j]);
                    if (live) {
                        acc[pass][0][j] += g;
                        acc[pass][1][j] += u;
                    }
                }
            }
        }
        // Lane l of the sums holds pass l / kEach / kPad and column l / kEach % kPad.
        constexpr int kPad  = C == 3 ? 4 : C;
        constexpr int kEach = 32 / (kUpPasses * kPad);
        float sums[2][kUpPasses * kPad];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int pass = 0; pass < kUpPasses; ++pass) {
#pragma unroll
                for (int j = 0; j < kPad; ++j) { sums[r][pass * kPad + j] = acc[pass][r][min(j, C - 1)]; }
            }
        }
        const float gate_sum = butterfly<32>(sums[0], lane);
        const float up_sum   = butterfly<32>(sums[1], lane);
        const int pass = lane / kEach / kPad, j = lane / kEach % kPad;
        const int row = row_begin + kUpWarps * pass + warp;
        if (lane % kEach != 0 || j >= m_cols || row >= p.rows) { return; }
        // The multipliers as swiglu_kernel applies them (moe_experts_gguf).
        p.middle[std::int64_t(pairs[c0 + j]) * p.rows + row] =
            scaled ? __float2bfloat16(vec_silu(gate_sum * gate_scale) * (up_sum * up_scale))
                   : __float2bfloat16(vec_gate(gate_sum, kDecodeActivation<K>) * up_sum);
    };
    for (int c0 = 0; c0 < n; c0 += T) {
        const int m = min(T, n - c0);
        if constexpr (T >= 2) { if (m == 1) { up_columns.template operator()<1>(c0); continue; } }
        if constexpr (T >= 4) {
            if (m == 2) { up_columns.template operator()<2>(c0); continue; }
            if (m == 3) { up_columns.template operator()<3>(c0); continue; }
        }
        if constexpr (T >= 8) { if (m <= 4) { up_columns.template operator()<4>(c0); continue; } }
        up_columns.template operator()<T>(c0);
    }
    if (p.middle_qs == nullptr) { return; }
    // The group's last block to finish quantizes it. Every thread's middles are made visible
    // before its block counts itself done; the count returns to zero for the next call.
    const int g = blockIdx.x / kUpGroupBlocks; // the group: 32 rows
    unsigned int* done = p.group_done + std::int64_t(blockIdx.y) * (p.rows / QK8_1) + g;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) { last = atomicAdd(done, 1u) == kUpGroupBlocks - 1; }
    __syncthreads();
    if (!last) { return; }
    __threadfence();
    if (threadIdx.x == 0) { *done = 0; }
    // Warp w quantizes pair w's 32 values, lane l value l: the warp butterfly of
    // quantize_vector_kernel (offsets 16 .. 1) for the maximum and the sum. Through L2: other
    // blocks wrote the group.
    for (int j = warp; j < n; j += kUpWarps) {
        const float v = __bfloat162float(__ushort_as_bfloat16(__ldcg(
            reinterpret_cast<const unsigned short*>(p.middle) + std::int64_t(pairs[j]) * p.rows +
            QK8_1 * g + lane)));
        float amax    = fabsf(v);
        float total   = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
            total += __shfl_xor_sync(0xFFFFFFFFu, total, o);
        }
        const float d = amax / 127.0f;
        const int q   = amax == 0.0f ? 0 : int(static_cast<std::int8_t>(roundf(v / d)));
        int qtotal    = q;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { qtotal += __shfl_xor_sync(0xFFFFFFFFu, qtotal, o); }
        const int pair  = p.middle_places ? place + j : pairs[j];
        const int width = p.rows, groups = width / QK8_1;
        // Transposed: value v of a 16-value half h sits at word 4h + v % 4, byte (v % 16) / 4.
        const int at = p.middle_transposed
                           ? (lane >> 4) * 16 + (lane & 3) * 4 + ((lane >> 2) & 3)
                           : lane;
        p.middle_qs[std::int64_t(pair) * width + 32 * g + at] = static_cast<std::int8_t>(q);
        if (lane == 0) {
            p.middle_ds[pair * groups + g] = make_half2(d, total);
            if (p.middle_qsum != nullptr) { p.middle_qsum[pair * groups + g] = qtotal; }
        }
    }
}

// A down row's slices (width / 32) on one warp, or on each half of it when they fit: two rows a
// warp then, each half summing its own with the butterfly's offsets 8 .. 1. The full warp's
// first step (offset 16) only added the dead lanes' zeros, which changes a sum at most in a zero's
// sign, and fixed_product takes both zeros to 0.
template <int Slices>
inline constexpr int kDownHalves = Slices <= 16 ? 2 : 1;

// The per-slot down kernel's decoder. Before sm_80 the E2M1 types' two dots a word cost more at
// eight columns than the reordering they save (2560 x 640, Quadro RTX 6000 at 200 W: 12% slower).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
template <ggml_type type, int T>
using DownDecoder =
    std::conditional_t<T >= 8 && (type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4),
                       ValueOrder<Decoder<type>>, Decoder<type>>;
#else
template <ggml_type type, int T>
using DownDecoder = Decoder<type>;
#endif

// Block (x, y) takes Passes passes of kVecWarps row pairs (row quadruples with half warps) of
// slot y's down rows; every pass and slice is unrolled with unconditional loads as in
// moe_decode_up, and a lane's two rows share each input load.
template <ggml_type type, int T, int W, int Passes>
__launch_bounds__(kVecWarps * 32) __global__ void moe_decode_down_kernel(MoeDecodeDownArgs p) {
    ninfer::pdl::arch_enter();
    using D                 = DownDecoder<type, T>;
    constexpr int kTable    = D::kTableWords > 0 ? D::kTableWords : 4;
    constexpr int kRows     = 2; // a lane's
    constexpr int kWidth    = W;
    constexpr int slices    = kWidth / 32;
    constexpr int kHalves   = kDownHalves<slices>;
    constexpr int kLanes    = 32 / kHalves; // a row's
    constexpr bool kT       = transposed<D>::value;
    __shared__ __align__(16) std::int8_t qs[kDecodeTokens * kWidth];
    __shared__ half2 ds[kDecodeTokens * (kWidth / QK8_1)];
    __shared__ int qsum[kDecodeTokens * (kWidth / QK8_1)];
    __shared__ __align__(16) std::uint32_t table[kTable];
    __shared__ int pairs[kDecodeTokens], slots_of[kDecodeTokens], count, expert_shared, source;
    __shared__ bool last;
    if (threadIdx.x < 32) {
        const int lane = int(threadIdx.x);
        int expert = -1, n = 0, from = 0;
        if (p.records != nullptr) {
            const MoeDecodeRecord& record = p.records[blockIdx.y];
            n      = record.n;
            expert = record.expert;
            from   = record.source;
            if (lane < n) { pairs[lane] = record.pairs[lane]; }
        } else {
            n = decode_pairs(p.ids_a, p.slots, blockIdx.y, p.per_token, pairs, slots_of, expert,
                             lane);
            if (n == 0 && p.ids_b != nullptr && p.ids_a[blockIdx.y] < 0) {
                n    = decode_pairs(p.ids_b, p.slots, blockIdx.y, p.per_token, pairs, slots_of,
                                    expert, lane);
                from = 1;
            }
        }
        __syncwarp();
        // decode_pairs filled columns with the token; the middle is indexed by pair.
        if (lane < n) { slots_of[lane] = pairs[lane]; }
        if (lane == 0) {
            count         = n;
            expert_shared = expert;
            source        = from;
        }
    }
    __syncthreads();
    const int n = count;
    if (n > 0) {
        if constexpr (D::kTableWords > 0) {
            const std::uint32_t* src = D::table();
            for (int i = threadIdx.x; i < D::kTableWords; i += kVecWarps * 32) { table[i] = src[i]; }
        }
        // Prepared middles are read by pair where the up launches left them; else
        // this block quantizes its pairs' middles into shared memory.
        const bool prepared = p.qs != nullptr;
        if (!prepared) { decode_quantize<kT>(p.middle, kWidth, slots_of, n, kWidth, qs, ds, qsum); }
        __syncthreads();
        const std::int8_t* q_base = prepared ? p.qs : qs;
        const half2* d_base       = prepared ? p.ds : ds;
        const int* s_base         = prepared ? p.qsum : qsum;
        const std::uint8_t* first =
            (source == 0 ? p.table_a : p.table_b)[expert_shared];
        const bool scaled              = kMultiplied<type> && p.scales != nullptr;
        const float down_scale = scaled ? p.scales[3 * expert_shared + 2] : 1.0f;
        const int warp                 = threadIdx.x >> 5;
        const int lane                 = threadIdx.x & 31;
        const int part                 = lane % kLanes; // the lane within its row's lanes
        const int stride               = gridDim.x * kVecWarps * kRows * kHalves;
        const int row_base             = (blockIdx.x * kVecWarps + warp) * kRows * kHalves +
                                         lane / kLanes * kRows;
        // slices < 32: one pass over them. As in moe_decode_up, every load is unconditional (a
        // lane past the last slice reads the last one) and only the sums are predicated.
        const bool live                = part < slices;
        const int s                    = min(part, slices - 1);
        // Every chunk runs the T-column unrolling: its inputs come from shared memory, and
        // moe_decode_up's narrower unrollings made these blocks slower on an RTX 3090.
        for (int c0 = 0; c0 < n; c0 += T) {
            const int m_cols = min(T, n - c0);
            float acc[Passes][kRows][T];
#pragma unroll
            for (int pass = 0; pass < Passes; ++pass) {
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
#pragma unroll
                    for (int j = 0; j < T; ++j) { acc[pass][r][j] = 0.0f; }
                }
            }
            {
                int a[T][8], qs_sum[T];
                float d[T], sum[T];
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    const int c     = c0 + min(j, m_cols - 1);
                    const int col   = prepared ? pairs[c] : c;
                    const float2 dv = __half22float2(d_base[col * slices + s]);
                    d[j]            = dv.x;
                    sum[j]          = dv.y;
                    qs_sum[j]       = kT ? s_base[col * slices + s] : 0;
                    const auto* q   = reinterpret_cast<const int4*>(q_base + col * kWidth + 32 * s);
                    const int4 v0 = q[0], v1 = q[1];
                    a[j][0] = v0.x; a[j][1] = v0.y; a[j][2] = v0.z; a[j][3] = v0.w;
                    a[j][4] = v1.x; a[j][5] = v1.y; a[j][6] = v1.z; a[j][7] = v1.w;
                    order_inputs<D>(a[j]);
                }
#pragma unroll
                for (int pass = 0; pass < Passes; ++pass) {
                    const int row0 = row_base + pass * stride;
#pragma unroll
                    for (int r = 0; r < kRows; ++r) {
                        Slice sl;
                        decode_slice<D>(first +
                                            row_offset<D>(first, min(row0 + r, p.rows - 1),
                                                          p.row_bytes, kWidth) +
                                            block_offset<D>(s),
                                        slice_place<D>(s), table, sl);
#pragma unroll
                        for (int j = 0; j < T; ++j) {
                            const float v = dot_slice<D>(sl, a[j], d[j], sum[j], qs_sum[j]);
                            if (live) { acc[pass][r][j] += v; }
                        }
                    }
                }
            }
#pragma unroll
            for (int pass = 0; pass < Passes; ++pass) {
                const int row0 = row_base + pass * stride;
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
#pragma unroll
                    for (int j = 0; j < T; ++j) {
#pragma unroll
                        for (int o = kLanes / 2; o > 0; o >>= 1) {
                            acc[pass][r][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[pass][r][j], o);
                        }
                    }
                }
                if (part != 0 || row0 >= p.rows) { continue; }
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    if (j >= m_cols) { break; }
                    const int pair = pairs[c0 + j];
#pragma unroll
                    for (int r = 0; r < kRows; ++r) {
                        const int row = row0 + r;
                        if (row >= p.rows) { break; }
                        const float value = scaled ? acc[pass][r][j] * down_scale : acc[pass][r][j];
                        atomicAdd(p.fixed + std::int64_t(pair / p.per_token) * p.rows + row,
                                  static_cast<unsigned long long>(
                                      fixed_product(value, p.weights[pair])));
                    }
                }
            }
        }
    }
    if (p.y == nullptr) { return; }
    // The last block to finish adds the external products and stores y. Every thread's sums are
    // made visible before its block counts itself done.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) { last = atomicAdd(p.counter, 1u) == gridDim.x * gridDim.y - 1; }
    __syncthreads();
    if (!last) { return; }
    __threadfence();
    const int products = p.product_count != nullptr ? *p.product_count : 0;
    for (int i = 0; i < products; ++i) {
        const int pair = p.product_pairs[i];
        for (int r = threadIdx.x; r < p.rows; r += blockDim.x) {
            atomicAdd(p.fixed + std::int64_t(pair / p.per_token) * p.rows + r,
                      static_cast<unsigned long long>(fixed_product(
                          p.products[std::int64_t(i) * p.rows + r], p.weights[pair])));
        }
    }
    __threadfence();
    __syncthreads();
    for (int i = threadIdx.x; i < p.tokens * p.rows; i += blockDim.x) {
        // Through L2: other blocks' sums never passed this block's L1.
        p.y[i] = static_cast<float>(static_cast<double>(static_cast<long long>(__ldcg(p.fixed + i))) *
                                    (1.0 / 4294967296.0));
    }
    if (threadIdx.x == 0) { *p.counter = 0; }
}

// The prepared down product, row-major, one block a multiprocessor: the warps of the grid share the
// call's experts and rows evenly, whatever the number of experts, and each loads its next expert's
// rows before it computes the current one's. An expert's rows are decoded once for all its pairs; a
// row's weighted products are summed in fixed point in shared memory and join the call's sum once.
//
// Wide: the units of a wide call's records are divided over the blocks, and a block runs its share
// one part of the call at a time: the records that begin at `p.part` consecutive places, whose
// pairs then lie in p.part + 7 places at most. It loads those places' middles.
inline constexpr int kDownWarps = 16;
inline constexpr int kDownSlots = kDecodeTokens * 10;
inline constexpr int kDownParts = kDecodeWideSlots / kDecodeTokens; // the most parts of a call

template <ggml_type type, int T, int W, bool Wide = false>
__launch_bounds__(kDownWarps * 32) __global__
    void moe_decode_down_rows_kernel(MoeDecodeDownArgs p) {
    ninfer::pdl::arch_enter();
    const bool scaled       = kMultiplied<type> && p.scales != nullptr;
    using D                 = Decoder<type>;
    constexpr int kTable    = D::kTableWords > 0 ? D::kTableWords : 4;
    constexpr int slices    = W / 32;
    constexpr int kHalves   = kDownHalves<slices>;
    constexpr int kLanes    = 32 / kHalves; // a row's
    constexpr int kOwn      = 2;            // a lane's rows
    constexpr int kRows     = kOwn * kHalves;
    constexpr int kColumns  = Wide ? kDecodeWideTokens : T;
    // The pairs' records, or a wide call's places. The arrays below hold the call's slots, or those
    // of the part of a wide call that runs.
    __shared__ MoeDecodeRecord records[Wide ? 1 : kDownSlots];
    __shared__ MoeDecodePlace places[Wide ? kDecodeWideSlots : 1];
    __shared__ int before[Wide ? kDownParts + 1 : 1]; // the records of the parts before each part
    __shared__ const std::uint8_t* bases[kDownSlots];
    __shared__ float weights[kDownSlots];
    __shared__ unsigned char listed[kDownSlots + 32];
    __shared__ int count;
    __shared__ unsigned long long totals[kDownWarps][kRows][kColumns];
    __shared__ __align__(16) std::uint32_t table[kTable];
    if constexpr (Wide) {
        for (int i = threadIdx.x; i < p.slots; i += blockDim.x) { places[i] = p.places[i]; }
        for (int i = threadIdx.x; i <= kDownParts; i += blockDim.x) { before[i] = 0; }
    } else {
        for (int i = threadIdx.x; i < p.slots * int(sizeof(MoeDecodeRecord) / 4); i += blockDim.x) {
            reinterpret_cast<int*>(records)[i] = reinterpret_cast<const int*>(p.records)[i];
        }
        for (int i = threadIdx.x; i < p.slots; i += blockDim.x) { weights[i] = p.weights[i]; }
    }
    // The quantized middles of the slots from `origin`.
    extern __shared__ __align__(16) std::int8_t middles[];
    const int slots       = Wide ? p.part + kDecodeTokens - 1 : p.slots;
    auto* ds              = reinterpret_cast<half2*>(middles + slots * W);
    auto* qsum            = reinterpret_cast<int*>(ds + slots * slices);
    const auto load_slots = [&](int origin, int n) {
        const std::int64_t from = origin;
        for (int i = threadIdx.x; i < n * W / 16; i += blockDim.x) {
            reinterpret_cast<int4*>(middles)[i] = reinterpret_cast<const int4*>(p.qs + from * W)[i];
        }
        for (int i = threadIdx.x; i < n * slices; i += blockDim.x) {
            ds[i] = p.ds[from * slices + i];
            if constexpr (transposed<D>::value) { qsum[i] = p.qsum[from * slices + i]; }
        }
    };
    if constexpr (!Wide) { load_slots(0, p.slots); }
    for (int i = threadIdx.x; i < kDownWarps * kRows * kColumns; i += blockDim.x) {
        totals[0][0][i] = 0;
    }
    if constexpr (D::kTableWords > 0) {
        const std::uint32_t* src = D::table();
        for (int i = threadIdx.x; i < D::kTableWords; i += blockDim.x) { table[i] = src[i]; }
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // Lists the slots below n where a record begins.
    const auto list = [&](int n, const auto& begins) {
        if (warp != 0) { return; }
        int found = 0;
        for (int y0 = 0; y0 < n; y0 += 32) {
            const bool mine     = y0 + lane < n && begins(y0 + lane);
            const unsigned mask = __ballot_sync(0xFFFFFFFFu, mine);
            if (mine) {
                listed[found + __popc(mask & ((1u << lane) - 1u))] = static_cast<unsigned char>(y0 + lane);
            }
            found += __popc(mask);
        }
        if (lane == 0) { count = found; }
    };
    const int half = lane / kLanes, part = lane % kLanes; // the lane within its row's lanes
    const bool live = part < slices;
    const int s     = min(part, slices - 1);
    // Units [begin, end) of `experts` listed records, whose slots count from `origin`: a unit is
    // one record's kRows rows, the rows' groups in turn, every record of a group before the next.
    const auto run_units = [&](int origin, int experts, int begin, int end) {
        Slice next[kOwn];
        const auto load = [&](int unit) {
            const std::uint8_t* base = bases[unit % experts];
            const int row0           = unit / experts * kRows;
#pragma unroll
            for (int r = 0; r < kOwn; ++r) {
                const int row = min(row0 + half + kHalves * r, p.rows - 1);
                decode_slice<D>(base + row_offset<D>(base, row, p.row_bytes, W) +
                                    block_offset<D>(s),
                                slice_place<D>(s), table, next[r]);
            }
        };
        const auto add = [&](int group) {
            __syncwarp();
#pragma unroll
            for (int c = lane; c < kRows * kColumns; c += 32) {
                const int row = group * kRows + c / kColumns, t = c % kColumns;
                const unsigned long long total = totals[warp][c / kColumns][t];
                // Most of a wide call's tokens have no pair among a warp's experts.
                if (t < p.tokens && row < p.rows && (!Wide || total != 0)) {
                    atomicAdd(p.fixed + std::int64_t(t) * p.rows + row, total);
                }
                totals[warp][c / kColumns][t] = 0;
            }
            __syncwarp();
        };
        load(begin);
#pragma unroll 1
        for (int unit = begin; unit < end; ++unit) {
            Slice now[kOwn];
#pragma unroll
            for (int r = 0; r < kOwn; ++r) { now[r] = next[r]; }
            load(min(unit + 1, end - 1));
            const int i = unit % experts;
            if (i == 0 && unit > begin) { add(unit / experts - 1); }
            // The record's expert and pairs, the slot of pair j and the token of a slot's pair.
            const int from   = listed[i];
            const int expert = Wide ? places[origin + from].entry >> 8 : records[from].expert;
            const int n      = Wide ? places[origin + from].entry & 15 : records[from].n;
            const auto slot  = [&](int j) { return Wide ? from + j : records[from].pairs[j]; };
            const auto token = [&](int at) {
                return (Wide ? places[origin + at].pair : at) / p.per_token;
            };
            // The unrolling follows the expert's pairs; a column's sum is the same in each.
            const auto run = [&]<int C>() {
                int4 v0[C], v1[C];
                half2 d[C];
                int qs_sum[C];
#pragma unroll
                for (int j = 0; j < C; ++j) {
                    const int pair = slot(min(j, n - 1));
                    const auto* q  = reinterpret_cast<const int4*>(middles + pair * W + 32 * s);
                    v0[j]          = q[0];
                    v1[j]          = q[1];
                    d[j]           = ds[pair * slices + s];
                    qs_sum[j]      = transposed<D>::value ? qsum[pair * slices + s] : 0;
                }
                float v[kOwn * C];
#pragma unroll
                for (int j = 0; j < C; ++j) {
                    const float2 dv = __half22float2(d[j]);
                    int a[8]        = {v0[j].x, v0[j].y, v0[j].z, v0[j].w,
                                       v1[j].x, v1[j].y, v1[j].z, v1[j].w};
                    order_inputs<D>(a);
#pragma unroll
                    for (int r = 0; r < kOwn; ++r) {
                        const float f = dot_slice<D>(now[r], a, dv.x, dv.y, qs_sum[j]);
                        v[r * C + j]  = live ? f : 0.0f;
                    }
                }
                const float total   = butterfly<kLanes, kOwn * C>(v, part);
                constexpr int kEach = kLanes / (kOwn * C);
                const int own = part / kEach, j = own % C;
                // Another lane may have added the last expert's product to this token's sum, and
                // the shuffles above order no memory.
                __syncwarp();
                if (part % kEach == 0 && j < n) {
                    const int pair    = slot(j);
                    const float value = scaled ? total * p.scales[3 * expert + 2] : total;
                    totals[warp][half + kHalves * (own / C)][token(pair)] +=
                        static_cast<unsigned long long>(fixed_product(value, weights[pair]));
                }
            };
            if constexpr (T > 1) {
                if (n == 1) {
                    run.template operator()<1>();
                    continue;
                }
            }
            if constexpr (T > 2) {
                if (n == 2) {
                    run.template operator()<2>();
                    continue;
                }
            }
            if constexpr (T > 4) {
                if (n <= 4) {
                    run.template operator()<4>();
                    continue;
                }
            }
            run.template operator()<T>();
        }
        add((end - 1) / experts);
    };
    const int groups = (p.rows + kRows - 1) / kRows;
    if constexpr (Wide) {
        const auto begins = [&](int i) {
            return places[i].pair >= 0 && (places[i].entry >> 4 & 15) == 0;
        };
        for (int i = threadIdx.x; i < p.slots; i += blockDim.x) {
            if (begins(i)) { atomicAdd(before + i / p.part + 1, 1); }
        }
        __syncthreads();
        const int parts = (p.slots + p.part - 1) / p.part;
        if (threadIdx.x == 0) {
            for (int q = 0; q < parts; ++q) { before[q + 1] += before[q]; }
        }
        __syncthreads();
        const std::int64_t units = std::int64_t(before[parts]) * groups;
        const int block_begin    = int(units * blockIdx.x / gridDim.x);
        const int block_end      = int(units * (blockIdx.x + 1) / gridDim.x);
        for (int q = 0; q < parts; ++q) {
            const int first = before[q] * groups, experts = before[q + 1] - before[q];
            const int lo = max(block_begin - first, 0),
                      hi = min(block_end - first, experts * groups);
            if (lo >= hi) { continue; }
            const int origin = q * p.part, held = min(p.slots - origin, slots);
            load_slots(origin, held);
            for (int i = threadIdx.x; i < held; i += blockDim.x) {
                const int pair = places[origin + i].pair;
                weights[i]     = pair >= 0 ? p.weights[pair] : 0.0f;
            }
            list(min(p.part, held), [&](int i) { return begins(origin + i); });
            __syncthreads();
            for (int i = threadIdx.x; i < experts; i += blockDim.x) {
                bases[i] = p.table_a[places[origin + listed[i]].entry >> 8];
            }
            __syncthreads();
            const int begin = lo + int(std::int64_t(hi - lo) * warp / kDownWarps);
            const int end   = lo + int(std::int64_t(hi - lo) * (warp + 1) / kDownWarps);
            if (begin < end) { run_units(origin, experts, begin, end); }
            __syncthreads();
        }
    } else {
        list(p.slots, [&](int i) { return records[i].n > 0; });
        __syncthreads();
        const int experts = count;
        if (experts == 0) { return; }
        for (int i = threadIdx.x; i < experts; i += blockDim.x) {
            const MoeDecodeRecord& record = records[listed[i]];
            bases[i] = (record.source == 0 ? p.table_a : p.table_b)[record.expert];
        }
        __syncthreads();
        // Warp w of the grid's W takes units [w U / W, (w + 1) U / W) of the U.
        const int units   = experts * groups;
        const int workers = gridDim.x * kDownWarps, worker = blockIdx.x * kDownWarps + warp;
        const int begin = int(std::int64_t(units) * worker / workers);
        const int end   = int(std::int64_t(units) * (worker + 1) / workers);
        if (begin < end) { run_units(0, experts, begin, end); }
    }
}

template <ggml_type type, int T, bool Cooperative, int K>
void moe_decode_up_chunk(const MoeDecodeUpArgs& args, cudaStream_t stream) {
    if (args.middle_qs != nullptr && (args.rows % QK8_1 != 0 || args.group_done == nullptr)) {
        throw std::invalid_argument("gguf moe decode: quantized middles need whole groups and counts");
    }
    const int groups    = (args.rows + kUpRows - 1) / kUpRows;
    const int columns   = args.slots / args.per_token;
    const std::size_t shared_bytes =
        args.qs != nullptr ? 0
                           : std::size_t(columns) * K +
                                 std::size_t(columns) * (K / QK8_1) * (sizeof(half2) + sizeof(int));
    ninfer::pdl::launch_arch(dim3(groups, args.slots, 1), kUpWarps * 32, shared_bytes, stream,
                             moe_decode_up_kernel<type, T, Cooperative, K>, args);
    check(cudaGetLastError(), "moe decode up launch");
}

// A quantized middle in the down rows kernel's shared memory.
template <ggml_type type, int W>
inline constexpr std::size_t kDownPlaneBytes =
    W + W / 32 * (sizeof(half2) + (transposed<Decoder<type>>::value ? sizeof(int) : 0));

// The places a wide down launch's blocks take at a time: what this device's shared memory holds
// beside the kernel's own, at most kDownSlots with the pairs that run past them. 0 where that is
// less than one record's.
template <ggml_type type, int W>
int moe_decode_down_part() {
    static SharedRoom room;
    const auto kernel = moe_decode_down_rows_kernel<type, kDecodeTokens, W, true>;
    const int held    = int(std::min<std::size_t>(
        room.of(reinterpret_cast<const void*>(kernel)) / kDownPlaneBytes<type, W>, kDownSlots));
    return held >= 2 * kDecodeTokens ? held - (kDecodeTokens - 1) : 0;
}

template <ggml_type type, int W>
void moe_decode_down_wide(MoeDecodeDownArgs args, cudaStream_t stream) {
    args.part = moe_decode_down_part<type, W>();
    if (args.part == 0 || args.qs == nullptr || args.y != nullptr ||
        args.tokens > kDecodeWideTokens || args.slots > kDecodeWideSlots) {
        throw std::invalid_argument("gguf moe decode: unsupported wide down launch");
    }
    const auto kernel         = moe_decode_down_rows_kernel<type, kDecodeTokens, W, true>;
    const std::size_t middles = (args.part + kDecodeTokens - 1) * kDownPlaneBytes<type, W>;
    ninfer::raise_dynamic_shared_memory(reinterpret_cast<const void*>(kernel), int(middles));
    ninfer::pdl::launch_arch(device_facts().sm_count, kDownWarps * 32, middles, stream, kernel,
                             args);
    check(cudaGetLastError(), "moe decode wide down launch");
}

template <ggml_type type, int T, int W>
void moe_decode_down_chunk(const MoeDecodeDownArgs& args, cudaStream_t stream) {
    // Wider experimental routes use the per-slot kernel below, with no shared slot array.
    if (args.records != nullptr && args.qs != nullptr && args.y == nullptr &&
        args.slots <= kDownSlots) {
        // A pair's quantized middle, its slices' scales and sums.
        constexpr std::size_t kPlanes =
            W + W / 32 * (sizeof(half2) + (transposed<Decoder<type>>::value ? sizeof(int) : 0));
        const std::size_t middles = args.slots * kPlanes;
        // Pascal's 48 KiB and Turing's 64 KiB do not hold the middles of the widest calls beside the
        // kernel's own variables, of which a format's table alone may take 8 KiB.
        static SharedRoom room;
        const auto kernel = moe_decode_down_rows_kernel<type, T, W>;
        if (middles <= room.of(reinterpret_cast<const void*>(kernel))) {
            ninfer::raise_dynamic_shared_memory(reinterpret_cast<const void*>(kernel), int(middles));
            ninfer::pdl::launch_arch(device_facts().sm_count, kDownWarps * 32, middles, stream,
                                     kernel, args);
            check(cudaGetLastError(), "moe decode down launch");
            return;
        }
    }
    // Without ids every slot is expert 0's and slot 0 takes all of them: one block row.
    if (args.ids_a == nullptr && args.records == nullptr) {
        const int per_block = 2 * kDownHalves<W / 32> * kVecWarps;
        ninfer::pdl::launch_arch((args.rows + per_block - 1) / per_block, kVecWarps * 32, 0, stream,
                                 moe_decode_down_kernel<type, T, W, 1>, args);
        check(cudaGetLastError(), "moe decode down launch");
        return;
    }
    const int per_block = 2 * kDownHalves<W / 32> * kVecWarps * kDecodeRowPasses;
    const int groups    = (args.rows + per_block - 1) / per_block;
    ninfer::pdl::launch_arch(dim3(groups, args.slots, 1), kVecWarps * 32, 0, stream,
                             moe_decode_down_kernel<type, T, W, kDecodeRowPasses>, args);
    check(cudaGetLastError(), "moe decode down launch");
}

// Groups a wide call's pairs by expert, in one block: the pairs of the experts in ascending order,
// eight to a record, and the records without gaps. The order of an expert's pairs may differ from
// run to run; every pair's product is its own, and their sum is one of integers.
__device__ __forceinline__ void decode_group_wide(const MoeDecodePrepArgs& p) {
    constexpr int kExperts = 512; // the most a routed bank holds
    constexpr int kWarps   = kExperts / 32;
    __shared__ int uses[kExperts], ranks[kDecodeWideSlots];
    // The pairs (low half) and records (high half) of the experts before each, and of each warp's.
    __shared__ unsigned int before[kExperts], sums[kWarps];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int e = threadIdx.x; e < kExperts; e += blockDim.x) { uses[e] = 0; }
    for (int i = threadIdx.x; i < p.slots; i += blockDim.x) {
        p.records[i].n = 0;
        p.places[i]    = {-1, 0};
    }
    __syncthreads();
    for (int i = threadIdx.x; i < p.slots; i += blockDim.x) {
        ranks[i] = p.ids[i] >= 0 ? atomicAdd(uses + p.ids[i], 1) : 0;
    }
    __syncthreads();
    for (int w = warp; w < kWarps; w += blockDim.x >> 5) {
        const unsigned int n   = uses[32 * w + lane];
        const unsigned int own = (n + kDecodeTokens - 1) / kDecodeTokens << 16 | n;
        unsigned int total     = own; // of the lanes up to this one
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned int left = __shfl_up_sync(0xFFFFFFFFu, total, o);
            total += lane >= o ? left : 0u;
        }
        before[32 * w + lane] = total - own;
        if (lane == 31) { sums[w] = total; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int total = 0;
        for (int w = 0; w < kWarps; ++w) {
            const unsigned int own = sums[w];
            sums[w]                = total;
            total += own;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < p.slots; i += blockDim.x) {
        const int e = p.ids[i];
        if (e < 0) { continue; }
        const unsigned int at = before[e] + sums[e / 32];
        const int whole = ranks[i] / kDecodeTokens, j = ranks[i] % kDecodeTokens;
        const int n             = min(uses[e] - whole * kDecodeTokens, kDecodeTokens);
        MoeDecodeRecord& record = p.records[int(at >> 16) + whole];
        record.pairs[j]         = i;
        record.columns[j]       = i / p.per_token;
        const int first         = int(at & 0xFFFFu) + whole * kDecodeTokens;
        if (j == 0) {
            record.expert = e;
            record.n      = n;
            record.source = 0;
            record.first  = first;
        }
        p.places[first + j] = {i, e << 8 | j << 4 | n};
    }
    if (p.shared_records == nullptr) { return; }
    for (int i = threadIdx.x; i < p.tokens; i += blockDim.x) {
        const int j = i % kDecodeTokens, n = min(p.tokens - i + j, kDecodeTokens);
        MoeDecodeRecord& record = p.shared_records[i / kDecodeTokens];
        record.pairs[j]         = i;
        record.columns[j]       = i;
        if (j == 0) {
            record.expert = 0;
            record.n      = n;
            record.source = 0;
            record.first  = i;
        }
        p.shared_places[i] = {i, j << 4 | n};
    }
}

// moe_decode_prep: blocks 0 .. tokens - 1 quantize one token's input each, the last block lists
// every slot of the first stage's set and zeroes the sum.
template <bool Transposed, int K>
__launch_bounds__(256) __global__ void moe_decode_prep_kernel(MoeDecodePrepArgs p) {
    ninfer::pdl::arch_enter();
    __shared__ int column;
    if (int(blockIdx.x) < p.tokens) {
        if (threadIdx.x == 0) { column = blockIdx.x; }
        __syncthreads();
        constexpr int groups = K / QK8_1;
        decode_quantize<Transposed>(p.m, K, &column, 1, K,
                                    p.qs + std::int64_t(blockIdx.x) * K,
                                    p.ds + blockIdx.x * groups, p.qsum + blockIdx.x * groups);
        return;
    }
    if (p.zero != nullptr) {
        for (int i = threadIdx.x; i < p.zero_count; i += blockDim.x) { p.zero[i] = 0; }
    }
    if (p.places != nullptr) {
        decode_group_wide(p);
        return;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int slot = warp; slot < p.slots; slot += blockDim.x >> 5) {
        MoeDecodeRecord& record = p.records[slot];
        int expert              = -1;
        const int n = decode_pairs(p.ids, p.slots, slot, p.per_token, record.pairs, record.columns,
                                   expert, lane);
        if (lane == 0) {
            record.expert = expert;
            record.n      = n;
            record.source = 0;
        }
    }
}

} // namespace vec

template <ggml_type type>
void moe_decode_up_launch(const MoeDecodeUpArgs& args, int chunk, cudaStream_t stream) {
    using D = vec::Decoder<type>;
    if (!vec::decode_geometry<type>(vec::kDecodeHidden, args.k) || args.k % D::kBlockElems != 0 ||
        args.slots <= 0 || args.slots > 65535) {
        throw std::invalid_argument("gguf moe decode: unsupported geometry");
    }
    // Eight columns at once spill the unrolled loads out of registers: wider calls take four at
    // a time.
    const auto launch = [&]<bool Cooperative>() {
        const auto with = [&]<int K>() {
            switch (chunk) {
            case 1: return vec::moe_decode_up_chunk<type, 1, Cooperative, K>(args, stream);
            case 2: return vec::moe_decode_up_chunk<type, 2, Cooperative, K>(args, stream);
            default: return vec::moe_decode_up_chunk<type, 4, Cooperative, K>(args, stream);
            }
        };
        if (args.k == vec::kDecodeHidden[0]) { return with.template operator()<vec::kDecodeHidden[0]>(); }
        if constexpr (vec::kDecodeGeometries<type> > 2) {
            if (args.k == vec::kDecodeHidden[2]) {
                return with.template operator()<vec::kDecodeHidden[2]>();
            }
        }
        return with.template operator()<vec::kDecodeHidden[1]>();
    };
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) {
        if (vec::cooperative_loads<type, vec::VectorFamily::MoeUp>(chunk == 1 || chunk == 2 ? chunk : 4)) {
            return launch.template operator()<true>();
        }
    }
    launch.template operator()<false>();
}

template <ggml_type type>
void moe_decode_down_launch(const MoeDecodeDownArgs& args, int chunk, cudaStream_t stream) {
    using D = vec::Decoder<type>;
    if (!vec::decode_geometry<type>(vec::kDecodeWidth, args.k) || args.k % D::kBlockElems != 0 ||
        args.slots <= 0 || args.slots > 65535) {
        throw std::invalid_argument("gguf moe decode: unsupported geometry");
    }
    const auto with = [&]<int W>() {
        // A width of 640 holds no whole 256-value block: no kernel of that pair.
        if constexpr (W % D::kBlockElems == 0) {
            if constexpr (W != vec::kDecodeWidth[2]) {
                if (args.places != nullptr) {
                    return vec::moe_decode_down_wide<type, W>(args, stream);
                }
            }
            switch (chunk) {
            case 1: return vec::moe_decode_down_chunk<type, 1, W>(args, stream);
            case 2: return vec::moe_decode_down_chunk<type, 2, W>(args, stream);
            case 4: return vec::moe_decode_down_chunk<type, 4, W>(args, stream);
            default: return vec::moe_decode_down_chunk<type, 8, W>(args, stream);
            }
        }
    };
    if (args.k == vec::kDecodeWidth[0]) { return with.template operator()<vec::kDecodeWidth[0]>(); }
    if constexpr (vec::kDecodeGeometries<type> > 2) {
        if (args.k == vec::kDecodeWidth[2]) {
            return with.template operator()<vec::kDecodeWidth[2]>();
        }
    }
    with.template operator()<vec::kDecodeWidth[1]>();
}

template <ggml_type type>
bool moe_decode_wide_fits(int width) {
    const auto fits = [&]<int W>() {
        if constexpr (W % vec::Decoder<type>::kBlockElems == 0) {
            return vec::moe_decode_down_part<type, W>() != 0;
        }
        return false;
    };
    return width == vec::kDecodeWidth[0]   ? fits.template operator()<vec::kDecodeWidth[0]>()
           : width == vec::kDecodeWidth[1] ? fits.template operator()<vec::kDecodeWidth[1]>()
                                           : false;
}

template <ggml_type type>
void moe_decode_prep_launch(const MoeDecodePrepArgs& args, cudaStream_t stream) {
    const bool wide = args.places != nullptr;
    if (args.tokens <= 0 || args.tokens > (wide ? vec::kDecodeWideTokens : vec::kDecodeTokens) ||
        args.slots < 0 || (wide && args.slots > vec::kDecodeWideSlots) ||
        (args.slots > 0 && args.records == nullptr) || args.qs == nullptr ||
        (args.k != vec::kDecodeHidden[0] && args.k != vec::kDecodeHidden[1])) {
        throw std::invalid_argument("gguf moe decode: invalid preparation");
    }
    constexpr bool kT = vec::transposed<vec::Decoder<type>>::value;
    ninfer::pdl::launch_arch(args.tokens + 1, 256, 0, stream,
                             args.k == vec::kDecodeHidden[0]
                                 ? vec::moe_decode_prep_kernel<kT, vec::kDecodeHidden[0]>
                                 : vec::moe_decode_prep_kernel<kT, vec::kDecodeHidden[1]>,
                             args);
    check(cudaGetLastError(), "moe decode prep launch");
}

template <ggml_type type>
void moe_launch(const MoeVecArgs& args, int max_active, int chunk, bool fused,
                cudaStream_t stream) {
    using D = vec::Decoder<type>;
    if (args.k % D::kBlockElems != 0 || args.row_bytes % D::kBlockBytes != 0 ||
        args.row_bytes < std::int64_t(args.k / D::kBlockElems) * D::kBlockBytes || args.rows <= 0 ||
        max_active <= 0 || max_active > 65535) {
        throw std::invalid_argument("gguf moe product: unsupported geometry");
    }
    const vec::MoeSchedule schedule = vec::moe_schedule<type>(args, max_active, fused, chunk);
    const auto launch = [&]<bool Cooperative>() {
        if (fused) {
            vec::moe_launch_fused<type, true, Cooperative>(args, max_active, schedule.columns,
                                                           stream);
        } else {
            vec::moe_launch_fused<type, false, Cooperative>(args, max_active, schedule.columns,
                                                            stream);
        }
    };
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) {
        if (schedule.cooperative) { return launch.template operator()<true>(); }
    }
    launch.template operator()<false>();
}

template <ggml_type type>
void vec_launch(const VecJobs& args, int columns, bool fused, cudaStream_t stream) {
    using D = vec::Decoder<type>;
    if (args.count < 1 || args.count > kMaxVecJobs || (fused && args.count != 1)) {
        throw std::invalid_argument("gguf vector product: 1..4 products, one when fused");
    }
    for (int i = 0; i < args.count; ++i) {
        const VecArgs& job = args.job[i];
        if (job.k % D::kBlockElems != 0 || job.row_bytes % D::kBlockBytes != 0 ||
            job.row_bytes < std::int64_t(job.k / D::kBlockElems) * D::kBlockBytes ||
            job.rows <= 0 || job.k != args.job[0].k || job.row_bytes != args.job[0].row_bytes) {
            throw std::invalid_argument("gguf vector product: unsupported geometry");
        }
        if (job.row_map != nullptr && (fused || args.count != 1)) {
            throw std::invalid_argument(
                "gguf vector product: a row map takes one unfused product a launch");
        }
    }
    const auto launch = [&]<bool Cooperative>() {
        if (args.job[0].row_map != nullptr) {
            vec::launch_gathered<type, Cooperative>(args.job[0], columns, stream);
        } else if (args.count > 1) {
            vec::jobs_columns<type, Cooperative>(args, columns, stream);
        } else if (fused) {
            vec::launch_columns<type, true, Cooperative>(args.job[0], columns, stream);
        } else {
            vec::launch_columns<type, false, Cooperative>(args.job[0], columns, stream);
        }
    };
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) {
        const int choice = args.job[0].schedule;
        if (choice >= 0 ? choice == 1 : vec::cooperative_loads<type>(std::min(columns, 8))) {
            return launch.template operator()<true>();
        }
    }
    launch.template operator()<false>();
}

namespace vec {

// Value j of word e (value 4e + j of the slice) as dequantize_row_* gives it, from the decoded
// slice: each type's dot product above, with one activation set to one.
template <ggml_type type>
__device__ __forceinline__ float slice_value(const Slice& s, int e, int j) {
    const float c = float(static_cast<std::int8_t>(std::uint32_t(s.w[e]) >> (8 * j)));
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q4_1 ||
                  type == GGML_TYPE_Q5_1) {
        return s.f[0] * c - s.f[1];
    } else if constexpr (type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ2_XS ||
                         type == GGML_TYPE_IQ2_S || type == GGML_TYPE_NVFP4 ||
                         type == GGML_TYPE_TQ1_G) {
        return __fmul_rn(e < 4 ? s.f[0] : s.f[1], c);
    } else if constexpr (type == GGML_TYPE_Q2_K) {
        return e < 4 ? s.f[0] * c - s.f[2] : s.f[1] * c - s.f[3];
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        const float h = float(static_cast<std::int8_t>(std::uint32_t(s.h[e]) >> (8 * j)));
        return (e < 4 ? s.f[0] : s.f[1]) * (c + h - 4.0f);
    } else if constexpr (type == GGML_TYPE_IQ1_S) {
        return s.f[0] * (c + s.f[1]);
    } else {
        return s.f[0] * c;
    }
}

template <typename dst_t>
__device__ __forceinline__ void store8(dst_t* out, const float (&v)[8]) {
    if constexpr (std::is_same_v<dst_t, float>) {
        reinterpret_cast<float4*>(out)[0] = make_float4(v[0], v[1], v[2], v[3]);
        reinterpret_cast<float4*>(out)[1] = make_float4(v[4], v[5], v[6], v[7]);
    } else {
        uint4 packed;
        std::uint32_t* words = reinterpret_cast<std::uint32_t*>(&packed);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (std::is_same_v<dst_t, half>) {
                const half2 pair = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
                words[i]         = *reinterpret_cast<const std::uint32_t*>(&pair);
            } else {
                const __nv_bfloat162 pair = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
                words[i]                  = *reinterpret_cast<const std::uint32_t*>(&pair);
            }
        }
        *reinterpret_cast<uint4*>(out) = packed;
    }
}

// One thread a 32-value slice; consecutive threads take consecutive slices of a row, so a warp
// reads consecutive blocks and writes 2 KiB of FP16 in 16-byte stores. The generic kernel
// (ggml_bridge.cu) runs one 32-thread block a super-block with 2-byte stores, about a quarter of
// the write rate on a Tesla V100.
template <ggml_type type, typename dst_t>
__launch_bounds__(256) __global__
    void slice_dequantize_kernel(const std::uint8_t* __restrict__ weight, std::int64_t row_bytes,
                                 const std::int32_t* __restrict__ row_ids, int rows, int k,
                                 dst_t* __restrict__ out, std::int64_t out_row_stride) {
    ninfer::pdl::arch_enter();
    using D                 = Decoder<type>;
    constexpr int kTable    = D::kTableWords > 0 ? D::kTableWords : 4;
    constexpr int kPerBlock = D::kBlockElems / 32;
    __shared__ __align__(16) std::uint32_t table[kTable];
    if constexpr (D::kTableWords > 0) {
        const std::uint32_t* src = D::table();
        for (int i = threadIdx.x; i < D::kTableWords; i += blockDim.x) { table[i] = src[i]; }
        __syncthreads();
    }
    const int slices          = k / 32;
    const std::int64_t total  = std::int64_t(rows) * slices;
    for (std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        const int row         = int(i / slices);
        const int slice       = int(i % slices);
        const std::int64_t at = row_ids != nullptr ? row_ids[row] : row;
        Slice s;
        D::decode(weight + at * row_bytes + std::int64_t(slice / kPerBlock) * D::kBlockBytes,
                  slice % kPerBlock, table, s);
        dst_t* y = out + std::int64_t(row) * out_row_stride + 32 * std::int64_t(slice);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float v[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) { v[t] = slice_value<type>(s, 2 * q + t / 4, t % 4); }
            store8(y + 8 * q, v);
        }
    }
}

} // namespace vec

template <ggml_type type, typename dst_t>
void slice_dequantize(const void* weight, std::int64_t row_bytes, int k, const std::int32_t* row_ids,
                      int rows, dst_t* out, std::int64_t out_row_stride, cudaStream_t stream) {
    using D = vec::Decoder<type>;
    if (!kSliceDequantize<type> || k % D::kBlockElems != 0 || rows <= 0 ||
        out_row_stride % 8 != 0 || reinterpret_cast<std::uintptr_t>(out) % 16 != 0) {
        throw std::invalid_argument("gguf slice dequantize: unsupported type or geometry");
    }
    static VectorOccupancy occupancy;
    const auto& device = device_facts();
    const int resident = occupancy.blocks_per_sm(
        device, reinterpret_cast<const void*>(&vec::slice_dequantize_kernel<type, dst_t>), 256);
    const std::int64_t threads = std::int64_t(rows) * (k / 32);
    const int blocks = int(std::min<std::int64_t>((threads + 255) / 256,
                                                  std::int64_t(resident) * device.sm_count));
    ninfer::pdl::launch_arch(blocks, 256, 0, stream, vec::slice_dequantize_kernel<type, dst_t>,
                             static_cast<const std::uint8_t*>(weight), row_bytes, row_ids, rows, k,
                             out, out_row_stride);
    check(cudaGetLastError(), "slice dequantize launch");
}

} // namespace ninfer::ops::gguf::detail

#include "ggml_bridge_sm70.cuh"

#define NINFER_GGUF_SLICE_DEQUANTIZE_INSTANCE(TYPE, DST)                                           \
    template void ninfer::ops::gguf::detail::slice_dequantize<TYPE, DST>(                          \
        const void*, std::int64_t, int, const std::int32_t*, int, DST*, std::int64_t, cudaStream_t)

// The routed experts' products alone (Agention's trellis types).
#define NINFER_GGUF_MOE_VECTOR_INSTANCE(TYPE)                                                      \
    template void ninfer::ops::gguf::detail::moe_launch<TYPE>(                                     \
        const ninfer::ops::gguf::detail::MoeVecArgs&, int, int, bool, cudaStream_t);               \
    template void ninfer::ops::gguf::detail::moe_decode_up_launch<TYPE>(                           \
        const ninfer::ops::gguf::MoeDecodeUpArgs&, int, cudaStream_t);                             \
    template void ninfer::ops::gguf::detail::moe_decode_down_launch<TYPE>(                         \
        const ninfer::ops::gguf::MoeDecodeDownArgs&, int, cudaStream_t);                           \
    template void ninfer::ops::gguf::detail::moe_decode_prep_launch<TYPE>(                         \
        const ninfer::ops::gguf::MoeDecodePrepArgs&, cudaStream_t);                                \
    template bool ninfer::ops::gguf::detail::moe_decode_wide_fits<TYPE>(int)

#define NINFER_GGUF_VECTOR_INSTANCE(TYPE)                                                          \
    template void ninfer::ops::gguf::detail::vec_launch<TYPE>(                                     \
        const ninfer::ops::gguf::detail::VecJobs&, int, bool, cudaStream_t);                       \
    NINFER_GGUF_MOE_VECTOR_INSTANCE(TYPE);                                                         \
    NINFER_GGUF_SLICE_DEQUANTIZE_INSTANCE(TYPE, half);                                             \
    NINFER_GGUF_SLICE_DEQUANTIZE_INSTANCE(TYPE, __nv_bfloat16);                                    \
    NINFER_GGUF_SLICE_DEQUANTIZE_INSTANCE(TYPE, float)
