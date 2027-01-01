#pragma once

// The trellis of the TCQ*_ROW_FP16 formats (core/qtype.h): 576 weights are a circular stream of 144
// steps of R bits, the first bit the highest of the first byte. The 16 bits that end with a step's
// last one, hashed, select four signed codes: a row of the table of 1024 x 4 INT8 codes, where they
// begin in it, and a sign each.

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::tcq {

inline constexpr int kTable   = 1024; // rows of four codes
inline constexpr int kColumns = 576, kSteps = 144;
inline constexpr float kUnit   = 1.0F / 36.0F; // a code's value
inline constexpr int kPairSpan = 9;            // two trellises are 288 steps: nine a lane

// The table; for its copy in a block's shared memory 256 threads bring 16 bytes each.
struct Table {
    uint4 rows[kTable / 4];
};

__device__ __forceinline__ void load_table(Table& to, const void* table, int thread) {
    if (thread < kTable / 4) { to.rows[thread] = static_cast<const Table*>(table)->rows[thread]; }
}

// The codes of the step whose window is the low half of `x`; the upper one may hold anything. From
// its first product on the hash, one of 16 bits, is in the upper half of a word over zeros, where
// it needs no masks.
__device__ __forceinline__ std::uint32_t codes(const Table& table, std::uint32_t x) {
    x ^= (x >> 8) & 0xFFU;
    x *= 34997U << 16;
    x ^= (x >> 7) & 0x01FF0000U;
    x *= 56109U;
    const std::uint32_t at  = ((x >> 14) ^ (x >> 23)) & (4U * (kTable - 1U)); // bytes
    const std::uint32_t row = *reinterpret_cast<const std::uint32_t*>(
        reinterpret_cast<const std::uint8_t*>(table.rows) + at);
    const std::uint32_t turned   = __funnelshift_r(row, row, (x >> 27) & 0x18U);
    const std::uint32_t negative = ((x >> 26) * 0x00204081U) & 0x01010101U;
    // -c is ~c + 1; no code is -128, so in offset binary no carry leaves its byte.
    return ((turned ^ 0x80808080U ^ (negative * 255U)) + negative) ^ 0x80808080U;
}

// Lane `lane`'s stretch of a row: of two trellises, whose 9 R words are `span`, the nine steps from
// 9 lane on.
template <int R>
class Stretch {
    static constexpr int kLoaded = R <= 5 ? 3 : 4;

public:
    // Their bits, the first step's window from bit R on, the highest of the first word being bit 0.
    using Bits = std::uint32_t[kLoaded - 1];

    __device__ __forceinline__ explicit Stretch(int lane) {
        const int from = kPairSpan * R * lane - 16;
        first_         = from >> 5;
        turn_          = from & 31;
        begins_        = lane == 0;
        wraps_         = lane % 16 == 0; // a trellis begins: its last halfword comes before it
        back_          = begins_ ? (9 * R - 1) / 2 : 9 * R - 1;
        final_         = min(first_ + kLoaded - 1, 9 * R - 1);
    }

    __device__ __forceinline__ void load(const std::uint32_t* span, Bits& bits) const {
        std::uint32_t w[kLoaded];
        w[0] = stream(span[(R % 2 == 0 ? wraps_ : begins_) ? back_ : first_]);
        if (R % 2 != 0 && wraps_) {
            w[0] = begins_ ? w[0] >> 16 : stream(span[back_]) << 16 | (w[0] & 0xFFFFU);
        }
#pragma unroll
        for (int i = 1; i < kLoaded; ++i) {
            w[i] = stream(span[i == kLoaded - 1 ? final_ : first_ + i]);
        }
#pragma unroll
        for (int i = 0; i < kLoaded - 1; ++i) { bits[i] = __funnelshift_l(w[i + 1], w[i], turn_); }
    }

    // The window of step `step` of the nine in the low half.
    __device__ __forceinline__ static std::uint32_t window(const Bits& bits, int step) {
        const int from = R * (step + 1), word = from / 32, bit = from % 32;
        return bit <= 16 ? bits[word] >> (16 - bit)
                         : __funnelshift_r(bits[word + 1], bits[word], 48 - bit);
    }

    // The bits as the next step's come first.
    __device__ __forceinline__ static void advance(Bits& bits) {
#pragma unroll
        for (int i = 0; i < kLoaded - 1; ++i) {
            bits[i] = i == kLoaded - 2 ? bits[i] << R : __funnelshift_l(bits[i + 1], bits[i], R);
        }
    }

private:
    __device__ __forceinline__ static std::uint32_t stream(std::uint32_t word) {
        return __byte_perm(word, 0, 0x0123); // the first byte highest
    }

    int first_, turn_, back_, final_;
    bool wraps_, begins_;
};

// Lane `lane`'s part of a row in a tensor core product of 32 steps: the steps 4 m + lane % 4 for
// m < 8, of the 32 from step 32 it on. Those begin with word R it of the 9 R words of two
// trellises.
template <int R>
class Fragment {
public:
    // The row's bits from the 32 before the first of the 32 steps on, turned to the lane's first
    // one.
    using Bits = std::uint32_t[R + 1];

    __device__ __forceinline__ explicit Fragment(int lane) : turn_(lane % 4 * R) {}

    __device__ __forceinline__ void load(const std::uint32_t* span, int it, Bits& bits) const {
        const std::uint32_t* from = span + R * it;
        std::uint32_t w[R + 1];
        w[0] = it == 0 ? 0U : from[-1]; // begins() replaces it
        if constexpr (R % 4 == 0) {
#pragma unroll
            for (int i = 0; i < R; i += 4) {
                const uint4 v = *reinterpret_cast<const uint4*>(from + i);
                w[i + 1] = v.x, w[i + 2] = v.y, w[i + 3] = v.z, w[i + 4] = v.w;
            }
        } else if constexpr (R % 2 == 0) {
#pragma unroll
            for (int i = 0; i < R; i += 2) {
                const uint2 v = *reinterpret_cast<const uint2*>(from + i);
                w[i + 1] = v.x, w[i + 2] = v.y;
            }
        } else {
#pragma unroll
            for (int i = 0; i < R; ++i) { w[i + 1] = from[i]; }
        }
#pragma unroll
        for (int i = 0; i <= R; ++i) { w[i] = __byte_perm(w[i], 0, 0x0123); }
#pragma unroll
        for (int i = 0; i < R; ++i) { bits[i] = __funnelshift_l(w[i + 1], w[i], turn_); }
        bits[R] = w[R] << turn_;
    }

    // The window of step 4 m + lane % 4 in the low half.
    __device__ __forceinline__ static std::uint32_t window(const Bits& bits, int m) {
        const int from = 16 + R * (4 * m + 1), word = from / 32, bit = from % 32;
        return bit <= 16 ? bits[word] >> (16 - bit)
                         : __funnelshift_r(bits[word + 1], bits[word], 48 - bit);
    }

    // The window of a step among the first four of trellis `which` of the two: what it lacks is the
    // trellis's last halfword.
    __device__ __forceinline__ std::uint32_t begins(const std::uint32_t* span, int which,
                                                    std::uint32_t window) const {
        const int own = turn_ + R;
        if (own >= 16) { return window; }
        const auto* halves = reinterpret_cast<const std::uint8_t*>(span) + (which + 1) * 18 * R - 2;
        const std::uint32_t last = std::uint32_t(halves[0]) << 8 | halves[1];
        return (window & ((1U << own) - 1U)) | last << own;
    }

private:
    int turn_;
};

} // namespace ninfer::ops::tcq
