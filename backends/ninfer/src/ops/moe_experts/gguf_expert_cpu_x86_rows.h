#pragma once

// The vector rows of the GGUF CPU experts (gguf_expert_cpu.h) for each x86 translation unit that
// builds them: gguf_expert_cpu_avx2.cpp with AVX2's vpmaddubsw + vpmaddwd integer dots,
// gguf_expert_cpu_avx_vnni.cpp with AVX-VNNI's vpdpbusd and gguf_expert_cpu_avx512_vnni.cpp with
// AVX512-VNNI's (NINFER_GGUF_CPU_AVX_VNNI, NINFER_GGUF_CPU_AVX512_VNNI), on 256-bit vectors here;
// that last unit adds 512-bit rows for most formats. The dots are the same integers, so every unit
// gives the same bits. Everything here has internal linkage: each unit keeps its own code for its
// own instruction set.
//
// The scalar products' arithmetic (gguf_expert_cpu.cpp) eight slices at a time. Group g holds
// slices 8 g .. 8 g + 7, which are GPU lanes 8 (g mod 4) .. 8 (g mod 4) + 7: one vector of each
// token's four holds their partial sums, and groups g and g + 4 add to it in slice order.

#include "core/qtype.h"
#include "ops/moe_experts/gguf_cpu_tables.h"
#include "ops/moe_experts/gguf_expert_cpu.h"
#include "ops/moe_experts/gguf_trellis.h"

#include <immintrin.h>

#include <array>
#include <cstring>
#include <type_traits>

namespace ninfer::ops::gguf_cpu_detail {
namespace {

inline float half_at(const std::uint8_t* p) {
    std::uint16_t bits;
    std::memcpy(&bits, p, 2);
    // The vector F16C form: MSVC does not declare the scalar _cvtsh_ss.
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
}

// Unsigned codes times signed activations: eight int32 lanes, each the sum of four adjacent
// products. The codes are at most 128 and the activations at most 127 in magnitude (q8_1's
// round(v / (amax / 127))), so maddubs' int16 sums of two products never saturate and vpdpbusd's
// sums of four, taken directly in int32, are the same integers.
#if defined(NINFER_GGUF_CPU_AVX_VNNI)
inline __m256i dot_u8s8(__m256i codes, __m256i a) {
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), codes, a);
}
inline __m256i dot_add_u8s8(__m256i sums, __m256i codes, __m256i a) {
    return _mm256_dpbusd_avx_epi32(sums, codes, a);
}
#elif defined(NINFER_GGUF_CPU_AVX512_VNNI)
inline __m256i dot_u8s8(__m256i codes, __m256i a) {
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), codes, a);
}
inline __m256i dot_add_u8s8(__m256i sums, __m256i codes, __m256i a) {
    return _mm256_dpbusd_epi32(sums, codes, a);
}
#else
inline __m256i dot_u8s8(__m256i codes, __m256i a) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(codes, a), _mm256_set1_epi16(1));
}
// sums + dot_u8s8(codes, a).
inline __m256i dot_add_u8s8(__m256i sums, __m256i codes, __m256i a) {
    return _mm256_add_epi32(sums, dot_u8s8(codes, a));
}
#endif

inline std::uint32_t load32(const std::uint8_t* p) {
    std::uint32_t value;
    std::memcpy(&value, p, 4);
    return value;
}

// 32 bits, bit j for byte j, as 32 bytes of -1 (bit set) or 0: ggml's bit-selector expansion
// (each byte broadcast to eight lanes, masked by its bit, compared).
inline __m256i bit_bytes(std::uint32_t bits) {
    const __m256i spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2,
                                            2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i select = _mm256_set1_epi64x(0x8040201008040201LL);
    const __m256i set    = _mm256_and_si256(
        _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(bits)), spread), select);
    return _mm256_cmpeq_epi8(set, select);
}

// 32 sign bits, bit j for value j, as 32 bytes of -1 (bit set) or +1.
inline __m256i sign_bytes(std::uint32_t bits) {
    return _mm256_or_si256(bit_bytes(bits), _mm256_set1_epi8(1));
}

// The 32 bytes at `p` shifted right by `shift` bits each and masked by `mask`.
inline __m256i bits_of(const std::uint8_t* p, int shift, int mask) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm256_and_si256(_mm256_srl_epi16(v, _mm_cvtsi32_si128(shift)), _mm256_set1_epi8(char(mask)));
}

// ggml's 16 IQ4_NL values for 16 bytes of two 4-bit indices: the low nibbles are values 0..15,
// the high ones 16..31.
inline __m256i iq4_values(const std::uint8_t* q) {
    const __m128i table = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl));
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
    const __m128i nib   = _mm_set1_epi8(15);
    return _mm256_set_m128i(_mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(bytes, 4), nib)),
                            _mm_shuffle_epi8(table, _mm_and_si128(bytes, nib)));
}

// A group's eight slices: per slice magnitudes (unsigned) and signs (bytes whose sign is the
// weight's, never zero where the weight is not), so that its products are
// maddubs(magnitude, sign(a, sign)), and its factors (decode_slice's). A slice past the row's end
// has factors 0 and no codes. Signs and magnitudes from signed codes c: abs(c) and c (a zero weight
// zeroes its activation, adding nothing).
struct Group {
    __m256i magnitude[8], sign[8];
    __m256 factor[4];
};

// Eight unsigned 8-bit or 16-bit values at `p` as eight int32 lanes.
inline __m256i u8x8(const std::uint8_t* p) {
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
}
inline __m256i u16x8(const std::uint8_t* p) {
    return _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

// float(2 s + 1) of eight int32 lanes, exactly.
inline __m256 odd_floats(__m256i s) {
    return _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_slli_epi32(s, 1), _mm256_set1_epi32(1)));
}

// Lanes i < live set (all bits), the others clear.
inline __m256i live_mask(int live) {
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(live), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}

// Eight slices' binary16 multipliers as floats (_mm256_cvtph_ps converts each exactly, as half_at
// does): slice i's at `p + (i >> shift) * stride` for i < live, zero past it. Built in a register:
// eight narrow stores read back as one vector would stall the load.
inline __m256 halves_at(const std::uint8_t* p, std::size_t stride, int shift, int live) {
    const auto word = [&](int i) -> std::uint32_t {
        std::uint16_t bits;
        std::memcpy(&bits, p + std::size_t(i) * stride, 2);
        return bits;
    };
    if (live == 8) {
        // Two words to a lane: slices 2 j, 2 j + 1, or (shift 1) word j for both.
        if (shift == 1) {
            const __m128i four = _mm_setr_epi32(int(word(0) | word(1) << 16), int(word(2) | word(3) << 16), 0, 0);
            return _mm256_cvtph_ps(_mm_unpacklo_epi16(four, four));
        }
        return _mm256_cvtph_ps(_mm_setr_epi32(int(word(0) | word(1) << 16), int(word(2) | word(3) << 16),
                                              int(word(4) | word(5) << 16), int(word(6) | word(7) << 16)));
    }
    const auto h = [&](int i) -> short { return i < live ? static_cast<short>(word(i >> shift)) : short(0); };
    return _mm256_cvtph_ps(_mm_setr_epi16(h(0), h(1), h(2), h(3), h(4), h(5), h(6), h(7)));
}

// Eight 4-bit fields of the 32-bit word at `p`, lane i bits 4 i .. 4 i + 3.
inline __m256i nibbles8(const std::uint8_t* p) {
    return _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(load32(p))),
                                              _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)),
                            _mm256_set1_epi32(15));
}

// The second 32-bit word of each of eight 8-byte records from `p`.
inline __m256i odd_words(const std::uint8_t* p) {
    const __m256 a = _mm256_loadu_ps(reinterpret_cast<const float*>(p));
    const __m256 b = _mm256_loadu_ps(reinterpret_cast<const float*>(p + 32));
    // Records 0, 1, 4, 5 in the low half and 2, 3, 6, 7 in the high one; the permute orders them.
    const __m256 odd_lanes = _mm256_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1));
    return _mm256_permute4x64_epi64(_mm256_castps_si256(odd_lanes), _MM_SHUFFLE(3, 1, 2, 0));
}

// The integer dots of a group's eight slices for one token, lane i slice i's: its first 16 values
// and its last 16 (the halves of the formats with a factor each), or its whole dot.
struct Dots {
    __m256i first, second;
};

// The dots from each slice's eight int32 lanes of four products each (lanes 0..3: values 0..15).
// hadd sums adjacent lanes of two slices within each 128-bit half, so after two rounds the low half
// holds lanes 0..3 of four slices and the high half their lanes 4..7; the permutes put slices 0..7
// in order.
inline Dots halves8(const __m256i* u) {
    const __m256i h0123 =
        _mm256_hadd_epi32(_mm256_hadd_epi32(u[0], u[1]), _mm256_hadd_epi32(u[2], u[3]));
    const __m256i h4567 =
        _mm256_hadd_epi32(_mm256_hadd_epi32(u[4], u[5]), _mm256_hadd_epi32(u[6], u[7]));
    return {_mm256_permute2x128_si256(h0123, h4567, 0x20),
            _mm256_permute2x128_si256(h0123, h4567, 0x31)};
}

// The warp butterfly over a token's 32 lanes (four vectors of eight): lane l takes lane l + 16,
// then + 8, + 4, + 2, + 1.
inline float butterfly8(const __m256* lanes) {
    const __m256 c = _mm256_add_ps(_mm256_add_ps(lanes[0], lanes[2]), _mm256_add_ps(lanes[1], lanes[3]));
    const __m128 d = _mm_add_ps(_mm256_castps256_ps128(c), _mm256_extractf128_ps(c, 1));
    const __m128 e = _mm_add_ps(d, _mm_movehl_ps(d, d));
    return _mm_cvtss_f32(_mm_add_ss(e, _mm_shuffle_ps(e, e, 1)));
}

// Eight per-slice values from `from`: the live ones, zero for slices past the row's end (a
// group of a 640-value row holds four).
inline __m256 live_floats(const float* from, int live) {
    if (live == 8) { return _mm256_loadu_ps(from); }
    return _mm256_maskload_ps(from, live_mask(live));
}

inline __m256i live_ints(const std::int32_t* from, int live) {
    if (live == 8) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from)); }
    return _mm256_maskload_epi32(reinterpret_cast<const int*>(from), live_mask(live));
}

// The tokens whose sums one pass over the rows holds.
constexpr int kMaxTokens = 16;

// A slice's product from its dots (decode_slice's factors f0, f1 and the activation's scale a):
// Whole (f0 a) dot; Halves IQ2_XS's, IQ2_S's and IQ1_M's a fma(f0, dot0, f1 dot1); SixK Q6_K's
// a (f0 dot0 + f1 dot1); Minimum Q4_K's and Q5_K's (f0 a) dot - f1 s and Delta IQ1_S's
// f0 fma(a, dot, f1 s), s the activation's value sum; Minimums Q2_K's a v, v being Halves' inner
// term less f2 times the first half's code sum and f3 times the second's, each step fused.
enum class Form { Whole, Halves, SixK, Minimum, Delta, Minimums };

// Token t's products of group g's slices from their integer dots `d` (Dots for the halves'
// forms, else the whole dots) and the group's factors.
template <Form kForm, class D>
inline __m256 slice_products(const GgufCpuActivation& x, int t, int g, int live, const Group& group,
                             const D& d) {
    const __m256 a = live_floats(x.scales(t) + 8 * g, live);
    if constexpr (kForm == Form::Halves) {
        const __m256 inner = _mm256_fmadd_ps(group.factor[0], _mm256_cvtepi32_ps(d.first),
                                             _mm256_mul_ps(group.factor[1], _mm256_cvtepi32_ps(d.second)));
        return _mm256_mul_ps(a, inner);
    } else if constexpr (kForm == Form::Delta) {
        const __m256 sums = live_floats(x.value_sums(t) + 8 * g, live);
        return _mm256_mul_ps(group.factor[0], _mm256_fmadd_ps(a, _mm256_cvtepi32_ps(d),
                                                              _mm256_mul_ps(group.factor[1], sums)));
    } else if constexpr (kForm == Form::Minimums) {
        const __m256i first  = live_ints(x.first_sums(t) + 8 * g, live);
        const __m256i second = _mm256_sub_epi32(live_ints(x.sums(t) + 8 * g, live), first);
        __m256 v = _mm256_mul_ps(group.factor[1], _mm256_cvtepi32_ps(d.second));
        v        = _mm256_fmadd_ps(group.factor[0], _mm256_cvtepi32_ps(d.first), v);
        v        = _mm256_fnmadd_ps(group.factor[2], _mm256_cvtepi32_ps(first), v);
        v        = _mm256_fnmadd_ps(group.factor[3], _mm256_cvtepi32_ps(second), v);
        return _mm256_mul_ps(a, v);
    } else if constexpr (kForm == Form::SixK) {
        const __m256 low  = _mm256_mul_ps(group.factor[0], _mm256_cvtepi32_ps(d.first));
        const __m256 high = _mm256_mul_ps(group.factor[1], _mm256_cvtepi32_ps(d.second));
        return _mm256_mul_ps(a, _mm256_add_ps(low, high));
    } else {
        const __m256 product = _mm256_mul_ps(_mm256_mul_ps(group.factor[0], a), _mm256_cvtepi32_ps(d));
        if constexpr (kForm == Form::Minimum) {
            return _mm256_sub_ps(product,
                                 _mm256_mul_ps(group.factor[1], live_floats(x.value_sums(t) + 8 * g, live)));
        } else {
            return product;
        }
    }
}

// Every format's rows: `decode(row, g, live, group)` fills group g's slices (live of them) and
// `dot(t, g, live, group)` gives token t's integer dots of them (Dots for the halves' forms, else
// the whole dots). With one token, `single(row, g, live, group)` (if given) fills only the factors
// and returns that token's dots, decoding each slice as it goes.
template <Form kForm, class Decode, class Dot, class Single = std::nullptr_t>
void rows_in_lane_order(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin,
                        int row_end, float* y, std::size_t y_stride, const Decode& decode,
                        const Dot& dot, const Single& single = nullptr) {
    const int tokens = x.tokens();
    const int slices = w.k / 32;
    const int groups = (slices + 7) / 8;
    Group group;
    if constexpr (!std::is_same_v<Single, std::nullptr_t>) {
        if (tokens == 1) {
            for (int row = row_begin; row < row_end; ++row) {
                const std::uint8_t* r = w.data + std::size_t(row) * w.row_bytes;
                __m256 acc[4]         = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                                         _mm256_setzero_ps()};
                for (int g = 0; g < groups; ++g) {
                    const int live = slices - 8 * g < 8 ? slices - 8 * g : 8;
                    const auto d   = single(r, g, live, group);
                    acc[g & 3]     = _mm256_add_ps(acc[g & 3], slice_products<kForm>(x, 0, g, live, group, d));
                }
                y[row] = butterfly8(acc);
            }
            return;
        }
    }
    // Wider calls take kMaxTokens tokens at a time, each block over every row.
    __m256 acc[kMaxTokens][4];
    for (int first = 0; first < tokens; first += kMaxTokens) {
        const int count = tokens - first < kMaxTokens ? tokens - first : kMaxTokens;
        for (int row = row_begin; row < row_end; ++row) {
            const std::uint8_t* r = w.data + std::size_t(row) * w.row_bytes;
            for (int t = 0; t < count; ++t) {
                for (__m256& v : acc[t]) { v = _mm256_setzero_ps(); }
            }
            for (int g = 0; g < groups; ++g) {
                const int live = slices - 8 * g < 8 ? slices - 8 * g : 8;
                decode(r, g, live, group);
                for (int t = 0; t < count; ++t) {
                    const int token = first + t;
                    acc[t][g & 3]   = _mm256_add_ps(
                        acc[t][g & 3],
                        slice_products<kForm>(x, token, g, live, group, dot(token, g, live, group)));
                }
            }
            for (int t = 0; t < count; ++t) {
                y[std::size_t(first + t) * y_stride + row] = butterfly8(acc[t]);
            }
        }
    }
}

// IQ1_M's block multiplier: a nibble of each of its four scale words.
inline float iq1m_multiplier(const std::uint8_t* block) {
    std::uint16_t sc[4];
    std::memcpy(sc, block + 48, 8);
    const auto bits = std::uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0U) | ((sc[2] >> 4) & 0x0F00U) |
                                    (sc[3] & 0xF000U));
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
}

// An i-quant block's eight slices' factors, decode_slice's products in its order.
template <QType F>
inline void iq_factors(const std::uint8_t* block, Group& out) {
    const __m256 d = _mm256_set1_ps(F == QType::GGUF_IQ1_M ? iq1m_multiplier(block) : half_at(block));
    const auto times = [](__m256 a, __m256 b) { return _mm256_mul_ps(a, b); };
    const __m256 eighth = _mm256_set1_ps(0.125F);
    if constexpr (F == QType::GGUF_IQ1_S) {
        const __m256i qh = u16x8(block + 34);
        out.factor[0] = times(d, odd_floats(_mm256_and_si256(_mm256_srli_epi32(qh, 12), _mm256_set1_epi32(7))));
        // Bit 15 of qh as the sign bit picks -1.125.
        out.factor[1] = _mm256_blendv_ps(_mm256_set1_ps(-0.875F), _mm256_set1_ps(-1.125F),
                                         _mm256_castsi256_ps(_mm256_slli_epi32(qh, 16)));
    } else if constexpr (F == QType::GGUF_IQ1_M) {
        // Slice s's six bits at bit 6 (s mod 2) of scale word s / 2.
        const __m128i words = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(block + 48));
        const __m256i tmp   = _mm256_srlv_epi32(_mm256_cvtepu16_epi32(_mm_unpacklo_epi16(words, words)),
                                                _mm256_setr_epi32(0, 6, 0, 6, 0, 6, 0, 6));
        const __m256i seven = _mm256_set1_epi32(7);
        out.factor[0] = times(times(d, odd_floats(_mm256_and_si256(tmp, seven))), eighth);
        out.factor[1] = times(times(d, odd_floats(_mm256_and_si256(_mm256_srli_epi32(tmp, 3), seven))), eighth);
    } else if constexpr (F == QType::GGUF_IQ2_XXS) {
        out.factor[0] = times(times(d, odd_floats(_mm256_srli_epi32(odd_words(block + 2), 28))), eighth);
    } else if constexpr (F == QType::GGUF_IQ2_S || F == QType::GGUF_IQ2_XS) {
        const __m256i scale = u8x8(block + (F == QType::GGUF_IQ2_S ? 74 : 66));
        out.factor[0] = times(times(d, odd_floats(_mm256_and_si256(scale, _mm256_set1_epi32(15)))), eighth);
        out.factor[1] = times(times(d, odd_floats(_mm256_srli_epi32(scale, 4))), eighth);
    } else if constexpr (F == QType::GGUF_IQ3_XXS) {
        const __m256i aux = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 66));
        out.factor[0] = times(times(d, odd_floats(_mm256_srli_epi32(aux, 28))), _mm256_set1_ps(0.25F));
    } else if constexpr (F == QType::GGUF_IQ3_S) {
        out.factor[0] = times(d, odd_floats(nibbles8(block + 106)));
    } else {
        static_assert(F == QType::GGUF_IQ4_XS);
        std::uint16_t high;
        std::memcpy(&high, block + 2, 2);
        const __m256i top = _mm256_and_si256(
            _mm256_srlv_epi32(_mm256_set1_epi32(high), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
            _mm256_set1_epi32(3));
        const __m256i scale = _mm256_sub_epi32(_mm256_or_si256(nibbles8(block + 4), _mm256_slli_epi32(top, 4)),
                                               _mm256_set1_epi32(32));
        out.factor[0] = times(d, _mm256_cvtepi32_ps(scale));
    }
}

inline __m128i u8x4(const std::uint8_t* p) {
    return _mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(load32(p))));
}

// IQ1_M forms its grid indices in a register: a slice's two qh bytes hold a nibble a grid row,
// the index's top three bits and the row's offset (the other i-quants form theirs one at a time,
// which measured faster for them). The qh nibbles of slice `sub`, lane l the l-th row's.
inline __m128i iq1m_nibbles(const std::uint8_t* block, int sub) {
    std::uint16_t qh;
    std::memcpy(&qh, block + 32 + 2 * sub, 2);
    return _mm_srlv_epi32(_mm_set1_epi32(qh), _mm_setr_epi32(0, 4, 8, 12));
}
inline __m128i iq1m_index(const std::uint8_t* block, int sub, __m128i nibbles) {
    return _mm_or_si128(u8x4(block + 4 * sub), _mm_slli_epi32(_mm_and_si128(nibbles, _mm_set1_epi32(7)), 8));
}
// IQ1_M's codes from its grid rows: eight times each (at most 16: no bit leaves its byte) less 7,
// or 9 where the row's nibble has bit 3.
inline __m256i iq1m_values(__m256i rows, __m128i nibbles) {
    const __m256i nine = _mm256_cmpeq_epi64(_mm256_cvtepi32_epi64(_mm_and_si128(nibbles, _mm_set1_epi32(8))),
                                            _mm256_set1_epi64x(8));
    const __m256i offsets = _mm256_add_epi8(_mm256_set1_epi8(7), _mm256_and_si256(nine, _mm256_set1_epi8(2)));
    return _mm256_sub_epi8(_mm256_slli_epi16(_mm256_add_epi8(rows, _mm256_set1_epi8(1)), 3), offsets);
}
// IQ1_M's four grid rows by loads, row l at index lane l (stored, then read back as scalars).
inline __m256i load64_rows(const std::uint64_t* table, __m128i index) {
    alignas(16) std::int32_t at[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(at), index);
    return _mm256_setr_epi64x(static_cast<long long>(table[at[0]]), static_cast<long long>(table[at[1]]),
                              static_cast<long long>(table[at[2]]), static_cast<long long>(table[at[3]]));
}

// Slice `sub` of an i-quant block: its magnitudes and signs.
template <QType F>
inline void iq_slice(const std::uint8_t* block, int sub, __m256i& magnitude, __m256i& sign) {
    if constexpr (F == QType::GGUF_IQ1_S) {
        const std::uint8_t* qs = block + 2 + 4 * sub;
        std::uint16_t qh;
        std::memcpy(&qh, block + 34 + 2 * sub, 2);
        // Index l: qs[l] and bits 3 l .. 3 l + 2 of qh at bit 8; the codes 0..2 are the grid's
        // values plus one.
        magnitude = _mm256_add_epi8(
            _mm256_setr_epi64x(static_cast<long long>(iq1s_grid[qs[0] | ((unsigned(qh) << 8) & 0x700U)]),
                               static_cast<long long>(iq1s_grid[qs[1] | ((unsigned(qh) << 5) & 0x700U)]),
                               static_cast<long long>(iq1s_grid[qs[2] | ((unsigned(qh) << 2) & 0x700U)]),
                               static_cast<long long>(iq1s_grid[qs[3] | ((unsigned(qh) >> 1) & 0x700U)])),
            _mm256_set1_epi8(1));
    } else if constexpr (F == QType::GGUF_IQ1_M) {
        const __m128i nibbles = iq1m_nibbles(block, sub);
        const __m256i value   = iq1m_values(load64_rows(iq1s_grid, iq1m_index(block, sub, nibbles)), nibbles);
        magnitude             = _mm256_sign_epi8(value, value);
        sign                  = value; // never zero
    } else if constexpr (F == QType::GGUF_IQ2_XXS || F == QType::GGUF_IQ3_XXS) {
        const std::uint8_t* qs = block + 2 + 8 * sub;
        std::uint32_t aux;
        if constexpr (F == QType::GGUF_IQ2_XXS) {
            aux       = load32(block + 6 + 8 * sub);
            magnitude = _mm256_set_epi64x(
                static_cast<long long>(iq2xxs_grid[qs[3]]), static_cast<long long>(iq2xxs_grid[qs[2]]),
                static_cast<long long>(iq2xxs_grid[qs[1]]), static_cast<long long>(iq2xxs_grid[qs[0]]));
        } else {
            aux       = load32(block + 66 + 4 * sub);
            magnitude = _mm256_set_epi32(
                static_cast<int>(iq3xxs_grid[qs[7]]), static_cast<int>(iq3xxs_grid[qs[6]]),
                static_cast<int>(iq3xxs_grid[qs[5]]), static_cast<int>(iq3xxs_grid[qs[4]]),
                static_cast<int>(iq3xxs_grid[qs[3]]), static_cast<int>(iq3xxs_grid[qs[2]]),
                static_cast<int>(iq3xxs_grid[qs[1]]), static_cast<int>(iq3xxs_grid[qs[0]]));
        }
        const std::uint32_t bits = std::uint32_t(ksigns_iq2xs[aux & 127U]) |
                                   std::uint32_t(ksigns_iq2xs[(aux >> 7) & 127U]) << 8 |
                                   std::uint32_t(ksigns_iq2xs[(aux >> 14) & 127U]) << 16 |
                                   std::uint32_t(ksigns_iq2xs[(aux >> 21) & 127U]) << 24;
        sign = sign_bytes(bits);
    } else if constexpr (F == QType::GGUF_IQ2_S) {
        const std::uint8_t* qs = block + 2 + 4 * sub;
        const unsigned qh      = block[66 + sub];
        magnitude              = _mm256_setr_epi64x(static_cast<long long>(iq2s_grid[qs[0] | ((qh << 8) & 0x300U)]),
                                                    static_cast<long long>(iq2s_grid[qs[1] | ((qh << 6) & 0x300U)]),
                                                    static_cast<long long>(iq2s_grid[qs[2] | ((qh << 4) & 0x300U)]),
                                                    static_cast<long long>(iq2s_grid[qs[3] | ((qh << 2) & 0x300U)]));
        sign = sign_bytes(load32(block + 34 + 4 * sub));
    } else if constexpr (F == QType::GGUF_IQ2_XS) {
        // Four 16-bit words: a 9-bit grid index and a 7-bit sign index each.
        std::uint16_t q[4];
        std::memcpy(q, block + 2 + 8 * sub, 8);
        magnitude = _mm256_setr_epi64x(static_cast<long long>(iq2xs_grid[q[0] & 511U]),
                                       static_cast<long long>(iq2xs_grid[q[1] & 511U]),
                                       static_cast<long long>(iq2xs_grid[q[2] & 511U]),
                                       static_cast<long long>(iq2xs_grid[q[3] & 511U]));
        sign = sign_bytes(std::uint32_t(ksigns_iq2xs[q[0] >> 9]) |
                          std::uint32_t(ksigns_iq2xs[q[1] >> 9]) << 8 |
                          std::uint32_t(ksigns_iq2xs[q[2] >> 9]) << 16 |
                          std::uint32_t(ksigns_iq2xs[q[3] >> 9]) << 24);
    } else if constexpr (F == QType::GGUF_IQ3_S) {
        const std::uint8_t* qs = block + 2 + 8 * sub;
        const unsigned qh      = block[66 + sub];
        magnitude              = _mm256_setr_epi32(static_cast<int>(iq3s_grid[qs[0] | ((qh << 8) & 256U)]),
                                                   static_cast<int>(iq3s_grid[qs[1] | ((qh << 7) & 256U)]),
                                                   static_cast<int>(iq3s_grid[qs[2] | ((qh << 6) & 256U)]),
                                                   static_cast<int>(iq3s_grid[qs[3] | ((qh << 5) & 256U)]),
                                                   static_cast<int>(iq3s_grid[qs[4] | ((qh << 4) & 256U)]),
                                                   static_cast<int>(iq3s_grid[qs[5] | ((qh << 3) & 256U)]),
                                                   static_cast<int>(iq3s_grid[qs[6] | ((qh << 2) & 256U)]),
                                                   static_cast<int>(iq3s_grid[qs[7] | ((qh << 1) & 256U)]));
        sign = sign_bytes(load32(block + 74 + 4 * sub));
    } else {
        static_assert(F == QType::GGUF_IQ4_XS);
        const __m256i value = iq4_values(block + 8 + 16 * sub);
        magnitude           = _mm256_sign_epi8(value, value);
        sign                = value; // no IQ4_NL value is zero
    }
}

// An i-quant group is one 256-value block.
template <QType F>
inline void decode_iq(const std::uint8_t* block, Group& out) {
    iq_factors<F>(block, out);
    for (int sub = 0; sub < 8; ++sub) { iq_slice<F>(block, sub, out.magnitude[sub], out.sign[sub]); }
}

template <QType F>
void iq_rows(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
             float* y, std::size_t y_stride) {
    constexpr int bytes   = gguf_block_shape(F).bytes;
    constexpr bool halves = F == QType::GGUF_IQ2_S || F == QType::GGUF_IQ2_XS || F == QType::GGUF_IQ1_M;
    constexpr bool delta  = F == QType::GGUF_IQ1_S; // unsigned codes
    const auto dots = [](const __m256i* u) {
        const Dots d = halves8(u);
        if constexpr (halves) {
            return d;
        } else {
            return _mm256_add_epi32(d.first, d.second);
        }
    };
    const auto decode = [](const std::uint8_t* row, int g, int, Group& group) {
        decode_iq<F>(row + std::size_t(g) * bytes, group);
    };
    const auto dot = [&x, &dots](int t, int g, int, const Group& group) {
        const std::int8_t* a = x.codes(t) + g * 256;
        __m256i u[8];
        for (int i = 0; i < 8; ++i) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32 * i));
            u[i] = dot_u8s8(group.magnitude[i], delta ? v : _mm256_sign_epi8(v, group.sign[i]));
        }
        return dots(u);
    };
    // One token: each slice's products as it is decoded, with no group kept for other tokens.
    [[maybe_unused]] const auto single = [&x, &dots](const std::uint8_t* row, int g, int,
                                                     Group& group) {
        const std::uint8_t* block = row + std::size_t(g) * bytes;
        iq_factors<F>(block, group);
        const std::int8_t* a = x.codes(0) + g * 256;
        __m256i u[8];
        for (int i = 0; i < 8; ++i) {
            __m256i magnitude, sign;
            iq_slice<F>(block, i, magnitude, sign);
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32 * i));
            u[i] = dot_u8s8(magnitude, delta ? v : _mm256_sign_epi8(v, sign));
        }
        return dots(u);
    };
    constexpr Form form = halves ? Form::Halves : delta ? Form::Delta : Form::Whole;
    if constexpr (F == QType::GGUF_IQ1_S || F == QType::GGUF_IQ1_M) {
        // IQ1's one-token rows decode each group whole before its products, as wider calls do:
        // on an EPYC 7K62 its slice-by-slice products were 3-4% slower.
        rows_in_lane_order<form>(w, x, row_begin, row_end, y, y_stride, decode, dot);
    } else {
        rows_in_lane_order<form>(w, x, row_begin, row_end, y, y_stride, decode, dot, single);
    }
}

// Q2_0: a 64-value block is two slices, so a group is four blocks. Its 16 code bytes hold values
// 4 i + L at bits 2 L of byte i; the activations' lane order stores value 4 i + L at position
// 16 L + i, so the codes of L = 0, 1 (and 2, 3) pair with the block's first (second) 32 positions.
// Of a block's int32 lanes, 0, 1, 4 and 5 then belong to its first slice and 2, 3, 6 and 7 to its
// second, which hadd pairs up as halves8 does. Codes c stand for c - 1: each slice's sum of
// activation codes comes off its dot.
void q2_rows(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
             float* y, std::size_t y_stride) {
    const auto decode = [](const std::uint8_t* row, int g, int live, Group& group) {
        const __m128i three = _mm_set1_epi8(3);
        group.factor[0]     = halves_at(row + std::size_t(4 * g) * 18, 18, 1, live);
        for (int b = 0; 2 * b < live; ++b) {
            const __m128i q =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + std::size_t(4 * g + b) * 18 + 2));
            group.magnitude[2 * b] =
                _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q, 2), three), _mm_and_si128(q, three));
            group.magnitude[2 * b + 1] = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q, 6), three),
                                                          _mm_and_si128(_mm_srli_epi16(q, 4), three));
        }
    };
    const auto dot = [&x](int t, int g, int live, const Group& group) {
        __m256i v[4];
        for (int b = 0; b < 4; ++b) {
            if (2 * b >= live) {
                v[b] = _mm256_setzero_si256();
                continue;
            }
            const std::int8_t* a = x.codes(t) + (4 * g + b) * 64;
            v[b] = dot_add_u8s8(
                dot_u8s8(group.magnitude[2 * b], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a))),
                group.magnitude[2 * b + 1], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32)));
        }
        const __m256i h01 = _mm256_hadd_epi32(v[0], v[1]), h23 = _mm256_hadd_epi32(v[2], v[3]);
        const __m256i dots = _mm256_add_epi32(_mm256_permute2x128_si256(h01, h23, 0x20),
                                              _mm256_permute2x128_si256(h01, h23, 0x31));
        return _mm256_sub_epi32(dots, live_ints(x.sums(t) + 8 * g, live));
    };
    rows_in_lane_order<Form::Whole>(w, x, row_begin, row_end, y, y_stride, decode, dot);
}

// The codes of a 32-value block: Q8_0's bytes, IQ4_NL's values, Q4_0's nibbles less 8, Q5_0's five
// bits less 16, or Q4_1's and Q5_1's unsigned codes (decode_slice's).
template <QType F>
inline __m256i block32_codes(const std::uint8_t* block) {
    if constexpr (F == QType::GGUF_IQ4_NL) {
        return iq4_values(block + 2);
    } else if constexpr (F == QType::GGUF_Q8_0) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 2));
    } else {
        constexpr bool offset = F == QType::GGUF_Q4_1 || F == QType::GGUF_Q5_1; // d and m
        constexpr bool five   = F == QType::GGUF_Q5_0 || F == QType::GGUF_Q5_1;
        const std::uint8_t* q = block + (offset ? 4 : 2) + (five ? 4 : 0);
        const __m128i bytes   = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q));
        const __m128i nib     = _mm_set1_epi8(15);
        __m256i codes = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(bytes, 4), nib), _mm_and_si128(bytes, nib));
        if constexpr (five) {
            codes = _mm256_or_si256(codes, _mm256_and_si256(bit_bytes(load32(q - 4)), _mm256_set1_epi8(16)));
        }
        if constexpr (offset) {
            return codes;
        } else {
            return _mm256_sub_epi8(codes, _mm256_set1_epi8(five ? 16 : 8));
        }
    }
}

// Q8_0, IQ4_NL, Q4_0, Q5_0, Q4_1 and Q5_1: a slice is a block. The last two hold unsigned codes and
// an offset, taken as the K-quants' minimum with the opposite sign.
template <QType F>
void block32_rows(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
                  float* y, std::size_t y_stride) {
    constexpr int bytes   = gguf_block_shape(F).bytes;
    constexpr bool offset = F == QType::GGUF_Q4_1 || F == QType::GGUF_Q5_1;
    const auto decode     = [](const std::uint8_t* row, int g, int live, Group& group) {
        group.factor[0] = halves_at(row + std::size_t(8 * g) * bytes, bytes, 0, live);
        if constexpr (offset) {
            group.factor[1] = _mm256_xor_ps(halves_at(row + std::size_t(8 * g) * bytes + 2, bytes, 0, live),
                                            _mm256_set1_ps(-0.0F));
        }
        for (int i = 0; i < 8; ++i) {
            if (i >= live) {
                group.magnitude[i] = group.sign[i] = _mm256_setzero_si256();
                continue;
            }
            const __m256i codes = block32_codes<F>(row + std::size_t(8 * g + i) * bytes);
            group.magnitude[i]  = offset ? codes : _mm256_sign_epi8(codes, codes);
            group.sign[i]       = codes;
        }
    };
    const auto dot = [&x](int t, int g, int live, const Group& group) {
        const std::int8_t* a = x.codes(t) + g * 256;
        __m256i u[8];
        for (int i = 0; i < 8; ++i) {
            // A slice past the row's end has no codes and reads no activation.
            const __m256i v = i < live ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32 * i))
                                       : _mm256_setzero_si256();
            u[i] = dot_u8s8(group.magnitude[i], offset ? v : _mm256_sign_epi8(v, group.sign[i]));
        }
        const Dots d = halves8(u);
        return _mm256_add_epi32(d.first, d.second);
    };
    rows_in_lane_order<offset ? Form::Minimum : Form::Whole>(w, x, row_begin, row_end, y, y_stride,
                                                             decode, dot);
}

// Q1_0: a 128-value block is four slices of 32 bits each, so a group is two blocks and a row may end
// after the first. A slice's products are its activations, negated where the bit is clear.
inline void q1_rows(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
                    float* y, std::size_t y_stride) {
    const auto decode = [](const std::uint8_t* row, int g, int live, Group& group) {
        const std::uint8_t* block = row + std::size_t(2 * g) * 18;
        const __m128 first        = _mm_set1_ps(half_at(block));
        const __m128 second       = live > 4 ? _mm_set1_ps(half_at(block + 18)) : _mm_setzero_ps();
        group.factor[0]           = _mm256_set_m128(second, first);
        for (int i = 0; i < 8; ++i) {
            // -1 where the bit is clear, +1 where it is set; nothing past the row's end.
            group.sign[i] = i < live ? sign_bytes(~load32(block + (i / 4) * 18 + 2 + 4 * (i % 4)))
                                     : _mm256_setzero_si256();
        }
    };
    const auto dot = [&x](int t, int g, int live, const Group& group) {
        const std::int8_t* a = x.codes(t) + g * 256;
        const __m256i one    = _mm256_set1_epi8(1);
        __m256i u[8];
        for (int i = 0; i < 8; ++i) {
            u[i] = i < live ? dot_u8s8(one, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                                                                a + 32 * i)),
                                                            group.sign[i]))
                            : _mm256_setzero_si256();
        }
        const Dots d = halves8(u);
        return _mm256_add_epi32(d.first, d.second);
    };
    rows_in_lane_order<Form::Whole>(w, x, row_begin, row_end, y, y_stride, decode, dot);
}

// Agention's trellis types: a 128-value block is four slices of 16 value pairs, so a group is two
// blocks and a row may end after the first. Eight steps' states come out of 16 stream bytes at once:
// 8 * bits stream bits are whole bytes, so the steps' offsets repeat every eight.
template <QType F>
struct TrellisSlices {
    static constexpr TrellisShape kShape = trellis_shape(F);
    static constexpr int kStream         = gguf_block_shape(F).bytes - 2;
    static constexpr bool kBytes         = F == QType::GGUF_TQ2_T;

    // Step j's state in lane j: the bytes that hold it, then the shift to its first bit.
    static __m256i states(const std::uint8_t* from) {
        alignas(32) static constexpr auto bytes = [] {
            std::array<std::uint8_t, 32> out{};
            for (int j = 0; j < 8; ++j) {
                const int first = kBytes ? j : (7 - j) * kShape.bits / 8;
                for (int b = 0; b < 4; ++b) {
                    out[std::size_t(4 * j + b)] =
                        kBytes ? std::uint8_t(b == 0 ? j + 1 : b == 1 ? j : 0x80) : std::uint8_t(first + b);
                }
            }
            return out;
        }();
        alignas(32) static constexpr auto shifts = [] {
            std::array<std::int32_t, 8> out{};
            for (int j = 0; j < 8; ++j) { out[std::size_t(j)] = kBytes ? 0 : (7 - j) * kShape.bits % 8; }
            return out;
        }();
        const __m256i window =
            _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(from)));
        return _mm256_and_si256(
            _mm256_srlv_epi32(_mm256_shuffle_epi8(window, _mm256_load_si256(reinterpret_cast<const __m256i*>(bytes.data()))),
                              _mm256_load_si256(reinterpret_cast<const __m256i*>(shifts.data()))),
            _mm256_set1_epi32(0x7FFF));
    }

    // The codebook's point of each lane's index, zero-extended.
    static __m256i points(__m256i index) {
        // Two bytes past the last point, which a gather of 32-bit words reads.
        static const auto lut = [] {
            std::array<std::uint16_t, TQ_LUT_POINTS + 1> out{};
            for (std::size_t i = 0; i < TQ_LUT_POINTS; ++i) { out[i] = tq_lut_i8[i]; }
            return out;
        }();
        return _mm256_and_si256(_mm256_i32gather_epi32(reinterpret_cast<const int*>(lut.data()), index, 2),
                                _mm256_set1_epi32(0xFFFF));
    }

    // The four slices' codes of a block.
    static void decode(const std::uint8_t* block, __m256i* codes) {
        std::uint8_t stream[1 + kStream + 16];
        stream[0] = block[2 + kStream - 1];
        std::memcpy(stream + 1, block + 2, kStream);
        std::memcpy(stream + 1 + kStream, block + 2, 16);
        const __m256i hash = _mm256_set1_epi32(static_cast<int>(kTrellisHash));
        constexpr int chunks = 8 / kShape.pairs; // of eight steps
        const auto hashed    = [&](int chunk) {
            const std::uint8_t* from =
                kBytes ? stream + 8 * chunk : stream + 1 + (chunks - 1 - chunk) * kShape.bits;
            return _mm256_mullo_epi32(states(from), hash);
        };
        for (int slice = 0; slice < 4; ++slice) {
            if constexpr (kShape.pairs == 2) {
                const __m256i x = hashed(slice);
                codes[slice]    = _mm256_or_si256(
                    points(_mm256_srli_epi32(x, 21)),
                    _mm256_slli_epi32(points(_mm256_and_si256(_mm256_srli_epi32(x, 10), _mm256_set1_epi32(2047))), 16));
            } else {
                const __m256i low  = points(_mm256_srli_epi32(hashed(2 * slice), 21));
                const __m256i high = points(_mm256_srli_epi32(hashed(2 * slice + 1), 21));
                codes[slice]       = _mm256_permute4x64_epi64(_mm256_packus_epi32(low, high), 0xD8);
            }
        }
    }
};

template <QType F>
void trellis_rows(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
                  float* y, std::size_t y_stride) {
    constexpr int bytes = gguf_block_shape(F).bytes;
    const auto decode   = [](const std::uint8_t* row, int g, int live, Group& group) {
        const std::uint8_t* block = row + std::size_t(2 * g) * bytes;
        const __m128 first        = _mm_set1_ps(half_at(block) * TQ_LUT_I8_SCALE);
        const __m128 second = live > 4 ? _mm_set1_ps(half_at(block + bytes) * TQ_LUT_I8_SCALE) : _mm_setzero_ps();
        group.factor[0]     = _mm256_set_m128(second, first);
        TrellisSlices<F>::decode(block, group.sign);
        if (live > 4) {
            TrellisSlices<F>::decode(block + bytes, group.sign + 4);
        } else {
            for (int i = 4; i < 8; ++i) { group.sign[i] = _mm256_setzero_si256(); }
        }
        for (int i = 0; i < 8; ++i) { group.magnitude[i] = _mm256_sign_epi8(group.sign[i], group.sign[i]); }
    };
    const auto dot = [&x](int t, int g, int live, const Group& group) {
        const std::int8_t* a = x.codes(t) + g * 256;
        __m256i u[8];
        for (int i = 0; i < 8; ++i) {
            // A slice past the row's end reads no activation.
            const __m256i v = i < live ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32 * i))
                                       : _mm256_setzero_si256();
            u[i] = dot_u8s8(group.magnitude[i], _mm256_sign_epi8(v, group.sign[i]));
        }
        const Dots d = halves8(u);
        return _mm256_add_epi32(d.first, d.second);
    };
    rows_in_lane_order<Form::Whole>(w, x, row_begin, row_end, y, y_stride, decode, dot);
}

// TernaryNet's blocks. A group's activation codes stand in dword order (CodeOrder::SliceDwords): vector i
// holds values 4 i .. 4 i + 3 of the eight slices, so a lane of the eight products' sum is a slice's
// dot. The codes are the stored digits, 0 .. 2 or 0 .. 4: each slice's sum of activation codes comes
// off its dot once or twice. A P5_1 row may end after a group's first block.

// T3_2: the two groups of 128 values from `group` on. Digit n of a byte x is the whole part of
// 3 x_n / 256 with x_n = 3^n x mod 256. x + 128 keeps its 128 under the factor 3, so signed compares
// with 86 and 171 give every digit.
inline void ternary_codes_t3_2(const std::uint8_t* block, int group, __m256i* codes) {
    const auto digit = [](__m256i x) {
        return _mm256_abs_epi8(_mm256_add_epi8(_mm256_cmpgt_epi8(x, _mm256_set1_epi8(-43)),
                                               _mm256_cmpgt_epi8(x, _mm256_set1_epi8(42))));
    };
    const auto triple  = [](__m256i x) { return _mm256_add_epi8(x, _mm256_add_epi8(x, x)); };
    const __m256i bias = _mm256_set1_epi8(-128);
    const std::uint8_t* qs = block + 12 + 24 * group;
    const auto at = [](const std::uint8_t* p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); };
    // Five digits of 16 bytes a group, four bytes a slice.
    __m256i x = _mm256_xor_si256(_mm256_set_m128i(at(qs + 24), at(qs)), bias);
    for (int n = 0; n < 5; ++n) {
        codes[n] = digit(x);
        x        = triple(x);
    }
    // Eight bytes a group, two a slice, then the two that hold four digits of two slices each.
    const auto rest = [&](int g) {
        std::uint16_t last;
        std::memcpy(&last, block + 4 + 2 * (group + g), 2);
        return _mm_insert_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24 * g + 16)), last, 4);
    };
    __m256i t[5];
    x = _mm256_xor_si256(_mm256_set_m128i(rest(1), rest(0)), bias);
    for (__m256i& d : t) {
        d = digit(x);
        x = triple(x);
    }
    const __m256i t01 = _mm256_unpacklo_epi8(t[0], t[1]), t23 = _mm256_unpacklo_epi8(t[2], t[3]);
    const __m256 low  = _mm256_castsi256_ps(_mm256_unpacklo_epi16(t01, t23)); // slices 0, 0, 1, 1
    const __m256 high = _mm256_castsi256_ps(_mm256_unpackhi_epi16(t01, t23)); // slices 2, 2, 3, 3
    codes[5] = _mm256_castps_si256(_mm256_shuffle_ps(low, high, _MM_SHUFFLE(2, 0, 2, 0)));
    codes[6] = _mm256_castps_si256(_mm256_shuffle_ps(low, high, _MM_SHUFFLE(3, 1, 3, 1)));
    codes[7] = _mm256_unpacklo_epi16(
        t[4], _mm256_unpacklo_epi16(_mm256_unpackhi_epi8(t[0], t[1]), _mm256_unpackhi_epi8(t[2], t[3])));
}

// P5_1: two blocks of 128 values. Digit n of a fraction f of 256 is the whole part of 5 f_n / 256
// with f_n = 5^n f mod 256. Every f is even: h = f / 2 < 128 has 5 f / 256 = (h + h / 4) / 32.
inline void ternary_codes_p5_1(const std::uint8_t* blocks, __m256i* codes) {
    const auto digits = [](__m256i h, int count, __m256i* out) {
        for (int n = 0; n < count; ++n) {
            const __m256i q = _mm256_add_epi8(
                h, _mm256_and_si256(_mm256_srli_epi16(h, 2), _mm256_set1_epi8(0x1F)));
            out[n]          = _mm256_and_si256(_mm256_srli_epi16(q, 5), _mm256_set1_epi8(7));
            const __m256i h2 = _mm256_add_epi8(h, h);
            h = _mm256_and_si256(_mm256_add_epi8(h, _mm256_add_epi8(h2, h2)), _mm256_set1_epi8(0x7F));
        }
    };
    const auto pair = [&](int offset) {
        return _mm256_castsi256_ps(_mm256_set_m128i(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks + 40 + offset)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks + offset))));
    };
    const __m256 a = pair(0), b = pair(16);
    const __m256i first  = _mm256_castps_si256(_mm256_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0)));
    const __m256i second = _mm256_castps_si256(_mm256_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1)));
    const __m256i half   = _mm256_set1_epi8(0x7F);
    digits(_mm256_and_si256(_mm256_srli_epi16(first, 1), half), 3, codes);
    digits(_mm256_and_si256(_mm256_srli_epi16(second, 1), half), 3, codes + 3);
    // The last eight values of a slice: both bytes' lowest bits and three of the block's 48 high bits
    // (field m at bit 3 m), here at bits 4 .. 6 of a byte.
    const auto fields = [&](const std::uint8_t* high) {
        const __m256i bytes = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 2, 3, 2, 3, // m = 0 .. 7
                                               3, 4, 3, 4, 3, 4, 4, 5, 4, 5, 4, 5, 5, 6, 5, 6);
        const __m256i shift = _mm256_setr_epi16(1 << 12, 1 << 9, 1 << 6, 1 << 11, 1 << 8, 1 << 5, 1 << 10, 1 << 7,
                                                1 << 12, 1 << 9, 1 << 6, 1 << 11, 1 << 8, 1 << 5, 1 << 10, 1 << 7);
        const __m256i all = _mm256_broadcastsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(high)));
        return _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(all, bytes), shift), 8);
    };
    const __m256i three = _mm256_permute4x64_epi64(
        _mm256_packus_epi16(fields(blocks + 32), fields(blocks + 72)), 0xD8);
    const __m256i one = _mm256_set1_epi8(1);
    __m256i h = _mm256_and_si256(three, _mm256_set1_epi8(0x70));
    h = _mm256_or_si256(h, _mm256_slli_epi16(_mm256_and_si256(first, one), 2));
    h = _mm256_or_si256(h, _mm256_slli_epi16(_mm256_and_si256(second, one), 3));
    digits(h, 2, codes + 6);
}

template <QType F>
void ternary_rows(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
                  float* y, std::size_t y_stride) {
    constexpr bool three = F == QType::GGUF_T3_2;
    const auto decode    = [](const std::uint8_t* row, int g, int live, Group& group) {
        float first, second;
        if constexpr (three) {
            const std::uint8_t* block = row + std::size_t(g / 2) * 108;
            first                     = t3_2_grid[block[2 * (g % 2)]];
            second                    = t3_2_grid[block[2 * (g % 2) + 1]];
            ternary_codes_t3_2(block, 2 * (g % 2), group.magnitude);
        } else {
            const std::uint8_t* blocks = row + std::size_t(g) * 80;
            std::uint8_t last[80]{};
            if (live == 4) {
                std::memcpy(last, blocks, 40);
                blocks = last;
            }
            first                      = half_at(blocks + 38);
            second                     = half_at(blocks + 78);
            ternary_codes_p5_1(blocks, group.magnitude);
        }
        group.factor[0] = _mm256_set_m128(_mm_set1_ps(second), _mm_set1_ps(first));
    };
    const auto dot = [&x](int t, int g, int live, const Group& group) {
        const std::int8_t* a = x.codes(t) + g * 256;
        const auto at        = [a](int i) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32 * i)); };
#if defined(NINFER_GGUF_CPU_AVX_VNNI) || defined(NINFER_GGUF_CPU_AVX512_VNNI)
        __m256i dots = dot_u8s8(group.magnitude[0], at(0));
        for (int i = 1; i < 8; ++i) { dots = dot_add_u8s8(dots, group.magnitude[i], at(i)); }
#else
        // Sixteen products of at most 4 x 127 a lane fit in 16 bits.
        __m256i words = _mm256_maddubs_epi16(group.magnitude[0], at(0));
        for (int i = 1; i < 8; ++i) { words = _mm256_add_epi16(words, _mm256_maddubs_epi16(group.magnitude[i], at(i))); }
        const __m256i dots = _mm256_madd_epi16(words, _mm256_set1_epi16(1));
#endif
        const __m256i sums = live_ints(x.sums(t) + 8 * g, live);
        return _mm256_sub_epi32(dots, three ? sums : _mm256_slli_epi32(sums, 1));
    };
    rows_in_lane_order<Form::Whole>(w, x, row_begin, row_end, y, y_stride, decode, dot);
}

// A slice's two factors from its signed byte pair, d times each, for eight slices.
inline void pair_factors(__m256 d, __m128i pairs, __m256* factor) {
    factor[0] = _mm256_mul_ps(
        d, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_srai_epi16(_mm_slli_epi16(pairs, 8), 8))));
    factor[1] =
        _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_srai_epi16(pairs, 8))));
}

// Q4_K, Q5_K and Q6_K: a group is one 256-value block, decoded as decode_slice does. The K-quants
// with a minimum store unsigned codes (no signs); Q6_K's are signed, with a factor per half.
template <QType F>
void k_rows(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
            float* y, std::size_t y_stride) {
    constexpr int bytes = gguf_block_shape(F).bytes;
    constexpr bool six  = F == QType::GGUF_Q6_K;
    const auto decode   = [](const std::uint8_t* row, int g, int, Group& group) {
        const std::uint8_t* block = row + std::size_t(g) * bytes;
        if constexpr (six) {
            // Slice s's two signed scales are bytes 2 s and 2 s + 1 of the 16 at 192.
            const __m256 d       = _mm256_set1_ps(half_at(block + 208));
            const __m128i scales = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 192));
            pair_factors(d, scales, group.factor);
            for (int sub = 0; sub < 8; ++sub) {
                const int h = sub / 4, q = sub % 4;
                const __m256i low   = bits_of(block + 64 * h + 32 * (q & 1), 4 * (q >> 1), 15);
                const __m256i high  = bits_of(block + 128 + 32 * h, 2 * q, 3);
                const __m256i codes = _mm256_sub_epi8(
                    _mm256_or_si256(low, _mm256_slli_epi16(high, 4)), _mm256_set1_epi8(32));
                group.magnitude[sub] = _mm256_sign_epi8(codes, codes);
                group.sign[sub]      = codes;
            }
        } else {
            constexpr bool five = F == QType::GGUF_Q5_K;
            // The twelve bytes at 4 as eight 6-bit scales and eight 6-bit minimums (ggml's utmp):
            // slices 0..3 keep the low six bits of bytes 0..3 (scales) and 4..7 (minimums); slices
            // 4..7 take the low (scales) or high (minimums) nibble of bytes 8..11 and the top two
            // bits of bytes 0..3 (scales) or 4..7 (minimums).
            const std::uint32_t u0 = load32(block + 4), u1 = load32(block + 8), u2 = load32(block + 12);
            const std::uint32_t low6 = 0x3F3F3F3FU, nib = 0x0F0F0F0FU, top2 = 0x03030303U;
            const std::uint32_t sc_lo = u0 & low6, sc_hi = (u2 & nib) | (((u0 >> 6) & top2) << 4);
            const std::uint32_t m_lo = u1 & low6, m_hi = ((u2 >> 4) & nib) | (((u1 >> 6) & top2) << 4);
            const auto widen = [](std::uint32_t lo, std::uint32_t hi) {
                return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                    _mm_set_epi32(0, 0, static_cast<int>(hi), static_cast<int>(lo))));
            };
            group.factor[0] = _mm256_mul_ps(_mm256_set1_ps(half_at(block)), widen(sc_lo, sc_hi));
            group.factor[1] = _mm256_mul_ps(_mm256_set1_ps(half_at(block + 2)), widen(m_lo, m_hi));
            for (int sub = 0; sub < 8; ++sub) {
                __m256i codes = bits_of(block + (five ? 48 : 16) + 32 * (sub / 2), 4 * (sub & 1), 15);
                if constexpr (five) {
                    codes = _mm256_or_si256(codes, _mm256_slli_epi16(bits_of(block + 16, sub, 1), 4));
                }
                group.magnitude[sub] = codes;
            }
        }
    };
    const auto dot = [&x](int t, int g, int, const Group& group) {
        const std::int8_t* a = x.codes(t) + g * 256;
        __m256i u[8];
        for (int i = 0; i < 8; ++i) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32 * i));
            u[i] = dot_u8s8(group.magnitude[i], six ? _mm256_sign_epi8(v, group.sign[i]) : v);
        }
        const Dots d = halves8(u);
        if constexpr (six) {
            return d;
        } else {
            return _mm256_add_epi32(d.first, d.second);
        }
    };
    rows_in_lane_order<six ? Form::SixK : Form::Minimum>(w, x, row_begin, row_end, y, y_stride,
                                                         decode, dot);
}

// Q2_K: a group is one 256-value block, decoded as decode_slice does: slice u's scale bytes are
// 2 u and 2 u + 1 (a 4-bit scale and a 4-bit minimum each), its unsigned codes bits 2 (u mod 4) of
// the 32 bytes at 16 + 32 (u / 4).
void q2k_rows(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
              float* y, std::size_t y_stride) {
    const auto factors = [](const std::uint8_t* block, Group& group) {
        const __m256 d    = _mm256_set1_ps(half_at(block + 80));
        const __m256 dmin = _mm256_set1_ps(half_at(block + 82));
        const __m256i pairs = u16x8(block);
        const __m256i nib   = _mm256_set1_epi32(15);
        const auto times    = [&nib](__m256 by, __m256i v) {
            return _mm256_mul_ps(by, _mm256_cvtepi32_ps(_mm256_and_si256(v, nib)));
        };
        group.factor[0] = times(d, pairs);
        group.factor[2] = times(dmin, _mm256_srli_epi32(pairs, 4));
        group.factor[1] = times(d, _mm256_srli_epi32(pairs, 8));
        group.factor[3] = times(dmin, _mm256_srli_epi32(pairs, 12));
    };
    const auto codes = [](const std::uint8_t* block, int sub) {
        return bits_of(block + 16 + 32 * (sub / 4), 2 * (sub % 4), 3);
    };
    const auto decode = [&](const std::uint8_t* row, int g, int, Group& group) {
        const std::uint8_t* block = row + std::size_t(g) * 84;
        factors(block, group);
        for (int sub = 0; sub < 8; ++sub) { group.magnitude[sub] = codes(block, sub); }
    };
    const auto dot = [&x](int t, int g, int, const Group& group) {
        const std::int8_t* a = x.codes(t) + g * 256;
        __m256i u[8];
        for (int i = 0; i < 8; ++i) {
            u[i] = dot_u8s8(group.magnitude[i],
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32 * i)));
        }
        return halves8(u);
    };
    const auto single = [&](const std::uint8_t* row, int g, int, Group& group) {
        const std::uint8_t* block = row + std::size_t(g) * 84;
        factors(block, group);
        const std::int8_t* a = x.codes(0) + g * 256;
        __m256i u[8];
        for (int i = 0; i < 8; ++i) {
            u[i] = dot_u8s8(codes(block, i),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32 * i)));
        }
        return halves8(u);
    };
    rows_in_lane_order<Form::Minimums>(w, x, row_begin, row_end, y, y_stride, decode, dot, single);
}

// Q3_K's sixteen scales, two a slice: scale k is nibble k / 8 of byte 96 + k mod 8 and, above it,
// bits 2 (k / 4) of byte 104 + k mod 4, less 32.
inline __m128i q3k_scales(const std::uint8_t* block) {
    const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(block + 96));
    const __m128i nib   = _mm_set1_epi8(15);
    const __m128i low =
        _mm_unpacklo_epi64(_mm_and_si128(bytes, nib), _mm_and_si128(_mm_srli_epi16(bytes, 4), nib));
    const __m128i top =
        _mm_and_si128(_mm_srlv_epi32(_mm_set1_epi32(static_cast<int>(load32(block + 104))),
                                     _mm_setr_epi32(0, 2, 4, 6)),
                      _mm_set1_epi8(3));
    return _mm_sub_epi8(_mm_or_si128(low, _mm_slli_epi16(top, 4)), _mm_set1_epi8(32));
}

// Q3_K: a group is one 256-value block, decoded as decode_slice does. Slice u = 4 h + j takes
// bits 2 j of the 32 bytes at 32 + 32 h and bit 4 h + j of the 32 bytes at 0, value
// low + 4 high - 4, and its two halves' 6-bit scales less 32 times d.
void q3k_rows(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
              float* y, std::size_t y_stride) {
    const auto decode = [](const std::uint8_t* row, int g, int, Group& group) {
        const std::uint8_t* block = row + std::size_t(g) * 110;
        pair_factors(_mm256_set1_ps(half_at(block + 108)), q3k_scales(block), group.factor);
        for (int sub = 0; sub < 8; ++sub) {
            const int h = sub / 4, j = sub % 4;
            const __m256i low   = bits_of(block + 32 + 32 * h, 2 * j, 3);
            const __m256i high  = bits_of(block, 4 * h + j, 1);
            const __m256i codes = _mm256_sub_epi8(_mm256_or_si256(low, _mm256_slli_epi16(high, 2)),
                                                  _mm256_set1_epi8(4));
            group.magnitude[sub] = _mm256_sign_epi8(codes, codes);
            group.sign[sub]      = codes;
        }
    };
    const auto dot = [&x](int t, int g, int, const Group& group) {
        const std::int8_t* a = x.codes(t) + g * 256;
        __m256i u[8];
        for (int i = 0; i < 8; ++i) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32 * i));
            u[i]            = dot_u8s8(group.magnitude[i], _mm256_sign_epi8(v, group.sign[i]));
        }
        return halves8(u);
    };
    rows_in_lane_order<Form::SixK>(w, x, row_begin, row_end, y, y_stride, decode, dot);
}

// ue4m3_half of NVFP4's scale bytes in a group: `scales` holds four blocks' four bytes each, a
// slice's two halves side by side.
inline void nvfp4_factors(__m128i scales, __m256* factor) {
    const auto halves = [](__m256i x) {
        // Bits 6..3 are the exponent, 2..0 the fraction: (8 + f) 2^(e - 11), or f 2^-10 for e = 0.
        // The byte 0x7F is zero; bit 7 counts for nothing else.
        const __m256i none =
            _mm256_cmpeq_epi32(_mm256_and_si256(x, _mm256_set1_epi32(255)), _mm256_set1_epi32(127));
        x                   = _mm256_and_si256(x, _mm256_set1_epi32(127));
        const __m256 normal = _mm256_castsi256_ps(
            _mm256_add_epi32(_mm256_slli_epi32(x, 20), _mm256_set1_epi32(119 << 23)));
        const __m256 small  = _mm256_mul_ps(_mm256_cvtepi32_ps(x), _mm256_set1_ps(0x1p-10F));
        const __m256i below = _mm256_cmpgt_epi32(_mm256_set1_epi32(8), x);
        return _mm256_andnot_ps(_mm256_castsi256_ps(none),
                                _mm256_blendv_ps(normal, small, _mm256_castsi256_ps(below)));
    };
    const __m256i pairs = _mm256_cvtepu16_epi32(scales);
    factor[0]           = halves(pairs);
    factor[1]           = halves(_mm256_srli_epi32(pairs, 8));
}

// NVFP4: a group is four 64-value blocks, two slices each, decoded as decode_slice does: ggml's
// doubled E2M1 values of the low nibbles of a slice's 16 code bytes (values 0..7 and 16..23) and of
// their high nibbles (8..15 and 24..31), and the halved UE4M3 scales of its two 16-value halves.
void nvfp4_rows(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
                float* y, std::size_t y_stride) {
    const auto decode = [](const std::uint8_t* row, int g, int live, Group& group) {
        const __m128i table = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4));
        const __m128i nib   = _mm_set1_epi8(15);
        const std::uint8_t* blocks = row + std::size_t(4 * g) * 36;
        const auto scales          = [&](int b) {
            return 2 * b < live ? static_cast<int>(load32(blocks + 36 * b)) : 0;
        };
        nvfp4_factors(_mm_setr_epi32(scales(0), scales(1), scales(2), scales(3)), group.factor);
        for (int i = 0; i < 8; ++i) {
            if (i >= live) {
                group.magnitude[i] = group.sign[i] = _mm256_setzero_si256();
                continue;
            }
            const __m128i bytes = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(blocks + 36 * (i / 2) + 4 + 16 * (i % 2)));
            const __m128i lo    = _mm_shuffle_epi8(table, _mm_and_si128(bytes, nib));
            const __m128i hi    = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(bytes, 4), nib));
            const __m256i codes = _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi));
            group.magnitude[i]  = _mm256_sign_epi8(codes, codes);
            group.sign[i]       = codes;
        }
    };
    const auto dot = [&x](int t, int g, int live, const Group& group) {
        const std::int8_t* a = x.codes(t) + g * 256;
        __m256i u[8];
        for (int i = 0; i < 8; ++i) {
            // A slice past the row's end reads no activation.
            const __m256i v = i < live ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32 * i))
                                       : _mm256_setzero_si256();
            u[i] = dot_u8s8(group.magnitude[i], _mm256_sign_epi8(v, group.sign[i]));
        }
        return halves8(u);
    };
    rows_in_lane_order<Form::SixK>(w, x, row_begin, row_end, y, y_stride, decode, dot);
}

// Every format's rows, from rows_scalar for a format without vector rows.
inline void rows_x86(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
                     float* y, std::size_t y_stride) {
    switch (w.format) {
    case QType::GGUF_IQ1_S: return iq_rows<QType::GGUF_IQ1_S>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ1_M: return iq_rows<QType::GGUF_IQ1_M>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ2_XXS:
        return iq_rows<QType::GGUF_IQ2_XXS>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ2_XS:
        return iq_rows<QType::GGUF_IQ2_XS>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ2_S: return iq_rows<QType::GGUF_IQ2_S>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ3_XXS:
        return iq_rows<QType::GGUF_IQ3_XXS>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ3_S: return iq_rows<QType::GGUF_IQ3_S>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ4_XS:
        return iq_rows<QType::GGUF_IQ4_XS>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q2_0: return q2_rows(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ4_NL:
        return block32_rows<QType::GGUF_IQ4_NL>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q8_0: return block32_rows<QType::GGUF_Q8_0>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q4_0: return block32_rows<QType::GGUF_Q4_0>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q5_0: return block32_rows<QType::GGUF_Q5_0>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q4_1: return block32_rows<QType::GGUF_Q4_1>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q5_1: return block32_rows<QType::GGUF_Q5_1>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q1_0: return q1_rows(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q4_K: return k_rows<QType::GGUF_Q4_K>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q5_K: return k_rows<QType::GGUF_Q5_K>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q6_K: return k_rows<QType::GGUF_Q6_K>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q2_K: return q2k_rows(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q3_K: return q3k_rows(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_NVFP4: return nvfp4_rows(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_TQ2_T: return trellis_rows<QType::GGUF_TQ2_T>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_TQK6: return trellis_rows<QType::GGUF_TQK6>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_TQK7: return trellis_rows<QType::GGUF_TQK7>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_TQP5: return trellis_rows<QType::GGUF_TQP5>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_TQP6: return trellis_rows<QType::GGUF_TQP6>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_TQP7: return trellis_rows<QType::GGUF_TQP7>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_T3_2: return ternary_rows<QType::GGUF_T3_2>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_P5_1: return ternary_rows<QType::GGUF_P5_1>(w, x, row_begin, row_end, y, y_stride);
    default: return rows_scalar(w, x, row_begin, row_end, y, y_stride);
    }
}

} // namespace
} // namespace ninfer::ops::gguf_cpu_detail
