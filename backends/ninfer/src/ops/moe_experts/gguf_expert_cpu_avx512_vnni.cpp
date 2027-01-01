// The GGUF CPU experts' rows with AVX512-VNNI: the AVX2 rows' bits (gguf_expert_cpu_x86_rows.h),
// sixteen slices at a time on 512-bit vectors for the K-quants, the i-quants, NVFP4, Q4_0, Q4_1 and
// IQ4_NL; the other formats take the AVX2 code with vpdpbusd on 256-bit vectors.
//
// A piece is two groups, 512 values: slices 16 p .. 16 p + 15. A vector of codes holds the same 16
// values (the first or the second) of four slices, one slice to a 128-bit lane, so that vpdpbusd
// adds a slice's second 16 products to its first and four vectors hold the sixteen dots, four
// addends each. The activations of a call are laid out the same way once, for every row. Signed
// codes c are stored as c + bias, unsigned; bias times the slice's activation sum comes off the
// dot, which leaves the same integer.
#define NINFER_GGUF_CPU_AVX512_VNNI 1
#include "ops/moe_experts/gguf_expert_cpu_x86_rows.h"

#include <vector>

// A row loop holds one format's decoding and products: out of line they pass their vectors through
// memory, which halved Q5_K's rows on a Ryzen 9 7900X.
#if defined(_MSC_VER) && !defined(__clang__)
#    define NINFER_ROW_LOOP_INLINE __forceinline
#else
#    define NINFER_ROW_LOOP_INLINE inline __attribute__((always_inline))
#endif

namespace ninfer::ops::gguf_cpu_detail {
namespace {

constexpr int kPieceSlices = 16;

// A piece's codes: vector i holds values 0..15 (first) or 16..31 (second) of slices 4 i + lane,
// lanes 1 and 2 exchanged where the format's kSwapped says so.
struct PieceCodes {
    __m512i first[4], second[4];
};

// A token's activation for a piece in the codes' layout, with its sixteen slices' q8_1 scales and
// value sums, and what comes off the dots: bias times the slices' code sums (for the halves' forms
// the first halves' and the second halves'), or Q2_K's two sums themselves.
struct PieceActivation {
    PieceCodes codes;
    __m512 scales, values;
    __m512i offset[2];
};

inline __m512i load512(const void* p) { return _mm512_loadu_si512(p); }

inline __m512 join(__m256 low, __m256 high) {
    return _mm512_insertf32x8(_mm512_castps256_ps512(low), high, 1);
}

// Four slices' 16 bytes each at `p`, `stride` apart.
inline __m512i lanes_at(const std::uint8_t* p, std::size_t stride) {
    const auto at = [&](int i) {
        return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + std::size_t(i) * stride));
    };
    __m512i v = _mm512_castsi128_si512(at(0));
    v         = _mm512_inserti32x4(v, at(1), 1);
    v         = _mm512_inserti32x4(v, at(2), 2);
    return _mm512_inserti32x4(v, at(3), 3);
}

inline __m512i low_nibbles(__m512i v) { return _mm512_and_si512(v, _mm512_set1_epi8(15)); }

inline __m512i high_nibbles(__m512i v) { return low_nibbles(_mm512_srli_epi16(v, 4)); }

// The same 16 bytes in every lane.
inline __m512i repeat16(const std::uint8_t* p) {
    return _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

// Both quadwords of lane i as the i-th count.
inline __m512i lane_counts(int a, int b, int c, int d) {
    return _mm512_setr_epi64(a, a, b, b, c, c, d, d);
}

// low | (bits & mask).
inline __m512i merge_bits(__m512i low, __m512i bits, int mask) {
    return _mm512_ternarylogic_epi32(low, bits, _mm512_set1_epi8(static_cast<char>(mask)), 0xF8);
}

// Sixteen 4-bit indices a lane to `values[index] + 128`.
inline __m512i biased_table(const std::int8_t* values) {
    return _mm512_xor_si512(repeat16(reinterpret_cast<const std::uint8_t*>(values)),
                            _mm512_set1_epi8(static_cast<char>(0x80)));
}

// The formats: `kBlocks` stored blocks of `kBytes` a group of eight slices; codes() fills a group's
// two vectors of first and of second halves, factors() its slices' factors (decode_slice's).

// Q4_K and Q5_K: a 32-byte half block holds two slices' codes in its low and high nibbles, so the
// lanes hold slices 0, 2, 1, 3.
template <QType F>
struct KRows {
    static constexpr Form kForm    = Form::Minimum;
    static constexpr int kBytes    = gguf_block_shape(F).bytes;
    static constexpr int kBlocks   = 1;
    static constexpr int kBias     = 0;
    static constexpr int kFactors  = 2;
    static constexpr bool kSwapped = true;
    static constexpr bool kFive    = F == QType::GGUF_Q5_K;

    NINFER_ROW_LOOP_INLINE static void codes(const std::uint8_t* block, __m512i* first,
                                             __m512i* second) {
        for (int i = 0; i < 2; ++i) {
            const __m512i bytes = load512(block + (kFive ? 48 : 16) + 64 * i);
            const __m512i low = low_nibbles(bytes), high = high_nibbles(bytes);
            first[i]  = _mm512_shuffle_i64x2(low, high, _MM_SHUFFLE(2, 0, 2, 0));
            second[i] = _mm512_shuffle_i64x2(low, high, _MM_SHUFFLE(3, 1, 3, 1));
            if constexpr (kFive) {
                // Slice s's fifth bit is bit s of its value's byte.
                const auto turn  = [i](int s) { return (4 - (4 * i + s)) & 63; };
                const __m512i by = lane_counts(turn(0), turn(2), turn(1), turn(3));
                first[i]  = merge_bits(first[i], _mm512_rolv_epi64(repeat16(block + 16), by), 16);
                second[i] = merge_bits(second[i], _mm512_rolv_epi64(repeat16(block + 32), by), 16);
            }
        }
    }

    NINFER_ROW_LOOP_INLINE static void factors(const std::uint8_t* block, __m256* factor) {
        const std::uint32_t u0 = load32(block + 4), u1 = load32(block + 8), u2 = load32(block + 12);
        const std::uint32_t low6 = 0x3F3F3F3FU, nib = 0x0F0F0F0FU, top2 = 0x03030303U;
        const auto widen = [](std::uint32_t lo, std::uint32_t hi) {
            return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                _mm_cvtsi64_si128(static_cast<long long>(std::uint64_t(hi) << 32 | lo))));
        };
        factor[0] = _mm256_mul_ps(_mm256_set1_ps(half_at(block)),
                                  widen(u0 & low6, (u2 & nib) | (((u0 >> 6) & top2) << 4)));
        factor[1] = _mm256_mul_ps(_mm256_set1_ps(half_at(block + 2)),
                                  widen(u1 & low6, ((u2 >> 4) & nib) | (((u1 >> 6) & top2) << 4)));
    }
};

// Q6_K: slices 4 h + q, their low four bits in the nibbles of 64 bytes, the top two of value v at
// bit 2 q of byte v of the 32 at 128 + 32 h.
struct Q6KRows {
    static constexpr Form kForm    = Form::SixK;
    static constexpr int kBytes    = 208 + 2;
    static constexpr int kBlocks   = 1;
    static constexpr int kBias     = 32;
    static constexpr int kFactors  = 2;
    static constexpr bool kSwapped = false;

    NINFER_ROW_LOOP_INLINE static void codes(const std::uint8_t* block, __m512i* first,
                                             __m512i* second) {
        const __m512i by = lane_counts(4, 2, 0, 62);
        for (int h = 0; h < 2; ++h) {
            const __m512i bytes = load512(block + 64 * h);
            const __m512i low = low_nibbles(bytes), high = high_nibbles(bytes);
            const std::uint8_t* top = block + 128 + 32 * h;
            first[h]  = merge_bits(_mm512_shuffle_i64x2(low, high, _MM_SHUFFLE(2, 0, 2, 0)),
                                   _mm512_rolv_epi64(repeat16(top), by), 48);
            second[h] = merge_bits(_mm512_shuffle_i64x2(low, high, _MM_SHUFFLE(3, 1, 3, 1)),
                                   _mm512_rolv_epi64(repeat16(top + 16), by), 48);
        }
    }

    NINFER_ROW_LOOP_INLINE static void factors(const std::uint8_t* block, __m256* factor) {
        pair_factors(_mm256_set1_ps(half_at(block + 208)),
                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 192)), factor);
    }
};

// Q3_K: slices 4 h + j, two bits 2 j of the 32 bytes at 32 + 32 h and bit 4 h + j of the 32 at 0.
struct Q3KRows {
    static constexpr Form kForm    = Form::SixK;
    static constexpr int kBytes    = 110;
    static constexpr int kBlocks   = 1;
    static constexpr int kBias     = 4;
    static constexpr int kFactors  = 2;
    static constexpr bool kSwapped = false;

    NINFER_ROW_LOOP_INLINE static void codes(const std::uint8_t* block, __m512i* first,
                                             __m512i* second) {
        const __m512i three = _mm512_set1_epi8(3), by = lane_counts(0, 2, 4, 6);
        for (int h = 0; h < 2; ++h) {
            const auto turn    = [h](int j) { return (2 - (4 * h + j)) & 63; };
            const __m512i top  = lane_counts(turn(0), turn(1), turn(2), turn(3));
            const auto half_of = [&](int at) {
                const __m512i low = _mm512_and_si512(
                    _mm512_srlv_epi64(repeat16(block + 32 + 32 * h + at), by), three);
                return merge_bits(low, _mm512_rolv_epi64(repeat16(block + at), top), 4);
            };
            first[h]  = half_of(0);
            second[h] = half_of(16);
        }
    }

    NINFER_ROW_LOOP_INLINE static void factors(const std::uint8_t* block, __m256* factor) {
        pair_factors(_mm256_set1_ps(half_at(block + 108)), q3k_scales(block), factor);
    }
};

// Q2_K: slices 4 h + j, unsigned bits 2 j of the 32 bytes at 16 + 32 h.
struct Q2KRows {
    static constexpr Form kForm    = Form::Minimums;
    static constexpr int kBytes    = 84;
    static constexpr int kBlocks   = 1;
    static constexpr int kBias     = 1; // offset[] holds the two sums themselves
    static constexpr int kFactors  = 4;
    static constexpr bool kSwapped = false;

    NINFER_ROW_LOOP_INLINE static void codes(const std::uint8_t* block, __m512i* first,
                                             __m512i* second) {
        const __m512i three = _mm512_set1_epi8(3), by = lane_counts(0, 2, 4, 6);
        for (int h = 0; h < 2; ++h) {
            const auto half_of = [&](int at) {
                return _mm512_and_si512(_mm512_srlv_epi64(repeat16(block + 16 + 32 * h + at), by),
                                        three);
            };
            first[h]  = half_of(0);
            second[h] = half_of(16);
        }
    }

    NINFER_ROW_LOOP_INLINE static void factors(const std::uint8_t* block, __m256* factor) {
        const __m256 d      = _mm256_set1_ps(half_at(block + 80));
        const __m256 dmin   = _mm256_set1_ps(half_at(block + 82));
        const __m256i pairs = u16x8(block);
        const auto times    = [](__m256 by, __m256i v) {
            return _mm256_mul_ps(by,
                                 _mm256_cvtepi32_ps(_mm256_and_si256(v, _mm256_set1_epi32(15))));
        };
        factor[0] = times(d, pairs);
        factor[2] = times(dmin, _mm256_srli_epi32(pairs, 4));
        factor[1] = times(d, _mm256_srli_epi32(pairs, 8));
        factor[3] = times(dmin, _mm256_srli_epi32(pairs, 12));
    }
};

// IQ4_XS: a slice's 16 bytes hold values 0..15 in their low nibbles and 16..31 in the high ones.
struct Iq4XsRows {
    static constexpr Form kForm    = Form::Whole;
    static constexpr int kBytes    = 136;
    static constexpr int kBlocks   = 1;
    static constexpr int kBias     = 128;
    static constexpr int kFactors  = 1;
    static constexpr bool kSwapped = false;

    NINFER_ROW_LOOP_INLINE static void codes(const std::uint8_t* block, __m512i* first,
                                             __m512i* second) {
        const __m512i table = biased_table(kvalues_iq4nl);
        for (int i = 0; i < 2; ++i) {
            const __m512i bytes = load512(block + 8 + 64 * i);
            first[i]            = _mm512_shuffle_epi8(table, low_nibbles(bytes));
            second[i]           = _mm512_shuffle_epi8(table, high_nibbles(bytes));
        }
    }

    NINFER_ROW_LOOP_INLINE static void factors(const std::uint8_t* block, __m256* factor) {
        Group group;
        iq_factors<QType::GGUF_IQ4_XS>(block, group);
        factor[0] = group.factor[0];
    }
};

// Q4_0, Q4_1 and IQ4_NL: a slice is a block, its values as IQ4_XS's; Q4_1's offset is taken as the
// K-quants' minimum with the opposite sign.
template <QType F>
struct Block32Rows {
    static constexpr bool kOffset  = F == QType::GGUF_Q4_1;
    static constexpr Form kForm    = kOffset ? Form::Minimum : Form::Whole;
    static constexpr int kBytes    = gguf_block_shape(F).bytes;
    static constexpr int kBlocks   = 8;
    static constexpr int kHeader   = kOffset ? 4 : 2; // binary16 scale and offset
    static constexpr int kBias     = F == QType::GGUF_IQ4_NL ? 128 : F == QType::GGUF_Q4_0 ? 8 : 0;
    static constexpr int kFactors  = kOffset ? 2 : 1;
    static constexpr bool kSwapped = false;

    NINFER_ROW_LOOP_INLINE static void codes(const std::uint8_t* block, __m512i* first,
                                             __m512i* second) {
        for (int i = 0; i < 2; ++i) {
            const __m512i bytes = lanes_at(block + std::size_t(4 * i) * kBytes + kHeader, kBytes);
            first[i]            = low_nibbles(bytes);
            second[i]           = high_nibbles(bytes);
            if constexpr (F == QType::GGUF_IQ4_NL) {
                const __m512i table = biased_table(kvalues_iq4nl);
                first[i]            = _mm512_shuffle_epi8(table, first[i]);
                second[i]           = _mm512_shuffle_epi8(table, second[i]);
            }
        }
    }

    NINFER_ROW_LOOP_INLINE static void factors(const std::uint8_t* block, __m256* factor) {
        factor[0] = halves_at(block, kBytes, 0, 8);
        if constexpr (kOffset) {
            factor[1] = _mm256_xor_ps(halves_at(block + 2, kBytes, 0, 8), _mm256_set1_ps(-0.0F));
        }
    }
};

// NVFP4: blocks of two slices, four scale bytes before 32 of codes. A slice's first eight code
// bytes hold values 0..7 in their low nibbles and 8..15 in the high ones, the other eight its
// second half.
struct Nvfp4Rows {
    static constexpr Form kForm    = Form::SixK;
    static constexpr int kBytes    = 36;
    static constexpr int kBlocks   = 4;
    static constexpr int kHeader   = 4;
    static constexpr int kBias     = 128;
    static constexpr int kFactors  = 2;
    static constexpr bool kSwapped = false;

    NINFER_ROW_LOOP_INLINE static void codes(const std::uint8_t* block, __m512i* first,
                                             __m512i* second) {
        const __m512i table = biased_table(kvalues_mxfp4);
        const auto two      = [&](int b) { // blocks b and b + 1
            const auto at = [&](int i) {
                return _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(block + std::size_t(i) * kBytes + kHeader));
            };
            return _mm512_inserti64x4(_mm512_castsi256_si512(at(b)), at(b + 1), 1);
        };
        for (int i = 0; i < 2; ++i) {
            const __m512i bytes = two(2 * i);
            const __m512i low   = _mm512_shuffle_epi8(table, low_nibbles(bytes));
            const __m512i high  = _mm512_shuffle_epi8(table, high_nibbles(bytes));
            first[i]            = _mm512_unpacklo_epi64(low, high);
            second[i]           = _mm512_unpackhi_epi64(low, high);
        }
    }

    NINFER_ROW_LOOP_INLINE static void factors(const std::uint8_t* block, __m256* factor) {
        const auto scales = [&](int b) { return static_cast<int>(load32(block + b * kBytes)); };
        nvfp4_factors(_mm_setr_epi32(scales(0), scales(1), scales(2), scales(3)), factor);
    }
};

// The i-quants with grids: two slices' 64 values from their grid rows, eight of eight bytes or
// sixteen of four, the signs put on before the bias.
template <QType F>
struct GridRows {
    static constexpr bool kHalves =
        F == QType::GGUF_IQ2_S || F == QType::GGUF_IQ2_XS || F == QType::GGUF_IQ1_M;
    static constexpr bool kDelta   = F == QType::GGUF_IQ1_S;
    static constexpr Form kForm    = kHalves ? Form::Halves : kDelta ? Form::Delta : Form::Whole;
    static constexpr int kBytes    = gguf_block_shape(F).bytes;
    static constexpr int kBlocks   = 1;
    static constexpr int kBias     = kDelta ? 0 : 128;
    static constexpr int kFactors  = kHalves || kDelta ? 2 : 1;
    static constexpr bool kSwapped = false;

    template <class T>
    static T word(const std::uint8_t* p) {
        T value;
        std::memcpy(&value, p, sizeof(T));
        return value;
    }

    // ksigns_iq2xs of eight 7-bit indices, a byte each: the index with its parity as bit 7.
    NINFER_ROW_LOOP_INLINE static std::uint64_t sign_bits(std::uint64_t index) {
        std::uint64_t odd = index ^ (index >> 4);
        odd ^= odd >> 2;
        odd ^= odd >> 1;
        return index | (odd & 0x0101010101010101ULL) << 7;
    }

    // The four 7-bit sign indices of a slice's 28 low bits, a byte each.
    NINFER_ROW_LOOP_INLINE static std::uint64_t sign_index(std::uint32_t v) {
        return (v & 127U) | (v & 0x3F80U) << 1 | (v & 0x1FC000U) << 2 | (v & 0xFE00000U) << 3;
    }

    // Four grid indices, 16 bits each: a byte of `low` and the bits of `high` that `where` names.
    NINFER_ROW_LOOP_INLINE static std::uint64_t spread(std::uint32_t low, unsigned high,
                                                       std::uint64_t where) {
        return _pdep_u64(low, 0x00FF00FF00FF00FFULL) | _pdep_u64(high, where);
    }

    NINFER_ROW_LOOP_INLINE static unsigned index(const std::uint64_t* at, int i) {
        return static_cast<std::uint16_t>(at[i / 4] >> (16 * (i % 4)));
    }

    // Slices `sub` and `sub` + 1, value i of the pair in byte i, plus the bias.
    NINFER_ROW_LOOP_INLINE static __m512i pair(const std::uint8_t* block, int sub) {
        const auto row8 = [](const std::uint64_t* grid, const auto& at) {
            return _mm512_setr_epi64(
                static_cast<long long>(grid[at(0)]), static_cast<long long>(grid[at(1)]),
                static_cast<long long>(grid[at(2)]), static_cast<long long>(grid[at(3)]),
                static_cast<long long>(grid[at(4)]), static_cast<long long>(grid[at(5)]),
                static_cast<long long>(grid[at(6)]), static_cast<long long>(grid[at(7)]));
        };
        const auto row4 = [](const std::uint32_t* grid, const auto& at) {
            const auto four = [&](int i) {
                const auto row = [&](int l) { return static_cast<int>(grid[at(i + l)]); };
                __m128i v      = _mm_cvtsi32_si128(row(0));
                v              = _mm_insert_epi32(v, row(1), 1);
                v              = _mm_insert_epi32(v, row(2), 2);
                return _mm_insert_epi32(v, row(3), 3);
            };
            const __m256i low =
                _mm256_inserti128_si256(_mm256_castsi128_si256(four(0)), four(4), 1);
            const __m256i up =
                _mm256_inserti128_si256(_mm256_castsi128_si256(four(8)), four(12), 1);
            return _mm512_inserti64x4(_mm512_castsi256_si512(low), up, 1);
        };
        if constexpr (F == QType::GGUF_IQ1_S || F == QType::GGUF_IQ1_M) {
            // Row l of a slice: its byte and three bits of the slice's qh, 3 (IQ1_S) or 4 apart.
            constexpr bool small      = F == QType::GGUF_IQ1_S;
            constexpr auto high       = small ? 0x0700070007000700ULL : 0x0F000F000F000F00ULL;
            const std::uint8_t* qs    = block + (small ? 2 : 0) + 4 * sub;
            const std::uint8_t* qh    = block + (small ? 34 : 32) + 2 * sub;
            const std::uint64_t at[2] = {spread(load32(qs), word<std::uint16_t>(qh), high),
                                         spread(load32(qs + 4), word<std::uint16_t>(qh + 2), high)};
            const __m512i rows        = _mm512_add_epi8(
                row8(iq1s_grid, [&](int i) { return index(at, i) & 2047U; }), _mm512_set1_epi8(1));
            if constexpr (F == QType::GGUF_IQ1_S) {
                return rows; // codes 0..2
            } else {
                // Eight times the rows less 7, or 9 where the row's fourth bit is set.
                const auto nine =
                    static_cast<__mmask8>(_pext_u64(at[0], 0x0800080008000800ULL) |
                                          _pext_u64(at[1], 0x0800080008000800ULL) << 4);
                const __m512i offsets =
                    _mm512_mask_blend_epi64(nine, _mm512_set1_epi8(static_cast<char>(kBias - 7)),
                                            _mm512_set1_epi8(static_cast<char>(kBias - 9)));
                return _mm512_add_epi8(_mm512_slli_epi16(rows, 3), offsets);
            }
        } else {
            __m512i magnitude;
            std::uint64_t negative;
            if constexpr (F == QType::GGUF_IQ2_S) {
                // Row i's index: byte i and, above it, bits 2 i of the slices' two qh bytes.
                const std::uint8_t* qs    = block + 2 + 4 * sub;
                constexpr auto high       = 0x0300030003000300ULL;
                const std::uint64_t at[2] = {spread(load32(qs), block[66 + sub], high),
                                             spread(load32(qs + 4), block[67 + sub], high)};
                magnitude                 = row8(iq2s_grid, [&](int i) { return index(at, i); });
                negative                  = word<std::uint64_t>(block + 34 + 4 * sub);
            } else if constexpr (F == QType::GGUF_IQ2_XS) {
                // Eight 16-bit words: a 9-bit grid index and a 7-bit sign index each.
                const std::uint8_t* q     = block + 2 + 8 * sub;
                const std::uint64_t at[2] = {word<std::uint64_t>(q), word<std::uint64_t>(q + 8)};
                magnitude = row8(iq2xs_grid, [&](int i) { return index(at, i) & 511U; });
                negative  = sign_bits(static_cast<std::uint64_t>(_mm_cvtsi128_si64(_mm_packus_epi16(
                    _mm_srli_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q)), 9),
                    _mm_setzero_si128()))));
            } else if constexpr (F == QType::GGUF_IQ2_XXS) {
                const std::uint8_t* qs = block + 2 + 8 * sub;
                magnitude              = row8(iq2xxs_grid, [&](int i) { return qs[i + (i & 4)]; });
                negative =
                    sign_bits(sign_index(load32(qs + 4)) | sign_index(load32(qs + 12)) << 32);
            } else if constexpr (F == QType::GGUF_IQ3_XXS) {
                const std::uint8_t* qs = block + 2 + 8 * sub;
                magnitude              = row4(iq3xxs_grid, [&](int i) { return qs[i]; });
                negative               = sign_bits(sign_index(load32(block + 66 + 4 * sub)) |
                                                   sign_index(load32(block + 70 + 4 * sub)) << 32);
            } else {
                static_assert(F == QType::GGUF_IQ3_S);
                // Row i's index: byte i and, above it, bit i of the slices' two qh bytes.
                const std::uint8_t* qs    = block + 2 + 8 * sub;
                const unsigned qh         = word<std::uint16_t>(block + 66 + sub);
                constexpr auto high       = 0x0100010001000100ULL;
                const std::uint64_t at[4] = {
                    spread(load32(qs), qh, high), spread(load32(qs + 4), qh >> 4, high),
                    spread(load32(qs + 8), qh >> 8, high), spread(load32(qs + 12), qh >> 12, high)};
                magnitude = row4(iq3s_grid, [&](int i) { return index(at, i); });
                negative  = word<std::uint64_t>(block + 74 + 4 * sub);
            }
            const __m512i bias = _mm512_set1_epi8(static_cast<char>(kBias));
            return _mm512_mask_sub_epi8(_mm512_add_epi8(bias, magnitude), _cvtu64_mask64(negative),
                                        bias, magnitude);
        }
    }

    NINFER_ROW_LOOP_INLINE static void codes(const std::uint8_t* block, __m512i* first,
                                             __m512i* second) {
        // Without a loop: GCC keeps one of this size and passes the codes through memory.
        const __m512i a = pair(block, 0), b = pair(block, 2);
        const __m512i c = pair(block, 4), d = pair(block, 6);
        first[0]  = _mm512_shuffle_i64x2(a, b, _MM_SHUFFLE(2, 0, 2, 0));
        second[0] = _mm512_shuffle_i64x2(a, b, _MM_SHUFFLE(3, 1, 3, 1));
        first[1]  = _mm512_shuffle_i64x2(c, d, _MM_SHUFFLE(2, 0, 2, 0));
        second[1] = _mm512_shuffle_i64x2(c, d, _MM_SHUFFLE(3, 1, 3, 1));
    }

    NINFER_ROW_LOOP_INLINE static void factors(const std::uint8_t* block, __m256* factor) {
        Group group;
        iq_factors<F>(block, group);
        for (int f = 0; f < kFactors; ++f) { factor[f] = group.factor[f]; }
    }
};

constexpr bool two_halves(Form form) {
    return form == Form::SixK || form == Form::Halves || form == Form::Minimums;
}

// The sixteen slices' dots, slice s in lane s, from four vectors whose 128-bit lane j holds four
// addends of slice 4 i + j (or with lanes 1 and 2 exchanged).
template <bool kSwapped>
NINFER_ROW_LOOP_INLINE __m512i slice_dots(const __m512i* u) {
    const auto pairs = [](__m512i a, __m512i b) {
        return _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
    };
    const __m512i a = pairs(u[0], u[1]), b = pairs(u[2], u[3]);
    const __m512i lanes =
        _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
    const __m512i order =
        kSwapped ? _mm512_setr_epi32(0, 8, 4, 12, 1, 9, 5, 13, 2, 10, 6, 14, 3, 11, 7, 15)
                 : _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    return _mm512_permutexvar_epi32(order, lanes);
}

// Token `t`'s activation for piece `p` of R's rows.
template <class R>
inline void lay_out(const GgufCpuActivation& x, int t, int p, PieceActivation& out) {
    const int from          = kPieceSlices * p;
    const int live          = x.k() / 32 - from < kPieceSlices ? x.k() / 32 - from : kPieceSlices;
    const auto mask         = static_cast<__mmask16>((1U << live) - 1U);
    const std::int8_t* code = x.codes(t) + 32 * from;
    for (int i = 0; i < 4; ++i) {
        // Values 0..63 and 64..127 of four slices; none past the activation's last whole group.
        const bool held   = 4 * i < (live + 7) / 8 * 8;
        const __m512i low = held ? load512(code + 128 * i) : _mm512_setzero_si512();
        const __m512i up  = held ? load512(code + 128 * i + 64) : _mm512_setzero_si512();
        __m512i first     = _mm512_shuffle_i64x2(low, up, _MM_SHUFFLE(2, 0, 2, 0));
        __m512i second    = _mm512_shuffle_i64x2(low, up, _MM_SHUFFLE(3, 1, 3, 1));
        if constexpr (R::kSwapped) {
            first  = _mm512_shuffle_i64x2(first, first, _MM_SHUFFLE(3, 1, 2, 0));
            second = _mm512_shuffle_i64x2(second, second, _MM_SHUFFLE(3, 1, 2, 0));
        }
        out.codes.first[i]  = first;
        out.codes.second[i] = second;
    }
    out.scales         = _mm512_maskz_loadu_ps(mask, x.scales(t) + from);
    out.values         = _mm512_maskz_loadu_ps(mask, x.value_sums(t) + from);
    const __m512i sums = _mm512_maskz_loadu_epi32(mask, x.sums(t) + from);
    const __m512i bias = _mm512_set1_epi32(R::kBias);
    if constexpr (two_halves(R::kForm)) {
        const __m512i first = _mm512_maskz_loadu_epi32(mask, x.first_sums(t) + from);
        out.offset[0]       = _mm512_mullo_epi32(first, bias);
        out.offset[1]       = _mm512_mullo_epi32(_mm512_sub_epi32(sums, first), bias);
    } else {
        out.offset[0] = _mm512_mullo_epi32(sums, bias);
    }
}

// slice_products of a piece's sixteen slices: every product and sum in its order.
template <class R>
NINFER_ROW_LOOP_INLINE __m512 piece_products(const PieceActivation& x, const PieceCodes& codes,
                                             const __m512* factor) {
    const auto floats  = [](__m512i v) { return _mm512_cvtepi32_ps(v); };
    const __m512i zero = _mm512_setzero_si512();
    __m512i u[4];
    for (int i = 0; i < 4; ++i) {
        u[i] = _mm512_dpbusd_epi32(zero, codes.first[i], x.codes.first[i]);
    }
    if constexpr (two_halves(R::kForm)) {
        __m512i v[4];
        for (int i = 0; i < 4; ++i) {
            v[i] = _mm512_dpbusd_epi32(zero, codes.second[i], x.codes.second[i]);
        }
        __m512i first = slice_dots<R::kSwapped>(u), second = slice_dots<R::kSwapped>(v);
        if constexpr (R::kForm == Form::Minimums) {
            __m512 sum = _mm512_mul_ps(factor[1], floats(second));
            sum        = _mm512_fmadd_ps(factor[0], floats(first), sum);
            sum        = _mm512_fnmadd_ps(factor[2], floats(x.offset[0]), sum);
            sum        = _mm512_fnmadd_ps(factor[3], floats(x.offset[1]), sum);
            return _mm512_mul_ps(x.scales, sum);
        } else {
            first  = _mm512_sub_epi32(first, x.offset[0]);
            second = _mm512_sub_epi32(second, x.offset[1]);
            if constexpr (R::kForm == Form::Halves) {
                return _mm512_mul_ps(x.scales,
                                     _mm512_fmadd_ps(factor[0], floats(first),
                                                     _mm512_mul_ps(factor[1], floats(second))));
            } else {
                return _mm512_mul_ps(x.scales,
                                     _mm512_add_ps(_mm512_mul_ps(factor[0], floats(first)),
                                                   _mm512_mul_ps(factor[1], floats(second))));
            }
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            u[i] = _mm512_dpbusd_epi32(u[i], codes.second[i], x.codes.second[i]);
        }
        __m512i dots = slice_dots<R::kSwapped>(u);
        if constexpr (R::kBias != 0) { dots = _mm512_sub_epi32(dots, x.offset[0]); }
        if constexpr (R::kForm == Form::Delta) {
            return _mm512_mul_ps(factor[0], _mm512_fmadd_ps(x.scales, floats(dots),
                                                            _mm512_mul_ps(factor[1], x.values)));
        }
        const __m512 product = _mm512_mul_ps(_mm512_mul_ps(factor[0], x.scales), floats(dots));
        if constexpr (R::kForm == Form::Minimum) {
            return _mm512_sub_ps(product, _mm512_mul_ps(factor[1], x.values));
        } else {
            return product;
        }
    }
}

// Adds a piece's products to every token's lanes; without kUpper its last eight slices are absent,
// and their products zero.
template <class R, bool kOne, bool kUpper>
NINFER_ROW_LOOP_INLINE void add_piece(const std::uint8_t* piece, const PieceActivation* x, int step,
                                      int count, __m512 (*sums)[2], int group) {
    const std::uint8_t* upper = piece + std::size_t(R::kBlocks) * R::kBytes;
    PieceCodes codes;
    __m256 low[4], high[4];
    R::codes(piece, codes.first, codes.second);
    R::factors(piece, low);
    if constexpr (kUpper) {
        R::codes(upper, codes.first + 2, codes.second + 2);
        R::factors(upper, high);
    } else {
        codes.first[2] = codes.first[3] = _mm512_setzero_si512();
        codes.second[2] = codes.second[3] = _mm512_setzero_si512();
        for (int f = 0; f < R::kFactors; ++f) { high[f] = _mm256_setzero_ps(); }
    }
    __m512 factor[4];
    for (int f = 0; f < R::kFactors; ++f) { factor[f] = join(low[f], high[f]); }
    if constexpr (kOne) {
        // The two sums trade places instead, which keeps them in registers: they meet in either
        // order at the row's end.
        const __m512 sum = _mm512_add_ps(sums[0][0], piece_products<R>(x[0], codes, factor));
        sums[0][0]       = sums[0][1];
        sums[0][1]       = sum;
    } else {
        for (int t = 0; t < count; ++t) {
            sums[t][group] =
                _mm512_add_ps(sums[t][group], piece_products<R>(x[t * step], codes, factor));
        }
    }
}

// The rows of `count` tokens (kOne: one). Pieces p and p + 2 add to the same 16 lanes in slice
// order, as groups g and g + 4 do.
template <class R, bool kOne>
void piece_rows(const GgufCpuMatrix& w, const PieceActivation* x, int count, int row_begin,
                int row_end, float* y, std::size_t y_stride) {
    constexpr std::size_t kPieceBytes = std::size_t(2 * R::kBlocks) * R::kBytes;
    const int slices = w.k / 32, whole = slices / kPieceSlices,
              pieces = (slices + kPieceSlices - 1) / kPieceSlices;
    const std::size_t left =
        std::size_t(slices - whole * kPieceSlices) * kPieceBytes / kPieceSlices;
    alignas(64) std::uint8_t tail[kPieceBytes] = {}; // zero blocks have zero factors
    __m512 sums[kOne ? 1 : kMaxTokens][2];
    if constexpr (kOne) { count = 1; }
    for (int row = row_begin; row < row_end; ++row) {
        const std::uint8_t* r = w.data + std::size_t(row) * w.row_bytes;
        for (int t = 0; t < count; ++t) { sums[t][0] = sums[t][1] = _mm512_setzero_ps(); }
        for (int p = 0; p < whole; ++p) {
            add_piece<R, kOne, true>(r + std::size_t(p) * kPieceBytes, x + p, pieces, count, sums,
                                     p & 1);
        }
        if (left != 0) {
            const std::uint8_t* piece = r + std::size_t(whole) * kPieceBytes;
            if constexpr (R::kBlocks > 1) {
                if (left != kPieceBytes / 2) {
                    // Blocks of 32 or 64 values, each field as it is read: a wider copy would hold
                    // up the loads behind it.
                    for (std::size_t at = 0; at < left; at += R::kBytes) {
                        std::memcpy(tail + at, piece + at, R::kHeader);
                        std::memcpy(tail + at + R::kHeader, piece + at + R::kHeader,
                                    R::kBytes - R::kHeader);
                    }
                    piece = tail;
                }
            }
            if (left > kPieceBytes / 2) {
                add_piece<R, kOne, true>(piece, x + whole, pieces, count, sums, whole & 1);
            } else {
                add_piece<R, kOne, false>(piece, x + whole, pieces, count, sums, whole & 1);
            }
        }
        for (int t = 0; t < count; ++t) {
            const __m512 c = _mm512_add_ps(sums[t][0], sums[t][1]);
            const __m256 d8 =
                _mm256_add_ps(_mm512_castps512_ps256(c), _mm512_extractf32x8_ps(c, 1));
            const __m128 d4 = _mm_add_ps(_mm256_castps256_ps128(d8), _mm256_extractf128_ps(d8, 1));
            const __m128 d2 = _mm_add_ps(d4, _mm_movehl_ps(d4, d4));
            y[std::size_t(t) * y_stride + row] =
                _mm_cvtss_f32(_mm_add_ss(d2, _mm_shuffle_ps(d2, d2, 1)));
        }
    }
}

template <class R>
void rows_in_pieces(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
                    float* y, std::size_t y_stride) {
    const int pieces = (w.k / 32 + kPieceSlices - 1) / kPieceSlices;
    thread_local std::vector<PieceActivation> laid;
    laid.resize(std::size_t(kMaxTokens) * std::size_t(pieces));
    for (int first = 0; first < x.tokens(); first += kMaxTokens) {
        const int count = x.tokens() - first < kMaxTokens ? x.tokens() - first : kMaxTokens;
        for (int t = 0; t < count; ++t) {
            for (int p = 0; p < pieces; ++p) {
                lay_out<R>(x, first + t, p, laid[std::size_t(t * pieces + p)]);
            }
        }
        float* out = y + std::size_t(first) * y_stride;
        if (count == 1) {
            piece_rows<R, true>(w, laid.data(), 1, row_begin, row_end, out, y_stride);
        } else {
            piece_rows<R, false>(w, laid.data(), count, row_begin, row_end, out, y_stride);
        }
    }
}

} // namespace

void rows_avx512_vnni(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin,
                      int row_end, float* y, std::size_t y_stride) {
    switch (w.format) {
    case QType::GGUF_Q4_K:
        return rows_in_pieces<KRows<QType::GGUF_Q4_K>>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q5_K:
        return rows_in_pieces<KRows<QType::GGUF_Q5_K>>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q6_K:
        return rows_in_pieces<Q6KRows>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q3_K:
        return rows_in_pieces<Q3KRows>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q2_K:
        return rows_in_pieces<Q2KRows>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ4_XS:
        return rows_in_pieces<Iq4XsRows>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_NVFP4:
        return rows_in_pieces<Nvfp4Rows>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ4_NL:
        return rows_in_pieces<Block32Rows<QType::GGUF_IQ4_NL>>(w, x, row_begin, row_end, y,
                                                               y_stride);
    case QType::GGUF_Q4_0:
        return rows_in_pieces<Block32Rows<QType::GGUF_Q4_0>>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_Q4_1:
        return rows_in_pieces<Block32Rows<QType::GGUF_Q4_1>>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ1_S:
        return rows_in_pieces<GridRows<QType::GGUF_IQ1_S>>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ1_M:
        return rows_in_pieces<GridRows<QType::GGUF_IQ1_M>>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ2_XXS:
        return rows_in_pieces<GridRows<QType::GGUF_IQ2_XXS>>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ2_XS:
        return rows_in_pieces<GridRows<QType::GGUF_IQ2_XS>>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ2_S:
        return rows_in_pieces<GridRows<QType::GGUF_IQ2_S>>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ3_XXS:
        return rows_in_pieces<GridRows<QType::GGUF_IQ3_XXS>>(w, x, row_begin, row_end, y, y_stride);
    case QType::GGUF_IQ3_S:
        return rows_in_pieces<GridRows<QType::GGUF_IQ3_S>>(w, x, row_begin, row_end, y, y_stride);
    default:
        return rows_x86(w, x, row_begin, row_end, y, y_stride);
    }
}

} // namespace ninfer::ops::gguf_cpu_detail
