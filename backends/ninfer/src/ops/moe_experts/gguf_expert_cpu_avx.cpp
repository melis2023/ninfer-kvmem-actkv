#include "ops/moe_experts/gguf_expert_cpu_slice_rows.h"

#include <immintrin.h>

#include <cstring>

namespace ninfer::ops::gguf_cpu_detail {
namespace {

// AVX1 has 128-bit integer operations. Widen both signed bytes before the product
// so even a pair of (-128)*(-128) terms cannot saturate an intermediate sum.
inline __m128i partials(__m128i w, __m128i a) {
    const auto lo = _mm_madd_epi16(_mm_cvtepi8_epi16(w), _mm_cvtepi8_epi16(a));
    const auto hi = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_srli_si128(w, 8)),
                                   _mm_cvtepi8_epi16(_mm_srli_si128(a, 8)));
    return _mm_add_epi32(lo, hi);
}

inline std::array<std::int32_t, 2> dots(const std::int8_t* w, const std::int8_t* a,
                                       CodeOrder order, int slice) {
    __m128i lo, hi;
    if (order == CodeOrder::Q2Lanes) {
        // Transpose the four eight-byte columns of this half of the Q2_0 block.
        a += 8 * (slice % 2);
        const auto column = [a](int i) {
            return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + 16 * i));
        };
        const auto ab = _mm_unpacklo_epi8(column(0), column(1));
        const auto cd = _mm_unpacklo_epi8(column(2), column(3));
        lo = _mm_unpacklo_epi16(ab, cd);
        hi = _mm_unpackhi_epi16(ab, cd);
    } else if (order == CodeOrder::SliceDwords) {
        const auto dwords = [a = a + 4 * (slice % 8)](int i) {
            std::int32_t v[4];
            for (int n = 0; n < 4; ++n) { std::memcpy(v + n, a + 32 * (i + n), 4); }
            return _mm_loadu_si128(reinterpret_cast<const __m128i*>(v));
        };
        lo = dwords(0);
        hi = dwords(4);
    } else {
        lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
        hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 16));
    }
    const auto left  = partials(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w)), lo);
    const auto right = partials(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 16)), hi);
    const auto pairs = _mm_hadd_epi32(left, right);
    const auto sums  = _mm_hadd_epi32(pairs, pairs);
    return {_mm_cvtsi128_si32(sums), _mm_extract_epi32(sums, 1)};
}

} // namespace

void rows_avx(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
              float* y, std::size_t y_stride) {
    slice_rows(w, x, row_begin, row_end, y, y_stride, dots);
}

} // namespace ninfer::ops::gguf_cpu_detail
