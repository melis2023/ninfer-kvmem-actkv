#include "models/mistral5/cpu_rows_x86.h"

namespace ninfer::models::mistral5 {
namespace {

// For one input, decode both signs with a byte shuffle before widening. Each E2M1 value
// fits in the high byte of an IEEE half. F16C converts the codes only: the E8M0 scale
// still multiplies in FP32, even when the weight is outside the half range.
void single(const CpuRowsCall& call) {
    const __m128i values = _mm_setr_epi8(0, 0x38, 0x3c, 0x3e, 0x40, 0x42, 0x44, 0x46, -128, -72,
                                         -68, -66, -64, -62, -60, -58);
    const __m128i mask   = _mm_set1_epi8(15);
    rows<1>(call, [&](const std::uint8_t* w, float* sums) {
        __m256 acc[4] = {};
        for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
            const __m256 scale  = _mm256_set1_ps(block_scale(w[0]));
            const __m128i codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1));
            const __m128i lo    = _mm_shuffle_epi8(values, _mm_and_si128(codes, mask));
            const __m128i hi =
                _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(codes, 4), mask));
            for (int h = 0; h < 2; ++h) {
                const auto expand = [&](const __m128i bytes) {
                    const __m128i zero = _mm_setzero_si128();
                    const __m128i halves =
                        h ? _mm_unpackhi_epi8(zero, bytes) : _mm_unpacklo_epi8(zero, bytes);
                    return _mm256_mul_ps(_mm256_cvtph_ps(halves), scale);
                };
                const float* x = call.x[0] + at + 8 * h;
                acc[h]         = _mm256_fmadd_ps(expand(lo), _mm256_loadu_ps(x), acc[h]);
                acc[2 + h]     = _mm256_fmadd_ps(expand(hi), _mm256_loadu_ps(x + 16), acc[2 + h]);
            }
        }
        sums[0] = tree(_mm256_add_ps(acc[0], acc[2]), _mm256_add_ps(acc[1], acc[3]));
    });
}

template <int C>
void run(const CpuRowsCall& call) {
    const __m256 magnitudes = _mm256_setr_ps(0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F);
    const __m256i sign      = _mm256_set1_epi32(int(0x80000000U));
    rows<C>(call, [&](const std::uint8_t* w, float* sums) {
        __m256 acc[C][4];
        for (auto& lanes : acc) {
            for (auto& lane : lanes) { lane = _mm256_setzero_ps(); }
        }
        for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
            const __m256 table = _mm256_mul_ps(magnitudes, _mm256_set1_ps(block_scale(w[0])));
            for (int h = 0; h < 2; ++h) {
                const __m256i codes = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 1 + 8 * h)));
                // Columns 8 h .. (the low nibbles) and 16 + 8 h .. (the high ones).
                const __m256 low = _mm256_castsi256_ps(
                    _mm256_xor_si256(_mm256_castps_si256(_mm256_permutevar8x32_ps(table, codes)),
                                     _mm256_and_si256(_mm256_slli_epi32(codes, 28), sign)));
                const __m256 high = _mm256_castsi256_ps(
                    _mm256_xor_si256(_mm256_castps_si256(_mm256_permutevar8x32_ps(
                                         table, _mm256_srli_epi32(codes, 4))),
                                     _mm256_and_si256(_mm256_slli_epi32(codes, 24), sign)));
                for (int c = 0; c < C; ++c) {
                    const float* x = call.x[c] + at + 8 * h;
                    acc[c][h]      = _mm256_fmadd_ps(low, _mm256_loadu_ps(x), acc[c][h]);
                    acc[c][2 + h]  = _mm256_fmadd_ps(high, _mm256_loadu_ps(x + 16), acc[c][2 + h]);
                }
            }
        }
        for (int c = 0; c < C; ++c) {
            sums[c] =
                tree(_mm256_add_ps(acc[c][0], acc[c][2]), _mm256_add_ps(acc[c][1], acc[c][3]));
        }
    });
}

} // namespace

void cpu_rows_avx2(const CpuRowsCall& call) {
    switch (call.columns) {
    case 1:
        return single(call);
    case 2:
        return run<2>(call);
    case 3:
        return run<3>(call);
    default:
        return run<4>(call);
    }
}

} // namespace ninfer::models::mistral5
