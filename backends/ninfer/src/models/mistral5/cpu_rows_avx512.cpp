#include "models/mistral5/cpu_rows_x86.h"

namespace ninfer::models::mistral5 {
namespace {

template <int C>
void run(const CpuRowsCall& call) {
    const __m512 values = _mm512_setr_ps(0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F, -0.F, -.5F, -1.F,
                                         -1.5F, -2.F, -3.F, -4.F, -6.F);
    rows<C>(call, [&](const std::uint8_t* w, float* sums) {
        __m512 acc[C][2];
        for (auto& lanes : acc) { lanes[0] = lanes[1] = _mm512_setzero_ps(); }
        for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
            const __m512 table = _mm512_mul_ps(values, _mm512_set1_ps(block_scale(w[0])));
            const __m512i codes =
                _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1)));
            // permutexvar reads the low four bits of each lane.
            const __m512 low  = _mm512_permutexvar_ps(codes, table);
            const __m512 high = _mm512_permutexvar_ps(_mm512_srli_epi32(codes, 4), table);
            for (int c = 0; c < C; ++c) {
                acc[c][0] = _mm512_fmadd_ps(low, _mm512_loadu_ps(call.x[c] + at), acc[c][0]);
                acc[c][1] = _mm512_fmadd_ps(high, _mm512_loadu_ps(call.x[c] + at + 16), acc[c][1]);
            }
        }
        for (int c = 0; c < C; ++c) {
            const __m512 t = _mm512_add_ps(acc[c][0], acc[c][1]);
            sums[c]        = tree(_mm512_castps512_ps256(t),
                                  _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(t), 1)));
        }
    });
}

} // namespace

void cpu_rows_avx512(const CpuRowsCall& call) {
    switch (call.columns) {
    case 1:
        return run<1>(call);
    case 2:
        return run<2>(call);
    case 3:
        return run<3>(call);
    default:
        return run<4>(call);
    }
}

} // namespace ninfer::models::mistral5
