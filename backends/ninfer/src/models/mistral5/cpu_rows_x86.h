#pragma once

// What the AVX2 and the AVX-512 rows share, in each one's own unnamed namespace.

#include "models/mistral5/cpu_rows.h"

#include <bit>
#include <immintrin.h>

namespace ninfer::models::mistral5 {
namespace {

inline float block_scale(std::uint8_t exponent) {
    return exponent ? std::bit_cast<float>(std::uint32_t(exponent) << 23) : 0x1p-127F;
}

// BF16's nearest value, ties to even, as FP32.
inline __m256 to_bf16(__m256 x) {
    const __m256i bits = _mm256_castps_si256(x);
    const __m256i odd  = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const __m256i sum  = _mm256_add_epi32(bits, _mm256_add_epi32(odd, _mm256_set1_epi32(0x7FFF)));
    return _mm256_castsi256_ps(_mm256_and_si256(sum, _mm256_set1_epi32(int(0xFFFF0000U))));
}

// activation.h's expert_relu2, eight values at a time: the same operations in the same order.
// Past e^80 the tanh is 1 whatever the exponential.
inline __m256 expert_relu2(__m256 sum) {
    const auto set   = [](float v) { return _mm256_set1_ps(v); };
    const __m256 one = set(1.0F);
    const __m256 x   = to_bf16(sum);
    const __m256 a   = _mm256_mul_ps(_mm256_max_ps(x, _mm256_setzero_ps()), set(1.0F / 16.0F));
    const __m256 z   = _mm256_mul_ps(a, a);
    __m256 p         = _mm256_fmadd_ps(set(-5.70498872745e-3F), z, set(2.06390887954e-2F));
    p                = _mm256_fmadd_ps(p, z, set(-5.37397155531e-2F));
    p                = _mm256_fmadd_ps(p, z, set(1.33314422036e-1F));
    p                = _mm256_fmadd_ps(p, z, set(-3.33332819422e-1F));
    __m256 t         = _mm256_fmadd_ps(_mm256_mul_ps(p, z), a, a);
    const __m256 far = _mm256_cmp_ps(a, set(0.625F), _CMP_GE_OQ);
    if (_mm256_movemask_ps(far)) {
        const __m256 y  = _mm256_min_ps(_mm256_mul_ps(set(2.0F), a), set(80.0F));
        const __m256 n  = _mm256_round_ps(_mm256_mul_ps(y, set(1.44269504F)),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r        = _mm256_fmadd_ps(n, set(-0.693145751953125F), y);
        r               = _mm256_fmadd_ps(n, set(-1.42860677e-6F), r);
        __m256 e        = _mm256_fmadd_ps(set(1.9875691500e-4F), r, set(1.3981999507e-3F));
        e               = _mm256_fmadd_ps(e, r, set(8.3334519073e-3F));
        e               = _mm256_fmadd_ps(e, r, set(4.1665795894e-2F));
        e               = _mm256_fmadd_ps(e, r, set(1.6666665459e-1F));
        e               = _mm256_fmadd_ps(e, r, set(5.0000001201e-1F));
        e               = _mm256_fmadd_ps(e, _mm256_mul_ps(r, r), r);
        e               = _mm256_add_ps(e, one);
        const __m256i k = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127));
        e               = _mm256_mul_ps(e, _mm256_castsi256_ps(_mm256_slli_epi32(k, 23)));
        const __m256 q  = _mm256_div_ps(set(2.0F), _mm256_add_ps(e, one));
        t               = _mm256_blendv_ps(t, _mm256_sub_ps(one, q), far);
    }
    t = to_bf16(_mm256_mul_ps(set(16.0F), t));
    return _mm256_mul_ps(t, t);
}

// The sum of t[0 .. 16) as the GPU's tree: neighbours, then pairs of them, and so on.
inline float tree(__m256 low, __m256 high) {
    const __m256 pairs = _mm256_hadd_ps(low, high);    // per half: t0+t1, t2+t3, t8+t9, t10+t11
    const __m256 quads = _mm256_hadd_ps(pairs, pairs); // Q0, Q2 | Q1, Q3
    const __m128 eight = _mm_add_ps(_mm256_castps256_ps128(quads), _mm256_extractf128_ps(quads, 1));
    return _mm_cvtss_f32(_mm_hadd_ps(eight, eight));
}

// Rows(...)<C>: the row sums of C columns; then the activation and the BF16 rounding in place.
template <int C, class Row>
void rows(const CpuRowsCall& call, Row&& row) {
    const std::int64_t stride = std::int64_t(call.k / 32) * kMxfp4Block;
    for (int r = call.begin; r < call.end; ++r) {
        float sums[C];
        row(call.weights + r * stride, sums);
        for (int c = 0; c < C; ++c) { call.out[c][r] = sums[c]; }
    }
    for (int c = 0; c < C; ++c) {
        for (int r = call.begin; r < call.end; r += 8) {
            __m256 x = _mm256_loadu_ps(call.out[c] + r);
            if (call.activate) { x = expert_relu2(x); }
            _mm256_storeu_ps(call.out[c] + r, to_bf16(x));
        }
    }
}

} // namespace
} // namespace ninfer::models::mistral5
