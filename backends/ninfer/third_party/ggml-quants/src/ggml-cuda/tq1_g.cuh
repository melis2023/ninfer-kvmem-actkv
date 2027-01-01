#pragma once

// Loyal Puli TQ1_G shared constants and fast integer decode: 256 values in 58 bytes
// (qs[48], qh[4], g[4], s[2]). Used by the NInfer vector decoder and by ggml's integer
// tensor-core tile loader.

#include <cstdint>
#include <cuda_runtime.h>

namespace tq1_g {

// 2^((s - 128) / 24) for s = 0..255 (bit-exact with llama.cpp-puli-tq1g.patch's tq1_g_scale_tab).
static __device__ __constant__ float kScale[256] = {
    0.0248031411f, 0.0255299285f, 0.0262780134f, 0.0270480178f, 0.0278405845f, 0.0286563765f, 0.0294960719f, 0.0303603727f,
    0.03125f, 0.032165695f, 0.0331082232f, 0.0340783671f, 0.0350769386f, 0.0361047722f, 0.0371627212f, 0.0382516719f,
    0.0393725336f, 0.0405262373f, 0.0417137444f, 0.0429360531f, 0.0441941731f, 0.0454891622f, 0.0468220972f, 0.048194088f,
    0.0496062823f, 0.051059857f, 0.0525560267f, 0.0540960357f, 0.055681169f, 0.0573127531f, 0.0589921437f, 0.0607207455f,
    0.0625f, 0.06433139f, 0.0662164465f, 0.0681567341f, 0.0701538771f, 0.0722095445f, 0.0743254423f, 0.0765033439f,
    0.0787450671f, 0.0810524747f, 0.0834274888f, 0.0858721063f, 0.0883883461f, 0.0909783244f, 0.0936441943f, 0.0963881761f,
    0.0992125645f, 0.102119714f, 0.105112053f, 0.108192071f, 0.111362338f, 0.114625506f, 0.117984287f, 0.121441491f,
    0.125f, 0.12866278f, 0.132432893f, 0.136313468f, 0.140307754f, 0.144419089f, 0.148650885f, 0.153006688f,
    0.157490134f, 0.162104949f, 0.166854978f, 0.171744213f, 0.176776692f, 0.181956649f, 0.187288389f, 0.192776352f,
    0.198425129f, 0.204239428f, 0.210224107f, 0.216384143f, 0.222724676f, 0.229251012f, 0.235968575f, 0.242882982f,
    0.25f, 0.25732556f, 0.264865786f, 0.272626936f, 0.280615509f, 0.288838178f, 0.297301769f, 0.306013376f,
    0.314980268f, 0.324209899f, 0.333709955f, 0.343488425f, 0.353553385f, 0.363913298f, 0.374576777f, 0.385552704f,
    0.396850258f, 0.408478856f, 0.420448214f, 0.432768285f, 0.445449352f, 0.458502024f, 0.47193715f, 0.485765964f,
    0.5f, 0.51465112f, 0.529731572f, 0.545253873f, 0.561231017f, 0.577676356f, 0.594603539f, 0.612026751f,
    0.629960537f, 0.648419797f, 0.66741991f, 0.68697685f, 0.707106769f, 0.727826595f, 0.749153554f, 0.771105409f,
    0.793700516f, 0.816957712f, 0.840896428f, 0.865536571f, 0.890898705f, 0.917004049f, 0.9438743f, 0.971531928f,
    1.0f, 1.02930224f, 1.05946314f, 1.09050775f, 1.12246203f, 1.15535271f, 1.18920708f, 1.2240535f,
    1.25992107f, 1.29683959f, 1.33483982f, 1.3739537f, 1.41421354f, 1.45565319f, 1.49830711f, 1.54221082f,
    1.58740103f, 1.63391542f, 1.68179286f, 1.73107314f, 1.78179741f, 1.8340081f, 1.8877486f, 1.94306386f,
    2.0f, 2.05860448f, 2.11892629f, 2.18101549f, 2.24492407f, 2.31070542f, 2.37841415f, 2.448107f,
    2.51984215f, 2.59367919f, 2.66967964f, 2.7479074f, 2.82842708f, 2.91130638f, 2.99661422f, 3.08442163f,
    3.17480206f, 3.26783085f, 3.36358571f, 3.46214628f, 3.56359482f, 3.6680162f, 3.7754972f, 3.88612771f,
    4.0f, 4.11720896f, 4.23785257f, 4.36203098f, 4.48984814f, 4.62141085f, 4.75682831f, 4.89621401f,
    5.0396843f, 5.18735838f, 5.33935928f, 5.4958148f, 5.65685415f, 5.82261276f, 5.99322844f, 6.16884327f,
    6.34960413f, 6.5356617f, 6.72717142f, 6.92429256f, 7.12718964f, 7.33603239f, 7.5509944f, 7.77225542f,
    8.0f, 8.23441792f, 8.47570515f, 8.72406197f, 8.97969627f, 9.24282169f, 9.51365662f, 9.79242802f,
    10.0793686f, 10.3747168f, 10.6787186f, 10.9916296f, 11.3137083f, 11.6452255f, 11.9864569f, 12.3376865f,
    12.6992083f, 13.0713234f, 13.4543428f, 13.8485851f, 14.2543793f, 14.6720648f, 15.1019888f, 15.5445108f,
    16.0f, 16.4688358f, 16.9514103f, 17.4481239f, 17.9593925f, 18.4856434f, 19.0273132f, 19.584856f,
    20.1587372f, 20.7494335f, 21.3574371f, 21.9832592f, 22.6274166f, 23.290451f, 23.9729137f, 24.6753731f,
    25.3984165f, 26.1426468f, 26.9086857f, 27.6971703f, 28.5087585f, 29.3441296f, 30.2039776f, 31.0890217f,
    32.0f, 32.9376717f, 33.9028206f, 34.8962479f, 35.9187851f, 36.9712868f, 38.0546265f, 39.1697121f,
};

__host__ __device__ __forceinline__ float gain(int i) {
    return i == 0 ? 0.62f : i == 1 ? 0.86f : i == 2 ? 1.12f : 1.48f;
}

// Read 4 bytes at a 2-byte-aligned address.
__host__ __device__ __forceinline__ std::uint32_t u32_a2(const std::uint8_t* p) {
    const auto* h = reinterpret_cast<const std::uint16_t*>(p);
    return std::uint32_t(h[0]) | (std::uint32_t(h[1]) << 16);
}

// 4 packed bytes each mapped to their signed trit (-1 -> 0xFF, 0 -> 0x00, 1 -> 0x01).
// Even bytes (0, 2) and odd bytes (1, 3) are multiplied in 16-bit lanes so no lane carries into
// the next, then the four trit bytes are gathered by a byte permute. `p` is 3^d as a word so
// callers can pick it without a table lookup or branch.
__host__ __device__ __forceinline__ std::uint32_t digit_signed_p(std::uint32_t word,
                                                               std::uint32_t p) {
#ifdef __CUDA_ARCH__
    const std::uint32_t lo = ((word & 0x00FF00FFu) * p) & 0x00FF00FFu;
    const std::uint32_t hi = (((word >> 8) & 0x00FF00FFu) * p) & 0x00FF00FFu;
    const std::uint32_t t  = __byte_perm(lo * 3u + 0x7F007F00u, hi * 3u + 0x7F007F00u, 0x7351);
    return t ^ 0x80808080u;
#else
    std::uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t q = ((word >> (8 * i)) & 0xFFu) * p & 0xFFu;
        const int trit        = int((q * 3u) >> 8) - 1;
        out |= (std::uint32_t(trit) & 0xFFu) << (8 * i);
    }
    return out;
#endif
}

__host__ __device__ __forceinline__ std::uint32_t pow3(int d) {
    return d == 0 ? 1u : d == 1 ? 3u : d == 2 ? 9u : d == 3 ? 27u : 81u;
}

__host__ __device__ __forceinline__ std::uint32_t digit_signed(std::uint32_t word, int power) {
    return digit_signed_p(word, pow3(power));
}

// 16 bytes at a 2-byte-aligned address as four 32-bit words, branchless for a warp whose lanes
// mix both alignments: four aligned 32-bit loads with the 16-bit head folded in by select and
// funnel shifts. Reads at most two bytes past the 16-byte window (always inside the 58-byte block
// for the chunk offsets this serves).
__device__ __forceinline__ void load16(const std::uint8_t* p, std::uint32_t (&w)[4]) {
    const auto address     = reinterpret_cast<std::uintptr_t>(p);
    const bool shifted     = (address & 2u) != 0;
    const auto* q          = reinterpret_cast<const std::uint32_t*>((address + 2) & ~std::uintptr_t(3));
    const std::uint32_t q0 = __ldg(q + 0), q1 = __ldg(q + 1), q2 = __ldg(q + 2), q3 = __ldg(q + 3);
    const std::uint32_t lo = *reinterpret_cast<const std::uint16_t*>(p);
    w[0]                   = shifted ? (lo | (q0 << 16)) : q0;
    w[1]                   = shifted ? __funnelshift_r(q0, q1, 16) : q1;
    w[2]                   = shifted ? __funnelshift_r(q1, q2, 16) : q2;
    w[3]                   = shifted ? __funnelshift_r(q2, q3, 16) : q3;
}

// Slice u (0..7) of block b: 32 values starting at 32*u. w[0..3] are the 16 trits of chunk 2u
// (4 int8x4 words), w[4..7] those of chunk 2u+1; f0, f1 are their respective gain*scale factors.
// Branchless: both 16-byte loads are issued for every u (u >= 5 reads b+32 twice; qh's high words
// use u32_a2(b+48) with digits 0..3), so the lanes of a warp taking different u values stay
// converged.
__device__ __forceinline__ void slice(const std::uint8_t* b, int u, std::uint32_t (&w)[8],
                                      float& f0, float& f1) {
    const bool low = u < 5;
    const bool qh  = u == 7;
    std::uint32_t q0[4], q1[4];
    load16(b + (low ? 0 : 32), q0);
    load16(b + (low ? 16 : 32), q1);
    const std::uint32_t qh_word = u32_a2(b + 48);
    const std::uint32_t p0      = pow3(low ? u : 2 * (u - 5));
    const std::uint32_t p1      = qh ? 1u : pow3(low ? u : 2 * (u - 5) + 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) { w[i] = digit_signed_p(q0[i], p0); }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // qh: the four words of u32_a2(b+48) hold digit i of their four bytes; q0 == q1 == b+32.
        const std::uint32_t pow = qh ? pow3(i) : p1;
        w[4 + i] = digit_signed_p(qh ? qh_word : q1[i], pow);
    }
    const std::uint32_t gb = b[52 + (u >> 1)];
    const float sc         = kScale[b[56 + (u >> 2)]];
    const int sh           = 4 * (u & 1);
    f0                     = __fmul_rn(gain(int((gb >> sh) & 3u)), sc);
    f1                     = __fmul_rn(gain(int((gb >> (sh + 2)) & 3u)), sc);
}

// Scalar value e (0..255) of block b: float(trit) * (gain * scale) with fixed f32 product order.
__device__ __forceinline__ float value(const std::uint8_t* b, int e) {
    static const std::uint8_t kPow3[5] = {1, 3, 9, 27, 81};
    const int c = e >> 4, k = e & 15;
    int byte, d;
    if (c < 10) {
        byte = b[16 * (c & 1) + k];
        d    = c >> 1;
    } else if (c < 15) {
        byte = b[32 + k];
        d    = c - 10;
    } else {
        byte = b[48 + (k & 3)];
        d    = k >> 2;
    }
    const std::uint32_t q = (std::uint32_t(byte) * kPow3[d]) & 0xFFu;
    const int trit        = int((q * 3u) >> 8) - 1;
    const std::uint32_t gb = b[52 + (c >> 2)];
    const float a = __fmul_rn(gain(int((gb >> (2 * (c & 3))) & 3u)), kScale[b[56 + (c >> 3)]]);
    return __fmul_rn(float(trit), a);
}

} // namespace tq1_g
