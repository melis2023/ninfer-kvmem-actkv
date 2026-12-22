// --fast-prefill's routed experts on a card with E4M3 tensor cores (sm_89, Blackwell), apart from
// experts.cu so that only these kernels take the separate sm_89 image of a build that lists 86 and
// 89 (ninfer_cuda_fp8_units). The weights' layout is experts.cu's: 17-byte blocks of 32 columns, an
// E8M0 scale and 32 E2M1 codes, the low nibble of code byte j column j and its high nibble column
// j + 16.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"

#include <cuda_fp8.h>

#include <cstdint>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kRows = 64, kPairs = 128, kWarps = 8, kStages = 3, kBlock = 17;

// --fast-prefill on a card with E4M3 tensor cores (sm_89, Blackwell): a prompt call's routed
// experts as plain m16n8k32 E4M3 products that sum in FP32. A weight block enters as its codes
// times 2^(its exponent - the row's largest + 6) in E4M3, exact while the block lies within 11
// binades of the row's largest scale and rounded (subnormal) below, and the row's factor
// 2^(largest - 133) joins its sums at the end. A token's up inputs enter as E4M3 values of one
// FP32 scale, their largest magnitude over 448. The middle, the squared ReLU of a value clamped
// to 16 and so at most 256, is rounded to BF16 as the default route stores it and then to E4M3
// without a scale. Against the default route on random MXFP4 banks and normal inputs (lab
// microbenchmark, 2,048 and 8,192 tokens, uniform and two recorded layers' routes) the up and
// down products together took 0.59-0.69x the time on an RTX 4090 and 0.68-0.74x on an RTX 5090,
// the products 4.1% from the BF16 route's in relative RMS. Blackwell's block-scaled
// kind::mxf8f6f4 form (the stored E2M1 codes with their E8M0 scales, the inputs and the middle in
// E4M3 with a scale a 32 columns) was as close and 0-7% slower there. FP16 products with FP16
// sums took 0.88-1.02x the default route's time on an RTX 3090, 4090 and 5090, and int8 ones with
// a scale a 32 columns 0.88-1.03x; the int8 route with a factor a row (experts_i8.cu) took
// 0.68-0.75x on an RTX 4090.
constexpr int kF8Blocks = 2, kF8Cols = 32 * kF8Blocks, kF8Pitch = kF8Cols + 16;

__device__ __forceinline__ unsigned e4m3_byte(float v) {
    return unsigned(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

// The E4M3 byte of E2M1 magnitude `idx` (0, .5, 1, 1.5, 2, 3, 4, 6) times 2^k, k at most 6.
__device__ __forceinline__ unsigned e4m3_entry(int idx, int k) {
    const int exponent = k + (idx >> 1) - 1 + 7, mant = (idx & 1) && idx > 1 ? 4 : 0;
    if (exponent >= 1) { return unsigned(exponent << 3 | mant); }
    const int sh = 1 - exponent;
    return sh > 4 ? 0u : unsigned(((8 + mant) + (1 << (sh - 1))) >> sh);
}

// The byte_perm tables of the magnitudes times 2^k: 0, .5, 1, 1.5 in `lo`, 2, 3, 4, 6 in `hi`.
__device__ __forceinline__ void e4m3_table(int k, unsigned& lo, unsigned& hi) {
    if (k >= -5) {
        const unsigned kk = (unsigned(k << 3) & 0xFFu) * 0x01010101u;
        lo                = __vadd4(0x3C383000u, kk & 0xFFFFFF00u);
        hi                = __vadd4(0x4C484440u, kk);
    } else {
        lo = e4m3_entry(1, k) << 8 | e4m3_entry(2, k) << 16 | e4m3_entry(3, k) << 24;
        hi = e4m3_entry(4, k) | e4m3_entry(5, k) << 8 | e4m3_entry(6, k) << 16 |
             e4m3_entry(7, k) << 24;
    }
}

// The codes in the low nibbles of four bytes as four E4M3 bytes through the tables.
__device__ __forceinline__ unsigned e4m3_codes(unsigned nibbles, unsigned lo, unsigned hi) {
    const unsigned pick = nibbles & 0x07070707u;
    const unsigned sel  = __byte_perm(pick | (pick >> 4), 0, 0x4420) & 0x7777u;
    return __byte_perm(lo, hi, sel) | ((nibbles << 4) & 0x80808080u);
}

// A token's K up inputs as E4M3 codes of one FP32 scale, a warp a token.
template <int K>
__global__ void __launch_bounds__(256)
    e4m3_tokens_kernel(const B* __restrict__ x, unsigned char* __restrict__ q,
                       float* __restrict__ scales, int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int t = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (t >= tokens) { return; }
    constexpr int kPer = K / 32;
    float v[kPer], amax = 0.f;
#    pragma unroll
    for (int j = 0; j < kPer; ++j) {
        v[j] = __bfloat162float(x[std::int64_t(t) * K + 32 * j + lane]);
        amax = fmaxf(amax, fabsf(v[j]));
    }
#    pragma unroll
    for (int o = 16; o > 0; o >>= 1) { amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o)); }
    const float scale = amax > 0.f ? amax / 448.f : 1.f, inv = 1.f / scale;
#    pragma unroll
    for (int j = 0; j < kPer; ++j) {
        q[std::int64_t(t) * K + 32 * j + lane] = static_cast<unsigned char>(e4m3_byte(v[j] * inv));
    }
    if (lane == 0) { scales[t] = scale; }
#endif
}

// Block (row tile, active slot) as grouped_kernel's: Rows rows of one expert against its pairs, 128
// at a time for 64 rows and 64 for 128; a step takes two blocks of 32 columns, the weights through
// registers two steps ahead and the inputs' codes in three cp.async stages. The up products write
// the middle's E4M3 codes, the down products BF16 rows.
template <int K, int N, bool Up, int Rows>
__global__ void __launch_bounds__(kWarps * 32, 2)
    e4m3_grouped_kernel(Weight base, const void* const* table, int count,
                        const int* __restrict__ bounds, const int* __restrict__ sorted,
                        const int* __restrict__ active, const int* __restrict__ active_count,
                        const unsigned char* __restrict__ xq, const float* __restrict__ xscale,
                        unsigned char* __restrict__ yq, B* __restrict__ y, int routes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int kTile = kRows * kPairs / Rows, kRowSets = Rows / 64, kRowWarps = Rows / 32;
    constexpr int kChunks = kF8Cols / 16;
    constexpr int kLoads  = (kTile * kChunks + kWarps * 32 - 1) / (kWarps * 32);
    static_assert(N % Rows == 0 && K % (2 * kF8Cols) == 0 && kRowWarps * kTile / 32 == kWarps);
    if (int(blockIdx.y) >= *active_count) { return; }
    constexpr int kSteps = K / kF8Cols, kStride = K / 32 * kBlock;
    __shared__ __align__(16) unsigned char ws[2][Rows][kF8Pitch];
    __shared__ __align__(16) unsigned char xs[kStages][kTile][kF8Pitch];
    __shared__ float rowf[Rows];
    const int e = active[blockIdx.y], begin = bounds[e], end = bounds[e + 1];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = warp % kRowWarps, wn = warp / kRowWarps, row0 = blockIdx.x * Rows;
    const int own = tid >> 2, quarter = tid & 3;
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += (row0 + own) * kStride + 1 + 4 * quarter;

    // The largest block exponent of each of the thread's rows, the four threads of a row sharing it.
    int emax[kRowSets];
#    pragma unroll
    for (int r = 0; r < kRowSets; ++r) {
        int m = 0;
        for (int b = quarter; b < K / 32; b += 4) {
            m = max(m, int(w[64 * r * kStride + b * kBlock - 1 - 4 * quarter]));
        }
        m       = max(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
        m       = max(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
        emax[r] = m;
        if (quarter == 0) { rowf[64 * r + own] = ldexpf(1.f, m - 133); }
    }

    struct Codes {
        unsigned low[kRowSets][kF8Blocks], high[kRowSets][kF8Blocks], scale[kRowSets][kF8Blocks];
    };
    const auto fetch = [&](Codes& c, int step) {
        if (step >= kSteps) { return; }
#    pragma unroll
        for (int r = 0; r < kRowSets; ++r) {
#    pragma unroll
            for (int b = 0; b < kF8Blocks; ++b) {
                const auto* row = w + 64 * r * kStride + (step * kF8Blocks + b) * kBlock;
                const auto at   = reinterpret_cast<std::uintptr_t>(row);
                c.low[r][b]     = *reinterpret_cast<const unsigned*>(at & ~std::uintptr_t(3));
                c.high[r][b]    = *reinterpret_cast<const unsigned*>((at + 3) & ~std::uintptr_t(3));
                c.scale[r][b]   = row[-1 - 4 * quarter];
            }
        }
    };
    const auto unpack = [&](const Codes& c, int step) {
        if (step >= kSteps) { return; }
#    pragma unroll
        for (int r = 0; r < kRowSets; ++r) {
#    pragma unroll
            for (int b = 0; b < kF8Blocks; ++b) {
                const auto* at       = w + 64 * r * kStride + (step * kF8Blocks + b) * kBlock;
                const unsigned shift = 8 * (unsigned(reinterpret_cast<std::uintptr_t>(at)) & 3);
                const unsigned codes = __funnelshift_rc(c.low[r][b], c.high[r][b], shift);
                unsigned char* row   = ws[step & 1][64 * r + own] + 32 * b;
                unsigned lo, hi;
                e4m3_table(int(c.scale[r][b]) - emax[r] + 6, lo, hi);
                *reinterpret_cast<unsigned*>(row + 4 * quarter)      = e4m3_codes(codes, lo, hi);
                *reinterpret_cast<unsigned*>(row + 16 + 4 * quarter) = e4m3_codes(codes >> 4, lo, hi);
            }
        }
    };
    for (int g = begin; g < end; g += kTile) {
        const int n = min(kTile, end - g);
        const unsigned char* from[kLoads];
#    pragma unroll
        for (int l = 0; l < kLoads; ++l) {
            const int c = tid + l * kWarps * 32, lp = c / kChunks, part = c % kChunks;
            from[l]     = nullptr;
            if (c < kTile * kChunks && lp < n) {
                const std::int64_t at = Up ? sorted[g + lp] / routes : sorted[g + lp];
                from[l]               = xq + at * K + 16 * part;
            }
        }
        const auto load = [&](int step) {
            if (step < kSteps) {
#    pragma unroll
                for (int l = 0; l < kLoads; ++l) {
                    const int c = tid + l * kWarps * 32, lp = c / kChunks, part = c % kChunks;
                    if (from[l]) {
                        ops::cp_async<16, ops::Cache::cg>(&xs[step % kStages][lp][16 * part],
                                                          from[l] + step * kF8Cols);
                    }
                }
            }
            ops::cp_commit();
        };
        const bool computes = 32 * wn < n;
        float acc[2][4][4];
#    pragma unroll
        for (int i = 0; i < 32; ++i) { acc[i / 16][i / 4 % 4][i % 4] = 0.f; }
        const auto run = [&](int step) {
            if (!computes) { return; }
            const auto& a_rows = ws[step & 1];
            const auto& b_rows = xs[step % kStages];
#    pragma unroll
            for (int kb = 0; kb < kF8Blocks; ++kb) {
                unsigned a[2][4], b[4][2];
#    pragma unroll
                for (int m = 0; m < 2; ++m) {
                    ops::ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                                     ops::smem_addr(&a_rows[32 * wm + 16 * m + (lane & 15)]
                                                           [32 * kb + 16 * (lane >> 4)]));
                    ops::ldmatrix_x4(
                        b[2 * m][0], b[2 * m][1], b[2 * m + 1][0], b[2 * m + 1][1],
                        ops::smem_addr(&b_rows[32 * wn + 16 * m + (lane & 7) + 8 * (lane >> 4)]
                                              [32 * kb + 16 * ((lane >> 3) & 1)]));
                }
#    pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float(&c)[4]        = acc[i / 4][i % 4];
                    const unsigned* am = a[i / 4];
                    const unsigned* bm = b[i % 4];
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                                 : "r"(am[0]), "r"(am[1]), "r"(am[2]), "r"(am[3]), "r"(bm[0]),
                                   "r"(bm[1]));
                }
            }
        };
        Codes even{}, odd{};
        __syncthreads();
        fetch(even, 0);
        fetch(odd, 1);
        load(0);
        load(1);
        unpack(even, 0);
        fetch(even, 2);
        const auto advance = [&](Codes& next, int step) {
            ops::cp_wait<kStages - 2>();
            __syncthreads();
            unpack(next, step + 1);
            fetch(next, step + 3);
            load(step + 2);
            run(step);
        };
        for (int step = 0; step < kSteps; step += 2) {
            advance(odd, step);
            advance(even, step + 1);
        }
        if (!computes) { continue; }
        float rf[4];
#    pragma unroll
        for (int i = 0; i < 4; ++i) { rf[i] = rowf[32 * wm + 16 * (i / 2) + 8 * (i % 2) + gid]; }
#    pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int p = 32 * wn + 8 * (j / 2) + 2 * tig + j % 2;
            if (p >= n) { continue; }
            const std::int64_t pair = sorted[g + p];
            if constexpr (Up) {
                const float ts     = xscale[pair / routes];
                unsigned char* out = yq + pair * N + row0 + 32 * wm + gid;
#    pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float sum = acc[i / 2][j / 2][2 * (i % 2) + j % 2] * rf[i] * ts;
                    out[16 * (i / 2) + 8 * (i % 2)] =
                        static_cast<unsigned char>(e4m3_byte(bf16_value(expert_relu2(sum))));
                }
            } else {
                B* out = y + pair * N + row0 + 32 * wm + gid;
#    pragma unroll
                for (int i = 0; i < 4; ++i) {
                    out[16 * (i / 2) + 8 * (i % 2)] =
                        __float2bfloat16_rn(acc[i / 2][j / 2][2 * (i % 2) + j % 2] * rf[i]);
                }
            }
        }
    }
#endif
}

} // namespace

template <class G>
void e4m3_experts(const Layer& l, const void* const* table, int count, const int* bounds,
                  const int* sorted, const int* active, const int* active_count, int slots,
                  const B* input, B* intermediate, B* products, int n, int routes,
                  cudaStream_t stream) {
    constexpr int latent = G::latent, width = G::width;
    // The middle's E4M3 codes, then the tokens' E4M3 inputs and their scales, in the place of the
    // BF16 middle (less than its bytes).
    auto* middle = reinterpret_cast<unsigned char*>(intermediate);
    auto* codes  = middle + std::size_t(n) * routes * width;
    auto* scales = reinterpret_cast<float*>(codes + std::size_t(n) * latent);
    e4m3_tokens_kernel<latent><<<(n + 7) / 8, 256, 0, stream>>>(input, codes, scales, n);
    e4m3_grouped_kernel<latent, width, true, 128><<<dim3(width / 128, slots), kWarps * 32, 0, stream>>>(
        l.w1, table, count, bounds, sorted, active, active_count, codes, scales, middle, nullptr,
        routes);
    e4m3_grouped_kernel<width, latent, false, kRows>
        <<<dim3(latent / kRows, slots), kWarps * 32, 0, stream>>>(
            l.w2, table, count, bounds, sorted, active, active_count, middle, nullptr, nullptr,
            products, routes);
    CUDA_CHECK(cudaGetLastError());
}

#define NINFER_MISTRAL5_E4M3_EXPERTS(G)                                                           \
    template void e4m3_experts<G>(const Layer&, const void* const*, int, const int*, const int*,  \
                                  const int*, const int*, int, const B*, B*, B*, int, int,        \
                                  cudaStream_t);
NINFER_MISTRAL5_E4M3_EXPERTS(Nano)
NINFER_MISTRAL5_E4M3_EXPERTS(Flash)
#undef NINFER_MISTRAL5_E4M3_EXPERTS
} // namespace ninfer::models::mistral5::kernels
