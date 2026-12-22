// --fast-prefill's routed experts on the Ampere tier's int8 tensor cores (sm_80, sm_86 and the
// cards that run their code), apart from experts.cu. The weights' layout is experts.cu's: 17-byte blocks of
// 32 columns, an E8M0 scale and 32 E2M1 codes, the low nibble of code byte j column j and its high
// nibble column j + 16.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"

#include <cstdint>

namespace ninfer::models::mistral5::kernels {
namespace {

// A prompt call's routed experts as m16n8k32 int8 products that sum exactly in int32. A weight
// block enters as its codes' magnitudes doubled (0, 1, 2, 3, 4, 6, 8, 12) times 2^(its exponent -
// the largest of its group + 3), at most 96 with the sign applied, so a block within three binades
// of its group's largest is exact and one four to seven binades below rounds its magnitudes half
// up (eight or more below: zero). An up row is one group, a down row a group a 128 columns: in the
// release's routed experts every block of an up row and 99.99% of the blocks of a whole down row
// lie within three binades of the row's largest (layers 3, 14 and 30). A token's up inputs enter
// as int8 codes of one FP32 scale, their largest magnitude over 127. The middle, the squared ReLU
// rounded to BF16 as the default route stores it, enters the down products as u8 codes with an
// FP32 scale a pair and 128 rows, their largest over 255. A group's int32 sums join FP32 sums
// times its row's factor and its input's scale. Against the default route on random MXFP4 banks
// and normal inputs (lab microbenchmark, 2,048 and 8,192 tokens, uniform and two recorded layers'
// routes) the up and down products together took 0.74-0.78x the time at 8,192 tokens on an RTX
// 3090 and 0.93-0.97x at 2,048, 0.83-0.87x and 0.74-0.91x on an A100 PCIe board with 126 SMs, the
// products 1.1-1.5% from the BF16 route's in relative RMS (a factor a 128 up columns instead:
// 0.80-0.82x and 1.0-1.3%). The E4M3 route was faster on an RTX 4090 (0.60-0.69x against
// 0.68-0.75x), so the cards with E4M3 tensor cores keep it. Sixteen warps a block of 128 rows and
// 128 pairs took 0.73-0.80x at 8,192 tokens and 1.03-1.11x at 2,048.
constexpr int kWarps = 8, kStages = 3, kBlock = 17, kShift = 3, kCols = 64, kPitch = kCols + 16;

// The int8 magnitudes of E2M1 codes 0-7 doubled, times 2^s (rounded half up below): 0, 1, 2, 3 in
// `lo` and 4, 6, 8, 12 in `hi`.
__device__ __forceinline__ void i8_table(int s, unsigned& lo, unsigned& hi) {
    if (s >= 0) {
        lo = 0x03020100u << s;
        hi = 0x0C080604u << s;
    } else if (s >= -4) {
        const int k        = -s;
        const unsigned add = (1u << (k - 1)) * 0x01010101u, mask = (0xFFu >> k) * 0x01010101u;
        lo                 = ((0x03020100u + add) >> k) & mask;
        hi                 = ((0x0C080604u + add) >> k) & mask;
    } else {
        lo = hi = 0u;
    }
}

// The codes in the low nibbles of four bytes as four int8 values through the tables.
__device__ __forceinline__ unsigned i8_codes(unsigned nibbles, unsigned lo, unsigned hi) {
    const unsigned pick = nibbles & 0x07070707u;
    const unsigned sel  = __byte_perm(pick | (pick >> 4), 0, 0x4420) & 0x7777u;
    const unsigned mag  = __byte_perm(lo, hi, sel);
    const unsigned neg  = ((nibbles >> 3) & 0x01010101u) * 0xFFu;
    return __vsub4(mag ^ neg, neg);
}

// The factor of a group whose largest block exponent is `ref`: 2^(ref - 127 - 1 - kShift).
__device__ __forceinline__ float i8_factor(int ref) {
    return ref > 1 + kShift ? __int_as_float((ref - 1 - kShift) << 23) : ldexpf(1.f, ref - 131);
}

// A token's K up inputs as int8 codes of one FP32 scale, a warp a token.
template <int K>
__global__ void __launch_bounds__(256)
    i8_tokens_kernel(const B* __restrict__ x, signed char* __restrict__ q,
                     float* __restrict__ scales, int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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
    const float scale = amax > 0.f ? amax / 127.f : 1.f, inv = 1.f / scale;
#    pragma unroll
    for (int j = 0; j < kPer; ++j) {
        q[std::int64_t(t) * K + 32 * j + lane] = static_cast<signed char>(__float2int_rn(v[j] * inv));
    }
    if (lane == 0) { scales[t] = scale; }
#endif
}

// The bytes of the inputs' cp.async stages, dynamic shared memory.
template <int Rows>
constexpr int i8_stage_bytes() {
    return kStages * (kWarps / (Rows / 32)) * 32 * kPitch;
}

// Block (row tile, active slot) as e4m3_grouped_kernel's: Rows rows of one expert against its
// pairs, 128 at a time for 64 rows and 64 for 128; a step takes two blocks of 32 columns, the
// weights through registers two steps ahead and the inputs' codes in three cp.async stages. The up
// products (128 rows, the middle's scale) write the middle's u8 codes and scales, the down products
// BF16 rows.
template <int K, int N, bool Up, int Rows>
__global__ void __launch_bounds__(kWarps * 32, 2)
    i8_grouped_kernel(Weight base, const void* const* table, int count,
                      const int* __restrict__ bounds, const int* __restrict__ sorted,
                      const int* __restrict__ active, const int* __restrict__ active_count,
                      const signed char* __restrict__ xq, const float* __restrict__ xscale,
                      unsigned char* __restrict__ yq, float* __restrict__ yscale,
                      B* __restrict__ y, int routes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kGroup = Up ? K : 128, kGroups = K / kGroup, kGroupSteps = kGroup / kCols;
    constexpr int kRowWarps = Rows / 32, kTile = (kWarps / kRowWarps) * 32, kRowSets = Rows / 64;
    constexpr int kChunks = kCols / 16;
    constexpr int kLoads  = (kTile * kChunks + kWarps * 32 - 1) / (kWarps * 32);
    constexpr int kSteps = K / kCols, kStride = K / 32 * kBlock;
    static_assert(N % Rows == 0 && K % kGroup == 0 && kGroupSteps % 2 == 0 && (!Up || Rows == 128));
    if (int(blockIdx.y) >= *active_count) { return; }
    __shared__ __align__(16) unsigned char ws[2][Rows][kPitch];
    extern __shared__ __align__(16) unsigned char stages[];
    auto& xs = *reinterpret_cast<unsigned char (*)[kStages][kTile][kPitch]>(stages);
    __shared__ unsigned char refs[Rows][kGroups];
    __shared__ float amax_s[Up ? kRowWarps : 1][Up ? kTile : 1];
    __shared__ int scale_at[kTile];
    const int e = active[blockIdx.y], begin = bounds[e], end = bounds[e + 1];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = warp % kRowWarps, wn = warp / kRowWarps, row0 = blockIdx.x * Rows;
    const int own = tid >> 2, quarter = tid & 3;
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * count + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += (row0 + own) * kStride + 1 + 4 * quarter;

    // Each group's largest block exponent of the thread's rows, the four threads of a row sharing it.
#    pragma unroll
    for (int r = 0; r < kRowSets; ++r) {
        for (int g = 0; g < kGroups; ++g) {
            int m = 0;
            for (int b = quarter; b < kGroup / 32; b += 4) {
                m = max(m, int(w[64 * r * kStride + (kGroup / 32 * g + b) * kBlock - 1 - 4 * quarter]));
            }
            m = max(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
            m = max(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
            if (quarter == 0) { refs[64 * r + own][g] = static_cast<unsigned char>(m); }
        }
    }

    struct Codes {
        unsigned low[kRowSets][2], high[kRowSets][2], scale[kRowSets][2];
    };
    const auto fetch = [&](Codes& c, int step) {
        if (step >= kSteps) { return; }
#    pragma unroll
        for (int r = 0; r < kRowSets; ++r) {
#    pragma unroll
            for (int b = 0; b < 2; ++b) {
                const auto* row = w + 64 * r * kStride + (step * 2 + b) * kBlock;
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
            const int ref = refs[64 * r + own][step / kGroupSteps];
#    pragma unroll
            for (int b = 0; b < 2; ++b) {
                const auto* at       = w + 64 * r * kStride + (step * 2 + b) * kBlock;
                const unsigned shift = 8 * (unsigned(reinterpret_cast<std::uintptr_t>(at)) & 3);
                const unsigned codes = __funnelshift_rc(c.low[r][b], c.high[r][b], shift);
                unsigned char* row   = ws[step & 1][64 * r + own] + 32 * b;
                unsigned lo, hi;
                i8_table(int(c.scale[r][b]) - ref + kShift, lo, hi);
                *reinterpret_cast<unsigned*>(row + 4 * quarter)      = i8_codes(codes, lo, hi);
                *reinterpret_cast<unsigned*>(row + 16 + 4 * quarter) = i8_codes(codes >> 4, lo, hi);
            }
        }
    };
    for (int g = begin; g < end; g += kTile) {
        const int n = min(kTile, end - g);
        const signed char* from[kLoads];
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
                                                          from[l] + step * kCols);
                    }
                }
            }
            ops::cp_commit();
        };
        const bool computes = 32 * wn < n;
        int acc[2][4][4];
        float sum[2][4][4];
#    pragma unroll
        for (int i = 0; i < 32; ++i) {
            acc[i / 16][i / 4 % 4][i % 4] = 0;
            sum[i / 16][i / 4 % 4][i % 4] = 0.f;
        }
        const auto run = [&](int step) {
            if (!computes) { return; }
            const auto& a_rows = ws[step & 1];
            const auto& b_rows = xs[step % kStages];
#    pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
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
                    int(&c)[4]         = acc[i / 4][i % 4];
                    const unsigned* am = a[i / 4];
                    const unsigned* bm = b[i % 4];
                    if constexpr (Up) {
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                                     : "r"(am[0]), "r"(am[1]), "r"(am[2]), "r"(am[3]),
                                       "r"(bm[0]), "r"(bm[1]));
                    } else {
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                                     : "r"(am[0]), "r"(am[1]), "r"(am[2]), "r"(am[3]),
                                       "r"(bm[0]), "r"(bm[1]));
                    }
                }
            }
        };
        // A group's int32 sums into the FP32 sums, times the rows' factors and the inputs' scales.
        const auto fold = [&](int group) {
            if (!computes) { return; }
            float rf[4], xf[8];
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                rf[i] = i8_factor(refs[32 * wm + 16 * (i / 2) + 8 * (i % 2) + gid][group]);
            }
#    pragma unroll
            for (int j = 0; j < 8; ++j) {
                xf[j] = xscale[scale_at[32 * wn + 8 * (j / 2) + 2 * tig + j % 2] + group];
            }
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
#    pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int& c   = acc[i / 2][j / 2][2 * (i % 2) + j % 2];
                    float& s = sum[i / 2][j / 2][2 * (i % 2) + j % 2];
                    s        = fmaf(float(c), rf[i] * xf[j], s);
                    c        = 0;
                }
            }
        };
        Codes even{}, odd{};
        __syncthreads();
        // The rows of the tile's pairs' input scales, read after the barrier that ends the previous
        // tile.
        for (int p = tid; p < kTile; p += kWarps * 32) {
            const int pair = sorted[g + min(p, n - 1)];
            scale_at[p]    = (Up ? pair / routes : pair) * kGroups;
        }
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
            if ((step + 2) % kGroupSteps == 0) { fold((step + 2) / kGroupSteps - 1); }
        }
        if constexpr (Up) {
            // The middle of the block's 128 rows: the BF16-rounded squared ReLU as u8 codes of one
            // scale a pair, its largest value over 255.
            float most[8];
#    pragma unroll
            for (int j = 0; j < 8; ++j) {
                float m = 0.f;
#    pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float& s = sum[i / 2][j / 2][2 * (i % 2) + j % 2];
                    s        = bf16_value(expert_relu2(s));
                    m        = fmaxf(m, s);
                }
                m       = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
                m       = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 8));
                m       = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 16));
                most[j] = m;
            }
            if (computes && gid == 0) {
#    pragma unroll
                for (int j = 0; j < 8; ++j) {
                    amax_s[wm][32 * wn + 8 * (j / 2) + 2 * tig + j % 2] = most[j];
                }
            }
            __syncthreads();
            if (!computes) { continue; }
#    pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int p = 32 * wn + 8 * (j / 2) + 2 * tig + j % 2;
                float m     = 0.f;
#    pragma unroll
                for (int r = 0; r < kRowWarps; ++r) { m = fmaxf(m, amax_s[r][p]); }
                if (p >= n) { continue; }
                const std::int64_t pair = sorted[g + p];
                const float scale = m > 0.f ? m / 255.f : 1.f, inv = 1.f / scale;
                unsigned char* out = yq + pair * N + row0 + 32 * wm + gid;
#    pragma unroll
                for (int i = 0; i < 4; ++i) {
                    out[16 * (i / 2) + 8 * (i % 2)] = static_cast<unsigned char>(
                        __float2int_rn(sum[i / 2][j / 2][2 * (i % 2) + j % 2] * inv));
                }
                if (wm == 0 && gid == 0) { yscale[pair * (N / 128) + row0 / 128] = scale; }
            }
        } else {
            if (!computes) { continue; }
#    pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int p = 32 * wn + 8 * (j / 2) + 2 * tig + j % 2;
                if (p >= n) { continue; }
                const std::int64_t pair = sorted[g + p];
                B* out                  = y + pair * N + row0 + 32 * wm + gid;
#    pragma unroll
                for (int i = 0; i < 4; ++i) {
                    out[16 * (i / 2) + 8 * (i % 2)] =
                        __float2bfloat16_rn(sum[i / 2][j / 2][2 * (i % 2) + j % 2]);
                }
            }
        }
    }
#endif
}

} // namespace

template <class G>
void i8_experts(const Layer& l, const void* const* table, int count, const int* bounds,
                const int* sorted, const int* active, const int* active_count, int slots,
                const B* input, B* intermediate, B* products, int n, int routes,
                cudaStream_t stream) {
    constexpr int latent = G::latent, width = G::width;
    // The middle's u8 codes, the tokens' int8 inputs, their scales and the middle's scales, in the
    // place of the BF16 middle (less than its bytes).
    const std::size_t pairs = std::size_t(n) * routes;
    auto* middle            = reinterpret_cast<unsigned char*>(intermediate);
    auto* codes             = reinterpret_cast<signed char*>(middle + pairs * width);
    auto* scales            = reinterpret_cast<float*>(codes + std::size_t(n) * latent);
    auto* middle_scales     = scales + n;
    static constexpr auto up   = i8_grouped_kernel<latent, width, true, 128>;
    static constexpr auto down = i8_grouped_kernel<width, latent, false, 64>;
    constexpr int up_bytes = i8_stage_bytes<128>(), down_bytes = i8_stage_bytes<64>();
    static const bool attributes = [] {
        CUDA_CHECK(cudaFuncSetAttribute(up, cudaFuncAttributeMaxDynamicSharedMemorySize, up_bytes));
        CUDA_CHECK(
            cudaFuncSetAttribute(down, cudaFuncAttributeMaxDynamicSharedMemorySize, down_bytes));
        return true;
    }();
    (void)attributes;
    i8_tokens_kernel<latent><<<(n + 7) / 8, 256, 0, stream>>>(input, codes, scales, n);
    up<<<dim3(width / 128, slots), kWarps * 32, up_bytes, stream>>>(
        l.w1, table, count, bounds, sorted, active, active_count, codes, scales, middle,
        middle_scales, nullptr, routes);
    down<<<dim3(latent / 64, slots), kWarps * 32, down_bytes, stream>>>(
        l.w2, table, count, bounds, sorted, active, active_count,
        reinterpret_cast<const signed char*>(middle), middle_scales, nullptr, nullptr, products,
        routes);
    CUDA_CHECK(cudaGetLastError());
}

#define NINFER_MISTRAL5_I8_EXPERTS(G)                                                             \
    template void i8_experts<G>(const Layer&, const void* const*, int, const int*, const int*,    \
                                const int*, const int*, int, const B*, B*, B*, int, int,          \
                                cudaStream_t);
NINFER_MISTRAL5_I8_EXPERTS(Nano)
NINFER_MISTRAL5_I8_EXPERTS(Flash)
#undef NINFER_MISTRAL5_I8_EXPERTS
} // namespace ninfer::models::mistral5::kernels
