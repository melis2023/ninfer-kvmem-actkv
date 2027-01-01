#pragma once

// PTQ1_0's products of 2 to 20 q8 activation columns on the integer tensor cores (sm_80 and newer;
// ggml_bridge_ptq1.cuh's lane-per-block kernel takes one column, and up to eight on the older
// targets). A measured profile can select a register ring for one tile or a
// shared-memory ring for two or three tiles. The reduction order stays the same.

#include "ggml_bridge_ptq1.cuh"

namespace ninfer::ops::gguf::detail::ptq1::tc {

__device__ __forceinline__ void mma(int (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                    std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                    std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a0;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)b0;
    (void)b1;
#endif
}

inline constexpr int kWarps          = 8;
inline constexpr int kThreads        = kWarps * 32;
inline constexpr int kStages         = 2;
inline constexpr int kMaxColumnTiles = 3;
inline constexpr int kMaxColumns     = 20;
static_assert(kMaxColumns <= 8 * kMaxColumnTiles);

struct Words {
    std::uint32_t own, side, tail;
};

__device__ __forceinline__ Words load_words(const std::uint8_t* row, int block, int c, int h) {
    const auto* w = reinterpret_cast<const unsigned int*>(row + std::int64_t(block) * kBlockBytes);
    return {__ldg(w + c), __ldg(w + 4 + h), __ldg(w + 6)};
}

// The compiled route's decode.
__device__ __forceinline__ void decode(const Words& w, int h, int o, std::uint32_t (&a)[4],
                                       std::uint32_t (&b)[4]) {
    Walk own = start(w.own);
    a[0]     = next(own);
    b[0]     = next(own);
    a[1]     = next(own);
    b[1]     = next(own);
    a[2]     = next<true>(own);
    Walk side              = start(w.side);
    const std::uint32_t x0 = next(side);
    const std::uint32_t x1 = next(side);
    const std::uint32_t x2 = next(side);
    const std::uint32_t x3 = next(side);
    const std::uint32_t x4 = next<true>(side);
    const std::uint32_t q  = (__byte_perm(w.tail, 0, 0x4140) * (h != 0 ? 9u : 1u)) & 0x00FF00FFu;
    const std::uint32_t p0 = q * 3u;
    const std::uint32_t p1 = (p0 & 0x00FF00FFu) * 3u;
    const std::uint32_t qh = __byte_perm(p0, p1, 0x7531);
    b[2]                   = o != 0 ? x1 : x0;
    a[3]                   = o != 0 ? x3 : x2;
    b[3]                   = o != 0 ? qh : x4;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        a[s] = std::uint32_t(to_signed(a[s]));
        b[s] = std::uint32_t(to_signed(b[s]));
    }
}

__device__ __forceinline__ float block_scale(const Words& w) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(w.tail >> 16)));
}

__device__ __forceinline__ float block_scale_tail(std::uint32_t tail) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(tail >> 16)));
}

// Fast algebraic decode helpers of the staged schedules.
template <bool Last = false>
__device__ __forceinline__ std::uint32_t next_signed(Walk& w) {
    const std::uint32_t lo = w.lo * 3u + 0x7F007F00u;
    const std::uint32_t hi = w.hi * 3u + 0x7F007F00u;
    if constexpr (!Last) {
        w.lo = lo & 0x00FF00FFu;
        w.hi = hi & 0x00FF00FFu;
    }
    return __byte_perm(lo, hi, 0x7531) ^ 0x80808080u;
}

__device__ __forceinline__ std::uint32_t next_signed_step9(Walk& w) {
    const std::uint32_t lo = w.lo * 3u + 0x7F007F00u;
    const std::uint32_t hi = w.hi * 3u + 0x7F007F00u;
    w.lo                   = (w.lo * 9u) & 0x00FF00FFu;
    w.hi                   = (w.hi * 9u) & 0x00FF00FFu;
    return __byte_perm(lo, hi, 0x7531) ^ 0x80808080u;
}

__device__ __forceinline__ Walk start_side(std::uint32_t word, std::uint32_t m0) {
    Walk s = start(word);
    s.lo   = (s.lo * m0) & 0x00FF00FFu;
    s.hi   = (s.hi * m0) & 0x00FF00FFu;
    return s;
}

__device__ __forceinline__ std::uint32_t decode_b3(const Walk& side, std::uint32_t tail, int o,
                                                   std::uint32_t mx, std::uint32_t my) {
    const std::uint32_t q  = __byte_perm(tail, 0, 0x4140);
    const std::uint32_t sx = o != 0 ? q : side.lo;
    const std::uint32_t sy = o != 0 ? q : side.hi;
    const std::uint32_t x  = (sx * mx) & 0x00FF00FFu;
    const std::uint32_t y  = (sy * my) & 0x00FF00FFu;
    return __byte_perm(x * 3u + 0x7F007F00u, y * 3u + 0x7F007F00u, 0x7531) ^ 0x80808080u;
}

__device__ __forceinline__ void decode_fast(const Words& w, int o, std::uint32_t m0,
                                            std::uint32_t mx, std::uint32_t my,
                                            std::uint32_t (&a)[4], std::uint32_t (&b)[4]) {
    Walk own  = start(w.own);
    a[0]      = next_signed(own);
    b[0]      = next_signed(own);
    a[1]      = next_signed(own);
    b[1]      = next_signed(own);
    a[2]      = next_signed<true>(own);
    Walk side = start_side(w.side, m0);
    b[2]      = next_signed_step9(side);
    a[3]      = next_signed<true>(side);
    b[3]      = decode_b3(side, w.tail, o, mx, my);
}

struct StageTile {
    std::uint32_t own[2][8][4];
    std::uint32_t extra[2][8][4];
};

template <int kTiles>
__device__ __forceinline__ void load_stage(StageTile (&dst)[kTiles],
                                           const std::uint8_t* const (&row)[kTiles][2], int block,
                                           int g, int c) {
    const std::int64_t off = std::int64_t(block) * kBlockBytes;
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const std::uint8_t* w = row[t][r] + off;
            cp_async_ca_4(&dst[t].own[r][g][c], w + 4 * c);
            if (c < 3) { cp_async_ca_4(&dst[t].extra[r][g][c], w + 4 * (4 + c)); }
        }
    }
}

template <int S>
__device__ __forceinline__ float unpack_dx(std::uint32_t d01, std::uint32_t d23) {
    if constexpr (S == 0) {
        return __half2float(__ushort_as_half(static_cast<unsigned short>(d01 & 0xFFFFu)));
    } else if constexpr (S == 1) {
        return __half2float(__ushort_as_half(static_cast<unsigned short>(d01 >> 16)));
    } else if constexpr (S == 2) {
        return __half2float(__ushort_as_half(static_cast<unsigned short>(d23 & 0xFFFFu)));
    } else {
        return __half2float(__ushort_as_half(static_cast<unsigned short>(d23 >> 16)));
    }
}

template <int S, int NT, int kTiles>
__device__ __forceinline__ void step_slice(const VecArgs& p, int columns, int slices, int b, int g,
                                           int c, int h, int o, std::uint32_t m0, std::uint32_t mx,
                                           std::uint32_t my, const StageTile (&st)[kTiles],
                                           Walk (&wk)[kTiles][2],
                                           const std::uint32_t (&dx_lo)[NT][2],
                                           const std::uint32_t (&dx_hi)[NT][2],
                                           float (&part)[kTiles][NT][4],
                                           float (&acc)[kTiles][NT][4]) {
    const int off_a = (S == 0)   ? (4 * c)
                      : (S == 1) ? (32 + 4 * c)
                      : (S == 2) ? (64 + 4 * c)
                                 : (96 + 8 * o + 4 * h);
    const int off_b = (S == 0)   ? (16 + 4 * c)
                      : (S == 1) ? (48 + 4 * c)
                      : (S == 2) ? (80 + 8 * o + 4 * h)
                                 : (112 + 8 * o + 4 * h);

    std::uint32_t xa[NT], xb[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int col         = min(8 * n + g, columns - 1);
        const std::int8_t* at = p.qs + std::int64_t(col) * p.k + kBlockValues * b;
        xa[n]                 = __ldg(reinterpret_cast<const unsigned int*>(at + off_a));
        xb[n]                 = __ldg(reinterpret_cast<const unsigned int*>(at + off_b));
    }

#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
        std::uint32_t a0, a1, a2, a3;
        std::uint32_t tail0 = 0, tail1 = 0;
        if constexpr (S == 0 || S == 1) {
            a0 = next_signed(wk[t][0]);
            a2 = next_signed(wk[t][0]);
            a1 = next_signed(wk[t][1]);
            a3 = next_signed(wk[t][1]);
        } else if constexpr (S == 2) {
            a0       = next_signed<true>(wk[t][0]);
            a1       = next_signed<true>(wk[t][1]);
            wk[t][0] = start_side(st[t].extra[0][g][h], m0);
            wk[t][1] = start_side(st[t].extra[1][g][h], m0);
            a2       = next_signed_step9(wk[t][0]);
            a3       = next_signed_step9(wk[t][1]);
        } else {
            a0    = next_signed<true>(wk[t][0]);
            a1    = next_signed<true>(wk[t][1]);
            tail0 = st[t].extra[0][g][2];
            tail1 = st[t].extra[1][g][2];
            a2    = decode_b3(wk[t][0], tail0, o, mx, my);
            a3    = decode_b3(wk[t][1], tail1, o, mx, my);
        }

#pragma unroll
        for (int n = 0; n < NT; ++n) {
            int q4[4] = {0, 0, 0, 0};
            mma(q4, a0, a1, a2, a3, xa[n], xb[n]);
            float d_act[2];
            if constexpr (NT <= 2) {
                d_act[0] = unpack_dx<S>(dx_lo[n][0], dx_hi[n][0]);
                d_act[1] = unpack_dx<S>(dx_lo[n][1], dx_hi[n][1]);
            } else {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col             = min(8 * n + 2 * c + j, columns - 1);
                    const unsigned short hval = __ldg(reinterpret_cast<const unsigned short*>(
                        p.ds + std::int64_t(col) * slices + 4 * b + S));
                    d_act[j]                  = __half2float(__ushort_as_half(hval));
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                part[t][n][i] = fmaf(float(q4[i]), d_act[i & 1], part[t][n][i]);
            }
        }

        if constexpr (S == 3) {
            const float d0 = block_scale_tail(tail0), d1 = block_scale_tail(tail1);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                acc[t][n][0] = fmaf(d0, part[t][n][0], acc[t][n][0]);
                acc[t][n][1] = fmaf(d0, part[t][n][1], acc[t][n][1]);
                acc[t][n][2] = fmaf(d1, part[t][n][2], acc[t][n][2]);
                acc[t][n][3] = fmaf(d1, part[t][n][3], acc[t][n][3]);
            }
        }
    }
}

[[nodiscard]] __host__ __device__ inline int groups(int rows, bool fused, int tiles) {
    return fused ? (rows + 15) / 16 : (rows + 16 * tiles - 1) / (16 * tiles);
}

// The compiled route's product.
template <int NT, bool Fused, int D, int kTiles>
__device__ __forceinline__ void product(const VecArgs& p, int group, int columns) {
    static_assert(!Fused || kTiles == 2, "a fused group is a gate tile and its up tile");
    __shared__ float partial[kWarps][kTiles][NT][32][4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, c = lane & 3, h = c >> 1, o = c & 1;
    const int nb     = p.k / kBlockValues;
    const int slices = p.k / 32;
    const int first  = int(std::int64_t(warp) * nb / kWarps);
    const int last   = int(std::int64_t(warp + 1) * nb / kWarps);

    const std::uint8_t* row[kTiles][2];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int at;
            if constexpr (Fused) {
                at = min(16 * group + g + 8 * r, p.rows - 1) + t * p.rows;
            } else {
                at = min(16 * kTiles * group + 16 * t + g + 8 * r, p.rows - 1);
            }
            row[t][r] = p.weight + std::int64_t(at) * p.row_bytes;
        }
    }
    const int off_a[4] = {4 * c, 32 + 4 * c, 64 + 4 * c, 96 + 8 * o + 4 * h};
    const int off_b[4] = {16 + 4 * c, 48 + 4 * c, 80 + 8 * o + 4 * h, 112 + 8 * o + 4 * h};
    const std::int8_t* bq[NT];
    const half2* sd[NT][2];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        bq[n] = p.qs + std::int64_t(min(8 * n + g, columns - 1)) * p.k;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            sd[n][j] = p.ds + std::int64_t(min(8 * n + 2 * c + j, columns - 1)) * slices;
        }
    }

    float acc[kTiles][NT][4];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[t][n][i] = 0.0f; }
        }
    }
    Words ring[D][kTiles][2];
#pragma unroll
    for (int q = 0; q < D; ++q) {
        if (first + q < last) {
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
#pragma unroll
                for (int r = 0; r < 2; ++r) { ring[q][t][r] = load_words(row[t][r], first + q, c, h); }
            }
        }
    }
    ninfer::pdl::arch_enter();
    for (int b0 = first; b0 < last; b0 += D) {
#pragma unroll
        for (int q = 0; q < D; ++q) {
            const int b = b0 + q;
            if (b >= last) { break; }
            Words cur[kTiles][2];
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
#pragma unroll
                for (int r = 0; r < 2; ++r) { cur[t][r] = ring[q][t][r]; }
            }
            if (b + D < last) {
#pragma unroll
                for (int t = 0; t < kTiles; ++t) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) { ring[q][t][r] = load_words(row[t][r], b + D, c, h); }
                }
            }
            std::uint32_t xa[NT][4], xb[NT][4];
            float dx[NT][2][4];
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const std::int8_t* at = bq[n] + kBlockValues * b;
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    xa[n][s] = __ldg(reinterpret_cast<const unsigned int*>(at + off_a[s]));
                    xb[n][s] = __ldg(reinterpret_cast<const unsigned int*>(at + off_b[s]));
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(sd[n][j] + 4 * b));
                    dx[n][j][0]   = __low2float(*reinterpret_cast<const half2*>(&v.x));
                    dx[n][j][1]   = __low2float(*reinterpret_cast<const half2*>(&v.y));
                    dx[n][j][2]   = __low2float(*reinterpret_cast<const half2*>(&v.z));
                    dx[n][j][3]   = __low2float(*reinterpret_cast<const half2*>(&v.w));
                }
            }
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                std::uint32_t a0[4], a1[4], a2[4], a3[4];
                decode(cur[t][0], h, o, a0, a2);
                decode(cur[t][1], h, o, a1, a3);
                const float d0 = block_scale(cur[t][0]), d1 = block_scale(cur[t][1]);
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        int q4[4] = {0, 0, 0, 0};
                        mma(q4, a0[s], a1[s], a2[s], a3[s], xa[n][s], xb[n][s]);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            part[i] = fmaf(float(q4[i]), dx[n][i & 1][s], part[i]);
                        }
                    }
                    acc[t][n][0] = fmaf(d0, part[0], acc[t][n][0]);
                    acc[t][n][1] = fmaf(d0, part[1], acc[t][n][1]);
                    acc[t][n][2] = fmaf(d1, part[2], acc[t][n][2]);
                    acc[t][n][3] = fmaf(d1, part[3], acc[t][n][3]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { partial[warp][t][n][lane][i] = acc[t][n][i]; }
        }
    }
    __syncthreads();
    constexpr int kOutputs = (Fused ? 1 : kTiles) * NT * 32 * 4;
    for (int e = threadIdx.x; e < kOutputs; e += kThreads) {
        const int i   = e & 3;
        const int ln  = (e >> 2) & 31;
        const int n   = (e >> 7) % NT;
        const int t   = (e >> 7) / NT;
        const int col = 8 * n + 2 * (ln & 3) + (i & 1);
        const int r   = (ln >> 2) + 8 * (i >> 1);
        if (col >= columns) { continue; }
        float x = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { x += partial[w][t][n][ln][i]; }
        if constexpr (Fused) {
            const int out_row = 16 * group + r;
            if (out_row >= p.rows) { continue; }
            float up = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { up += partial[w][1][n][ln][i]; }
            vec_store(p.out, out_row, col, vec_gate(x, p.out.activation) * up);
        } else {
            const int out_row = 16 * kTiles * group + 16 * t + r;
            if (out_row >= p.rows) { continue; }
            vec_store(p.out, out_row, col, x);
        }
    }
}

// The staged schedule's NT=1 register-ring path (D=2, Tiles=2, fast algebraic decode, 128 regs = 2 CTAs/SM).
template <bool Fused>
__device__ __forceinline__ void product_register_ring(const VecArgs& p, int group, int columns) {
    constexpr int kTiles = 2;
    constexpr int D      = 2;
    __shared__ float partial[kWarps][kTiles][32][4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, c = lane & 3, h = c >> 1, o = c & 1;
    const int nb     = p.k / kBlockValues;
    const int slices = p.k / 32;
    const int first  = int(std::int64_t(warp) * nb / kWarps);
    const int last   = int(std::int64_t(warp + 1) * nb / kWarps);

    const std::uint8_t* row[kTiles][2];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int at;
            if constexpr (Fused) {
                at = min(16 * group + g + 8 * r, p.rows - 1) + t * p.rows;
            } else {
                at = min(16 * kTiles * group + 16 * t + g + 8 * r, p.rows - 1);
            }
            row[t][r] = p.weight + std::int64_t(at) * p.row_bytes;
        }
    }
    const int off_a[4]     = {4 * c, 32 + 4 * c, 64 + 4 * c, 96 + 8 * o + 4 * h};
    const int off_b[4]     = {16 + 4 * c, 48 + 4 * c, 80 + 8 * o + 4 * h, 112 + 8 * o + 4 * h};
    const std::int8_t* bq  = p.qs + std::int64_t(min(g, columns - 1)) * p.k;
    const half2* sd[2]     = {p.ds + std::int64_t(min(2 * c, columns - 1)) * slices,
                              p.ds + std::int64_t(min(2 * c + 1, columns - 1)) * slices};
    const std::uint32_t m0 = o != 0 ? 3u : 1u;
    const std::uint32_t mx = o != 0 ? (h != 0 ? 9u : 1u) : 9u;
    const std::uint32_t my = o != 0 ? (h != 0 ? 27u : 3u) : 9u;

    float acc[kTiles][4];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[t][i] = 0.0f; }
    }
    Words ring[D][kTiles][2];
#pragma unroll
    for (int q = 0; q < D; ++q) {
        if (first + q < last) {
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
#pragma unroll
                for (int r = 0; r < 2; ++r) { ring[q][t][r] = load_words(row[t][r], first + q, c, h); }
            }
        }
    }
    ninfer::pdl::arch_enter();
    for (int b0 = first; b0 < last; b0 += D) {
#pragma unroll
        for (int q = 0; q < D; ++q) {
            const int b = b0 + q;
            if (b >= last) { break; }
            Words cur[kTiles][2];
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
#pragma unroll
                for (int r = 0; r < 2; ++r) { cur[t][r] = ring[q][t][r]; }
            }
            if (b + D < last) {
#pragma unroll
                for (int t = 0; t < kTiles; ++t) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) { ring[q][t][r] = load_words(row[t][r], b + D, c, h); }
                }
            }
            std::uint32_t xa[4], xb[4];
            float dx[2][4];
            const std::int8_t* at = bq + kBlockValues * b;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                xa[s] = __ldg(reinterpret_cast<const unsigned int*>(at + off_a[s]));
                xb[s] = __ldg(reinterpret_cast<const unsigned int*>(at + off_b[s]));
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(sd[j] + 4 * b));
                dx[j][0]      = __low2float(*reinterpret_cast<const half2*>(&v.x));
                dx[j][1]      = __low2float(*reinterpret_cast<const half2*>(&v.y));
                dx[j][2]      = __low2float(*reinterpret_cast<const half2*>(&v.z));
                dx[j][3]      = __low2float(*reinterpret_cast<const half2*>(&v.w));
            }
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                std::uint32_t a0[4], a1[4], a2[4], a3[4];
                decode_fast(cur[t][0], o, m0, mx, my, a0, a2);
                decode_fast(cur[t][1], o, m0, mx, my, a1, a3);
                const float d0 = block_scale(cur[t][0]), d1 = block_scale(cur[t][1]);
                float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    int q4[4] = {0, 0, 0, 0};
                    mma(q4, a0[s], a1[s], a2[s], a3[s], xa[s], xb[s]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        part[i] = fmaf(float(q4[i]), dx[i & 1][s], part[i]);
                    }
                }
                acc[t][0] = fmaf(d0, part[0], acc[t][0]);
                acc[t][1] = fmaf(d0, part[1], acc[t][1]);
                acc[t][2] = fmaf(d1, part[2], acc[t][2]);
                acc[t][3] = fmaf(d1, part[3], acc[t][3]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { partial[warp][t][lane][i] = acc[t][i]; }
    }
    __syncthreads();
    constexpr int kOutputs = (Fused ? 1 : kTiles) * 32 * 4;
    for (int e = threadIdx.x; e < kOutputs; e += kThreads) {
        const int i   = e & 3;
        const int ln  = (e >> 2) & 31;
        const int t   = e >> 7;
        const int col = 2 * (ln & 3) + (i & 1);
        const int r   = (ln >> 2) + 8 * (i >> 1);
        if (col >= columns) { continue; }
        float x = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { x += partial[w][t][ln][i]; }
        if constexpr (Fused) {
            const int out_row = 16 * group + r;
            if (out_row >= p.rows) { continue; }
            float up = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { up += partial[w][1][ln][i]; }
            vec_store(p.out, out_row, col, vec_gate(x, p.out.activation) * up);
        } else {
            const int out_row = 16 * kTiles * group + 16 * t + r;
            if (out_row >= p.rows) { continue; }
            vec_store(p.out, out_row, col, x);
        }
    }
}

// The staged schedule's NT>=2 shared-memory ring.
template <int NT, bool Fused>
__device__ __forceinline__ void product_shared_ring(const VecArgs& p, int group, int columns) {
    constexpr int kTiles = 2;
    union Shared {
        StageTile ring[kWarps][kStages][kTiles];
        float partial[kWarps][kTiles][NT][32][4];
    };
    __shared__ Shared smem;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, c = lane & 3, h = c >> 1, o = c & 1;
    const int nb     = p.k / kBlockValues;
    const int slices = p.k / 32;
    const int first  = int(std::int64_t(warp) * nb / kWarps);
    const int last   = int(std::int64_t(warp + 1) * nb / kWarps);

    const std::uint8_t* row[kTiles][2];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int at;
            if constexpr (Fused) {
                at = min(16 * group + g + 8 * r, p.rows - 1) + t * p.rows;
            } else {
                at = min(16 * kTiles * group + 16 * t + g + 8 * r, p.rows - 1);
            }
            row[t][r] = p.weight + std::int64_t(at) * p.row_bytes;
        }
    }

#pragma unroll
    for (int q = 0; q < kStages; ++q) {
        if (first + q < last) { load_stage<kTiles>(smem.ring[warp][q], row, first + q, g, c); }
        cp_async_commit();
    }

    const std::uint32_t m0 = o != 0 ? 3u : 1u;
    const std::uint32_t mx = o != 0 ? (h != 0 ? 9u : 1u) : 9u;
    const std::uint32_t my = o != 0 ? (h != 0 ? 27u : 3u) : 9u;

    float acc[kTiles][NT][4];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[t][n][i] = 0.0f; }
        }
    }

    ninfer::pdl::arch_enter();

    for (int b = first, stage = 0; b < last; ++b, stage ^= 1) {
        cp_async_wait<kStages - 1>();
        __syncwarp();

        std::uint32_t dx_lo[NT][2], dx_hi[NT][2];
        if constexpr (NT <= 2) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col = min(8 * n + 2 * c + j, columns - 1);
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        p.ds + std::int64_t(col) * slices + 4 * b));
                    dx_lo[n][j] = __byte_perm(v.x, v.y, 0x5410);
                    dx_hi[n][j] = __byte_perm(v.z, v.w, 0x5410);
                }
            }
        }

        float part[kTiles][NT][4];
        Walk wk[kTiles][2];
#pragma unroll
        for (int t = 0; t < kTiles; ++t) {
            wk[t][0] = start(smem.ring[warp][stage][t].own[0][g][c]);
            wk[t][1] = start(smem.ring[warp][stage][t].own[1][g][c]);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
#pragma unroll
                for (int i = 0; i < 4; ++i) { part[t][n][i] = 0.0f; }
            }
        }

        step_slice<0, NT, kTiles>(p, columns, slices, b, g, c, h, o, m0, mx, my,
                                  smem.ring[warp][stage], wk, dx_lo, dx_hi, part, acc);
        step_slice<1, NT, kTiles>(p, columns, slices, b, g, c, h, o, m0, mx, my,
                                  smem.ring[warp][stage], wk, dx_lo, dx_hi, part, acc);
        step_slice<2, NT, kTiles>(p, columns, slices, b, g, c, h, o, m0, mx, my,
                                  smem.ring[warp][stage], wk, dx_lo, dx_hi, part, acc);
        step_slice<3, NT, kTiles>(p, columns, slices, b, g, c, h, o, m0, mx, my,
                                  smem.ring[warp][stage], wk, dx_lo, dx_hi, part, acc);

        __syncwarp();
        if (b + kStages < last) {
            load_stage<kTiles>(smem.ring[warp][stage], row, b + kStages, g, c);
        }
        cp_async_commit();
    }

    cp_async_wait<0>();
    __syncthreads();

#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { smem.partial[warp][t][n][lane][i] = acc[t][n][i]; }
        }
    }
    __syncthreads();

    constexpr int kOutputs = (Fused ? 1 : kTiles) * NT * 32 * 4;
    for (int e = threadIdx.x; e < kOutputs; e += kThreads) {
        const int i   = e & 3;
        const int ln  = (e >> 2) & 31;
        const int n   = (e >> 7) % NT;
        const int t   = (e >> 7) / NT;
        const int col = 8 * n + 2 * (ln & 3) + (i & 1);
        const int r   = (ln >> 2) + 8 * (i >> 1);
        if (col >= columns) { continue; }
        float x = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) { x += smem.partial[w][t][n][ln][i]; }
        if constexpr (Fused) {
            const int out_row = 16 * group + r;
            if (out_row >= p.rows) { continue; }
            float up = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { up += smem.partial[w][1][n][ln][i]; }
            vec_store(p.out, out_row, col, vec_gate(x, p.out.activation) * up);
        } else {
            const int out_row = 16 * kTiles * group + 16 * t + r;
            if (out_row >= p.rows) { continue; }
            vec_store(p.out, out_row, col, x);
        }
    }
}

template <int NT, bool Fused, int D, int Tiles>
__launch_bounds__(kThreads, NT == 1 && D <= 2 ? 2 : 1) __global__ void kernel(VecJobs p,
                                                                              int columns) {
    const int b = blockIdx.x;
    int j       = 0;
#pragma unroll
    for (int i = 1; i < kMaxVecJobs; ++i) {
        if (i < p.count && b >= p.first[i]) { j = i; }
    }
    VecArgs job = p.job[0];
    int first   = p.first[0];
#pragma unroll
    for (int i = 1; i < kMaxVecJobs; ++i) {
        if (i == j) {
            job   = p.job[i];
            first = p.first[i];
        }
    }
    product<NT, Fused, D, Tiles>(job, b - first, columns);
}

template <int NT, bool Fused>
__launch_bounds__(kThreads, NT <= 2 ? 2 : 1) __global__ void staged_kernel(VecJobs p, int columns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int b = blockIdx.x;
    int j       = 0;
#pragma unroll
    for (int i = 1; i < kMaxVecJobs; ++i) {
        if (i < p.count && b >= p.first[i]) { j = i; }
    }
    VecArgs job = p.job[0];
    int first   = p.first[0];
#pragma unroll
    for (int i = 1; i < kMaxVecJobs; ++i) {
        if (i == j) {
            job   = p.job[i];
            first = p.first[i];
        }
    }
    if constexpr (NT == 1) {
        product_register_ring<Fused>(job, b - first, columns);
    } else {
        product_shared_ring<NT, Fused>(job, b - first, columns);
    }
#else
    (void)p;
    (void)columns;
#endif
}

template <int NT, bool Fused, int D, int Tiles>
void launch(const VecJobs& args, int columns, cudaStream_t stream) {
    VecJobs part  = args;
    part.first[0] = 0;
    for (int i = 0; i < part.count; ++i) {
        part.job[i].prefetch = false;
        part.first[i + 1]    = part.first[i] + groups(part.job[i].rows, Fused, Tiles);
    }
    ninfer::pdl::launch_arch(part.first[part.count], kThreads, 0, stream,
                             kernel<NT, Fused, D, Tiles>, part, columns);
    check(cudaGetLastError(), "ptq1 tensor-core product launch");
}

template <int NT, bool Fused>
void launch_staged(const VecJobs& args, int columns, cudaStream_t stream) {
    VecJobs part  = args;
    part.first[0] = 0;
    for (int i = 0; i < part.count; ++i) {
        part.job[i].prefetch = false;
        part.first[i + 1]    = part.first[i] + groups(part.job[i].rows, Fused, 2);
    }
    ninfer::pdl::launch_arch(part.first[part.count], kThreads, 0, stream,
                             staged_kernel<NT, Fused>, part, columns);
    check(cudaGetLastError(), "ptq1 tensor-core product launch");
}

template <int NT>
void launch_form(const VecJobs& args, int columns, bool fused, cudaStream_t stream) {
    if (args.job[0].schedule >= 0 ? args.job[0].schedule == 1 : use_staged(columns)) {
        if (fused) { return launch_staged<NT, true>(args, columns, stream); }
        if constexpr (NT == 1) {
            int total_t2 = 0;
            for (int i = 0; i < args.count; ++i) { total_t2 += groups(args.job[i].rows, false, 2); }
            if (total_t2 >= 4 * device_facts().sm_count) {
                return launch_staged<1, false>(args, columns, stream);
            }
            return launch<1, false, 2, 1>(args, columns, stream);
        }
        return launch_staged<NT, false>(args, columns, stream);
    }
    if (fused) {
        if constexpr (NT <= 2) { return launch<NT, true, 4, 2>(args, columns, stream); }
        return launch<NT, true, 2, 2>(args, columns, stream);
    }
    if constexpr (NT == 1) { return launch<1, false, 2, 1>(args, columns, stream); }
    return launch<NT, false, 2, 2>(args, columns, stream);
}

[[nodiscard]] inline bool takes() { return device_facts().cc >= 800; }

inline void launch_columns(const VecJobs& args, int columns, bool fused, cudaStream_t stream) {
    switch ((columns + 7) / 8) {
    case 1: return launch_form<1>(args, columns, fused, stream);
    case 2: return launch_form<2>(args, columns, fused, stream);
    case 3: return launch_form<3>(args, columns, fused, stream);
    default: break;
    }
    throw std::invalid_argument("ptq1 tensor-core product: columns must be 1..20");
}

} // namespace ninfer::ops::gguf::detail::ptq1::tc
