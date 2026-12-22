// The sparse attention of a prompt chunk: G::query_heads query heads a token (16 or 32) over one key
// and value head, on the 2048 positions its G::index_heads index heads (4 or 8) score highest.
#include "models/mistral5/kv_rows.cuh"

#include "core/device_launch.h"
#include "ops/common/device_multiprocessors.h"
#include "ops/common/device_tier.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace ninfer::models::mistral5::kernels {
namespace {

using ops::Cache;
using ops::cp_async;
using ops::cp_commit;
using ops::cp_wait;
using ops::ldmatrix_x2;
using ops::ldmatrix_x4;
using ops::ldmatrix_x4_t;
using ops::mma_bf16;
using ops::smem_addr;

__device__ __forceinline__ unsigned sortable(float f) {
    const unsigned u = __float_as_uint(f);
    return u ^ ((u & 0x80000000U) ? ~0U : 0x80000000U);
}

// Volta's m8n8k4 product with FP32 sums, B column-major or, with RowB, row-major; in the 70 image
// only.
template <bool RowB>
__device__ __forceinline__ void hmma884(float (&c)[8], unsigned a0, unsigned a1, unsigned b0,
                                        unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    if constexpr (RowB) {
        asm("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]),
              "+f"(c[7])
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    } else {
        asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]),
              "+f"(c[7])
            : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    }
#else
    (void)c, (void)a0, (void)a1, (void)b0, (void)b1;
#endif
}

// ---- Scores -------------------------------------------------------------------------------------
// Block (x, y): sixteen tokens against every gridDim.x-th tile of 64 keys. A token's H heads lie
// eight rows apart in shared memory, so that one thread holds all H dots of its token, in H / 2
// row tiles of the MMAs, and adds their weighted positive parts in head order. After the scores come
// the largest of every 32.
constexpr int kIndexTokens = 16, kIndexKeys = 64, kIndexPitch = 136;

// FP8 rows reach shared memory through registers: a thread loads its four 16-code pieces of the
// next tile while the block scores this one, and widens them to BF16 after.
template <class G, bool Fp8>
__global__ void __launch_bounds__(128)
    index_tc_kernel(Attention a, const void* __restrict__ cache, const int* position, int first,
                    int rows, int keys_end, int stride) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    constexpr int H = G::index_heads, M = H / 2; // heads, and row tiles a warp
    static_assert(H * kIndexTokens <= 2 * kIndexKeys);
    // The queries first, in both buffers' rows, then keys.
    __shared__ __align__(16) B ks[2][kIndexKeys][kIndexPitch];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2;
    const int wm = warp & 1, wn = warp >> 1;
    const int t0     = first + int(blockIdx.y) * kIndexTokens;
    const int tokens = min(kIndexTokens, rows - int(blockIdx.y) * kIndexTokens);
    const int end    = *position + t0 + tokens; // of the last token
    const auto load  = [&](int tile) {
        if (tile * kIndexKeys < end) {
#    pragma unroll
            for (int i = 0; i < kIndexKeys * 16 / 128; ++i) {
                const int row = (i * 128 + tid) / 16, piece = tid % 16;
                if (tile * kIndexKeys + row >= end) { continue; } // past the cache's capacity
                const B* from = static_cast<const B*>(cache) +
                                std::int64_t(tile * kIndexKeys + row) * cache_width + 512 + 8 * piece;
                cp_async<16, Cache::cg>(&ks[tile / gridDim.x & 1][row][8 * piece], from);
            }
        }
        cp_commit();
    };
    uint4 codes[4];
    unsigned scale[4];
    const RowLayout layout = row_layout(a.form);
    const auto fetch       = [&](int tile) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int piece = i * 128 + tid, key = tile * kIndexKeys + piece / 8;
            codes[i]        = make_uint4(0, 0, 0, 0);
            scale[i]        = 0;
            if (key < end) {
                const auto* row =
                    static_cast<const unsigned char*>(cache) + std::int64_t(key) * layout.bytes;
                codes[i] = __ldcg(
                    reinterpret_cast<const uint4*>(row + layout.index + 16 * (piece % 8)));
                scale[i] = row[layout.index_scale];
            }
        }
    };
    const auto put = [&](int buffer) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int piece = i * 128 + tid;
            uint4 lo, hi;
            widen16(codes[i], scale[i], lo, hi);
            auto* to = &ks[buffer][piece / 8][16 * (piece % 8)];
            *reinterpret_cast<uint4*>(to)     = lo;
            *reinterpret_cast<uint4*>(to + 8) = hi;
        }
    };
    B* qs = &ks[0][0][0]; // [H * kIndexTokens][kIndexPitch]
    for (int i = tid; i < H * kIndexTokens * 16; i += 128) {
        const int row = i / 16, piece = i % 16;
        const int token = row / (8 * H) * 8 + row % 8, h = row % (8 * H) / 8;
        *reinterpret_cast<uint4*>(qs + row * kIndexPitch + 8 * piece) =
            token < tokens ? *reinterpret_cast<const uint4*>(
                                 a.idx_q + (std::int64_t(H) * (t0 + token) + h) * 128 + 8 * piece)
                           : make_uint4(0, 0, 0, 0);
    }
    const int token = 8 * wm + g;
    float w[H];
#    pragma unroll
    for (int h = 0; h < H; ++h) {
        w[h] = token < tokens ? get(a.idx_weight, H * (t0 + token) + h) : 0.f;
    }
    auto* scores = a.scores + std::int64_t(int(blockIdx.y) * kIndexTokens + token) * stride;
    auto* most   = scores + keys_end;
    unsigned q[8][M][4];
    __syncthreads();
#    pragma unroll
    for (int i = 0; i < 8 * M; ++i) {
        auto& r = q[i / M][i % M];
        ldmatrix_x4(r[0], r[1], r[2], r[3],
                    smem_addr(qs + (8 * H * wm + 16 * (i % M) + (lane & 15)) * kIndexPitch +
                              16 * (i / M) + 8 * (lane >> 4)));
    }
    __syncthreads(); // every warp holds its queries
    int tile = blockIdx.x;
    if constexpr (Fp8) {
        fetch(tile);
        put(0);
    } else {
        load(tile);
    }
    for (; tile * kIndexKeys < end; tile += gridDim.x) {
        if constexpr (Fp8) {
            __syncthreads(); // this tile is in place, and the one before it is read
            fetch(tile + gridDim.x);
        } else {
            cp_wait<0>();
            __syncthreads(); // this tile has landed, and the one before it is read
            load(tile + gridDim.x);
        }
        const auto& keys = ks[tile / gridDim.x & 1];
        float c[M][4][4];
#    pragma unroll
        for (int i = 0; i < 16 * M; ++i) { c[i / 16][i / 4 % 4][i % 4] = 0.f; }
#    pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned b[4][2];
#    pragma unroll
            for (int i = 0; i < 2; ++i) {
                ldmatrix_x4(b[2 * i][0], b[2 * i][1], b[2 * i + 1][0], b[2 * i + 1][1],
                            smem_addr(&keys[32 * wn + 16 * i + (lane & 7) + 8 * (lane >> 4)]
                                           [16 * k + 8 * ((lane >> 3) & 1)]));
            }
#    pragma unroll
            for (int i = 0; i < 4 * M; ++i) {
                auto& z       = c[i / 4][i % 4];
                const auto& u = q[k][i / 4];
                mma_bf16(z[0], z[1], z[2], z[3], u[0], u[1], u[2], u[3], b[i % 4][0], b[i % 4][1]);
            }
        }
        unsigned largest = 0; // of the warp's 32 keys
#    pragma unroll
        for (int n = 0; n < 4; ++n) {
            float z[2] = {};
#    pragma unroll
            for (int h = 0; h < H; ++h) {
#    pragma unroll
                for (int j = 0; j < 2; ++j) {
                    z[j] = fmaf(fmaxf(0.f, c[h / 2][n][2 * (h % 2) + j]), w[h], z[j]);
                }
            }
            const uint2 v = make_uint2(sortable(z[0]), sortable(z[1]));
            largest       = max(largest, max(v.x, v.y));
            if (token < tokens) {
                *reinterpret_cast<uint2*>(scores + tile * kIndexKeys + 32 * wn + 8 * n +
                                          2 * (lane & 3)) = v;
            }
        }
        largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 1));
        largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 2));
        if (token < tokens && !(lane & 3)) { most[2 * tile + wn] = largest; }
        if constexpr (Fp8) { put((tile / gridDim.x & 1) ^ 1); }
    }
#endif
}

// Turing's FP16 tensor cores score FP8 index keys as index_tc_kernel does. A key's E4M3 codes moved
// into FP16 are its values times 2^-8, without rounding; its power of two, times 2^8, scales its
// column after the heads' sum. A query row's BF16 values times a power of two that brings the
// largest of them below 2^15 are FP16 values, also without rounding, unless a value falls under
// FP16's normal range; the head's weight carries the inverse.
template <class G>
__global__ void __launch_bounds__(128)
    index_f16_kernel(Attention a, const void* __restrict__ cache, const int* position, int first,
                     int rows, int keys_end, int stride) {
#if defined(NINFER_SM75_DEVICE)
    constexpr int H = G::index_heads, M = H / 2, R = H * kIndexTokens; // R: query rows
    static_assert(R <= 2 * kIndexKeys && R <= 128);
    __shared__ __align__(16) __half ks[2][kIndexKeys][kIndexPitch];
    __shared__ float column[2][kIndexKeys];
    __shared__ int factors[R];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2;
    const int wm = warp & 1, wn = warp >> 1;
    const int t0     = first + int(blockIdx.y) * kIndexTokens;
    const int tokens = min(kIndexTokens, rows - int(blockIdx.y) * kIndexTokens);
    const int end    = *position + t0 + tokens; // of the last token
    // Row r of the queries: token r / (8 H) * 8 + r % 8, head r % (8 H) / 8.
    const auto query = [&](int r) -> const B* {
        const int token = r / (8 * H) * 8 + r % 8, h = r % (8 * H) / 8;
        return token < tokens ? a.idx_q + (std::int64_t(H) * (t0 + token) + h) * 128 : nullptr;
    };
    if (tid < R) {
        const B* q    = query(tid);
        unsigned high = 0;
        if (q) {
#    pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint4 v       = *reinterpret_cast<const uint4*>(q + 8 * i);
                const unsigned u[4] = {v.x, v.y, v.z, v.w};
#    pragma unroll
                for (int j = 0; j < 4; ++j) {
                    high = max(high, max(u[j] & 0x7fffU, u[j] >> 16 & 0x7fffU));
                }
            }
        }
        factors[tid] = high ? min(141 - int(high >> 7), 127) : 0;
    }
    __syncthreads();
    uint4 codes[4];
    unsigned scale[4];
    const RowLayout layout = row_layout(a.form);
    const auto fetch       = [&](int tile) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int piece = i * 128 + tid, key = tile * kIndexKeys + piece / 8;
            codes[i]        = make_uint4(0, 0, 0, 0);
            scale[i]        = 0;
            if (key < end) {
                const auto* row =
                    static_cast<const unsigned char*>(cache) + std::int64_t(key) * layout.bytes;
                codes[i] = __ldcg(
                    reinterpret_cast<const uint4*>(row + layout.index + 16 * (piece % 8)));
                scale[i] = row[layout.index_scale];
            }
        }
    };
    const auto put = [&](int buffer) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int piece     = i * 128 + tid;
            const unsigned w[4] = {codes[i].x, codes[i].y, codes[i].z, codes[i].w};
            unsigned out[8];
#    pragma unroll
            for (int j = 0; j < 8; ++j) { // two codes, each shifted left by 8, then moved
                const unsigned l = __byte_perm(w[j / 2], 0U, j % 2 ? 0x3424U : 0x1404U);
                out[j]           = (l & 0x80008000U) | (l >> 1 & 0x3f803f80U);
            }
            auto* to = &ks[buffer][piece / 8][16 * (piece % 8)];
            *reinterpret_cast<uint4*>(to)     = make_uint4(out[0], out[1], out[2], out[3]);
            *reinterpret_cast<uint4*>(to + 8) = make_uint4(out[4], out[5], out[6], out[7]);
            if (piece % 8 == 0) {
                const unsigned e = scale[i];
                column[buffer][piece / 8] =
                    e ? __uint_as_float(unsigned(min(int(e) + 8, 254)) << 23) : 0.f;
            }
        }
    };
    __half* qs = &ks[0][0][0]; // [R][kIndexPitch]
    for (int i = tid; i < R * 16; i += 128) {
        const int row = i / 16, piece = i % 16;
        const B* q    = query(row);
        uint4 v       = make_uint4(0, 0, 0, 0);
        if (q) {
            const uint4 x       = *reinterpret_cast<const uint4*>(q + 8 * piece);
            const float factor  = __uint_as_float(unsigned(factors[row] + 127) << 23);
            const unsigned u[4] = {x.x, x.y, x.z, x.w};
            unsigned* h         = &v.x;
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float low    = __uint_as_float(u[j] << 16);
                const float high   = __uint_as_float(u[j] & ~0xffffU);
                const __half2 pair = __floats2half2_rn(low * factor, high * factor);
                h[j]               = *reinterpret_cast<const unsigned*>(&pair);
            }
        }
        *reinterpret_cast<uint4*>(qs + row * kIndexPitch + 8 * piece) = v;
    }
    const int token = 8 * wm + g;
    float w[H];
#    pragma unroll
    for (int h = 0; h < H; ++h) {
        const int f = factors[8 * H * wm + 8 * h + g];
        w[h] = token < tokens ? ldexpf(get(a.idx_weight, H * (t0 + token) + h), -f) : 0.f;
    }
    auto* scores = a.scores + std::int64_t(int(blockIdx.y) * kIndexTokens + token) * stride;
    auto* most   = scores + keys_end;
    unsigned q[8][M][4];
    __syncthreads();
#    pragma unroll
    for (int i = 0; i < 8 * M; ++i) {
        auto& r = q[i / M][i % M];
        ldmatrix_x4(r[0], r[1], r[2], r[3],
                    smem_addr(qs + (8 * H * wm + 16 * (i % M) + (lane & 15)) * kIndexPitch +
                              16 * (i / M) + 8 * (lane >> 4)));
    }
    __syncthreads(); // every warp holds its queries
    int tile = blockIdx.x;
    fetch(tile);
    put(0);
    for (; tile * kIndexKeys < end; tile += gridDim.x) {
        __syncthreads(); // this tile is in place, and the one before it is read
        fetch(tile + gridDim.x);
        const int buffer = tile / gridDim.x & 1;
        const auto& keys = ks[buffer];
        float c[M][4][4];
#    pragma unroll
        for (int i = 0; i < 16 * M; ++i) { c[i / 16][i / 4 % 4][i % 4] = 0.f; }
#    pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned b[4][2];
#    pragma unroll
            for (int i = 0; i < 2; ++i) {
                ldmatrix_x4(b[2 * i][0], b[2 * i][1], b[2 * i + 1][0], b[2 * i + 1][1],
                            smem_addr(&keys[32 * wn + 16 * i + (lane & 7) + 8 * (lane >> 4)]
                                           [16 * k + 8 * ((lane >> 3) & 1)]));
            }
#    pragma unroll
            for (int i = 0; i < 4 * M; ++i) {
                auto& z       = c[i / 4][i % 4];
                const auto& u = q[k][i / 4];
                ops::mma_f16(z[0], z[1], z[2], z[3], u[0], u[1], u[2], u[3], b[i % 4][0],
                             b[i % 4][1]);
            }
        }
        unsigned largest = 0; // of the warp's 32 keys
#    pragma unroll
        for (int n = 0; n < 4; ++n) {
            float z[2] = {};
#    pragma unroll
            for (int h = 0; h < H; ++h) {
#    pragma unroll
                for (int j = 0; j < 2; ++j) {
                    z[j] = fmaf(fmaxf(0.f, c[h / 2][n][2 * (h % 2) + j]), w[h], z[j]);
                }
            }
            const int col = 32 * wn + 8 * n + 2 * (lane & 3);
            const uint2 v = make_uint2(sortable(z[0] * column[buffer][col]),
                                       sortable(z[1] * column[buffer][col + 1]));
            largest       = max(largest, max(v.x, v.y));
            if (token < tokens) {
                *reinterpret_cast<uint2*>(scores + tile * kIndexKeys + col) = v;
            }
        }
        largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 1));
        largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 2));
        if (token < tokens && !(lane & 3)) { most[2 * tile + wn] = largest; }
        put(buffer ^ 1);
    }
#endif
}

// Volta's FP16 tensor cores score FP8 index keys with index_f16_kernel's operands, as m8n8k4
// products: the four quad pairs of a warp take a head each and share the key fragment, so that one
// product covers the warp's eight tokens times eight keys for four heads. A lane holds its query
// row of each four heads in registers, all 128 dimensions (PTX layouts: A row (lane % 4) + 4 h and
// B column (lane % 4) + 4 h with k 0..3, accumulator i at row (lane & 1) + (i & 2) + 4 h, column
// (i & 4) + (lane & 2) + (i & 1), h = lane / 16). The heads' weighted sum leaves the quad pairs in
// two exchanges, each of which keeps half of a lane's keys.
template <class G>
__global__ void __launch_bounds__(128)
    index_hmma_kernel(Attention a, const void* __restrict__ cache, const int* position, int first,
                      int rows, int keys_end, int stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    constexpr int H = G::index_heads, P = H / 4; // passes of four heads
    static_assert(H % 4 == 0);
    __shared__ __align__(16) __half ks[2][kIndexKeys][kIndexPitch];
    __shared__ float column[2][kIndexKeys];
    __shared__ int factors[kIndexTokens][H];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 1, wn = warp >> 1, qp = lane >> 2 & 3, hl = lane >> 4;
    const int t0     = first + int(blockIdx.y) * kIndexTokens;
    const int tokens = min(kIndexTokens, rows - int(blockIdx.y) * kIndexTokens);
    const int end    = *position + t0 + tokens; // of the last token
    // The lane's query rows: token ta of the block, head 4 p + qp.
    const int ta = 8 * wm + (lane & 3) + 4 * hl;
    unsigned q[P][32][2];
#    pragma unroll
    for (int p = 0; p < P; ++p) {
        const int h = 4 * p + qp;
        const B* row =
            ta < tokens ? a.idx_q + (std::int64_t(H) * (t0 + ta) + h) * 128 : nullptr;
        unsigned high = 0;
        if (row) {
#    pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint4 v       = *reinterpret_cast<const uint4*>(row + 8 * i);
                const unsigned u[4] = {v.x, v.y, v.z, v.w};
#    pragma unroll
                for (int j = 0; j < 4; ++j) {
                    high = max(high, max(u[j] & 0x7fffU, u[j] >> 16 & 0x7fffU));
                }
            }
        }
        const int f = high ? min(141 - int(high >> 7), 127) : 0;
        if (wn == 0) { factors[ta][h] = f; }
        const float factor = __uint_as_float(unsigned(f + 127) << 23);
#    pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint4 v =
                row ? *reinterpret_cast<const uint4*>(row + 8 * i) : make_uint4(0, 0, 0, 0);
            const unsigned u[4] = {v.x, v.y, v.z, v.w};
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 pair = __floats2half2_rn(__uint_as_float(u[j] << 16) * factor,
                                                       __uint_as_float(u[j] & ~0xffffU) * factor);
                q[p][2 * i + j / 2][j % 2] = *reinterpret_cast<const unsigned*>(&pair);
            }
        }
    }
    uint4 codes[4];
    unsigned scale[4];
    const RowLayout layout = row_layout(a.form);
    const auto fetch       = [&](int tile) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int piece = i * 128 + tid, key = tile * kIndexKeys + piece / 8;
            codes[i]        = make_uint4(0, 0, 0, 0);
            scale[i]        = 0;
            if (key < end) {
                const auto* row =
                    static_cast<const unsigned char*>(cache) + std::int64_t(key) * layout.bytes;
                codes[i] = __ldcg(
                    reinterpret_cast<const uint4*>(row + layout.index + 16 * (piece % 8)));
                scale[i] = row[layout.index_scale];
            }
        }
    };
    const auto put = [&](int buffer) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int piece     = i * 128 + tid;
            const unsigned w[4] = {codes[i].x, codes[i].y, codes[i].z, codes[i].w};
            unsigned out[8];
#    pragma unroll
            for (int j = 0; j < 8; ++j) { // two codes, each shifted left by 8, then moved
                const unsigned l = __byte_perm(w[j / 2], 0U, j % 2 ? 0x3424U : 0x1404U);
                out[j]           = (l & 0x80008000U) | (l >> 1 & 0x3f803f80U);
            }
            auto* to = &ks[buffer][piece / 8][16 * (piece % 8)];
            *reinterpret_cast<uint4*>(to)     = make_uint4(out[0], out[1], out[2], out[3]);
            *reinterpret_cast<uint4*>(to + 8) = make_uint4(out[4], out[5], out[6], out[7]);
            if (piece % 8 == 0) {
                const unsigned e = scale[i];
                column[buffer][piece / 8] =
                    e ? __uint_as_float(unsigned(min(int(e) + 8, 254)) << 23) : 0.f;
            }
        }
    };
    __syncthreads(); // the factors are in place
    // The lane's accumulator rows: tokens r0 and r0 + 2 of the block.
    const int r0 = 8 * wm + (lane & 1) + 4 * hl;
    float w[P][2];
#    pragma unroll
    for (int p = 0; p < P; ++p) {
#    pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int token = r0 + 2 * r, h = 4 * p + qp;
            w[p][r]         = 0.f;
            if (token < tokens) {
                w[p][r] = ldexpf(get(a.idx_weight, H * (t0 + token) + h), -factors[token][h]);
            }
        }
    }
    int tile = blockIdx.x;
    fetch(tile);
    put(0);
    for (; tile * kIndexKeys < end; tile += gridDim.x) {
        __syncthreads(); // this tile is in place, and the one before it is read
        fetch(tile + gridDim.x);
        const int buffer = tile / gridDim.x & 1;
        // The lane's key of each eight: 32 wn + 8 j + (lane & 3) + 4 hl.
        const __half* keys = &ks[buffer][32 * wn + (lane & 3) + 4 * hl][0];
        float c[P][4][8];
#    pragma unroll
        for (int i = 0; i < 32 * P; ++i) { c[i / 32][i / 8 % 4][i % 8] = 0.f; }
#    pragma unroll
        for (int s = 0; s < 32; s += 2) {
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 b = *reinterpret_cast<const uint4*>(keys + 8 * j * kIndexPitch + 4 * s);
#    pragma unroll
                for (int p = 0; p < P; ++p) {
                    hmma884<false>(c[p][j], q[p][s][0], q[p][s][1], b.x, b.y);
                    hmma884<false>(c[p][j], q[p][s + 1][0], q[p][s + 1][1], b.z, b.w);
                }
            }
        }
        float v[4][8]; // the quad pair's heads, weighted
#    pragma unroll
        for (int j = 0; j < 4; ++j) {
#    pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[j][i] = 0.f;
#    pragma unroll
                for (int p = 0; p < P; ++p) {
                    v[j][i] = fmaf(fmaxf(0.f, c[p][j][i]), w[p][i >> 1 & 1], v[j][i]);
                }
            }
        }
        // Lane bit 3 keeps keys 16 (qp >> 1) .. + 15 of the warp's 32, bit 2 then eight of those.
        const bool up = qp & 2, low = qp & 1;
        float u[2][8], z[8];
#    pragma unroll
        for (int j = 0; j < 2; ++j) {
#    pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float keep = up ? v[2 + j][i] : v[j][i], give = up ? v[j][i] : v[2 + j][i];
                u[j][i]          = keep + __shfl_xor_sync(0xffffffff, give, 8);
            }
        }
#    pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float keep = low ? u[1][i] : u[0][i], give = low ? u[0][i] : u[1][i];
            z[i]             = keep + __shfl_xor_sync(0xffffffff, give, 4);
        }
        unsigned largest[2] = {0, 0}; // of the warp's 32 keys, tokens r0 and r0 + 2
#    pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int col = 32 * wn + 8 * qp + (i & 4) + (lane & 2), r = i >> 1 & 1;
            const uint2 x = make_uint2(sortable(z[i] * column[buffer][col]),
                                       sortable(z[i + 1] * column[buffer][col + 1]));
            largest[r]    = max(largest[r], max(x.x, x.y));
            if (r0 + 2 * r < tokens) {
                *reinterpret_cast<uint2*>(
                    a.scores + std::int64_t(int(blockIdx.y) * kIndexTokens + r0 + 2 * r) * stride +
                    tile * kIndexKeys + col) = x;
            }
        }
#    pragma unroll
        for (int r = 0; r < 2; ++r) {
#    pragma unroll
            for (int m = 2; m <= 8; m *= 2) {
                largest[r] = max(largest[r], __shfl_xor_sync(0xffffffff, largest[r], m));
            }
            if (r0 + 2 * r < tokens && !(lane & 14)) {
                a.scores[std::int64_t(int(blockIdx.y) * kIndexTokens + r0 + 2 * r) * stride +
                         keys_end + 2 * tile + wn] = largest[r];
            }
        }
        put(buffer ^ 1);
    }
#endif
}

// Each warp computes one index score at a time, on the cards before Ampere.
template <class G, bool Fp8>
__global__ void index_kernel(Attention a, const void* cache, const int* position, int first,
                             int stride) {
    constexpr int H = G::index_heads;
    int t = first + blockIdx.y, end = *position + t + 1;
    if (end <= index_top) { return; }
    int lane = threadIdx.x & 31;
    float q[H][4], w[H]; // lane's dims lane + 32 i of the heads' queries
#pragma unroll
    for (int h = 0; h < H; ++h) {
        w[h] = get(a.idx_weight, H * t + h);
#pragma unroll
        for (int i = 0; i < 4; ++i) { q[h][i] = get(a.idx_q, (H * t + h) * 128 + 32 * i + lane); }
    }
    const RowLayout layout = row_layout(a.form);
    for (int pos = blockIdx.x * 8 + threadIdx.x / 32; pos < end; pos += gridDim.x * 8) {
        float k[4];
        if constexpr (Fp8) {
            const auto* r =
                static_cast<const unsigned char*>(cache) + std::int64_t(pos) * layout.bytes;
            const unsigned e = r[layout.index_scale];
            const float s    = fp8_scale(e);
            if (fp8_plain(e)) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    k[i] = fp8_code(r[layout.index + 32 * i + lane]) * s;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    k[i] = fp8_times(r[layout.index + 32 * i + lane], s);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) { k[i] = cached<false>(cache, pos, 512 + 32 * i + lane); }
        }
        float score = 0;
#pragma unroll
        for (int h = 0; h < H; ++h) {
            float dot = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) { dot += q[h][i] * k[i]; }
            score += fmaxf(0.f, warp_sum(dot)) * w[h];
        }
        if (!lane) { a.scores[std::int64_t(blockIdx.y) * stride + pos] = sortable(score); }
    }
}

// ---- Selection ----------------------------------------------------------------------------------
// One block a token. A sample of the scores gives a bound that a little more than 2048 of them
// reach; one pass over the row keeps those, in order, in shared memory, skipping every 32 keys whose
// largest score, where the scoring kernel left it, is below the bound; and the exact 2048th among
// them decides. A bound that kept too few or too many is bisected. Equal scores: the earliest win,
// so at most 2048 of those equal to a bound are kept.
constexpr int kLive = 2048;

template <int Capacity>
__global__ void __launch_bounds__(256)
    select_kernel(Attention a, const int* position, int first, int keys_end, int stride) {
    constexpr int kBatch = 2048, kRows = kBatch / 256;
    extern __shared__ unsigned shared[];
    unsigned* keys = shared;
    int* ids       = reinterpret_cast<int*>(shared + Capacity);
    __shared__ int above[8], equal[8];
    __shared__ unsigned short live[kLive]; // the groups of 32 keys to read, of kLive in a row
    const int t = first + blockIdx.x, count = *position + t + 1;
    if (count <= index_top) { return; }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const unsigned lower   = (1U << lane) - 1;
    const unsigned* scores = a.scores + std::int64_t(blockIdx.x) * stride;
    const unsigned* most   = keys_end ? scores + keys_end : nullptr;

    // The largest key that `rank` of keys[0, m) reach, to its top bits down to `last`.
    const auto kth = [&](int m, int rank, int last) {
        unsigned key = 0;
#pragma unroll 1
        for (int bit = 31; bit >= last; --bit) {
            const unsigned trial = key | 1U << bit;
            int reached          = 0;
            for (int i = tid; i < m; i += 256) { reached += keys[i] >= trial; }
#pragma unroll
            for (int i = 16; i; i >>= 1) { reached += __shfl_xor_sync(0xffffffff, reached, i); }
            if (!lane) { above[warp] = reached; }
            __syncthreads();
            reached = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) { reached += above[w]; }
            __syncthreads();
            if (reached >= rank) { key = trial; }
        }
        return key;
    };
    // Passes the elements above `bound` and the first `ties` equal to it to sink(slot, i, key), in
    // order; adds how many are above it and how many equal it to `total`. `where` places each of its
    // rows of 32 elements.
    const auto batches = [&](int2 total, const unsigned* from, int m, int rows, unsigned bound,
                             int ties, auto where, auto sink) {
        for (int base = 0; base < rows; base += 8 * kRows) {
            unsigned v[kRows], gt[kRows], eq[kRows];
            int place[kRows];
#pragma unroll
            for (int i = 0; i < kRows; ++i) {
                const int row = base + kRows * warp + i;
                place[i]      = row < rows ? 32 * where(row) + lane : m;
                v[i]          = place[i] < m ? from[place[i]] : 0;
            }
            int2 mine = {0, 0};
#pragma unroll
            for (int i = 0; i < kRows; ++i) {
                const bool in = place[i] < m;
                gt[i]         = __ballot_sync(0xffffffff, in && v[i] > bound);
                eq[i]         = __ballot_sync(0xffffffff, in && v[i] == bound);
                mine.x += __popc(gt[i]);
                mine.y += __popc(eq[i]);
            }
            if (!lane) { above[warp] = mine.x, equal[warp] = mine.y; }
            __syncthreads();
            int2 at = total;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) { at.x += above[w], at.y += equal[w]; }
                total.x += above[w], total.y += equal[w];
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < kRows; ++i) {
                const int high = at.x + __popc(gt[i] & lower), tie = at.y + __popc(eq[i] & lower);
                if ((gt[i] >> lane & 1) || ((eq[i] >> lane & 1) && tie < ties)) {
                    sink(high + min(tie, ties), place[i], v[i]);
                }
                at.x += __popc(gt[i]), at.y += __popc(eq[i]);
            }
        }
        return total;
    };
    const auto all     = [](int row) { return row; };
    const auto compact = [&](const unsigned* from, int m, unsigned bound, int ties, auto sink) {
        return batches({0, 0}, from, m, (m + 31) / 32, bound, ties, all, sink);
    };
    // The same over the token's scores.
    const auto scan = [&](unsigned bound, auto sink) {
        if (!most || !bound) { return compact(scores, count, bound, index_top, sink); }
        int2 total       = {0, 0};
        const int groups = (count + 31) / 32;
        for (int base = 0; base < groups; base += kLive) {
            const int2 reach =
                compact(most + base, min(kLive, groups - base), bound - 1, 0,
                        [&](int slot, int i, unsigned) { live[slot] = (unsigned short)i; });
            __syncthreads();
            total = batches(total, scores, count, reach.x, bound, index_top,
                            [&](int row) { return base + live[row]; }, sink);
            __syncthreads(); // the list is read
        }
        return total;
    };

    // The sampled key that about 2048 * rank / share of the row's reach.
    const float share = float(index_top) * Capacity / count;
    const auto sample = [&](float rank) {
        for (int i = tid; i < Capacity; i += 256) {
            keys[i] = scores[std::int64_t(i) * count / Capacity];
        }
        __syncthreads();
        return kth(Capacity, max(1, int(rank)), 0);
    };
    constexpr int kMost = Capacity - index_top; // above a bound, beside 2048 equal to it
    unsigned bound = 0, low = 0, high = UINT_MAX;
    float rank =
        fminf(share + 3.5f * sqrtf(share) + 1.f, .5f * share * (1 + kMost / float(index_top)));
    if (count > Capacity) { bound = sample(rank); }
    int2 kept;
    for (int attempt = 0;; ++attempt) {
        __syncthreads();
        kept = scan(bound, [&](int slot, int i, unsigned v) {
            if (slot < Capacity) { keys[slot] = v, ids[slot] = i; }
        });
        __syncthreads();
        const bool many = kept.x > kMost && count > Capacity;
        if (!many && kept.x + kept.y >= index_top) { break; }
        unsigned next;
        if (many) { // the first candidates are a sample of them all
            low  = bound + 1;
            next = kth(Capacity, int(Capacity * .5f * (index_top + kMost) / kept.x), 0);
        } else {
            high = bound - 1;
            rank *= 1.5f;
            next = sample(rank);
        }
        bound = attempt < 4 && next >= low && next <= high ? next : low + (high - low) / 2;
    }
    const int m             = kept.x + min(kept.y, index_top);
    const unsigned smallest = kth(m, index_top, 0);
    __syncthreads();
    int more = 0;
    for (int i = tid; i < m; i += 256) { more += keys[i] > smallest; }
#pragma unroll
    for (int i = 16; i; i >>= 1) { more += __shfl_xor_sync(0xffffffff, more, i); }
    if (!lane) { above[warp] = more; }
    __syncthreads();
    more = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) { more += above[w]; }
    __syncthreads();
    int* top = a.top + std::int64_t(t) * index_top;
    (void)compact(keys, m, smallest, index_top - more,
                  [&](int slot, int i, unsigned) { top[slot] = ids[i]; });
}

// ---- Attention ----------------------------------------------------------------------------------
// Block (token, piece, group), four warps: one piece of the token's 2048 positions, all of them in a
// wide call, for sixteen of its query heads (group z: heads 16 z to 16 z + 15), the rows of the
// MMAs. Positions pass
// through shared memory 32 at a time: warp w scores keys 8 w .. 8 w + 7 of a tile against the whole
// query, the block shares the rows' maxima, and warp w then adds P V for dimensions 64 w ..
// 64 w + 63 over all 32 keys. A probability enters P V in three BF16 parts, all 24 bits of it; the
// online softmax and its sums are FP32. Several pieces leave their maxima, sums and P V for
// merge_kernel.
constexpr int kTile = 32, kPitch = 256 + 8, kProbPitch = kTile + 8, kPart = 256 + 2;

// Coded rows (all but BF16) pass through registers as in index_tc_kernel: tile c + 1's keys load
// while tile c's values multiply, and its values while its keys score.
template <class G, KvForm F>
__global__ void __launch_bounds__(128, 2)
    attention_tc_kernel(Attention a, const void* __restrict__ cache, const int* position,
                        float* __restrict__ parts) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    constexpr int QH       = G::query_heads;
    constexpr bool Fp8     = F != KvForm::Bf16;
    constexpr RowLayout L  = row_layout(F);
    constexpr Coding KC = key_coding(F), VC = value_coding(F);
    __shared__ __align__(16) B queries[16][kPitch];
    __shared__ __align__(16) B tiles[2][kTile][kPitch]; // keys, values
    __shared__ __align__(16) B probs[3][16][kProbPitch];
    __shared__ float maxima[4][16], sums[4][16];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tq = lane & 3, end = *position + t + 1;
    const int head0 = QH * t + 16 * int(blockIdx.z); // the block's first query row
    const int count = min(end, index_top), tiles_n = (count + kTile - 1) / kTile;
    const int begin = blockIdx.y * tiles_n / gridDim.y,
              last  = (blockIdx.y + 1) * tiles_n / gridDim.y;
    const int* top  = end > index_top ? a.top + std::int64_t(t) * index_top : nullptr;
    // Warp w copies rows w, w + 4, ...; lane l the row's 16-byte piece l; zero past the end.
    const auto stage = [&](int c, int part) {
        if (c < last) {
#    pragma unroll
            for (int row = warp; row < kTile; row += 4) {
                const int i = c * kTile + row, p = i < count ? (top ? top[i] : i) : 0;
                ops::cp_async_zfill<16, Cache::cg>(&tiles[part][row][8 * lane],
                                                   static_cast<const B*>(cache) +
                                                       std::int64_t(p) * cache_width + 256 * part +
                                                       8 * lane,
                                                   i < count ? 16 : 0);
            }
        }
        cp_commit();
    };
    // A thread's four 16-value pieces of a tile's keys (part 0) or values (1), from the rows `rows`
    // chose; zeros past the end. The loads take no branch, so that none waits for another: a row
    // past the end reads position 0 and discards it.
    uint4 held[2][4];
    unsigned scale[2][4];
    int at[4];
    bool live[4];
    const auto rows = [&](int c) {
#    pragma unroll
        for (int k = 0; k < 4; ++k) { live[k] = false, at[k] = 0; }
        if (c < last) {
#    pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = c * kTile + (k * 128 + tid) / 16;
                live[k]     = i < count;
                at[k]       = live[k] ? (top ? top[i] : i) : 0;
            }
        }
    };
    const auto fetch = [&](int part) {
#    pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j     = (k * 128 + tid) % 16;
            const auto* row =
                static_cast<const unsigned char*>(cache) + std::int64_t(at[k]) * L.bytes;
            const uint4 x   = part ? piece_bits<VC>(row + L.values, j) : piece_bits<KC>(row, j);
            const unsigned e = part ? piece_scale<VC>(row + L.value_scales, j)
                                    : piece_scale<KC>(row + L.key_scales, j);
            held[part][k]  = live[k] ? x : make_uint4(0, 0, 0, 0);
            scale[part][k] = live[k] ? e : 0U;
        }
    };
    const auto put = [&](int part) {
#    pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int piece = k * 128 + tid;
            uint4 lo, hi;
            if (part) {
                widen_piece<VC>(held[part][k], scale[part][k], lo, hi);
            } else {
                widen_piece<KC>(held[part][k], scale[part][k], lo, hi);
            }
            auto* to = &tiles[part][piece / 16][16 * (piece % 16)];
            *reinterpret_cast<uint4*>(to)     = lo;
            *reinterpret_cast<uint4*>(to + 8) = hi;
        }
    };
    if constexpr (Fp8) {
        rows(begin);
        fetch(0);
        fetch(1);
    } else {
        stage(begin, 0);
        stage(begin, 1);
    }
    if constexpr (rotated(F)) {
        // The rk formats' keys are H k / 8: each 128 of the query turns by H / 16, in BF16.
#    pragma unroll
        for (int i = warp; i < 32; i += 4) {
            const B* from = a.q + std::int64_t(head0 + i / 2) * 256 + 128 * (i % 2);
            float x[4];
#    pragma unroll
            for (int r = 0; r < 4; ++r) { x[r] = get(from, lane + 32 * r); }
            ops::kv_row::hadamard128(x, lane);
#    pragma unroll
            for (int r = 0; r < 4; ++r) {
                queries[i / 2][128 * (i % 2) + lane + 32 * r] =
                    __float2bfloat16_rn(x[r] * ops::kv128::kRotatedQueryScale);
            }
        }
    } else {
#    pragma unroll
        for (int row = warp; row < 16; row += 4) {
            *reinterpret_cast<uint4*>(&queries[row][8 * lane]) =
                *reinterpret_cast<const uint4*>(a.q + std::int64_t(head0 + row) * 256 + 8 * lane);
        }
    }
    if constexpr (Fp8) { put(0); }
    float high[2] = {-FLT_MAX, -FLT_MAX}, sum[2] = {}, acc[8][4] = {};
    for (int c = begin; c < last; ++c) {
        if constexpr (!Fp8) { cp_wait<1>(); }
        __syncthreads(); // the tile's keys, and the query with the first
        float score[4] = {};
#    pragma unroll
        for (int k = 0; k < 256; k += 16) {
            unsigned q0, q1, q2, q3, k0, k1;
            ldmatrix_x2(k0, k1,
                        smem_addr(&tiles[0][8 * warp + (lane & 7)][k + 8 * ((lane >> 3) & 1)]));
            ldmatrix_x4(q0, q1, q2, q3, smem_addr(&queries[lane & 15][k + 8 * (lane >> 4)]));
            mma_bf16(score[0], score[1], score[2], score[3], q0, q1, q2, q3, k0, k1);
        }
        const int key0 = c * kTile + 8 * warp + 2 * tq;
        float most[2]  = {-FLT_MAX, -FLT_MAX};
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            score[i]    = key0 + (i & 1) < count ? score[i] * (1.f / 16.f) : -FLT_MAX;
            most[i / 2] = fmaxf(most[i / 2], score[i]);
        }
#    pragma unroll
        for (int r = 0; r < 2; ++r) {
            most[r] = fmaxf(most[r], __shfl_xor_sync(0xffffffff, most[r], 1));
            most[r] = fmaxf(most[r], __shfl_xor_sync(0xffffffff, most[r], 2));
            if (!tq) { maxima[warp][g + 8 * r] = most[r]; }
        }
        __syncthreads(); // every warp has scored its keys and shared its maxima
        if constexpr (Fp8) {
            rows(c + 1);
            fetch(0);
        } else {
            stage(c + 1, 0);
        }
        float decay[2], p[4], part[2] = {};
#    pragma unroll
        for (int r = 0; r < 2; ++r) {
            float next = high[r];
#    pragma unroll
            for (int w = 0; w < 4; ++w) { next = fmaxf(next, maxima[w][g + 8 * r]); }
            decay[r] = expf(high[r] - next);
            high[r]  = next;
        }
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            p[i] = key0 + (i & 1) < count ? expf(score[i] - high[i / 2]) : 0.f;
            part[i / 2] += p[i];
        }
#    pragma unroll
        for (int r = 0; r < 2; ++r) {
            part[r] += __shfl_xor_sync(0xffffffff, part[r], 1);
            part[r] += __shfl_xor_sync(0xffffffff, part[r], 2);
            sum[r]  = sum[r] * decay[r] + part[r];
            float x = p[2 * r], y = p[2 * r + 1];
#    pragma unroll
            for (int i = 0; i < 3; ++i) {
                const unsigned bits = pack(x, y);
                const float2 f      = pair_of(bits);
                *reinterpret_cast<unsigned*>(&probs[i][g + 8 * r][8 * warp + 2 * tq]) = bits;
                x -= f.x, y -= f.y;
            }
        }
        if constexpr (Fp8) {
            put(1);
        } else {
            cp_wait<1>();
        }
        __syncthreads(); // the tile's values and its probabilities
        float z[8][4] = {};
#    pragma unroll
        for (int k = 0; k < kTile; k += 16) {
            unsigned u[3][4];
#    pragma unroll
            for (int i = 0; i < 3; ++i) {
                ldmatrix_x4(u[i][0], u[i][1], u[i][2], u[i][3],
                            smem_addr(&probs[i][lane & 15][k + 8 * (lane >> 4)]));
            }
#    pragma unroll
            for (int j = 0; j < 8; j += 2) {
                unsigned b[4];
                ldmatrix_x4_t(b[0], b[1], b[2], b[3],
                              smem_addr(&tiles[1][k + (lane & 7) + 8 * ((lane >> 3) & 1)]
                                              [64 * warp + 8 * j + 8 * (lane >> 4)]));
#    pragma unroll
                for (int i = 0; i < 6; ++i) {
                    auto& f       = z[j + i % 2];
                    const auto& v = u[i / 2];
                    mma_bf16(f[0], f[1], f[2], f[3], v[0], v[1], v[2], v[3], b[2 * (i % 2)],
                             b[2 * (i % 2) + 1]);
                }
            }
        }
#    pragma unroll
        for (int i = 0; i < 32; ++i) {
            float& f = acc[i / 4][i % 4];
            f        = __fadd_rn(__fmul_rn(f, decay[i % 4 / 2]), z[i / 4][i % 4]);
        }
        __syncthreads(); // every warp has read the values, probabilities and maxima
        if constexpr (Fp8) {
            fetch(1);
            put(0);
        } else {
            stage(c + 1, 1);
        }
    }
    if constexpr (!Fp8) { cp_wait<0>(); }
#    pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (!tq) { sums[warp][g + 8 * r] = sum[r]; }
    }
    __syncthreads();
#    pragma unroll
    for (int r = 0; r < 2; ++r) {
        float total = 0.f;
#    pragma unroll
        for (int w = 0; w < 4; ++w) { total += sums[w][g + 8 * r]; }
        if (gridDim.y > 1) {
            float* out = parts + ((t * gridDim.y + blockIdx.y) * QH + head0 - QH * t + g + 8 * r) *
                                     kPart;
            if (!warp && !tq) { out[256] = high[r], out[257] = total; }
#    pragma unroll
            for (int j = 0; j < 8; ++j) {
                out[64 * warp + 8 * j + 2 * tq]     = acc[j][2 * r];
                out[64 * warp + 8 * j + 2 * tq + 1] = acc[j][2 * r + 1];
            }
            continue;
        }
        const float inv = 1.f / total;
        B* out          = a.out + std::int64_t(head0 + g + 8 * r) * 256 + 64 * warp + 2 * tq;
#    pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<unsigned*>(out + 8 * j) =
                pack(acc[j][2 * r] * inv, acc[j][2 * r + 1] * inv);
        }
    }
#endif
}

// Turing's FP16 tensor cores attend over E4M3 rows (`fp8`) as attention_tc_kernel does, in blocks
// small enough for two to share an SM's 64 KiB: one tile buffer takes a tile's keys, then its
// values. A row's codes moved into FP16 are its values times 2^-8 over its 128's power of two,
// without rounding. A query row's BF16 values times the power of two that brings the largest below
// 2^15 are FP16 values (as in index_f16_kernel), so each key 128 scores in an FP32 sum of its own,
// which its power of two then scales. The power of two of a value 128 joins the probabilities: a
// key's probability times its power of two over the tile's largest enters P V in three FP16 parts
// 11 bits apart, all 24 bits of it; the first part sums apart from the other two.
template <class G>
__global__ void __launch_bounds__(128, 2)
    attention_f16_kernel(Attention a, const void* __restrict__ cache, const int* position,
                         float* __restrict__ parts) {
#if defined(NINFER_SM75_DEVICE)
    constexpr int QH      = G::query_heads;
    constexpr RowLayout L = row_layout(KvForm::Exact);
    __shared__ __align__(16) __half queries[16][kPitch];
    __shared__ __align__(16) __half tile[kTile][kPitch]; // keys, then values
    __shared__ __align__(16) float probs[16][kTile + 8];
    __shared__ float maxima[4][16], sums[4][16];
    __shared__ unsigned char powers[2][2][kTile]; // keys' and values' exponent bytes, by 128
    __shared__ int factors[16];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tq = lane & 3, end = *position + t + 1;
    const int head0 = QH * t + 16 * int(blockIdx.z); // the block's first query row
    const int count = min(end, index_top), tiles_n = (count + kTile - 1) / kTile;
    const int begin = blockIdx.y * tiles_n / gridDim.y,
              last  = (blockIdx.y + 1) * tiles_n / gridDim.y;
    const int* top  = end > index_top ? a.top + std::int64_t(t) * index_top : nullptr;
    uint4 held[2][4];
    unsigned scale[2][4];
    int at[4];
    bool live[4];
    const auto rows = [&](int c) {
#    pragma unroll
        for (int k = 0; k < 4; ++k) { live[k] = false, at[k] = 0; }
        if (c < last) {
#    pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = c * kTile + (k * 128 + tid) / 16;
                live[k]     = i < count;
                at[k]       = live[k] ? (top ? top[i] : i) : 0;
            }
        }
    };
    const auto fetch = [&](int part) {
#    pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j     = (k * 128 + tid) % 16;
            const auto* row =
                static_cast<const unsigned char*>(cache) + std::int64_t(at[k]) * L.bytes;
            const uint4 x    = piece_bits<Coding::Exact>(row + (part ? L.values : 0), j);
            const unsigned e = piece_scale<Coding::Exact>(
                row + (part ? L.value_scales : L.key_scales), j);
            held[part][k]  = live[k] ? x : make_uint4(0, 0, 0, 0);
            scale[part][k] = live[k] ? e : 0U;
        }
    };
    const auto put = [&](int part) {
#    pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int piece     = k * 128 + tid;
            const uint4 x       = held[part][k];
            const unsigned w[4] = {x.x, x.y, x.z, x.w};
            unsigned out[8];
#    pragma unroll
            for (int j = 0; j < 8; ++j) { // two codes, each shifted left by 8, then moved
                const unsigned l = __byte_perm(w[j / 2], 0U, j % 2 ? 0x3424U : 0x1404U);
                out[j]           = (l & 0x80008000U) | (l >> 1 & 0x3f803f80U);
            }
            auto* to = &tile[piece / 16][16 * (piece % 16)];
            *reinterpret_cast<uint4*>(to)     = make_uint4(out[0], out[1], out[2], out[3]);
            *reinterpret_cast<uint4*>(to + 8) = make_uint4(out[4], out[5], out[6], out[7]);
            if (piece % 8 == 0) {
                powers[part][piece % 16 / 8][piece / 16] = (unsigned char)scale[part][k];
            }
        }
    };
    rows(begin);
    fetch(0);
    fetch(1);
    {
        // Eight threads a query row, 32 values each.
        const int row = tid >> 3, s = tid & 7;
        const B* from = a.q + std::int64_t(head0 + row) * 256 + 32 * s;
        uint4 v[4];
        unsigned high = 0;
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i]                = *reinterpret_cast<const uint4*>(from + 8 * i);
            const unsigned u[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                high = max(high, max(u[j] & 0x7fffU, u[j] >> 16 & 0x7fffU));
            }
        }
#    pragma unroll
        for (int i = 1; i < 8; i <<= 1) { high = max(high, __shfl_xor_sync(0xffffffff, high, i)); }
        const int f = high ? min(141 - int(high >> 7), 127) : 0;
        if (!s) { factors[row] = f; }
        const float factor = __uint_as_float(unsigned(f + 127) << 23);
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned u[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
            unsigned h[4];
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 pair = __floats2half2_rn(__uint_as_float(u[j] << 16) * factor,
                                                       __uint_as_float(u[j] & ~0xffffU) * factor);
                h[j]               = *reinterpret_cast<const unsigned*>(&pair);
            }
            *reinterpret_cast<uint4*>(&queries[row][32 * s + 8 * i]) =
                make_uint4(h[0], h[1], h[2], h[3]);
        }
    }
    put(0);
    // The parts of a probability pair: x and y, their residues times 2^11, and those residues'.
    const auto split = [](float x, float y, unsigned (&p)[3]) {
        const __half2 h0 = __floats2half2_rn(x, y);
        const float2 f0  = __half22float2(h0);
        x                = (x - f0.x) * 2048.f, y = (y - f0.y) * 2048.f;
        const __half2 h1 = __floats2half2_rn(x, y);
        const float2 f1  = __half22float2(h1);
        const __half2 h2 = __floats2half2_rn(x - f1.x, y - f1.y);
        p[0]             = *reinterpret_cast<const unsigned*>(&h0);
        p[1]             = *reinterpret_cast<const unsigned*>(&h1);
        p[2]             = *reinterpret_cast<const unsigned*>(&h2);
    };
    float high[2] = {-FLT_MAX, -FLT_MAX}, sum[2] = {}, acc[8][4] = {};
    for (int c = begin; c < last; ++c) {
        __syncthreads(); // the tile's keys and their powers, and the queries with the first
        float s[2][4] = {};
#    pragma unroll
        for (int k = 0; k < 256; k += 16) {
            unsigned q0, q1, q2, q3, k0, k1;
            ldmatrix_x2(k0, k1, smem_addr(&tile[8 * warp + (lane & 7)][k + 8 * ((lane >> 3) & 1)]));
            ldmatrix_x4(q0, q1, q2, q3, smem_addr(&queries[lane & 15][k + 8 * (lane >> 4)]));
            auto& z = s[k / 128];
            ops::mma_f16(z[0], z[1], z[2], z[3], q0, q1, q2, q3, k0, k1);
        }
        const int key0 = c * kTile + 8 * warp + 2 * tq;
        float kf[2][2], rf[2], score[4], most[2] = {-FLT_MAX, -FLT_MAX};
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned e = powers[0][i / 2][8 * warp + 2 * tq + i % 2];
            kf[i / 2][i % 2] = e ? __uint_as_float(e << 23) : 0.f; // 2^(e - 127)
        }
#    pragma unroll
        for (int r = 0; r < 2; ++r) { // 2^(4 - f): 2^8 for the codes, 1/16 for the scale
            rf[r] = __uint_as_float(unsigned(131 - factors[g + 8 * r]) << 23);
        }
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x = __fmul_rn(__fadd_rn(__fmul_rn(s[0][i], kf[0][i & 1]),
                                                __fmul_rn(s[1][i], kf[1][i & 1])),
                                      rf[i / 2]);
            score[i]      = key0 + (i & 1) < count ? x : -FLT_MAX;
            most[i / 2]   = fmaxf(most[i / 2], score[i]);
        }
#    pragma unroll
        for (int r = 0; r < 2; ++r) {
            most[r] = fmaxf(most[r], __shfl_xor_sync(0xffffffff, most[r], 1));
            most[r] = fmaxf(most[r], __shfl_xor_sync(0xffffffff, most[r], 2));
            if (!tq) { maxima[warp][g + 8 * r] = most[r]; }
        }
        __syncthreads(); // every warp has scored its keys and shared its maxima
        put(1);
        rows(c + 1);
        fetch(0);
        float decay[2], p[4], part[2] = {};
#    pragma unroll
        for (int r = 0; r < 2; ++r) {
            float next = high[r];
#    pragma unroll
            for (int w = 0; w < 4; ++w) { next = fmaxf(next, maxima[w][g + 8 * r]); }
            decay[r] = expf(high[r] - next);
            high[r]  = next;
        }
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            p[i] = key0 + (i & 1) < count ? expf(score[i] - high[i / 2]) : 0.f;
            part[i / 2] += p[i];
        }
#    pragma unroll
        for (int r = 0; r < 2; ++r) {
            part[r] += __shfl_xor_sync(0xffffffff, part[r], 1);
            part[r] += __shfl_xor_sync(0xffffffff, part[r], 2);
            sum[r] = sum[r] * decay[r] + part[r];
            *reinterpret_cast<float2*>(&probs[g + 8 * r][8 * warp + 2 * tq]) =
                make_float2(p[2 * r], p[2 * r + 1]);
        }
        __syncthreads(); // the tile's values, their powers and its probabilities
        // Lane l: key l's value power of two in the warp's 128, over the tile's largest.
        const unsigned e = powers[1][warp / 2][lane];
        unsigned most_e  = e;
#    pragma unroll
        for (int i = 16; i; i >>= 1) {
            most_e = max(most_e, __shfl_xor_sync(0xffffffff, most_e, i));
        }
        const int d     = int(e) - int(most_e);
        const float fac = e && d > -127 ? __uint_as_float(unsigned(d + 127) << 23) : 0.f;
        float z[2][8][4] = {};
#    pragma unroll
        for (int k = 0; k < kTile; k += 16) {
            unsigned u[3][4];
#    pragma unroll
            for (int h = 0; h < 2; ++h) { // columns k + 2 tq + 8 h and the next
                const int col = k + 8 * h + 2 * tq;
                const float f0 = __shfl_sync(0xffffffff, fac, col);
                const float f1 = __shfl_sync(0xffffffff, fac, col + 1);
#    pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float2 x = *reinterpret_cast<const float2*>(&probs[g + 8 * r][col]);
                    unsigned q[3];
                    split(x.x * f0, x.y * f1, q);
#    pragma unroll
                    for (int i = 0; i < 3; ++i) { u[i][2 * h + r] = q[i]; }
                }
            }
#    pragma unroll
            for (int j = 0; j < 8; j += 2) {
                unsigned b[4];
                ldmatrix_x4_t(b[0], b[1], b[2], b[3],
                              smem_addr(&tile[k + (lane & 7) + 8 * ((lane >> 3) & 1)]
                                             [64 * warp + 8 * j + 8 * (lane >> 4)]));
#    pragma unroll
                for (int i = 0; i < 6; ++i) {
                    auto& f       = z[i / 2 ? 1 : 0][j + i % 2];
                    const auto& v = u[i / 2];
                    ops::mma_f16(f[0], f[1], f[2], f[3], v[0], v[1], v[2], v[3], b[2 * (i % 2)],
                                 b[2 * (i % 2) + 1]);
                }
            }
        }
        // 2^(most_e - 119): 2^8 for the codes.
        const float vs = most_e ? __uint_as_float(unsigned(min(int(most_e) + 8, 254)) << 23) : 0.f;
#    pragma unroll
        for (int i = 0; i < 32; ++i) {
            float& f      = acc[i / 4][i % 4];
            const float y = __fmaf_rn(z[1][i / 4][i % 4], 1.f / 2048.f, z[0][i / 4][i % 4]);
            const float x = __fmul_rn(y, vs);
            f             = __fadd_rn(__fmul_rn(f, decay[i % 4 / 2]), x);
        }
        __syncthreads(); // every warp has read the values, probabilities and maxima
        fetch(1);
        put(0);
    }
#    pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (!tq) { sums[warp][g + 8 * r] = sum[r]; }
    }
    __syncthreads();
#    pragma unroll
    for (int r = 0; r < 2; ++r) {
        float total = 0.f;
#    pragma unroll
        for (int w = 0; w < 4; ++w) { total += sums[w][g + 8 * r]; }
        if (gridDim.y > 1) {
            float* out = parts + ((t * gridDim.y + blockIdx.y) * QH + head0 - QH * t + g + 8 * r) *
                                     kPart;
            if (!warp && !tq) { out[256] = high[r], out[257] = total; }
#    pragma unroll
            for (int j = 0; j < 8; ++j) {
                out[64 * warp + 8 * j + 2 * tq]     = acc[j][2 * r];
                out[64 * warp + 8 * j + 2 * tq + 1] = acc[j][2 * r + 1];
            }
            continue;
        }
        const float inv = 1.f / total;
        B* out          = a.out + std::int64_t(head0 + g + 8 * r) * 256 + 64 * warp + 2 * tq;
#    pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<unsigned*>(out + 8 * j) =
                pack(acc[j][2 * r] * inv, acc[j][2 * r + 1] * inv);
        }
    }
#endif
}

// Volta's FP16 tensor cores attend over E4M3 rows as attention_f16_kernel does, in m8n8k4
// products. In S = Q K^T a warp scores eight keys of the tile for the 16 query rows: quad pair qp
// takes rows 8 (qp & 1) .. + 7 and dimensions 128 (qp >> 1) .. + 127, so that each half meets its
// keys' power of two before the lanes 8 apart add the two. In P V a warp sums 64 dimensions: quad
// pair qp takes the same rows and dimensions 8 (qp >> 1) .. + 7 of every 16, from the
// probabilities' three FP16 parts in m8n8k4.row.row products. A lane's accumulator rows are the
// same in both, so its softmax state stays in its registers.
template <class G>
__global__ void __launch_bounds__(128)
    attention_hmma_kernel(Attention a, const void* __restrict__ cache, const int* position,
                          float* __restrict__ parts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    constexpr int QH      = G::query_heads;
    constexpr int VP      = 256 + 16; // the tile's pitch: consecutive rows 8 banks apart
    constexpr RowLayout L = row_layout(KvForm::Exact);
    __shared__ __align__(16) __half queries[16][kPitch];
    __shared__ __align__(16) __half tile[kTile][VP]; // keys, then values
    __shared__ __align__(16) float probs[16][kTile + 8];
    __shared__ float maxima[4][16], sums[4][16];
    __shared__ unsigned char powers[2][2][kTile]; // keys' and values' exponent bytes, by 128
    __shared__ int factors[16];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qp = lane >> 2 & 3, hl = lane >> 4, half = qp >> 1;
    // The lane's A row, and its accumulator rows crow and crow + 2.
    const int arow = 8 * (qp & 1) + (lane & 3) + 4 * hl;
    const int crow = 8 * (qp & 1) + (lane & 1) + 4 * hl;
    const int end   = *position + t + 1;
    const int head0 = QH * t + 16 * int(blockIdx.z); // the block's first query row
    const int count = min(end, index_top), tiles_n = (count + kTile - 1) / kTile;
    const int begin = blockIdx.y * tiles_n / gridDim.y,
              last  = (blockIdx.y + 1) * tiles_n / gridDim.y;
    const int* top  = end > index_top ? a.top + std::int64_t(t) * index_top : nullptr;
    uint4 held[2][4];
    unsigned scale[2][4];
    int at[4];
    bool live[4];
    const auto rows = [&](int c) {
#    pragma unroll
        for (int k = 0; k < 4; ++k) { live[k] = false, at[k] = 0; }
        if (c < last) {
#    pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = c * kTile + (k * 128 + tid) / 16;
                live[k]     = i < count;
                at[k]       = live[k] ? (top ? top[i] : i) : 0;
            }
        }
    };
    const auto fetch = [&](int part) {
#    pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j     = (k * 128 + tid) % 16;
            const auto* row =
                static_cast<const unsigned char*>(cache) + std::int64_t(at[k]) * L.bytes;
            const uint4 x    = piece_bits<Coding::Exact>(row + (part ? L.values : 0), j);
            const unsigned e = piece_scale<Coding::Exact>(
                row + (part ? L.value_scales : L.key_scales), j);
            held[part][k]  = live[k] ? x : make_uint4(0, 0, 0, 0);
            scale[part][k] = live[k] ? e : 0U;
        }
    };
    const auto put = [&](int part) {
#    pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int piece     = k * 128 + tid;
            const uint4 x       = held[part][k];
            const unsigned w[4] = {x.x, x.y, x.z, x.w};
            unsigned out[8];
#    pragma unroll
            for (int j = 0; j < 8; ++j) { // two codes, each shifted left by 8, then moved
                const unsigned l = __byte_perm(w[j / 2], 0U, j % 2 ? 0x3424U : 0x1404U);
                out[j]           = (l & 0x80008000U) | (l >> 1 & 0x3f803f80U);
            }
            auto* to = &tile[piece / 16][16 * (piece % 16)];
            *reinterpret_cast<uint4*>(to)     = make_uint4(out[0], out[1], out[2], out[3]);
            *reinterpret_cast<uint4*>(to + 8) = make_uint4(out[4], out[5], out[6], out[7]);
            if (piece % 8 == 0) {
                powers[part][piece % 16 / 8][piece / 16] = (unsigned char)scale[part][k];
            }
        }
    };
    rows(begin);
    fetch(0);
    fetch(1);
    {
        // Eight threads a query row, 32 values each.
        const int row = tid >> 3, s = tid & 7;
        const B* from = a.q + std::int64_t(head0 + row) * 256 + 32 * s;
        uint4 v[4];
        unsigned high = 0;
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i]                = *reinterpret_cast<const uint4*>(from + 8 * i);
            const unsigned u[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                high = max(high, max(u[j] & 0x7fffU, u[j] >> 16 & 0x7fffU));
            }
        }
#    pragma unroll
        for (int i = 1; i < 8; i <<= 1) { high = max(high, __shfl_xor_sync(0xffffffff, high, i)); }
        const int f = high ? min(141 - int(high >> 7), 127) : 0;
        if (!s) { factors[row] = f; }
        const float factor = __uint_as_float(unsigned(f + 127) << 23);
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned u[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
            unsigned h[4];
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 pair = __floats2half2_rn(__uint_as_float(u[j] << 16) * factor,
                                                       __uint_as_float(u[j] & ~0xffffU) * factor);
                h[j]               = *reinterpret_cast<const unsigned*>(&pair);
            }
            *reinterpret_cast<uint4*>(&queries[row][32 * s + 8 * i]) =
                make_uint4(h[0], h[1], h[2], h[3]);
        }
    }
    put(0);
    // The parts of a probability pair: x and y, their residues times 2^11, and those residues'.
    const auto split = [](float x, float y, unsigned (&p)[3]) {
        const __half2 h0 = __floats2half2_rn(x, y);
        const float2 f0  = __half22float2(h0);
        x                = (x - f0.x) * 2048.f, y = (y - f0.y) * 2048.f;
        const __half2 h1 = __floats2half2_rn(x, y);
        const float2 f1  = __half22float2(h1);
        const __half2 h2 = __floats2half2_rn(x - f1.x, y - f1.y);
        p[0]             = *reinterpret_cast<const unsigned*>(&h0);
        p[1]             = *reinterpret_cast<const unsigned*>(&h1);
        p[2]             = *reinterpret_cast<const unsigned*>(&h2);
    };
    // Element i of a lane's tiles: row crow + (i & 2); key 8 warp + (i & 4) + (lane & 2) + (i & 1)
    // of the scores, dimension 64 warp + 16 j + 8 half + (i & 4) + (lane & 2) + (i & 1) of acc[j].
    float high[2] = {-FLT_MAX, -FLT_MAX}, sum[2] = {}, acc[4][8] = {};
    for (int c = begin; c < last; ++c) {
        __syncthreads(); // the tile's keys and their powers, and the queries with the first
        float s[8] = {};
        {
            const __half* q = &queries[arow][128 * half];
            const __half* k = &tile[8 * warp + (lane & 3) + 4 * hl][128 * half];
#    pragma unroll
            for (int d = 0; d < 128; d += 8) {
                const uint4 x = *reinterpret_cast<const uint4*>(q + d);
                const uint4 y = *reinterpret_cast<const uint4*>(k + d);
                hmma884<false>(s, x.x, x.y, y.x, y.y);
                hmma884<false>(s, x.z, x.w, y.z, y.w);
            }
        }
        float rf[2], score[8], most[2] = {-FLT_MAX, -FLT_MAX};
#    pragma unroll
        for (int r = 0; r < 2; ++r) { // 2^(4 - f): 2^8 for the codes, 1/16 for the scale
            rf[r] = __uint_as_float(unsigned(131 - factors[crow + 2 * r]) << 23);
        }
#    pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col    = 8 * warp + (i & 4) + (lane & 2) + (i & 1);
            const unsigned e = powers[0][half][col];
            const float x    = __fmul_rn(s[i], e ? __uint_as_float(e << 23) : 0.f); // 2^(e - 127)
            const float y    = __shfl_xor_sync(0xffffffff, x, 8); // the other half's
            const float z    = __fmul_rn(half ? __fadd_rn(y, x) : __fadd_rn(x, y), rf[i >> 1 & 1]);
            score[i]         = c * kTile + col < count ? z : -FLT_MAX;
            most[i >> 1 & 1] = fmaxf(most[i >> 1 & 1], score[i]);
        }
#    pragma unroll
        for (int r = 0; r < 2; ++r) {
            most[r] = fmaxf(most[r], __shfl_xor_sync(0xffffffff, most[r], 2));
            if (!(lane & 10)) { maxima[warp][crow + 2 * r] = most[r]; }
        }
        __syncthreads(); // every warp has scored its keys and shared its maxima
        put(1);
        rows(c + 1);
        fetch(0);
        float decay[2], p[8], part[2] = {};
#    pragma unroll
        for (int r = 0; r < 2; ++r) {
            float next = high[r];
#    pragma unroll
            for (int w = 0; w < 4; ++w) { next = fmaxf(next, maxima[w][crow + 2 * r]); }
            decay[r] = expf(high[r] - next);
            high[r]  = next;
        }
#    pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = 8 * warp + (i & 4) + (lane & 2) + (i & 1);
            p[i]          = c * kTile + col < count ? expf(score[i] - high[i >> 1 & 1]) : 0.f;
            part[i >> 1 & 1] += p[i];
        }
#    pragma unroll
        for (int r = 0; r < 2; ++r) {
            part[r] += __shfl_xor_sync(0xffffffff, part[r], 2);
            sum[r] = sum[r] * decay[r] + part[r];
        }
        if (!half) {
#    pragma unroll
            for (int i = 0; i < 8; i += 2) {
                *reinterpret_cast<float2*>(
                    &probs[crow + (i & 2)][8 * warp + (i & 4) + (lane & 2)]) =
                    make_float2(p[i], p[i + 1]);
            }
        }
        __syncthreads(); // the tile's values, their powers and its probabilities
        // Lane l: key l's value power of two in the warp's 128, over the tile's largest.
        const unsigned e = powers[1][warp / 2][lane];
        unsigned most_e  = e;
#    pragma unroll
        for (int i = 16; i; i >>= 1) {
            most_e = max(most_e, __shfl_xor_sync(0xffffffff, most_e, i));
        }
        const int d      = int(e) - int(most_e);
        const float fac  = e && d > -127 ? __uint_as_float(unsigned(d + 127) << 23) : 0.f;
        const __half* v  = &tile[lane & 3][64 * warp + 8 * half + 4 * hl];
        float z[2][4][8] = {};
#    pragma unroll
        for (int k = 0; k < kTile; k += 4) {
            const float4 x = *reinterpret_cast<const float4*>(&probs[arow][k]);
            unsigned u[2][3]; // keys k, k + 1 and k + 2, k + 3
            split(x.x * __shfl_sync(0xffffffff, fac, k), x.y * __shfl_sync(0xffffffff, fac, k + 1),
                  u[0]);
            split(x.z * __shfl_sync(0xffffffff, fac, k + 2),
                  x.w * __shfl_sync(0xffffffff, fac, k + 3), u[1]);
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 b = *reinterpret_cast<const uint2*>(v + k * VP + 16 * j);
                hmma884<true>(z[0][j], u[0][0], u[1][0], b.x, b.y);
                hmma884<true>(z[1][j], u[0][1], u[1][1], b.x, b.y);
                hmma884<true>(z[1][j], u[0][2], u[1][2], b.x, b.y);
            }
        }
        // 2^(most_e - 119): 2^8 for the codes.
        const float vs = most_e ? __uint_as_float(unsigned(min(int(most_e) + 8, 254)) << 23) : 0.f;
#    pragma unroll
        for (int i = 0; i < 32; ++i) {
            float& f      = acc[i / 8][i % 8];
            const float y = __fmaf_rn(z[1][i / 8][i % 8], 1.f / 2048.f, z[0][i / 8][i % 8]);
            const float x = __fmul_rn(y, vs);
            f             = __fadd_rn(__fmul_rn(f, decay[i >> 1 & 1]), x);
        }
        __syncthreads(); // every warp has read the values, probabilities and maxima
        fetch(1);
        put(0);
    }
#    pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (!(lane & 10)) { sums[warp][crow + 2 * r] = sum[r]; }
    }
    __syncthreads();
#    pragma unroll
    for (int r = 0; r < 2; ++r) {
        float total = 0.f;
#    pragma unroll
        for (int w = 0; w < 4; ++w) { total += sums[w][crow + 2 * r]; }
        const int dim = 64 * warp + 8 * half + (lane & 2);
        if (gridDim.y > 1) {
            float* out = parts + ((t * gridDim.y + blockIdx.y) * QH + head0 - QH * t + crow +
                                  2 * r) * kPart;
            if (!warp && !(lane & 10)) { out[256] = high[r], out[257] = total; }
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
#    pragma unroll
                for (int ii = 0; ii < 8; ii += 4) {
                    out[dim + 16 * j + ii]     = acc[j][2 * r + ii];
                    out[dim + 16 * j + ii + 1] = acc[j][2 * r + ii + 1];
                }
            }
            continue;
        }
        const float inv = 1.f / total;
        B* out          = a.out + std::int64_t(head0 + crow + 2 * r) * 256 + dim;
#    pragma unroll
        for (int j = 0; j < 4; ++j) {
#    pragma unroll
            for (int ii = 0; ii < 8; ii += 4) {
                *reinterpret_cast<unsigned*>(out + 16 * j + ii) =
                    pack(acc[j][2 * r + ii] * inv, acc[j][2 * r + ii + 1] * inv);
            }
        }
    }
#endif
}

// Block (token, head): the pieces' softmaxes as one.
template <class G>
__global__ void merge_kernel(Attention a, const float* parts, int pieces) {
    constexpr int QH = G::query_heads;
    const int row = blockIdx.x * QH + blockIdx.y, tid = threadIdx.x;
    const auto part = [&](int p) {
        return parts + ((int(blockIdx.x) * pieces + p) * QH + int(blockIdx.y)) * kPart;
    };
    float high = -FLT_MAX, total = 0.f, sum = 0.f;
    for (int p = 0; p < pieces; ++p) { high = fmaxf(high, part(p)[256]); }
    for (int p = 0; p < pieces; ++p) {
        const float w = expf(part(p)[256] - high);
        total += w * part(p)[257];
        sum += w * part(p)[tid];
    }
    a.out[row * 256 + tid] = __float2bfloat16_rn(sum / total);
}

bool tensor_cores() {
    const auto tier = ops::current_device_tier();
    return tier == ops::DeviceTier::Ampere || tier == ops::DeviceTier::Blackwell;
}

// FP8 index keys on Turing's FP16 tensor cores (index_f16_kernel).
bool f16_index(KvForm form) {
    return form != KvForm::Bf16 && ops::current_device_tier() == ops::DeviceTier::Turing;
}

// FP8 index keys on Volta's FP16 tensor cores (index_hmma_kernel).
bool hmma_index(KvForm form) {
    return form != KvForm::Bf16 && ops::current_device_tier() == ops::DeviceTier::Volta;
}

// E4M3 rows on Turing's FP16 tensor cores (attention_f16_kernel), in calls of more than
// piece_tokens tokens; the narrower ones keep attention_kernel's pieces.
bool f16_attention(KvForm form, int n) {
    return form == KvForm::Exact && n > piece_tokens &&
           ops::current_device_tier() == ops::DeviceTier::Turing;
}

// E4M3 rows on Volta's FP16 tensor cores (attention_hmma_kernel), in the same calls.
bool hmma_attention(KvForm form, int n) {
    return form == KvForm::Exact && n > piece_tokens &&
           ops::current_device_tier() == ops::DeviceTier::Volta;
}

// Shared memory holds 8192 candidates on the cards that allow a block 99 KiB of it.
bool wide_selection() {
    const auto tier = ops::current_device_tier();
    return tier != ops::DeviceTier::Pascal && tier != ops::DeviceTier::Turing;
}

template <int Capacity>
void select(Attention a, const int* position, int first, int keys_end, int stride, int n,
            cudaStream_t stream) {
    // Only the dynamic part: the static arrays (4,160 bytes) count apart. With 5376 candidates both
    // fit the 48 KiB of a Pascal block.
    constexpr int kBytes = Capacity * 2 * sizeof(unsigned);
    raise_dynamic_shared_memory(select_kernel<Capacity>, kBytes);
    select_kernel<Capacity><<<n, 256, kBytes, stream>>>(a, position, first, keys_end, stride);
}

} // namespace

int index_rows(int context, int n) {
    constexpr std::int64_t kBytes = std::int64_t(264) << 20;
    const std::int64_t fit = kBytes / (index_stride(context) * std::int64_t(sizeof(unsigned)));
    return int(
        std::min<std::int64_t>(n, std::max<std::int64_t>(128, fit / kIndexTokens * kIndexTokens)));
}

template <class G>
void select_positions(Attention a, const void* cache, const int* position, int limit, int rows,
                      int n, cudaStream_t stream) {
    const int keys   = index_keys(limit);
    const int stride = index_stride(limit);
    const bool f16   = f16_index(a.form);
    const bool hmma  = hmma_index(a.form);
    const bool tiles = tensor_cores() || f16 || hmma;
    const int sms    = int(ops::detail::current_device_multiprocessors(80));
    for (int first = 0; first < n; first += rows) {
        const int m = std::min(n - first, rows);
        if (tiles) {
            const int y = (m + kIndexTokens - 1) / kIndexTokens;
            const int x = std::clamp((4 * sms + y - 1) / y, 1, keys / kIndexKeys);
            const auto kernel = hmma                     ? index_hmma_kernel<G>
                                : f16                    ? index_f16_kernel<G>
                                : a.form != KvForm::Bf16 ? index_tc_kernel<G, true>
                                                         : index_tc_kernel<G, false>;
            kernel<<<dim3(x, y), 128, 0, stream>>>(a, cache, position, first, m, keys, stride);
        } else {
            const auto kernel =
                a.form != KvForm::Bf16 ? index_kernel<G, true> : index_kernel<G, false>;
            kernel<<<dim3(std::min(512, (limit + 7) / 8), m), 256, 0, stream>>>(a, cache, position,
                                                                               first, stride);
        }
        const int most = tiles ? keys : 0;
        if (wide_selection()) {
            select<8192>(a, position, first, most, stride, m, stream);
        } else {
            select<5376>(a, position, first, most, stride, m, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
bool attend_tiles(Attention a, const void* cache, const int* position, float* parts, int n,
                  cudaStream_t stream) {
    const bool f16  = f16_attention(a.form, n);
    const bool hmma = hmma_attention(a.form, n);
    if (!tensor_cores() && !f16 && !hmma) { return false; }
    constexpr int groups = G::query_heads / 16;
    const int sms        = int(ops::detail::current_device_multiprocessors(80));
    int pieces           = 1;
    while (pieces < attention_pieces && 2 * pieces * n * groups <= sms) { pieces *= 2; }
    if (hmma) {
        attention_hmma_kernel<G>
            <<<dim3(n, pieces, groups), 128, 0, stream>>>(a, cache, position, parts);
    } else if (f16) {
        attention_f16_kernel<G>
            <<<dim3(n, pieces, groups), 128, 0, stream>>>(a, cache, position, parts);
    } else {
        with_form(a.form, [&](auto form) {
            attention_tc_kernel<G, form()>
                <<<dim3(n, pieces, groups), 128, 0, stream>>>(a, cache, position, parts);
        });
    }
    if (pieces > 1) {
        merge_kernel<G><<<dim3(n, G::query_heads), 256, 0, stream>>>(a, parts, pieces);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template <class G>
void merge_pieces(Attention a, const float* parts, int n, int pieces, cudaStream_t stream) {
    merge_kernel<G><<<dim3(n, G::query_heads), 256, 0, stream>>>(a, parts, pieces);
    CUDA_CHECK(cudaGetLastError());
}

#define NINFER_MISTRAL5_ATTENTION(G)                                                              \
    template void select_positions<G>(Attention, const void*, const int*, int, int, int,         \
                                      cudaStream_t);                                             \
    template bool attend_tiles<G>(Attention, const void*, const int*, float*, int, cudaStream_t); \
    template void merge_pieces<G>(Attention, const float*, int, int, cudaStream_t);
NINFER_MISTRAL5_ATTENTION(Nano)
NINFER_MISTRAL5_ATTENTION(Flash)
#undef NINFER_MISTRAL5_ATTENTION

} // namespace ninfer::models::mistral5::kernels
