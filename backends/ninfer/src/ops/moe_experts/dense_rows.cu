// ninfer::ops - routed-expert products over BF16 and MXFP8 rows (contract in
// ops/moe_experts/dense_rows.h): one kernel on CUDA cores for any card, one on tensor cores for
// sm_80 and newer.
#include "ops/moe_experts/dense_rows.h"

#include "core/pdl_arch.cuh"
#include "ops/common/device_route_lookup.h"
#include "ops/common/device_tier.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/kv_cache/kv_row_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::ops {
namespace {

void check_launch(const char* what) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

unsigned blocks_for(std::int64_t n, int threads) {
    return static_cast<unsigned>((n + threads - 1) / threads);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFu, v, o); }
    return v;
}

// ---- CUDA cores ---------------------------------------------------------------------------------

constexpr int kBfWarps = 4, kBfRowsPerWarp = 2, kBfPairs = 32, kBfChunk = 256;
constexpr int kBfRows = kBfWarps * kBfRowsPerWarp;

__device__ __forceinline__ void bf16x8(const uint4& v, float (&f)[8]) {
    const auto* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 x = __bfloat1622float2(h[i]);
        f[2 * i]       = x.x;
        f[2 * i + 1]   = x.y;
    }
}

// An expert's stored rows as expert_rows_kernel reads them: eight FP32 values of row `row` from
// column c, each the stored value exactly.
struct Bf16Rows {
    const void* const* table;
    struct Expert {
        const __nv_bfloat16* w;
        __device__ void load(int row, int k, int c, float (&f)[8]) const {
            bf16x8(*reinterpret_cast<const uint4*>(w + std::int64_t(row) * k + c), f);
        }
    };
    __device__ Expert expert(int e) const { return {static_cast<const __nv_bfloat16*>(table[e])}; }
};

// MXFP8 rows: K E4M3 codes and K/32 E8M0 scales a row, decoded as the MXFP8 KV planes are.
struct Mxfp8Rows {
    const void* const* codes;
    const void* const* scales;
    struct Expert {
        const std::uint8_t *codes, *scales;
        __device__ void load(int row, int k, int c, float (&f)[8]) const {
            kv_row::Chunk<kv_row::KvCoding::Mxfp8>::decode(
                *reinterpret_cast<const uint2*>(codes + std::int64_t(row) * k + c),
                scales[std::int64_t(row) * (k / 32) + c / 32], f);
        }
    };
    __device__ Expert expert(int e) const {
        return {static_cast<const std::uint8_t*>(codes[e]),
                static_cast<const std::uint8_t*>(scales[e])};
    }
};

// Block (row tile, active slot a): expert e = active[a]'s rows [8 tile, 8 tile + 8), each warp
// two of them, against the expert's pairs 32 at a time. The pairs' inputs pass through shared
// memory 256 columns at a time; lane l multiplies columns [8 l, 8 l + 8) of each, in order, into
// one FP32 sum per (row, pair), and the warp adds its lanes' sums. The weights' storage changes
// only how a lane reads its eight values, so equal values give equal bits.
template <class Rows>
__global__ void __launch_bounds__(kBfWarps * 32)
    expert_rows_kernel(Rows stored, int rows, int k, const std::int32_t* __restrict__ bounds,
                       const std::int32_t* __restrict__ sorted,
                       const std::int32_t* __restrict__ active,
                       const std::int32_t* __restrict__ active_count,
                       const __nv_bfloat16* __restrict__ x, int x_div, float* __restrict__ out) {
    ninfer::pdl::arch_enter();
    if (int(blockIdx.y) >= *active_count) { return; }
    const int e     = active[blockIdx.y];
    const int begin = bounds[e], end = bounds[e + 1];
    const auto w    = stored.expert(e);
    const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
    const int row0 = int(blockIdx.x) * kBfRows + warp * kBfRowsPerWarp;
    __shared__ __align__(16) __nv_bfloat16 xs[kBfPairs][kBfChunk];
    for (int g = begin; g < end; g += kBfPairs) {
        const int n = min(kBfPairs, end - g);
        float acc[kBfRowsPerWarp][kBfPairs];
#pragma unroll
        for (int r = 0; r < kBfRowsPerWarp; ++r) {
#pragma unroll
            for (int p = 0; p < kBfPairs; ++p) { acc[r][p] = 0.0f; }
        }
        for (int c = 0; c < k; c += kBfChunk) {
            const int vectors = min(kBfChunk, k - c) / 8;
            __syncthreads();
            for (int i = int(threadIdx.x); i < n * vectors; i += int(blockDim.x)) {
                const int p = i / vectors, v = i % vectors;
                const std::int64_t src = std::int64_t(sorted[g + p] / x_div) * k + c + 8 * v;
                reinterpret_cast<uint4*>(xs[p])[v] = *reinterpret_cast<const uint4*>(x + src);
            }
            __syncthreads();
            if (lane >= vectors) { continue; }
            float wf[kBfRowsPerWarp][8];
#pragma unroll
            for (int r = 0; r < kBfRowsPerWarp; ++r) {
                const int row = min(row0 + r, rows - 1); // a row past the end is never written
                w.load(row, k, c + 8 * lane, wf[r]);
            }
#pragma unroll
            for (int p = 0; p < kBfPairs; ++p) {
                if (p >= n) { break; }
                float xf[8];
                bf16x8(reinterpret_cast<const uint4*>(xs[p])[lane], xf);
#pragma unroll
                for (int r = 0; r < kBfRowsPerWarp; ++r) {
                    float sum = acc[r][p];
#pragma unroll
                    for (int j = 0; j < 8; ++j) { sum = fmaf(wf[r][j], xf[j], sum); }
                    acc[r][p] = sum;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < kBfRowsPerWarp; ++r) {
            const int row = row0 + r;
#pragma unroll
            for (int p = 0; p < kBfPairs; ++p) {
                if (p >= n) { break; }
                const float v = warp_sum(acc[r][p]);
                if (lane == 0 && row < rows) { out[std::int64_t(sorted[g + p]) * rows + row] = v; }
            }
        }
    }
}

// ---- Tensor cores -------------------------------------------------------------------------------
// Block (row tile, active slot a): expert e = active[a]'s rows [64 tile, 64 tile + 64) against its
// pairs 128 at a time, eight warps of 32 rows by 32 pairs. Each step brings 32 columns of the rows
// and of the pairs' inputs to shared memory, three steps in flight. The rows enter BF16 m16n8k16
// products with FP32 sums, an MXFP8 row as its codes times 2^-8 (exact in BF16). A step's two
// products start from zero, and its partial sum is then added to the row's FP32 sum, an MXFP8
// group's partial sum first multiplied by the group's scale times 2^8. Scaling a product's operand
// by a power of two scales its result exactly, so equal values in either storage give equal bits.
// A sum depends on its row and pair alone: not on the call's other pairs or their number.
constexpr int kMmaRows = 64, kMmaPairs = 128, kMmaCols = 32, kMmaStages = 3, kMmaWarps = 8;
constexpr int kMmaPitch = kMmaCols + 8; // BF16 values a shared row: ldmatrix without bank conflicts

template <bool Mxfp8>
struct MmaTiles {
    __nv_bfloat16 w[kMmaStages][kMmaRows][kMmaPitch];
    __nv_bfloat16 x[kMmaStages][kMmaPairs][kMmaPitch];
};
template <>
struct MmaTiles<true> {
    std::uint8_t codes[kMmaStages][kMmaRows][kMmaCols];
    __nv_bfloat16 w[1][kMmaRows][kMmaPitch]; // the current step's codes as BF16
    __nv_bfloat16 x[kMmaStages][kMmaPairs][kMmaPitch];
};

// Two codes (the low 16 bits) as their values times 2^-8 in BF16, exactly.
__device__ __forceinline__ unsigned mxfp8_bf16x2(unsigned codes) {
    const float2 v = __half22float2(kv_cache_fp8_code2_to_half2_x2m8(codes));
    return (__float_as_uint(v.x) >> 16) | (__float_as_uint(v.y) & 0xFFFF0000u);
}

template <bool Mxfp8>
__global__ void __launch_bounds__(kMmaWarps * 32, 2)
    expert_rows_mma_kernel(const void* const* table, const void* const* scales_table, int rows,
                           int k, const std::int32_t* __restrict__ bounds,
                           const std::int32_t* __restrict__ sorted,
                           const std::int32_t* __restrict__ active,
                           const std::int32_t* __restrict__ active_count,
                           const __nv_bfloat16* __restrict__ x, int x_div,
                           float* __restrict__ out) {
    ninfer::pdl::arch_enter();
#if !defined(NINFER_PRE_SM80_DEVICE) // Volta and Turing run expert_rows_kernel
    if (int(blockIdx.y) >= *active_count) { return; }
    const int e     = active[blockIdx.y];
    const int begin = bounds[e], end = bounds[e + 1];
    __shared__ __align__(16) MmaTiles<Mxfp8> s;
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int wm = warp & 1, wn = warp >> 1; // the warp's rows [32 wm, +32), pairs [32 wn, +32)
    const int row0  = int(blockIdx.x) * kMmaRows;
    const int steps = k / kMmaCols;
    // Each thread copies row tid / 4's 8 values at column 8 (tid % 4) of a step (a row past the
    // end repeats the last, never written), and the same of pairs tid / 4 and 64 + tid / 4.
    const int copy_row = tid >> 2, copy_col = 8 * (tid & 3);
    const std::int64_t stored = std::int64_t(min(row0 + copy_row, rows - 1)) * k + copy_col;
    const void* const w_e     = table[e];
    const auto* scales = Mxfp8 ? static_cast<const std::uint8_t*>(scales_table[e]) : nullptr;
    // The scale rows of this thread's sums: rows 32 wm + 16 mt + gid + 8 h.
    std::int64_t scale_row[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            scale_row[mt][h] =
                std::int64_t(min(row0 + 32 * wm + 16 * mt + gid + 8 * h, rows - 1)) * steps;
        }
    }
    for (int g = begin; g < end; g += kMmaPairs) {
        const int n = min(kMmaPairs, end - g);
        const __nv_bfloat16* x_row[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = 64 * i + copy_row;
            x_row[i] = p < n ? x + std::int64_t(sorted[g + p] / x_div) * k + copy_col : nullptr;
        }
        const auto load = [&](int step) {
            if (step < steps) {
                const int stage = step % kMmaStages, c = step * kMmaCols;
                if constexpr (Mxfp8) {
                    cp_async<8>(&s.codes[stage][copy_row][copy_col],
                                     static_cast<const std::uint8_t*>(w_e) + stored + c);
                } else {
                    cp_async<16, Cache::cg>(
                        &s.w[stage][copy_row][copy_col],
                        static_cast<const __nv_bfloat16*>(w_e) + stored + c);
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    if (x_row[i] != nullptr) {
                        cp_async<16, Cache::cg>(&s.x[stage][64 * i + copy_row][copy_col],
                                                          x_row[i] + c);
                    }
                }
            }
            cp_commit();
        };
        __syncthreads(); // the previous group's last reads of the tiles are done
#pragma unroll
        for (int step = 0; step < kMmaStages - 1; ++step) { load(step); }
        const bool computes = 32 * wn < n;
        float acc[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                for (int j = 0; j < 4; ++j) { acc[mt][nt][j] = 0.0f; }
            }
        }
        for (int step = 0; step < steps; ++step) {
            cp_wait<kMmaStages - 2>();
            __syncthreads();
            load(step + kMmaStages - 1);
            const int stage = step % kMmaStages;
            if constexpr (Mxfp8) {
                const uint2 c =
                    *reinterpret_cast<const uint2*>(&s.codes[stage][copy_row][copy_col]);
                *reinterpret_cast<uint4*>(&s.w[0][copy_row][copy_col]) =
                    make_uint4(mxfp8_bf16x2(c.x), mxfp8_bf16x2(c.x >> 16), mxfp8_bf16x2(c.y),
                               mxfp8_bf16x2(c.y >> 16));
                __syncthreads();
            }
            if (!computes) { continue; }
            const auto& w = s.w[Mxfp8 ? 0 : stage];
            float part[2][4][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) { part[mt][nt][j] = 0.0f; }
                }
            }
#pragma unroll
            for (int kk = 0; kk < kMmaCols; kk += 16) {
                unsigned a[2][4], b[4][2];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                                     smem_addr(&w[32 * wm + 16 * mt + (lane & 15)]
                                                     [kk + 8 * (lane >> 4)]));
                }
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const int p = 32 * wn + 16 * np + (lane & 7) + 8 * (lane >> 4);
                    ldmatrix_x4(b[2 * np][0], b[2 * np][1], b[2 * np + 1][0],
                                     b[2 * np + 1][1],
                                     smem_addr(&s.x[stage][p][kk + 8 * ((lane >> 3) & 1)]));
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        mma_bf16(part[mt][nt][0], part[mt][nt][1], part[mt][nt][2],
                                      part[mt][nt][3], a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                                      b[nt][0], b[nt][1]);
                    }
                }
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float scale = 1.0f;
                    if constexpr (Mxfp8) {
                        scale = kv_row::mxfp8_scale_x256(scales[scale_row[mt][h] + step]);
                    }
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            float v = part[mt][nt][2 * h + j];
                            if constexpr (Mxfp8) { v = __fmul_rn(v, scale); }
                            acc[mt][nt][2 * h + j] = __fadd_rn(acc[mt][nt][2 * h + j], v);
                        }
                    }
                }
            }
        }
        if (!computes) { continue; }
        std::int64_t at[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int p = 32 * wn + 8 * nt + 2 * tig + j;
                at[nt][j]   = p < n ? std::int64_t(sorted[g + p]) * rows : -1;
            }
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = row0 + 32 * wm + 16 * mt + gid + 8 * h;
                if (row >= rows) { continue; }
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        if (at[nt][j] >= 0) { out[at[nt][j] + row] = acc[mt][nt][2 * h + j]; }
                    }
                }
            }
        }
    }
#endif
}

} // namespace

DenseRowsRoute dense_rows_route(bool mxfp8, int pairs, int k) {
    if (k % kMmaCols != 0) { return DenseRowsRoute::Simt; }
    const DeviceTier tier = current_device_tier();
    if (tier != DeviceTier::Ampere && tier != DeviceTier::Blackwell) {
        return DenseRowsRoute::Simt;
    }
    const std::string_view routed =
        device_route_schedule(mxfp8 ? "moe_dense_rows/mxfp8" : "moe_dense_rows/bf16", pairs);
    if (routed == "simt") { return DenseRowsRoute::Simt; }
    if (routed == "mma") { return DenseRowsRoute::Mma; }
    return pairs >= kDenseRowsMmaPairs ? DenseRowsRoute::Mma : DenseRowsRoute::Simt;
}

void bf16_expert_rows(const void* const* table, int rows, int k, const std::int32_t* bounds,
                      const std::int32_t* sorted, const std::int32_t* active,
                      const std::int32_t* active_count, int max_active, int pairs,
                      const __nv_bfloat16* x, int x_div, float* out, cudaStream_t stream) {
    if (rows <= 0 || k <= 0 || k % 8 != 0 || x_div <= 0) {
        throw std::invalid_argument("bf16_expert_rows: rows, k a multiple of 8, x_div");
    }
    if (max_active <= 0) { return; }
    if (dense_rows_route(false, pairs, k) == DenseRowsRoute::Mma) {
        pdl::launch_arch(dim3(blocks_for(rows, kMmaRows), unsigned(max_active)), kMmaWarps * 32, 0,
                         stream, expert_rows_mma_kernel<false>, table, nullptr, rows, k, bounds,
                         sorted, active, active_count, x, x_div, out);
    } else {
        pdl::launch_arch(dim3(blocks_for(rows, kBfRows), unsigned(max_active)), kBfWarps * 32, 0,
                         stream, expert_rows_kernel<Bf16Rows>, Bf16Rows{table}, rows, k, bounds,
                         sorted, active, active_count, x, x_div, out);
    }
    check_launch("bf16_expert_rows");
}

void mxfp8_expert_rows(const void* const* codes_table, const void* const* scales_table, int rows,
                       int k, const std::int32_t* bounds, const std::int32_t* sorted,
                       const std::int32_t* active, const std::int32_t* active_count,
                       int max_active, int pairs, const __nv_bfloat16* x, int x_div, float* out,
                       cudaStream_t stream) {
    if (rows <= 0 || k <= 0 || k % 32 != 0 || x_div <= 0) {
        throw std::invalid_argument("mxfp8_expert_rows: rows, k a multiple of 32, x_div");
    }
    if (max_active <= 0) { return; }
    if (dense_rows_route(true, pairs, k) == DenseRowsRoute::Mma) {
        pdl::launch_arch(dim3(blocks_for(rows, kMmaRows), unsigned(max_active)), kMmaWarps * 32, 0,
                         stream, expert_rows_mma_kernel<true>, codes_table, scales_table, rows, k,
                         bounds, sorted, active, active_count, x, x_div, out);
    } else {
        pdl::launch_arch(dim3(blocks_for(rows, kBfRows), unsigned(max_active)), kBfWarps * 32, 0,
                         stream, expert_rows_kernel<Mxfp8Rows>,
                         Mxfp8Rows{codes_table, scales_table}, rows, k, bounds, sorted, active,
                         active_count, x, x_div, out);
    }
    check_launch("mxfp8_expert_rows");
}

} // namespace ninfer::ops
