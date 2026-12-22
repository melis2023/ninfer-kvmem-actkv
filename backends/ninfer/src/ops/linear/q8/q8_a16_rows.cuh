#pragma once

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "ops/common/math.cuh"
#include "ops/common/math.h"
#include "ops/common/warp.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/q8/q8_operands.h"

#include <cuda_fp16.h>

namespace ninfer::ops::detail {

// The narrow product over row-split Q8 storage without staging: a warp owns RowsPerWarp
// consecutive output rows and reads their codes straight into registers, sixteen a lane a phase of
// 512 inputs, one activation load for all its rows. A lane sums its sixteen products of a row
// unscaled (the codes are exact in FP32) and applies the group's scale once. A block of RowWarps
// warps streams RowWarps * RowsPerWarp rows, so the grid of a wide projection is a few hundred
// blocks, resident at once: every block has its first phase in flight before the wait
// (core/pdl_arch.cuh), and the kernel after it becomes resident beside it.
template <int RowWarps, int RowsPerWarp, int Ahead = 1, int MinBlocksPerSm = 1>
struct Q8A16RowsSchedule {
    static_assert(RowWarps > 0 && RowWarps <= 32 && RowsPerWarp > 0 && RowsPerWarp <= 8);
    static_assert(Ahead > 0 && Ahead <= 8 && MinBlocksPerSm > 0);
    static constexpr int kRowWarps       = RowWarps;
    static constexpr int kRowsPerWarp    = RowsPerWarp;
    static constexpr int kBlockRows      = RowWarps * RowsPerWarp;
    static constexpr int kThreads        = RowWarps * 32;
    static constexpr int kMinBlocksPerSm = MinBlocksPerSm;
    static constexpr int kLaneK          = 16;
    static constexpr int kPhaseK         = 32 * kLaneK;
    // Phases of a row's codes a thread keeps in flight: this many before the wait, and each one's
    // successor as it is consumed.
    static constexpr int kAhead = Ahead;
    // Columns one launch takes; a wider call runs as several. Past kWideColumns a lane takes half
    // of its inputs at a time, for the registers.
    static constexpr int kMaxTokens   = 8;
    static constexpr int kWideColumns = 4;
};

// A row's two scale bytes (zero-extended), issued where the load is written, as
// pdl::arch_load_weights issues the codes'.
__device__ __forceinline__ unsigned q8_rows_load_scale(const void* pointer) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=r"(v) : "l"(pointer));
    return v;
#else
    return __ldg(static_cast<const unsigned short*>(pointer));
#endif
}

// N codes of a 16-byte vector from code `from` on as FP32, exact: the code plus 128 as the low
// byte of 2^23's significand, then one subtraction, both at the full rate (a conversion from INT8
// issues at a quarter of it).
template <int N>
__device__ __forceinline__ void q8_rows_decode(const uint4& codes, int from, float (&w)[N]) {
    const unsigned words[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
    for (int i = 0; i < N; i += 4) {
        const unsigned biased = words[(from + i) >> 2] ^ 0x80808080u;
        w[i]     = __uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7660)) - 8388736.0f;
        w[i + 1] = __uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7661)) - 8388736.0f;
        w[i + 2] = __uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7662)) - 8388736.0f;
        w[i + 3] = __uint_as_float(__byte_perm(biased, 0x4B000000u, 0x7663)) - 8388736.0f;
    }
}

// Block `block` of one matrix: T columns from `token_begin` on, all of them live; k is a multiple
// of 32. FullRows: the rows fill every warp of the matrix's blocks.
template <class Schedule, int T, bool FullRows, class Output, class Epilogue>
__device__ __forceinline__ void q8_a16_rows_block(const __nv_bfloat16* x, const std::uint8_t* codes,
                                                  const std::uint8_t* scales, const Output& output,
                                                  const Epilogue& epilogue, int block, int rows,
                                                  int k, int padded_k, int token_begin) {
    constexpr int R = Schedule::kRowsPerWarp;
    constexpr int L = Schedule::kLaneK;
    static_assert(T > 0 && T <= Schedule::kMaxTokens && L == 16);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row0 = (block * Schedule::kRowWarps + warp) * R;
    if constexpr (!FullRows) {
        if (row0 >= rows) return;
    }
    const int phases = (k + Schedule::kPhaseK - 1) / Schedule::kPhaseK;
    const int lane_k = lane * L;
    const std::uint8_t* code_row[R];
    const std::uint8_t* scale_row[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = FullRows ? row0 + r : min(row0 + r, rows - 1);
        code_row[r]   = codes + static_cast<std::int64_t>(row) * padded_k + lane_k;
        scale_row[r] =
            scales + (static_cast<std::int64_t>(row) * (padded_k / 32) + (lane_k >> 5)) * 2;
    }
    struct Phase {
        uint4 codes[R];
        unsigned scales[R];
    };
    const auto load = [&](int phase, Phase& p) {
        const int kk = phase * Schedule::kPhaseK;
        if (kk + lane_k < k) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                p.codes[r]  = pdl::arch_load_weights(code_row[r] + kk);
                p.scales[r] = q8_rows_load_scale(scale_row[r] + (kk >> 5) * 2);
            }
        }
    };
    constexpr int A = Schedule::kAhead;
    Phase flight[A];
#pragma unroll
    for (int i = 0; i < A; ++i) {
        flight[i] = Phase{};
        if (i < phases) { load(i, flight[i]); }
    }
    pdl::arch_wait_release();
    const __nv_bfloat16* const xs =
        pdl::arch_coherent(x) + static_cast<std::int64_t>(token_begin) * k + lane_k;
    float acc[R][T] = {};
#pragma unroll 1
    for (int base = 0; base < phases; base += A) {
#pragma unroll
        for (int i = 0; i < A; ++i) {
            const int phase = base + i;
            if (phase >= phases) { break; }
            const Phase now = flight[i];
            if (phase + A < phases) { load(phase + A, flight[i]); }
            const int kk = phase * Schedule::kPhaseK;
            if (kk + lane_k >= k) { continue; }
            // Every column of `kAt` inputs at a time: the codes are decoded once, whatever T is.
            constexpr int kAt = T > Schedule::kWideColumns ? L / 2 : L;
            float low[R][T];
#pragma unroll
            for (int from = 0; from < L; from += kAt) {
                float xv[T][kAt];
#pragma unroll
                for (int c = 0; c < T; ++c) {
                    const auto* p = xs + static_cast<std::int64_t>(c) * k + kk + from;
#pragma unroll
                    for (int v = 0; v < kAt; v += 8) {
                        const uint4 bits        = load_vec<uint4>(p + v);
                        const unsigned words[4] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float2 pair    = bf16x2_bits_to_float2(words[e]);
                            xv[c][v + 2 * e]     = pair.x;
                            xv[c][v + 2 * e + 1] = pair.y;
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float w[kAt];
                    q8_rows_decode(now.codes[r], from, w);
                    const float scale =
                        __half2float(__ushort_as_half(static_cast<unsigned short>(now.scales[r])));
#pragma unroll
                    for (int c = 0; c < T; ++c) {
#pragma unroll
                        for (int v = 0; v < kAt; v += 8) {
                            float sum = 0.0f;
#pragma unroll
                            for (int e = 0; e < 8; ++e) { sum = fmaf(w[v + e], xv[c][v + e], sum); }
                            if (from + v == 0) {
                                low[r][c] = sum;
                            } else {
                                acc[r][c] = fmaf(low[r][c] + sum, scale, acc[r][c]);
                            }
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float sums[T];
#pragma unroll
        for (int t = 0; t < T; ++t) { sums[t] = warp_reduce_sum(acc[r][t]); }
        if (lane == 0 && (FullRows || row0 + r < rows)) {
            linear_finish_row(output, epilogue, row0 + r, token_begin, sums, T);
        }
    }
}

template <class Schedule, int T, bool FullRows, class Output, class Epilogue>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void q8_a16_rows_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, Output output, Epilogue epilogue, int rows, int k,
    int padded_k, int token_begin) {
    q8_a16_rows_block<Schedule, T, FullRows>(x, codes, scales, output, epilogue,
                                             static_cast<int>(blockIdx.x), rows, k, padded_k,
                                             token_begin);
}

// Up to kQ8RowsTogether matrices of one x in one launch: matrix i takes the blocks from
// first_block[i] on, and each runs q8_a16_rows_block as a launch of its own runs it.
inline constexpr int kQ8RowsTogether = 4;

struct Q8RowsProducts {
    const std::uint8_t* codes[kQ8RowsTogether];
    const std::uint8_t* scales[kQ8RowsTogether];
    void* out[kQ8RowsTogether];
    int stride[kQ8RowsTogether]; // elements from one column of out to the next
    int rows[kQ8RowsTogether];
    int first_block[kQ8RowsTogether];
    int count;
};

template <class Schedule, int T>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void q8_a16_rows_together_kernel(
    const __nv_bfloat16* __restrict__ x, const Q8RowsProducts products, int k, int padded_k) {
    // Read at compile-time indices, as bf16_general_gemv_together_kernel reads its products.
    const int block            = static_cast<int>(blockIdx.x);
    const std::uint8_t* codes  = products.codes[0];
    const std::uint8_t* scales = products.scales[0];
    __nv_bfloat16* out         = static_cast<__nv_bfloat16*>(products.out[0]);
    int stride                 = products.stride[0];
    int rows                   = products.rows[0];
    int first_block            = products.first_block[0];
#pragma unroll
    for (int i = 1; i < kQ8RowsTogether; ++i) {
        if (i < products.count && block >= products.first_block[i]) {
            codes       = products.codes[i];
            scales      = products.scales[i];
            out         = static_cast<__nv_bfloat16*>(products.out[i]);
            stride      = products.stride[i];
            rows        = products.rows[i];
            first_block = products.first_block[i];
        }
    }
    q8_a16_rows_block<Schedule, T, false>(x, codes, scales, LinearBf16Output{out, stride},
                                          LinearIdentityEpilogue{}, block - first_block, rows, k,
                                          padded_k, 0);
}

template <class Schedule, int T = 1>
void launch_q8_a16_rows_together(const __nv_bfloat16* x, const Q8RowsProducts& products, int blocks,
                                 int k, int padded_k, int tokens, cudaStream_t stream) {
    if constexpr (T < Schedule::kMaxTokens) {
        if (tokens != T) {
            return launch_q8_a16_rows_together<Schedule, T + 1>(x, products, blocks, k, padded_k,
                                                                tokens, stream);
        }
    }
    pdl::launch_arch(dim3(static_cast<unsigned>(blocks)), dim3(Schedule::kThreads), 0, stream,
                     q8_a16_rows_together_kernel<Schedule, T>, x, products, k, padded_k);
    CUDA_CHECK(cudaGetLastError());
}

template <class Schedule, int T, class Output, class Epilogue>
void launch_q8_a16_rows_columns(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                                int token_begin, cudaStream_t stream) {
    const dim3 grid(div_up(operands.rows, Schedule::kBlockRows));
    const dim3 block(Schedule::kThreads);
    if (operands.rows % Schedule::kBlockRows == 0) {
        pdl::launch_arch(grid, block, 0, stream,
                         q8_a16_rows_kernel<Schedule, T, true, Output, Epilogue>, operands.x,
                         operands.codes, operands.scales, output, epilogue, operands.rows,
                         operands.k, operands.padded_k, token_begin);
    } else {
        pdl::launch_arch(grid, block, 0, stream,
                         q8_a16_rows_kernel<Schedule, T, false, Output, Epilogue>, operands.x,
                         operands.codes, operands.scales, output, epilogue, operands.rows,
                         operands.k, operands.padded_k, token_begin);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Whether the rows kernel takes the operands: K in whole scale groups.
[[nodiscard]] inline bool q8_a16_rows_supported(const Q8LinearOperands& operands) {
    return operands.k % 32 == 0;
}

template <class Schedule, class Output, class Epilogue>
void launch_q8_a16_rows(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                        cudaStream_t stream) {
    validate_q8_operands(operands);
    for (int begin = 0; begin < operands.tokens; begin += Schedule::kMaxTokens) {
        switch (std::min(Schedule::kMaxTokens, operands.tokens - begin)) {
        case 1:
            launch_q8_a16_rows_columns<Schedule, 1>(operands, output, epilogue, begin, stream);
            break;
        case 2:
            launch_q8_a16_rows_columns<Schedule, 2>(operands, output, epilogue, begin, stream);
            break;
        case 3:
            launch_q8_a16_rows_columns<Schedule, 3>(operands, output, epilogue, begin, stream);
            break;
        case 4:
            launch_q8_a16_rows_columns<Schedule, 4>(operands, output, epilogue, begin, stream);
            break;
        case 5:
            launch_q8_a16_rows_columns<Schedule, 5>(operands, output, epilogue, begin, stream);
            break;
        case 6:
            launch_q8_a16_rows_columns<Schedule, 6>(operands, output, epilogue, begin, stream);
            break;
        case 7:
            launch_q8_a16_rows_columns<Schedule, 7>(operands, output, epilogue, begin, stream);
            break;
        default:
            launch_q8_a16_rows_columns<Schedule, 8>(operands, output, epilogue, begin, stream);
            break;
        }
    }
}

} // namespace ninfer::ops::detail
