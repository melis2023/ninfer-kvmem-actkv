// Prompt calls of the sparse attention over a cache of int8 keys and values, on the s8 tensor-core
// products (contract in byte_attention.h).
//
// Block (query, KV head) of four warps. The KV head's positions pass through shared memory in tiles
// of 64 as the cache stores them, a byte a dimension, so that a code enters its products without a
// conversion and a tile takes half the memory of FP16 rows:
//
// - A score is the exact integer product of the key's codes with the query's fixed-point digits:
//   each query row (rotated as the keys are) is rounded to 24 bits of its largest element and split
//   into three balanced base-256 digits, which stay in registers. Warp w scores keys 16 w ..
//   16 w + 15 of a tile against every head (the key rows are the m16 side of m16n8k32, the heads
//   the n8 side); the products of 64 dimensions, which share a key scale, join the score in FP32.
// - Each output dimension sums P s V the same way: the probability times the value's scale, rounded
//   to 23 bits of the tile's largest scale, in three digits against the value codes. Warp w takes
//   dimensions 64 w .. 64 w + 63, which share a value scale, over all 64 keys; a tile's sums join
//   the running ones in FP32.
//
// The online softmax is the one of sparse_attention.cu. The K of tile c + 1 crosses the memory
// while tile c's softmax and P V run, and its V while tile c + 1 is scored.
#include "ops/sparse_attention/byte_attention.h"

#include "core/device_launch.h"
#include "core/paged_kv_storage.h"
#include "ninfer/ops/kv_stream.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kHeadDim   = 256;
constexpr int kTopBlocks = 512;
constexpr int kWarps     = 4;
constexpr int kThreads   = kWarps * 32;
constexpr int kTile      = 64;
constexpr int kTileRuns  = kTile / 4;      // runs of four consecutive positions
constexpr int kStride    = kHeadDim + 16;  // bytes: ldmatrix's eight rows on distinct banks
constexpr int kRuns      = kTopBlocks + 1; // the selected blocks and the query's own
constexpr int kScales    = 4;              // of a row, one per 64 dimensions
constexpr int kDigits    = 3;
// The largest integer of three digits is 127 * 65536 + 127 * 256 + 127 = 8355711; a product with
// the rounded kDigitMax / x passes kDigitMax by up to two ulps of 0.5, which must not pass that
// one.
constexpr float kDigitMax = 8355708.0f;

// Shared memory: one K and one V tile with their scales, the probabilities, each run's first row in
// the planes, and each warp's maxima and sums.
template <int Columns>
struct Layout {
    static constexpr int kRowBytes    = kTile * kStride;
    static constexpr int kScaleBytes  = kTile * kScales * 2;
    static constexpr int kKeys        = 0;
    static constexpr int kValues      = kKeys + kRowBytes;
    static constexpr int kKeyScales   = kValues + kRowBytes;
    static constexpr int kValueScales = kKeyScales + kScaleBytes;
    static constexpr int kProbs       = kValueScales + kScaleBytes;
    static constexpr int kRunRows     = kProbs + Columns * kTile * 4;
    static constexpr int kMaxima      = kRunRows + (kRuns + 3) / 4 * 16;
    static constexpr int kSums        = kMaxima + kWarps * Columns * 4;
    static constexpr int kBytes       = kSums + kWarps * Columns * 4;
    static_assert(kDigits * Columns * kStride <= kRowBytes, "the query's digits pass through V");
};

// The three balanced base-256 digits of an integer of [-8421504, 8355711], in bytes 0 (the lowest)
// to 2.
__device__ __forceinline__ unsigned digits_of(int value) {
    return (static_cast<unsigned>(value) + 0x808080u) ^ 0x808080u;
}

// Four integers' digits to one word of four bytes per digit.
__device__ __forceinline__ void pack_digits(unsigned a, unsigned b, unsigned c, unsigned d,
                                            unsigned (&out)[kDigits]) {
    const unsigned ab = __byte_perm(a, b, 0x5140), cd = __byte_perm(c, d, 0x5140);
    out[0] = __byte_perm(ab, cd, 0x5410);
    out[1] = __byte_perm(ab, cd, 0x7632);
    out[2] = __byte_perm(__byte_perm(a, b, 0x0062), __byte_perm(c, d, 0x0062), 0x5410);
}

__device__ __forceinline__ float digits_sum(const int (&sum)[kDigits][4], int i) {
    return fmaf(static_cast<float>(sum[2][i]), 65536.0f,
                fmaf(static_cast<float>(sum[1][i]), 256.0f, static_cast<float>(sum[0][i])));
}

__device__ __forceinline__ float half_at(const unsigned short* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

template <int Group, int Shift>
__global__ void __launch_bounds__(kThreads, 2)
    byte_attention_kernel(const __nv_bfloat16* __restrict__ q, const int* __restrict__ first,
                          const int* __restrict__ selected, const int* __restrict__ counts,
                          const unsigned char* __restrict__ k_codes,
                          const unsigned char* __restrict__ v_codes,
                          const unsigned char* __restrict__ k_scales,
                          const unsigned char* __restrict__ v_scales,
                          const std::int32_t* __restrict__ block_table, int heads, float scale,
                          __nv_bfloat16* __restrict__ out) {
    constexpr int kBlocks  = (Group + 7) / 8; // of eight heads, the products' n8 side
    constexpr int kColumns = 8 * kBlocks;
    using L                = Layout<kColumns>;
    extern __shared__ __align__(16) unsigned char byte_shared[];
    auto* const keys         = byte_shared + L::kKeys;
    auto* const values       = byte_shared + L::kValues;
    auto* const key_scales   = reinterpret_cast<unsigned short*>(byte_shared + L::kKeyScales);
    auto* const value_scales = reinterpret_cast<unsigned short*>(byte_shared + L::kValueScales);
    auto* const probs        = reinterpret_cast<float*>(byte_shared + L::kProbs);
    auto* const run_rows     = reinterpret_cast<int*>(byte_shared + L::kRunRows);
    auto* const maxima       = reinterpret_cast<float*>(byte_shared + L::kMaxima);
    auto* const sums         = reinterpret_cast<float*>(byte_shared + L::kSums);

    const int t          = blockIdx.x;
    const int kv_head    = blockIdx.y;
    const int warp       = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const int g          = lane >> 2;
    const int tq         = lane & 3;
    const int position   = *first + t;
    const int count      = counts[t];
    const int tail_begin = (position + 1) / 4 * 4;
    const int total      = 4 * count + (position + 1 - tail_begin);
    const int runs       = (total + 3) / 4;
    const int tiles      = (total + kTile - 1) / kTile;
    const std::int64_t q_rows =
        static_cast<std::int64_t>(t) * heads * Group + kv_head * Group; // the group's first row

    {
        // Every run's first row in the planes, whose four positions lie in one page: the selection
        // and the page table cross the memory once.
        constexpr int kEach     = (kRuns + kThreads - 1) / kThreads;
        const int* const blocks = selected + static_cast<std::int64_t>(t) * kTopBlocks;
        int p[kEach];
#pragma unroll
        for (int i = 0; i < kEach; ++i) {
            const int run = threadIdx.x + i * kThreads;
            p[i]          = run < count ? blocks[run] * 4 : tail_begin;
        }
#pragma unroll
        for (int i = 0; i < kEach; ++i) {
            p[i] = threadIdx.x + i * kThreads < runs
                       ? ((block_table[p[i] >> Shift] * heads + kv_head) << Shift) +
                             (p[i] & ((1 << Shift) - 1))
                       : 0;
        }
#pragma unroll
        for (int i = 0; i < kEach; ++i) {
            if (threadIdx.x + i * kThreads < kRuns) { run_rows[threadIdx.x + i * kThreads] = p[i]; }
        }
    }

    // Tile c's K or V codes and scales into their buffers. Warp w copies runs w, w + 4, ...: 64
    // pieces of 16 bytes each, two a lane; warp 0 the scales, two pieces a run. Rows past the
    // list's end keep what they held: their scores and probabilities are masked.
    const auto stage = [&](int c, const unsigned char* codes, const unsigned char* scales,
                           unsigned char* rows, unsigned short* row_scales) {
#pragma unroll
        for (int r = warp; r < kTileRuns; r += kWarps) {
            if (c * kTileRuns + r >= runs) { break; }
            const std::int64_t source =
                static_cast<std::int64_t>(run_rows[c * kTileRuns + r]) * kHeadDim;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int piece = lane + 32 * half;
                cp_async<16, Cache::cg>(rows + (4 * r + (piece >> 4)) * kStride + (piece & 15) * 16,
                                        codes + source + piece * 16);
            }
        }
        if (warp == 0 && c * kTileRuns + (lane >> 1) < runs) {
            const std::int64_t source =
                static_cast<std::int64_t>(run_rows[c * kTileRuns + (lane >> 1)]) * (kScales * 2);
            cp_async<16, Cache::cg>(reinterpret_cast<unsigned char*>(row_scales) + lane * 16,
                                    scales + source + (lane & 1) * 16);
        }
    };
    __syncthreads(); // the runs' rows
    stage(0, k_codes, k_scales, keys, key_scales);
    cp_commit();

    // The query rows' digits, through the V tile into registers: digit d of block b's heads for
    // dimensions 16 k .. 16 k + 15 is the n8 operand word of lane (head g, dimension 4 tq).
    unsigned digits[kBlocks][kDigits][kHeadDim / 16];
    float unit[kBlocks][2]; // of heads 2 tq and 2 tq + 1, times `scale`
    for (int row = warp; row < kColumns; row += kWarps) {
        float x[kHeadDim / 32];
#pragma unroll
        for (int r = 0; r < kHeadDim / 32; ++r) {
            x[r] =
                row < Group ? __bfloat162float(q[(q_rows + row) * kHeadDim + lane + 32 * r]) : 0.0f;
        }
        normalized_hadamard_d256_inplace(x, lane);
        float largest = 0.0f;
#pragma unroll
        for (int r = 0; r < kHeadDim / 32; ++r) { largest = fmaxf(largest, fabsf(x[r])); }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
        }
        const float inverse = largest > 0.0f ? kDigitMax / largest : 0.0f;
#pragma unroll
        for (int r = 0; r < kHeadDim / 32; ++r) {
            const unsigned d = digits_of(__float2int_rn(x[r] * inverse));
#pragma unroll
            for (int digit = 0; digit < kDigits; ++digit) {
                values[(digit * kColumns + row) * kStride + lane + 32 * r] =
                    static_cast<unsigned char>(d >> (8 * digit));
            }
        }
        if (lane == 0) { maxima[row] = largest * (1.0f / kDigitMax) * scale; }
    }
    __syncthreads();
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        unit[b][0] = maxima[8 * b + 2 * tq];
        unit[b][1] = maxima[8 * b + 2 * tq + 1];
#pragma unroll
        for (int digit = 0; digit < kDigits; ++digit) {
            const unsigned at = smem_addr(
                values + (digit * kColumns + 8 * b + (lane & 7)) * kStride + (lane >> 3) * 16);
#pragma unroll
            for (int k = 0; k < kHeadDim / 64; ++k) {
                ldmatrix_x4(digits[b][digit][4 * k], digits[b][digit][4 * k + 1],
                            digits[b][digit][4 * k + 2], digits[b][digit][4 * k + 3], at + 64 * k);
            }
        }
    }
    __syncthreads();
    stage(0, v_codes, v_scales, values, value_scales);
    cp_commit();

    // Per thread: the scores of keys g and g + 8 of the warp's sixteen for heads 2 tq and 2 tq + 1
    // of a block; the sums of dimensions 2 g and 2 g + 1 of sixteen for those heads.
    float running_max[kBlocks][2], running_sum[kBlocks][2];
    float acc[kBlocks][4][4];
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        running_max[b][0] = running_max[b][1] = -INFINITY;
        running_sum[b][0] = running_sum[b][1] = 0.0f; // the warp's keys only
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[b][j][i] = 0.0f; }
        }
    }
    const unsigned key_address =
        smem_addr(keys + (16 * warp + (lane & 15)) * kStride + (lane >> 4) * 16);
    const unsigned value_address = smem_addr(values + lane * kStride + 64 * warp);
    for (int c = 0; c < tiles; ++c) {
        cp_wait<1>();
        __syncthreads(); // K(c) has landed
        float score[kBlocks][4]         = {};
        const unsigned short* const own = key_scales + (16 * warp + g) * kScales;
#pragma unroll
        for (int part = 0; part < kScales; ++part) {
            int sum[kBlocks][kDigits][4] = {};
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                unsigned a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, key_address + 64 * part + 32 * k);
#pragma unroll
                for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
                    for (int digit = 0; digit < kDigits; ++digit) {
                        int (&s)[4] = sum[b][digit];
                        mma_s8(s[0], s[1], s[2], s[3], a0, a1, a2, a3,
                               digits[b][digit][4 * part + 2 * k],
                               digits[b][digit][4 * part + 2 * k + 1]);
                    }
                }
            }
            const float s0 = half_at(own + part), s1 = half_at(own + 8 * kScales + part);
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) {
                score[b][0] = fmaf(digits_sum(sum[b], 0), s0, score[b][0]);
                score[b][1] = fmaf(digits_sum(sum[b], 1), s0, score[b][1]);
                score[b][2] = fmaf(digits_sum(sum[b], 2), s1, score[b][2]);
                score[b][3] = fmaf(digits_sum(sum[b], 3), s1, score[b][3]);
            }
        }
        const int key0   = c * kTile + 16 * warp + g;
        const bool in[2] = {key0 < total, key0 + 8 < total};
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                score[b][e]     = in[0] ? score[b][e] * unit[b][e] : -INFINITY;
                score[b][2 + e] = in[1] ? score[b][2 + e] * unit[b][e] : -INFINITY;
                float largest   = fmaxf(score[b][e], score[b][2 + e]);
#pragma unroll
                for (int offset = 4; offset < 32; offset <<= 1) {
                    largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
                }
                if (g == 0) { maxima[warp * kColumns + 8 * b + 2 * tq + e] = largest; }
            }
        }
        __syncthreads(); // every warp has scored K(c) and shared its maxima
        if (c + 1 < tiles) { stage(c + 1, k_codes, k_scales, keys, key_scales); }
        cp_commit();
        float correction[kBlocks][2];
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int head = 8 * b + 2 * tq + e;
                float largest  = maxima[head];
#pragma unroll
                for (int w = 1; w < kWarps; ++w) {
                    largest = fmaxf(largest, maxima[w * kColumns + head]);
                }
                largest           = fmaxf(largest, running_max[b][e]);
                correction[b][e]  = __expf(running_max[b][e] - largest);
                running_max[b][e] = largest;
                const float p0    = in[0] ? __expf(score[b][e] - largest) : 0.0f;
                const float p1    = in[1] ? __expf(score[b][2 + e] - largest) : 0.0f;
                probs[head * kTile + 16 * warp + g]     = p0;
                probs[head * kTile + 16 * warp + g + 8] = p1;
                float sum                               = p0 + p1;
#pragma unroll
                for (int offset = 4; offset < 32; offset <<= 1) {
                    sum += __shfl_xor_sync(0xffffffffu, sum, offset);
                }
                running_sum[b][e] = running_sum[b][e] * correction[b][e] + sum;
            }
        }
        cp_wait<1>();
        __syncthreads(); // V(c) has landed and P is complete
        // The probabilities times the value scales as digits: of heads g, for keys 2 tq, 2 tq + 1
        // of every eight.
        unsigned weights[kBlocks][4][kDigits];
        float value_unit;
        {
            float s[16];
            float largest = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int key = 8 * (i >> 1) + 2 * tq + (i & 1);
                s[i] =
                    c * kTile + key < total ? half_at(value_scales + key * kScales + warp) : 0.0f;
                largest = fmaxf(largest, s[i]);
            }
            largest             = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, 1));
            largest             = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, 2));
            value_unit          = largest * (1.0f / kDigitMax);
            const float inverse = largest > 0.0f ? kDigitMax / largest : 0.0f;
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) {
                const float* const row = probs + (8 * b + g) * kTile + 2 * tq;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 p0 = *reinterpret_cast<const float2*>(row + 16 * i);
                    const float2 p1 = *reinterpret_cast<const float2*>(row + 16 * i + 8);
                    pack_digits(digits_of(__float2int_rn(p0.x * s[4 * i] * inverse)),
                                digits_of(__float2int_rn(p0.y * s[4 * i + 1] * inverse)),
                                digits_of(__float2int_rn(p1.x * s[4 * i + 2] * inverse)),
                                digits_of(__float2int_rn(p1.y * s[4 * i + 3] * inverse)),
                                weights[b][i]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int sum[kBlocks][kDigits][4] = {};
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                // Transposed pairs of bytes: dimensions 2 g and 2 g + 1 of two keys a word.
                unsigned m0, m1, m2, m3;
                ldmatrix_x4_t(m0, m1, m2, m3, value_address + 32 * k * kStride + 16 * j);
                const unsigned a0 = __byte_perm(m0, m1, 0x6420), a1 = __byte_perm(m0, m1, 0x7531);
                const unsigned a2 = __byte_perm(m2, m3, 0x6420), a3 = __byte_perm(m2, m3, 0x7531);
#pragma unroll
                for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
                    for (int digit = 0; digit < kDigits; ++digit) {
                        int (&s)[4] = sum[b][digit];
                        mma_s8(s[0], s[1], s[2], s[3], a0, a1, a2, a3, weights[b][2 * k][digit],
                               weights[b][2 * k + 1][digit]);
                    }
                }
            }
#pragma unroll
            for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[b][j][i] = fmaf(digits_sum(sum[b], i), value_unit,
                                        acc[b][j][i] * correction[b][i & 1]);
                }
            }
        }
        __syncthreads(); // every warp has read V(c), P and the maxima
        if (c + 1 < tiles) { stage(c + 1, v_codes, v_scales, values, value_scales); }
        cp_commit();
    }
    cp_wait<0>();
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        if (g == 0) {
            sums[warp * kColumns + 8 * b + 2 * tq]     = running_sum[b][0];
            sums[warp * kColumns + 8 * b + 2 * tq + 1] = running_sum[b][1];
        }
    }
    __syncthreads();
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int head = 8 * b + 2 * tq + e;
            if (head >= Group) { continue; }
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { sum += sums[w * kColumns + head]; }
            const float inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = 64 * warp + 16 * j + 2 * g;
                *reinterpret_cast<__nv_bfloat162*>(out + (q_rows + head) * kHeadDim + d) =
                    __floats2bfloat162_rn(acc[b][j][e] * inverse, acc[b][j][2 + e] * inverse);
            }
        }
    }
}

template <int Group, int Shift>
void launch(const ByteAttention& call, cudaStream_t stream) {
    constexpr int kBytes   = Layout<(Group + 7) / 8 * 8>::kBytes;
    constexpr int kDevices = 64;
    static std::array<std::once_flag, kDevices> opted;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0 || device >= kDevices) {
        throw std::out_of_range("sparse_softmax_attention: device index out of range");
    }
    std::call_once(opted[static_cast<std::size_t>(device)], [] {
        CUDA_CHECK(cudaFuncSetAttribute(byte_attention_kernel<Group, Shift>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes));
    });
    const auto bytes = [](const void* p) { return static_cast<const unsigned char*>(p); };
    byte_attention_kernel<Group, Shift>
        <<<dim3(static_cast<unsigned>(call.tokens), static_cast<unsigned>(call.kv_heads)), kThreads,
           kBytes, stream>>>(call.q, call.first, call.selected, call.counts, bytes(call.k_pages),
                             bytes(call.v_pages), bytes(call.k_scales), bytes(call.v_scales),
                             call.block_table, call.kv_heads, call.scale, call.out);
    CUDA_CHECK(cudaGetLastError());
}

template <int Group>
void launch(const ByteAttention& call, cudaStream_t stream) {
    if (call.streamed) {
        launch<Group, 2>(call, stream);
    } else {
        launch<Group, 6>(call, stream);
    }
}

} // namespace

bool byte_attention_faster(DeviceTier tier) {
    return tier == DeviceTier::Ampere || tier == DeviceTier::Blackwell;
}

void launch_byte_attention(const ByteAttention& call, cudaStream_t stream) {
    static_assert(kPagedKVPageSize == 1 << 6 && kKvStreamPageTokens == 1 << 2);
    switch (call.group) {
    case 12:
        return launch<12>(call, stream);
    case 8:
        return launch<8>(call, stream);
    case 6:
        return launch<6>(call, stream);
    case 4:
        return launch<4>(call, stream);
    default:
        throw std::invalid_argument("sparse_softmax_attention: unsupported query heads");
    }
}

} // namespace ninfer::ops::detail
