// The packed INT4 products with INT8 activations (contract in fractional.h).
//
// The order of the activation's bytes. In a 32-input step of the MMA packing, lane c's 32-bit word
// holds the codes of the inputs 2c + 8i (low nibbles) and 2c + 1 + 8i (high nibbles), i = 0..3. One
// scale covers the group, so its products add up in any order: the activation puts the bytes of the
// first four inputs where an INT8 fragment reads lane c's first word and those of the others where it
// reads the second, and a mask and a shift unpack a lane's eight codes.
#include "ops/linear/q4/fractional.h"

#include "core/device_launch.h"
#include "core/device_shared_memory.h"
#include "core/fractional_q4.cuh"
#include "ops/common/device_tier.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

using B = __nv_bfloat16;

// The activation: codes [tokens][k], the sum of each group's codes [tokens][k / 256] and the scales.
struct Int8Input {
    signed char* codes;
    std::int16_t* sums;
    float* scales;
};

constexpr int kGroup = 256;

constexpr std::size_t round_up(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

__device__ __forceinline__ void store(float* at, float value) { *at = value; }
__device__ __forceinline__ void store(B* at, float value) { *at = __float2bfloat16_rn(value); }

__device__ __forceinline__ float2 scale_offset(const FractionalQ4Block& group) {
    return make_float2(__half2float(group.scale), __half2float(group.offset));
}

// Block: a token. Thread i takes input i of each four groups.
constexpr int kQuantizeThreads = 1024;

__global__ void __launch_bounds__(kQuantizeThreads)
    quantize_kernel(const B* __restrict__ x, Int8Input to, int k) {
    constexpr int kWarps = kQuantizeThreads / 32;
    __shared__ float most[kWarps];
    __shared__ int partial[kWarps];
    const int i = threadIdx.x, lane = i % 32, warp = i / 32, groups = k / kGroup;
    x += std::int64_t(blockIdx.x) * k;
    signed char* codes = to.codes + std::int64_t(blockIdx.x) * k;
    std::int16_t* sums = to.sums + std::int64_t(blockIdx.x) * groups;
    float largest      = 0.0f;
    for (int at = i; at < k; at += kQuantizeThreads) {
        largest = fmaxf(largest, fabsf(__bfloat162float(x[at])));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, offset));
    }
    if (lane == 0) { most[warp] = largest; }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < kWarps; ++w) { largest = fmaxf(largest, most[w]); }
    // fp16(max(largest / 127, 2^-24)); 2^-24 is the smallest binary16 number.
    const float scale =
        __half2float(__float2half_rn(fmaxf(largest / 127.0f, 5.9604644775390625e-8f)));
    if (i == 0) { to.scales[blockIdx.x] = scale; }
    // Byte 4c + j of a step is input 2c + 8j, byte 16 + 4c + j input 2c + 1 + 8j.
    const int source = i - lane + lane % 16 / 4 * 2 + lane % 4 * 8 + lane / 16;
    for (int base = 0; base < k; base += kQuantizeThreads) {
        int code = 0;
        if (base + i < k) {
            const float ratio = rintf(__bfloat162float(x[base + source]) / scale);
            code              = static_cast<int>(fminf(fmaxf(ratio, -127.0f), 127.0f));
            codes[base + i]   = static_cast<signed char>(code);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            code += __shfl_down_sync(0xffffffffu, code, offset);
        }
        __syncthreads(); // the sums of the groups before are out
        if (lane == 0) { partial[warp] = code; }
        __syncthreads();
        const int group = base / kGroup + i;
        if (i < kQuantizeThreads / kGroup && group < groups) {
            int sum = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) { sum += partial[8 * i + w]; }
            sums[group] = static_cast<std::int16_t>(sum);
        }
    }
}

// One token: a warp takes two rows, a lane one word of codes of each group.
template <class Out>
__global__ void __launch_bounds__(128)
    vector_kernel(const FractionalQ4Block* __restrict__ weights, Int8Input input,
                  Out* __restrict__ out, int n, int k) {
    const int lane = threadIdx.x % 32, groups = k / kGroup;
    const int row = (blockIdx.x * 4 + threadIdx.x / 32) * 2;
    if (row >= n) { return; }
    float sum[2]{};
    for (int g = 0; g < groups; ++g) {
        const auto* words = reinterpret_cast<const int*>(input.codes + g * kGroup + lane / 4 * 32);
        const int first = words[lane % 4], second = words[4 + lane % 4];
        const auto* group = weights + std::int64_t(row) * groups + g;
        const unsigned codes[2] = {reinterpret_cast<const unsigned*>(group[0].codes)[lane],
                                   reinterpret_cast<const unsigned*>(group[groups].codes)[lane]};
        const float2 scales[2]  = {scale_offset(group[0]), scale_offset(group[groups])};
        const float inputs      = static_cast<float>(pre_sm80::dp4a_s8(
            first, 0x01010101, pre_sm80::dp4a_s8(second, 0x01010101, 0)));
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int dot = pre_sm80::dp4a_s8(
                first, static_cast<int>(codes[r] & 0x0f0f0f0fu),
                pre_sm80::dp4a_s8(second, static_cast<int>(codes[r] >> 4 & 0x0f0f0f0fu), 0));
            sum[r] = fmaf(scales[r].x, fmaf(scales[r].y, inputs, static_cast<float>(dot)), sum[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum[r] += __shfl_down_sync(0xffffffffu, sum[r], offset);
        }
        if (lane == 0) { store(out + row + r, sum[r] * input.scales[0]); }
    }
}

// A block takes 64 rows and Columns tokens, its warps 16 rows and Columns / Parts tokens each; two
// stages of a group hold the codes and the activations.
constexpr int kRows       = 64;
constexpr int kCodeStride = kGroup / 2 + 16; // ldmatrix's rows on distinct banks
constexpr int kStride     = kGroup + 16;

__host__ __device__ constexpr int stage_bytes(int columns) { return kRows * kCodeStride + columns * kStride; }

template <int Columns, int Parts, class Out>
__global__ void matrix_kernel(const FractionalQ4Block* __restrict__ weights, Int8Input input,
                              Out* __restrict__ out, int n, int k, int tokens) {
    constexpr int M      = Columns / Parts / 8;
    constexpr int kStage = stage_bytes(Columns);
    extern __shared__ __align__(16) unsigned char staged[];
    const int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4;
    const int warp_row = threadIdx.x / 32 % 4, warp_token = threadIdx.x / 128;
    const int row0 = blockIdx.x * kRows, token0 = blockIdx.y * Columns, groups = k / kGroup;
    const auto stage = [&](int g) {
        unsigned char* at = staged + g % 2 * kStage;
        for (int p = threadIdx.x; p < kRows * 32; p += blockDim.x) {
            const int i = p / 32, word = p % 32;
            if (row0 + i >= n) { break; }
            cp_async<4>(at + i * kCodeStride + word * 4,
                        weights[std::int64_t(row0 + i) * groups + g].codes + word * 4);
        }
        at += kRows * kCodeStride;
        for (int p = threadIdx.x; p < Columns * 16; p += blockDim.x) {
            const int i = p / 16, piece = p % 16;
            if (token0 + i >= tokens) { break; }
            cp_async<16>(at + i * kStride + piece * 16,
                         input.codes + std::int64_t(token0 + i) * k + g * kGroup + piece * 16);
        }
        cp_commit();
    };
    const int row   = row0 + warp_row * 16 + r;
    const int token = token0 + warp_token * M * 8;
    const bool real = row0 + warp_row * 16 < n && token < tokens;
    const auto* lo  = weights + std::int64_t(row) * groups;
    const auto* hi  = lo + std::int64_t(8) * groups;
    float result[M][4]{};
    stage(0);
    for (int g = 0; g < groups; ++g) {
        cp_wait<0>();
        __syncthreads(); // the stage has landed, and every warp has read the one before
        if (g + 1 < groups) { stage(g + 1); }
        if (!real) { continue; }
        const unsigned base  = smem_addr(staged + g % 2 * kStage);
        const unsigned codes = base +
                               (warp_row * 16 + lane / 8 % 2 * 8 + lane % 8) * kCodeStride +
                               lane / 16 * 16;
        const unsigned at    = base + kRows * kCodeStride +
                            (warp_token * M * 8 + lane % 8) * kStride + lane / 8 * 16;
        int dot[M][4]{};
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            unsigned word[4]; // lo and hi of 32 inputs, then of the next 32
            ldmatrix_x4(word[0], word[1], word[2], word[3], codes + part * 32);
            unsigned a[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                a[i][0] = word[2 * i] & 0x0f0f0f0fu;
                a[i][1] = word[2 * i + 1] & 0x0f0f0f0fu;
                a[i][2] = word[2 * i] >> 4 & 0x0f0f0f0fu;
                a[i][3] = word[2 * i + 1] >> 4 & 0x0f0f0f0fu;
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, at + m * 8 * kStride + part * 64);
                auto& d = dot[m];
                mma_s8(d[0], d[1], d[2], d[3], a[0][0], a[0][1], a[0][2], a[0][3], b0, b1);
                mma_s8(d[0], d[1], d[2], d[3], a[1][0], a[1][1], a[1][2], a[1][3], b2, b3);
            }
        }
        const float2 scales[2] = {scale_offset(lo[g]), scale_offset(hi[g])};
#pragma unroll
        for (int m = 0; m < M; ++m) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::int64_t t = token + m * 8 + c * 2 + j;
                const float inputs   = t < tokens ? float(input.sums[t * groups + g]) : 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    result[m][2 * i + j] =
                        fmaf(scales[i].x, fmaf(scales[i].y, inputs, float(dot[m][2 * i + j])),
                             result[m][2 * i + j]);
                }
            }
        }
    }
    if (!real) { return; }
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = token + m * 8 + c * 2 + i % 2;
            if (t < tokens) {
                store(out + std::int64_t(t) * n + row + i / 2 * 8, result[m][i] * input.scales[t]);
            }
        }
    }
}

template <int Columns, int Parts, class Out>
void launch_matrix(const FractionalQ4Block* weights, Int8Input input, Out* out, int n, int k,
                   int tokens, cudaStream_t stream) {
    constexpr int bytes  = 2 * stage_bytes(Columns);
    const unsigned tiles = unsigned(tokens + Columns - 1) / Columns;
    if (tiles > 65535) { throw std::invalid_argument("fractional Q4: too many tokens"); }
    raise_dynamic_shared_memory(matrix_kernel<Columns, Parts, Out>, bytes);
    matrix_kernel<Columns, Parts><<<dim3((unsigned(n) + kRows - 1) / kRows, tiles), 128 * Parts,
                                    bytes, stream>>>(weights, input, out, n, k, tokens);
    CUDA_CHECK(cudaGetLastError());
}

template <class Out>
void product(const FractionalQ4Block* weights, Int8Input input, Out* out, int n, int k, int tokens,
             cudaStream_t stream) {
    if (tokens == 1) {
        vector_kernel<<<(unsigned(n) + 7) / 8, 128, 0, stream>>>(weights, input, out, n, k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // The widest tile whose two stages fit the card's shared memory: 48 KiB on Pascal, 64 on Turing.
    const int widest = current_device_pascal() ? 32 : current_device_turing() ? 64 : 128;
    // Whole tiles of it, then the narrowest that holds the rest.
    for (int done = 0; done < tokens;) {
        const int left  = tokens - done;
        const int count = left >= widest ? left / widest * widest : left;
        const Int8Input part{input.codes + std::int64_t(done) * k,
                             input.sums + std::int64_t(done) * (k / kGroup), input.scales + done};
        Out* const at = out + std::int64_t(done) * n;
        if (count <= 16) {
            launch_matrix<16, 2>(weights, part, at, n, k, count, stream);
        } else if (count <= 32 || widest == 32) {
            launch_matrix<32, 2>(weights, part, at, n, k, count, stream);
        } else if (count <= 64 || widest == 64) {
            launch_matrix<64, 2>(weights, part, at, n, k, count, stream);
        } else {
            launch_matrix<128, 4>(weights, part, at, n, k, count, stream);
        }
        done += count;
    }
}

} // namespace

std::size_t fractional_q4_int8_bytes(int k, int tokens) {
    return round_up(std::size_t(k) * tokens) + round_up(std::size_t(k / kGroup) * tokens * 2) +
           round_up(std::size_t(tokens) * sizeof(float));
}

void fractional_q4_int8(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& workspace,
                        cudaStream_t stream) {
    const int tokens = x.ne[1];
    auto scope       = workspace.scope();
    const Int8Input input{
        static_cast<signed char*>(workspace.alloc_bytes(std::size_t(w.k) * tokens).data),
        static_cast<std::int16_t*>(
            workspace.alloc_bytes(std::size_t(w.k / kGroup) * tokens * 2).data),
        static_cast<float*>(workspace.alloc_bytes(std::size_t(tokens) * sizeof(float)).data)};
    quantize_kernel<<<tokens, kQuantizeThreads, 0, stream>>>(static_cast<const B*>(x.data), input, w.k);
    CUDA_CHECK(cudaGetLastError());
    const auto* weights = static_cast<const FractionalQ4Block*>(w.qdata);
    if (out.dtype == DType::FP32) {
        product(weights, input, static_cast<float*>(out.data), w.n, w.k, tokens, stream);
    } else {
        product(weights, input, static_cast<B*>(out.data), w.n, w.k, tokens, stream);
    }
}

} // namespace ninfer::ops::detail
