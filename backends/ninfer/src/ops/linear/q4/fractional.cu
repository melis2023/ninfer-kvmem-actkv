#include "ops/linear/q4/fractional.h"

#include "core/device_launch.h"
#include "core/device_shared_memory.h"
#include "core/fractional_q4.cuh"
#include "ops/common/device_multiprocessors.h"
#include "ops/common/device_route_lookup.h"
#include "core/qtype.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"

#include <stdexcept>
#include <string_view>

namespace ninfer::ops::detail {
namespace {

using B = __nv_bfloat16;

template <class Out>
__device__ __forceinline__ void store(Out* dst, float value) {
    *dst = value;
}

// A BF16 word in the upper half of `bits` as FP32.
__device__ __forceinline__ float widen(unsigned bits) { return __uint_as_float(bits); }

// For a single token and on devices without BF16 MMA. A warp takes Rows consecutive outputs of one
// token and reads each activation once for all of them. Each lane reads a word of eight codes and
// owns the same eight positions across all groups, so the row count never changes a sum's order.
template <int Rows, bool Packed, class Out>
__global__ void vector_product(const FractionalQ4Block* weights, const B* x, Out* out, int n, int k,
                               int tokens) {
    const int lane   = threadIdx.x % 32;
    const int tiles  = (n + Rows - 1) / Rows;
    const auto index = std::int64_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (index >= std::int64_t(tiles) * tokens) { return; }
    const int first  = int(index % tiles) * Rows;
    const int groups = k / 256;
    const auto token = index / tiles;
    x += token * k;
    float sum[Rows]{};
    for (int g = 0; g < groups; ++g) {
        const B* at = x + g * 256 + lane * 8;
        float value[8];
        const uint4 words = *reinterpret_cast<const uint4*>(at);
        const unsigned pairs[4] = {words.x, words.y, words.z, words.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            value[2 * j]     = widen(pairs[j] << 16);
            value[2 * j + 1] = widen(pairs[j] & 0xffff0000u);
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (first + r >= n) { break; }
            const auto& group  = weights[std::int64_t(first + r) * groups + g];
            unsigned codes     = reinterpret_cast<const unsigned*>(group.codes)[lane];
            const float scale  = __half2float(group.scale);
            const float offset = __half2float(group.offset);
            if constexpr (Packed) {
                // Invert the byte transpose within the quad. Preserve each lane's
                // eight consecutive inputs and the original FP32 accumulation order.
                const unsigned p = (lane % 4) * 0x11u + 0x40u;
                const auto a = __shfl_sync(0xffffffff, codes, 0, 4);
                const auto b = __shfl_sync(0xffffffff, codes, 1, 4);
                const auto c = __shfl_sync(0xffffffff, codes, 2, 4);
                const auto d = __shfl_sync(0xffffffff, codes, 3, 4);
                codes = __byte_perm(__byte_perm(a, b, p), __byte_perm(c, d, p), 0x5410);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const B weight = __float2bfloat16_rn((float(codes & 15) + offset) * scale);
                sum[r]         = fmaf(__bfloat162float(weight), value[j], sum[r]);
                codes >>= 4;
            }
        }
    }
    out += token * n + first;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (first + r >= n) { break; }
        for (int d = 16; d; d >>= 1) { sum[r] += __shfl_down_sync(0xffffffff, sum[r], d); }
        if (!lane) { store(out + r, sum[r]); }
    }
}

__device__ __forceinline__ unsigned pair(const FractionalQ4Block& group, int at) {
    const unsigned byte = group.codes[at];
    return unsigned(__bfloat16_as_ushort(group.value(byte & 15))) |
           (unsigned(__bfloat16_as_ushort(group.value(byte >> 4))) << 16);
}

// A byte represents two consecutive columns. Keep the two FP32 operations
// before the paired BF16 cast. Rounding the fractional offset earlier changes logits.
__device__ __forceinline__ unsigned packed_pair(const FractionalQ4Block& group, unsigned byte) {
    const float scale = __half2float(group.scale), offset = __half2float(group.offset);
    const float a = (float(byte & 15) + offset) * scale;
    const float b = (float((byte >> 4) & 15) + offset) * scale;
    const auto v = __floats2bfloat162_rn(a, b);
    return __bfloat16_as_ushort(v.x) | (unsigned(__bfloat16_as_ushort(v.y)) << 16);
}

// The plain packing: each warp reuses one represented 16 x 16 tile across M groups of eight tokens.
// Keep the full K reduction on that warp and mask the last token tile on load and store.
template <class Out>
__global__ void prompt_product(const FractionalQ4Block* weights, const B* x, Out* out, int n, int k,
                               int tokens) {
#if __CUDA_ARCH__ >= 800
    constexpr int M = 8;
    const int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4;
    const int row = (int(blockIdx.x) * 4 + threadIdx.x / 32) * 16;
    if (row >= n) { return; }
    const int token  = blockIdx.y * (M * 8);
    const int groups = k / 256;
    const auto* a    = weights + std::int64_t(row + r) * groups;
    float result[M][4]{};
    for (int g = 0; g < groups; ++g) {
        const auto& lo = a[g];
        const auto& hi = a[8 * groups + g];
#    pragma unroll 4
        for (int j = 0; j < 16; ++j) {
            const int pos = 8 * j + c;
            const unsigned a0 = pair(lo, pos);
            const unsigned a1 = pair(hi, pos);
            const unsigned a2 = pair(lo, pos + 4);
            const unsigned a3 = pair(hi, pos + 4);
#    pragma unroll
            for (int m = 0; m < M; ++m) {
                unsigned b0 = 0, b1 = 0;
                const int t = token + 8 * m + r;
                if (t < tokens) {
                    const auto* b = reinterpret_cast<const unsigned*>(x + std::int64_t(t) * k +
                                                                      g * 256 + 16 * j);
                    b0            = b[c];
                    b1            = b[c + 4];
                }
                auto& v = result[m];
                mma_bf16(v[0], v[1], v[2], v[3], a0, a1, a2, a3, b0, b1);
            }
        }
    }
#    pragma unroll
    for (int m = 0; m < M; ++m) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = token + m * 8 + c * 2 + i % 2;
            if (t < tokens) {
                store(out + std::int64_t(t) * n + row + r + (i / 2) * 8, result[m][i]);
            }
        }
    }
#endif
}

// prompt_product's sums, bit for bit, for the MMA packing from staged tiles: a block takes 64 rows and
// Columns tokens, its warps 16 rows and Columns / 2 tokens each. Two stages of 128 inputs hold the
// codes and the activations, so 64 rows share each read of a token and Columns tokens each read of a
// group; the weights expand once for a warp's tokens.
constexpr int kStagedRows  = 64;
constexpr int kStagedCodes = 64 + 16; // bytes of a row's codes, ldmatrix's rows on distinct banks
constexpr int kStagedInput = 256 + 16;

constexpr int staged_bytes(int columns) {
    return 2 * (kStagedRows * kStagedCodes + columns * kStagedInput);
}

template <int Columns, class Out>
__global__ void staged_product(const FractionalQ4Block* __restrict__ weights,
                               const B* __restrict__ x, Out* __restrict__ out, int n, int k,
                               int tokens) {
#if __CUDA_ARCH__ >= 800
    constexpr int M      = Columns / 16;
    constexpr int kStage = kStagedRows * kStagedCodes + Columns * kStagedInput;
    extern __shared__ __align__(16) unsigned char staged[];
    const int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4;
    const int warp_row = threadIdx.x / 32 % 4, warp_token = threadIdx.x / 128;
    const int row0 = blockIdx.x * kStagedRows, token0 = blockIdx.y * Columns;
    const int groups = k / 256, halves = 2 * groups;
    const auto stage = [&](int half) {
        unsigned char* at = staged + half % 2 * kStage;
        for (int p = threadIdx.x; p < kStagedRows * 16; p += blockDim.x) {
            const int i = p / 16, word = p % 16;
            if (row0 + i >= n) { break; }
            const auto& group = weights[std::int64_t(row0 + i) * groups + half / 2];
            cp_async<4>(at + i * kStagedCodes + word * 4, group.codes + half % 2 * 64 + word * 4);
        }
        at += kStagedRows * kStagedCodes;
        for (int p = threadIdx.x; p < Columns * 16; p += blockDim.x) {
            const int i = p / 16, piece = p % 16;
            if (token0 + i >= tokens) { break; }
            cp_async<16>(at + i * kStagedInput + piece * 16,
                         x + std::int64_t(token0 + i) * k + half * 128 + piece * 8);
        }
        cp_commit();
    };
    const int row   = row0 + warp_row * 16 + r;
    const int token = token0 + warp_token * M * 8;
    const bool real = row0 + warp_row * 16 < n && token < tokens;
    const auto* lo = weights + std::int64_t(row) * groups;
    const auto* hi = lo + std::int64_t(8) * groups;
    float result[M][4]{};
    stage(0);
    for (int half = 0; half < halves; ++half) {
        cp_wait<0>();
        __syncthreads(); // the stage has landed, and every warp has read the one before
        if (half + 1 < halves) { stage(half + 1); }
        if (!real) { continue; }
        const float scale[2]  = {__half2float(lo[half / 2].scale), __half2float(hi[half / 2].scale)};
        const float offset[2] = {__half2float(lo[half / 2].offset),
                                 __half2float(hi[half / 2].offset)};
        const auto widen_pair = [&](unsigned byte, int part) {
            const auto v = __floats2bfloat162_rn((float(byte & 15) + offset[part]) * scale[part],
                                                 (float(byte >> 4 & 15) + offset[part]) * scale[part]);
            return __bfloat16_as_ushort(v.x) | unsigned(__bfloat16_as_ushort(v.y)) << 16;
        };
        const unsigned base  = smem_addr(staged + half % 2 * kStage);
        const unsigned codes = base +
                               (warp_row * 16 + lane / 8 % 2 * 8 + lane % 8) * kStagedCodes +
                               lane / 16 * 16;
        const unsigned input = base + kStagedRows * kStagedCodes +
                               (warp_token * M * 8 + lane / 16 * 8 + lane % 8) * kStagedInput +
                               lane / 8 % 2 * 16;
#    pragma unroll
        for (int part = 0; part < 2; ++part) {
            unsigned word[4]; // lo and hi of 32 inputs, then of the next 32
            ldmatrix_x4(word[0], word[1], word[2], word[3], codes + part * 32);
#    pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned l  = word[j / 2 * 2] >> (j % 2 * 16);
                const unsigned h  = word[j / 2 * 2 + 1] >> (j % 2 * 16);
                const unsigned a0 = widen_pair(l, 0), a1 = widen_pair(h, 1);
                const unsigned a2 = widen_pair(l >> 8, 0), a3 = widen_pair(h >> 8, 1);
#    pragma unroll
                for (int m = 0; m < M; m += 2) {
                    unsigned b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3,
                                input + m * 8 * kStagedInput + part * 128 + j * 32);
                    auto &u = result[m], &v = result[m + 1];
                    mma_bf16(u[0], u[1], u[2], u[3], a0, a1, a2, a3, b0, b1);
                    mma_bf16(v[0], v[1], v[2], v[3], a0, a1, a2, a3, b2, b3);
                }
            }
        }
    }
    if (!real) { return; }
#    pragma unroll
    for (int m = 0; m < M; ++m) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = token + m * 8 + c * 2 + i % 2;
            if (t < tokens) { store(out + std::int64_t(t) * n + row + i / 2 * 8, result[m][i]); }
        }
    }
#endif
}

template <int Columns, class Out>
void launch_staged(const FractionalQ4Block* a, const B* b, Out* out, int n, int k, int t,
                   cudaStream_t stream) {
    const unsigned tiles = unsigned(t + Columns - 1) / Columns;
    if (tiles > 65535) { throw std::invalid_argument("fractional Q4: too many tokens"); }
    raise_dynamic_shared_memory(staged_product<Columns, Out>, staged_bytes(Columns));
    staged_product<Columns><<<dim3((unsigned(n) + kStagedRows - 1) / kStagedRows, tiles), 256,
                              staged_bytes(Columns), stream>>>(a, b, out, n, k, t);
    CUDA_CHECK(cudaGetLastError());
}

// Verification uses 8*M tokens. W warps partition whole groups and
// sum the FP32 partial dots in warp order. Keep the 64-token prompt
// kernel separate so it can spend registers on activation reuse.
template <int M, int W, bool Packed, int Steps, class Out>
__global__ void matrix_product(const FractionalQ4Block* weights, const B* x, Out* out, int n, int k,
                               int tokens) {
#if __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4;
    const int warp   = threadIdx.x / 32;
    const int row    = int(blockIdx.x) * 16;
    const int token  = blockIdx.y * (M * 8);
    const int groups = k / 256;
    const auto* a    = weights + std::int64_t(row + r) * groups;
    float result[M][4]{};
    for (int g = warp; g < groups; g += W) {
        const auto& lo = a[g];
        const auto& hi = a[8 * groups + g];
        // A lane takes two K16 steps from one word. Prefetch multiple
        // words before consuming them to overlap reads with the pair casts.
#    pragma unroll 2
        for (int part = 0; part < 16; part += Steps) {
            unsigned l[Steps], h[Steps];
#    pragma unroll
            for (int i = 0; i < Steps; i++) {
                const int j = part + i;
                if constexpr (Packed) {
                    const int word = 4 * (j / 2) + c;
                    l[i] = reinterpret_cast<const unsigned*>(lo.codes)[word] >> (16 * (j % 2));
                    h[i] = reinterpret_cast<const unsigned*>(hi.codes)[word] >> (16 * (j % 2));
                } else {
                    const auto* lw = reinterpret_cast<const unsigned*>(lo.codes + 8 * j);
                    const auto* hw = reinterpret_cast<const unsigned*>(hi.codes + 8 * j);
                    const auto u = c < 2 ? lw[c] : hw[c - 2];
                    const auto l0 = __shfl_sync(0xffffffff, u, 0, 4);
                    const auto h0 = __shfl_sync(0xffffffff, u, 2, 4);
                    const auto l1 = __shfl_sync(0xffffffff, u, 1, 4);
                    const auto h1 = __shfl_sync(0xffffffff, u, 3, 4);
                    l[i] = __byte_perm(l0, l1, 0x4440 + 0x11 * c);
                    h[i] = __byte_perm(h0, h1, 0x4440 + 0x11 * c);
                }
            }
#    pragma unroll
            for (int i = 0; i < Steps; ++i) {
                const int j = part + i;
                const unsigned a0 = packed_pair(lo, l[i]), a1 = packed_pair(hi, h[i]);
                const unsigned a2 = packed_pair(lo, l[i] >> 8), a3 = packed_pair(hi, h[i] >> 8);
#    pragma unroll
                for (int m = 0; m < M; ++m) {
                    unsigned b0 = 0, b1 = 0;
                    const int t = token + 8 * m + r;
                    if (t < tokens) {
                        const auto* b = reinterpret_cast<const unsigned*>(x + std::int64_t(t) * k +
                                                                          g * 256 + 16 * j);
                        b0            = b[c];
                        b1            = b[c + 4];
                    }
                    auto& v = result[m];
                    mma_bf16(v[0], v[1], v[2], v[3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
    }
    __shared__ float4 parts[W][M][32];
#    pragma unroll
    for (int m = 0; m < M; ++m) {
        const auto& v        = result[m];
        parts[warp][m][lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    for (int m = warp; m < M; m += W) {
        float4 v = parts[0][m][lane];
#    pragma unroll
        for (int i = 1; i < W; ++i) {
            const float4 u = parts[i][m][lane];
            v.x += u.x;
            v.y += u.y;
            v.z += u.z;
            v.w += u.w;
        }
        const int t = token + 8 * m + c * 2;
        if (t >= tokens) continue;
        auto* y = out + std::int64_t(t) * n + row + r;
        store(y, v.x);
        store(y + 8, v.z);
        if (t + 1 < tokens) {
            store(y + n, v.y);
            store(y + n + 8, v.w);
        }
    }
#endif
}

template <int Rows, bool Packed, class Out>
void launch_vector(const FractionalQ4Block* a, const B* b, Out* out, int n, int k, int t,
                   cudaStream_t stream) {
    const auto blocks = (std::int64_t((n + Rows - 1) / Rows) * t + 3) / 4;
    if (blocks > 0x7fffffff) { throw std::invalid_argument("fractional Q4: grid too large"); }
    vector_product<Rows, Packed><<<unsigned(blocks), 128, 0, stream>>>(a, b, out, n, k, t);
}

template <bool Packed, int Steps, class Out>
void launch(const Tensor& x, const Weight& w, Out* out, cudaStream_t stream) {
    const auto* a = static_cast<const FractionalQ4Block*>(w.qdata);
    const auto* b = static_cast<const B*>(x.data);
    const int t   = x.ne[1];
    if (t == 1 || current_device_compute_capability(0) < 80) {
        const std::string_view rows = device_route_schedule(kFractionalQ4VectorRoute, t);
        if (rows == "r2") {
            launch_vector<2, Packed>(a, b, out, w.n, w.k, t, stream);
        } else if (rows == "r4") {
            launch_vector<4, Packed>(a, b, out, w.n, w.k, t, stream);
        } else if (rows == "r8") {
            launch_vector<8, Packed>(a, b, out, w.n, w.k, t, stream);
        } else {
            launch_vector<1, Packed>(a, b, out, w.n, w.k, t, stream);
        }
    } else {
        const unsigned rows = unsigned(w.n) / 16;
        // RTX 4090, Muse target. Narrow verification benefits from more K
        // partitions for long dots and wide output matrices. For 4K prompts
        // the one-warp reduction is faster end to end.
        if (t <= 8) {
            matrix_product<1, 8, Packed, Steps><<<rows, 256, 0, stream>>>(a, b, out, w.n, w.k, t);
        } else if (t <= 16) {
            if (w.n >= 39936 || w.k >= 19968) {
                matrix_product<2, 8, Packed, Steps><<<rows, 256, 0, stream>>>(a, b, out, w.n, w.k, t);
            } else {
                matrix_product<2, 4, Packed, Steps><<<rows, 128, 0, stream>>>(a, b, out, w.n, w.k, t);
            }
        } else if constexpr (Packed) {
            const int whole = t % 64 <= 32 ? t / 64 * 64 : t;
            if (whole > 0) { launch_staged<64>(a, b, out, w.n, w.k, whole, stream); }
            if (whole < t) {
                launch_staged<32>(a, b + std::int64_t(whole) * w.k,
                                  out + std::int64_t(whole) * w.n, w.n, w.k, t - whole, stream);
            }
        } else {
            const unsigned tiles = (unsigned(t) + 63) / 64;
            if (tiles > 65535) { throw std::invalid_argument("fractional Q4: too many tokens"); }
            prompt_product<<<dim3((rows + 3) / 4, tiles), 128, 0, stream>>>(a, b, out, w.n, w.k, t);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class Out>
void product(const Tensor& x, const Weight& w, Out* out, cudaStream_t stream) {
    const bool shallow = device_route_schedule(kFractionalQ4MatrixRoute, x.ne[1]) == "prefetch4";
    if (w.qtype == QType::FRACTIONAL_Q4_G256) {
        launch<false, 4>(x, w, out, stream);
    } else if (shallow) {
        launch<true, 4>(x, w, out, stream);
    } else {
        launch<true, 8>(x, w, out, stream);
    }
}

} // namespace

void validate_fractional_q4(int n, int k, LinearPolicy policy) {
    if (k <= 0 || k % 256 || n <= 0 || n % 16 ||
        (policy != LinearPolicy::A16Only && policy != LinearPolicy::AllowA8Int)) {
        throw std::invalid_argument("fractional Q4: expected A16 or integer A8, complete 16-row "
                                    "tiles and 256-column groups");
    }
}

void fractional_q4(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                   WorkspaceArena* workspace, cudaStream_t stream) {
    validate_fractional_q4(w.n, w.k, policy);
    if (w.layout != QuantLayout::RowBlocks || !w.qdata ||
        reinterpret_cast<std::uintptr_t>(w.qdata) % 4 || w.group != 256) {
        throw std::invalid_argument("fractional Q4: invalid row blocks");
    }
    if (policy == LinearPolicy::AllowA8Int && workspace != nullptr &&
        w.qtype == QType::FRACTIONAL_Q4_G256_MMA) {
        return fractional_q4_int8(x, w, out, *workspace, stream);
    }
    if (out.dtype == DType::FP32) {
        product(x, w, static_cast<float*>(out.data), stream);
    } else {
        product(x, w, static_cast<B*>(out.data), stream);
    }
}

} // namespace ninfer::ops::detail
