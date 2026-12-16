#include "models/dexter/kernels.h"

#include "core/device_launch.h"
#include "models/dexter/activations.cuh"
#include "models/dexter/int8_attention.cuh"
#include "models/dexter/int8_product.cuh"
#include "models/dexter/pixels.h"
#include "ops/common/device_tier.h"
#include "ops/common/f32_tile_gemm.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/bf16/bf16_gemm_mma.cuh"
#include "ops/softmax_attention/common/bf16_attention.cuh"
#include "ops/softmax_attention/common/history_rescale.cuh"

#include <math_constants.h>

#include <stdexcept>
#include <string>

namespace ninfer::models::dexter::kernels {
namespace {

namespace g = geometry;
using ops::warp_max;
using ops::warp_sum;

void check_launch(const char* what) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("dexter ") + what + ": " + cudaGetErrorString(status));
    }
}

constexpr int blocks_for(int items, int per_block) { return (items + per_block - 1) / per_block; }

// ---- pixels ------------------------------------------------------------------------------------

constexpr int kDctThreads = 256, kDctBlocks = kDctThreads / 8; // eight threads a block

__global__ void __launch_bounds__(kDctThreads)
    inverse_dct_kernel(JpegImage image, const std::uint32_t* __restrict__ blocks,
                       const std::uint32_t* __restrict__ coefficients, int count,
                       std::uint8_t* __restrict__ samples) {
    __shared__ int work[kDctBlocks][64];
    const int slot = threadIdx.x >> 3, lane = threadIdx.x & 7;
    const int block = blockIdx.x * kDctBlocks + slot;
    const bool live = block < count;
    int* const w    = work[slot];
    for (int row = 0; row < 8; ++row) { w[row * 8 + lane] = 0; }
    int c = 0;
    if (live) {
        while (c + 1 < image.components && block >= int(image.plane[c + 1].first_block)) { ++c; }
    }
    __syncthreads();
    if (live) {
        const std::uint32_t entry = blocks[block];
        const int stored = entry & 127, first = entry >> 7;
        for (int i = lane; i < stored; i += 8) {
            const std::uint32_t item = coefficients[first + i];
            const int at             = item & 63;
            w[at]                    = (int(item) >> 16) * image.plane[c].quant[at];
        }
    }
    __syncthreads();
    int out[8];
    idct_pass(w + lane, 8, out, 1, 11);
    __syncthreads();
    for (int row = 0; row < 8; ++row) { w[row * 8 + lane] = out[row]; }
    __syncthreads();
    if (!live) { return; }
    idct_pass(w + lane * 8, 1, out, 1, 18);
    const JpegPlane& plane = image.plane[c];
    const int at = block - int(plane.first_block), by = at / plane.blocks_w,
              bx      = at % plane.blocks_w;
    std::uint8_t* row = samples + std::size_t(plane.first_block) * 64 +
                        std::size_t(by * 8 + lane) * plane.blocks_w * 8 + bx * 8;
    std::uint32_t lo = 0, hi = 0;
    for (int i = 0; i < 4; ++i) {
        lo |= std::uint32_t(clamp_u8(out[i] + 128)) << (8 * i);
        hi |= std::uint32_t(clamp_u8(out[i + 4] + 128)) << (8 * i);
    }
    *reinterpret_cast<uint2*>(row) = make_uint2(lo, hi);
}

__global__ void samples_to_rgb_kernel(JpegImage image, const std::uint8_t* __restrict__ samples,
                                      uchar4* __restrict__ rgb) {
    const int pixels = image.width * image.height;
    const auto plane = [&](int c) {
        const JpegPlane& p = image.plane[c];
        return SamplePlane{samples + std::size_t(p.first_block) * 64,
                           p.blocks_w * 8,
                           p.width,
                           p.height,
                           p.h,
                           p.v,
                           image.h_max,
                           image.v_max};
    };
    const SamplePlane a = plane(0), b = plane(1), c = plane(2);
    for (int i = blockIdx.x * 1024 + threadIdx.x; i < min(pixels, int(blockIdx.x + 1) * 1024);
         i += blockDim.x) {
        const int y = i / image.width, x = i - y * image.width;
        const int first = sample_at(a, x, y);
        if (image.components == 1) {
            rgb[i] = make_uchar4(first, first, first, 255);
            continue;
        }
        const int second = sample_at(b, x, y), third = sample_at(c, x, y);
        if (image.rgb) {
            rgb[i] = make_uchar4(first, second, third, 255);
            continue;
        }
        const Rgb out = ycc_to_rgb(first, second, third);
        rgb[i]        = make_uchar4(out.r, out.g, out.b, 255);
    }
}

__device__ __forceinline__ uchar4 rounded(int r, int gr, int b, int precision) {
    return make_uchar4(resize_round(r, precision), resize_round(gr, precision),
                       resize_round(b, precision), 255);
}

// Rows of the crop, resized to horizontal.outputs.
__global__ void resize_rows_kernel(const uchar4* __restrict__ rgb, int image_w, int image_h, int x0,
                                   int y0, ResizeTable t, int rows, uchar4* __restrict__ out) {
    const int total = t.outputs * rows;
    for (int i = blockIdx.x * 1024 + threadIdx.x; i < min(total, int(blockIdx.x + 1) * 1024);
         i += blockDim.x) {
        const int row = i / t.outputs, x = i - row * t.outputs, y = y0 + row;
        if (y < 0 || y >= image_h) {
            out[i] = make_uchar4(0, 0, 0, 255);
            continue;
        }
        const uchar4* line = rgb + std::size_t(y) * image_w;
        if (t.inputs == t.outputs) {
            const int at = x0 + x;
            out[i]       = at >= 0 && at < image_w ? line[at] : make_uchar4(0, 0, 0, 255);
            continue;
        }
        int r = 0, gr = 0, b = 0;
        for (int j = 0; j < t.taps; ++j) {
            const int at = x0 + t.first[x] + j, weight = t.weights[x * t.taps + j];
            if (weight == 0 || at < 0 || at >= image_w) { continue; }
            const uchar4 p = line[at];
            r += weight * p.x;
            gr += weight * p.y;
            b += weight * p.z;
        }
        out[i] = rounded(r, gr, b, t.precision);
    }
}

__global__ void resize_columns_kernel(const uchar4* __restrict__ in, int width, ResizeTable t,
                                      uchar4* __restrict__ out) {
    const int total = t.outputs * width;
    for (int i = blockIdx.x * 1024 + threadIdx.x; i < min(total, int(blockIdx.x + 1) * 1024);
         i += blockDim.x) {
        const int y = i / width, x = i - y * width;
        if (t.inputs == t.outputs) {
            out[i] = in[i];
            continue;
        }
        int r = 0, gr = 0, b = 0;
        for (int j = 0; j < t.taps; ++j) {
            const int weight = t.weights[y * t.taps + j];
            if (weight == 0) { continue; }
            const uchar4 p = in[std::size_t(t.first[y] + j) * width + x];
            r += weight * p.x;
            gr += weight * p.y;
            b += weight * p.z;
        }
        out[i] = rounded(r, gr, b, t.precision);
    }
}

// A block makes one merged token's four patches; a thread eight pixels of one line of one frame.
__global__ void patchify_kernel(const uchar4* __restrict__ earlier,
                                const uchar4* __restrict__ newest, int cols,
                                const __nv_bfloat16* __restrict__ values,
                                __nv_bfloat16* __restrict__ patches) {
    const int token = blockIdx.x, row = token / cols, col = token - row * cols;
    const int sub = threadIdx.x >> 6, half = threadIdx.x & 1;
    const int line = (threadIdx.x >> 1) & 15, frame = (threadIdx.x >> 5) & 1;
    const int width    = cols * g::kPatch * g::kMerge;
    const int y        = (2 * row + (sub >> 1)) * g::kPatch + line;
    const int x        = (2 * col + (sub & 1)) * g::kPatch + half * 8;
    const uchar4* in   = (frame ? newest : earlier) + std::size_t(y) * width + x;
    __nv_bfloat16* out = patches + std::size_t(token * 4 + sub) * g::kPatchValues + frame * 256 +
                         line * 16 + half * 8;
    __nv_bfloat16 level[3][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uchar4 p = in[i];
        level[0][i]    = values[p.x];
        level[1][i]    = values[256 + p.y];
        level[2][i]    = values[512 + p.z];
    }
#pragma unroll
    for (int c = 0; c < 3; ++c) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { out[c * 512 + i] = level[c][i]; }
    }
}

// ---- products ----------------------------------------------------------------------------------

using namespace ninfer::ops::detail;

template <int M, int K>
struct Shape {
    static constexpr int kOutputRows = M;
    static constexpr int kInputRows  = K;
};

template <int BM, int BN, int BK, int WM, int WN, int Stages, int Blocks>
using Schedule = Bf16MmaSchedule<BM, BN, BK, WM, WN, Stages, Blocks, ops::Cache::cg, ops::Cache::cg,
                                 Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;

// Six blocks a processor hide one another's copies. A matrix of few rows and many columns makes
// too few blocks for that; two blocks with a deeper ring take it. An output that reads 64 rows at
// once asks for warps of 64.
template <int M, int K, class Output, int WarpRows = 32>
void product(const __nv_bfloat16* x, const __nv_bfloat16* weight, const Output& output, int rows,
             cudaStream_t stream) {
    const int count   = tiled(rows);
    const auto launch = [&]<class S>() {
        launch_bf16_gemm_mma<Shape<M, K>, S, true>(
            x, weight, output, count, M / S::kBlockRows * (count / S::kBlockCols), stream);
    };
    if constexpr (WarpRows == 64) {
        launch.template operator()<Schedule<128, 64, 64, 64, 32, 2, 2>>();
    } else if constexpr (M < 1024 && K > 2048) {
        launch.template operator()<Schedule<64, 64, 64, 32, 32, 3, 2>>();
    } else {
        launch.template operator()<Schedule<64, 64, 32, 32, 32, 2, 6>>();
    }
    check_launch("product");
}

// A tile's value at parent row `row`, token `token`.
template <class F>
struct Each {
    F f;

    struct Tile {
        F f;

        __device__ __forceinline__ void store(int row, int token, float value) const {
            f(row, token, value);
        }
    };

    __device__ __forceinline__ Tile tile(int) const { return {f}; }
};

struct AddResidual {
    float* residual;
    int width;

    __device__ __forceinline__ void operator()(int row, int token, float value) const {
        residual[std::size_t(token) * width + row] += value;
    }
};

struct AddResidualBias {
    float* residual;
    const float* bias;
    int width;

    __device__ __forceinline__ void operator()(int row, int token, float value) const {
        residual[std::size_t(token) * width + row] += value + bias[row];
    }
};

struct PatchResidual {
    float* residual;
    const float* bias;
    const float* positions;

    __device__ __forceinline__ void operator()(int row, int token, float value) const {
        const std::size_t at = std::size_t(token) * g::kVisionDim + row;
        residual[at]         = value + bias[row] + positions[at];
    }
};

struct GeluTanh {
    __nv_bfloat16* out;
    const float* bias;
    int width;

    __device__ __forceinline__ void operator()(int row, int token, float value) const {
        out[std::size_t(token) * width + row] = __float2bfloat16_rn(gelu_tanh(value + bias[row]));
    }
};

struct GeluErf {
    __nv_bfloat16* out;
    const float* bias;
    int width;

    __device__ __forceinline__ void operator()(int row, int token, float value) const {
        const float x = value + bias[row];
        out[std::size_t(token) * width + row] =
            __float2bfloat16_rn(0.5f * x * erfcf(-0.7071067811865476f * x));
    }
};

struct PlainBias {
    float* out;
    const float* bias;
    int width;

    __device__ __forceinline__ void operator()(int row, int token, float value) const {
        out[std::size_t(token) * width + row] = value + bias[row];
    }
};

struct AttentionInput {
    __nv_bfloat16 *query, *gate, *key, *value;

    __device__ __forceinline__ void operator()(int row, int token, float x) const {
        constexpr int wide = g::kHeads * g::kHeadDim, narrow = g::kKvHeads * g::kHeadDim;
        const std::size_t t = token;
        if (row < wide) {
            query[t * wide + row] = __float2bfloat16_rn(x);
        } else if (row < 2 * wide) {
            gate[t * wide + row - wide] = __float2bfloat16_rn(sigmoid(x));
        } else if (row < 2 * wide + narrow) {
            key[t * narrow + row - 2 * wide] = __float2bfloat16_rn(x);
        } else {
            value[t * narrow + row - 2 * wide - narrow] = __float2bfloat16_rn(x);
        }
    }
};

// Rows come in sixteens, eight of the gate and the same eight of the up projection: one thread
// holds both factors of its products.
struct SwigluUp {
    __nv_bfloat16* out;

    struct Tile {
        __nv_bfloat16* out;

        template <int MT, int NT>
        __device__ __forceinline__ void store_warp(int row0, int token0, int gid, int lid,
                                                   const float (&tile)[MT][NT][4]) const {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int column = (row0 + mi * 16) / 2 + gid;
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    __nv_bfloat16* at =
                        out + std::size_t(token0 + ni * 8 + 2 * lid) * g::kWidth + column;
                    const float* v = tile[mi][ni];
                    at[0]          = __float2bfloat16_rn(silu(v[0]) * v[2]);
                    at[g::kWidth]  = __float2bfloat16_rn(silu(v[1]) * v[3]);
                }
            }
        }
    };

    __device__ __forceinline__ Tile tile(int) const { return {out}; }
};

// A warp's 64 rows are one head of q, k or v: rows d and d + 32, which turn together, are in the
// same thread.
struct VisionQkv {
    __nv_bfloat16* out;
    const float* bias;
    const float2* rotation;

    struct Tile {
        __nv_bfloat16* out;
        const float* bias;
        const float2* rotation;

        template <int MT, int NT>
        __device__ __forceinline__ void store_warp(int row0, int token0, int gid, int lid,
                                                   const float (&tile)[MT][NT][4]) const {
            static_assert(MT == 4 && g::kVisionHeadDim == 64);
            constexpr int width = 3 * g::kVisionDim;
            const bool turned   = row0 < 2 * g::kVisionDim;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int high = 0; high < 2; ++high) {
                    const int d = mi * 16 + high * 8 + gid, a = row0 + d, b = a + 32;
                    const float bias_a = bias[a], bias_b = bias[b];
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
#pragma unroll
                        for (int odd = 0; odd < 2; ++odd) {
                            const int token = token0 + ni * 8 + 2 * lid + odd;
                            float x         = tile[mi][ni][high * 2 + odd] + bias_a;
                            float y         = tile[mi + 2][ni][high * 2 + odd] + bias_b;
                            if (turned) {
                                const float2 r = rotation[token * 32 + d];
                                const float x0 = x;
                                x              = x0 * r.x - y * r.y;
                                y              = y * r.x + x0 * r.y;
                            }
                            __nv_bfloat16* at = out + std::size_t(token) * width;
                            at[a]             = __float2bfloat16_rn(x);
                            at[b]             = __float2bfloat16_rn(y);
                        }
                    }
                }
            }
        }
    };

    __device__ __forceinline__ Tile tile(int) const { return {out, bias, rotation}; }
};

// What an INT8 product makes of its outputs (int8_product.cuh).

// Four BF16 values of a row.
__device__ __forceinline__ void store_bf16(__nv_bfloat16* at, const float (&y)[4]) {
    ops::store_vec(at, make_uint2(ops::pack_bf16x2(y[0], y[1]), ops::pack_bf16x2(y[2], y[3])));
}

// The rows of an INT8 activation, which groups of sixteen lanes write (encode_group).
struct EncodeRows {
    Int8Rows out;
    int width, rows;

    __device__ __forceinline__ void operator()(int row, int at, const float (&y)[4],
                                               int lane) const {
        encode_group(out, width, rows, row, at, y, lane);
    }
};

struct Int8Sum {
    static constexpr int kOutputsPerValue = 1;
    float* residual;
    const float* bias; // or null
    int columns;

    __device__ __forceinline__ void operator()(const float* row, int first, int token, int chunk,
                                               int) const {
        const int at   = first + chunk * 4;
        float* to      = residual + std::size_t(token) * columns + at;
        const float4 a = ops::load_vec<float4>(to), b = ops::load_vec<float4>(row + chunk * 4);
        float4 y = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        if (bias != nullptr) {
            const float4 c = ops::load_vec<float4>(bias + at);
            y              = make_float4(y.x + c.x, y.y + c.y, y.z + c.z, y.w + c.w);
        }
        ops::store_vec(to, y);
    }
};

// The sum, and the codes of its rms-norm. The codes do not depend on a row's norm, only their
// scales do: each block writes the scales without it and the sums of its columns' squares, and the
// last of the blocks that make a row's columns multiplies the scales by the norm.
struct Int8SumNorm {
    static constexpr int kOutputsPerValue = 1;
    float* residual;
    const float* weight; // the norm's
    float eps;
    float* squares; // [kHidden / kGroup][rows]
    unsigned* made; // the blocks of each tile of tokens that are done
    EncodeRows out;

    __device__ __forceinline__ void operator()(const float* row, int first, int token, int chunk,
                                               int lane) const {
        const int at   = first + chunk * 4;
        float* to      = residual + std::size_t(token) * out.width + at;
        const float4 a = ops::load_vec<float4>(to), b = ops::load_vec<float4>(row + chunk * 4);
        const float4 y = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        const float4 w = ops::load_vec<float4>(weight + at);
        ops::store_vec(to, y);
        float squares = y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
#pragma unroll
        for (int step = 8; step > 0; step >>= 1) {
            squares += __shfl_xor_sync(0xffffffffu, squares, step);
        }
        if ((lane & 15) == 0) {
            this->squares[std::size_t(at / kGroup) * out.rows + token] = squares;
        }
        const float value[4] = {y.x * w.x, y.y * w.y, y.z * w.z, y.w * w.w};
        out(token, at, value, lane);
    }

    template <int Blocks, int Tokens, int Threads>
    __device__ __forceinline__ void finish(float* shared, int first, int tid) const {
        static_assert(Tokens % kShortestTile == 0);
        constexpr int groups = g::kHidden / kGroup, turns = Tokens * groups / Threads;
        static_assert(groups == 16 && turns >= 1 && Tokens * groups % Threads == 0);
        unsigned& done = *reinterpret_cast<unsigned*>(shared);
        __threadfence();
        __syncthreads();
        if (tid == 0) { done = atomicAdd(made + first / Tokens, 1u); }
        __syncthreads();
        if (done != Blocks - 1) { return; }
        if (tid == 0) { made[first / Tokens] = 0; }
        // Sixteen lanes take one token, a lane one group.
        float sum[turns], scale[turns];
        const auto at = [&](int turn) {
            return std::size_t(tid % groups) * out.rows + first + turn * (Threads / groups) +
                   tid / groups;
        };
#pragma unroll
        for (int i = 0; i < turns; ++i) {
            sum[i]   = static_cast<const volatile float*>(squares)[at(i)]; // past this one's cache
            scale[i] = static_cast<const volatile float*>(out.out.scale)[at(i)];
        }
#pragma unroll
        for (int i = 0; i < turns; ++i) {
#pragma unroll
            for (int step = 8; step > 0; step >>= 1) {
                sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], step);
            }
            out.out.scale[at(i)] =
                scale[i] * __frsqrt_rn(__fmaf_rn(sum[i], 1.0f / float(g::kHidden), eps));
        }
    }
};

struct Int8Plain {
    static constexpr int kOutputsPerValue = 1;
    __nv_bfloat16* out;
    int columns;

    __device__ __forceinline__ void operator()(const float* row, int first, int token, int chunk,
                                               int) const {
        const float4 a   = ops::load_vec<float4>(row + chunk * 4);
        const float y[4] = {a.x, a.y, a.z, a.w};
        store_bf16(out + std::size_t(token) * columns + first + chunk * 4, y);
    }
};

struct Int8AttentionInput {
    static constexpr int kOutputsPerValue = 1;
    __nv_bfloat16 *query, *gate, *key, *value;

    __device__ __forceinline__ void operator()(const float* row, int first, int token, int chunk,
                                               int) const {
        constexpr int wide = g::kHeads * g::kHeadDim, narrow = g::kKvHeads * g::kHeadDim;
        const float4 a      = ops::load_vec<float4>(row + chunk * 4);
        float y[4]          = {a.x, a.y, a.z, a.w};
        const int at        = first + chunk * 4;
        const std::size_t t = token;
        if (at < wide) {
            store_bf16(query + t * wide + at, y);
        } else if (at < 2 * wide) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { y[i] = sigmoid(y[i]); }
            store_bf16(gate + t * wide + at - wide, y);
        } else if (at < 2 * wide + narrow) {
            store_bf16(key + t * narrow + at - 2 * wide, y);
        } else {
            store_bf16(value + t * narrow + at - 2 * wide - narrow, y);
        }
    }
};

// A head's 64 values are one group, whose scale the attention reads.
struct Int8VisionQkv {
    static constexpr int kOutputsPerValue = 1;
    EncodeRows out;
    const float* bias;
    const float2* rotation;

    __device__ __forceinline__ void operator()(const float* row, int first, int token, int chunk,
                                               int lane) const {
        constexpr int half = g::kVisionHeadDim / 2; // rows d and d + 32 of a head turn together
        const int at = chunk * 4, other = at ^ half, d = at & (half - 1);
        const float4 a = ops::load_vec<float4>(row + at);
        const float4 c = ops::load_vec<float4>(bias + first + at);
        float y[4]     = {a.x + c.x, a.y + c.y, a.z + c.z, a.w + c.w};
        if (first < 2 * g::kVisionDim) {
            const float4 b     = ops::load_vec<float4>(row + other);
            const float4 e     = ops::load_vec<float4>(bias + first + other);
            const float z[4]   = {b.x + e.x, b.y + e.y, b.z + e.z, b.w + e.w};
            const float2* turn = rotation + std::size_t(token) * half + d;
            const float4 r = ops::load_vec<float4>(turn), s = ops::load_vec<float4>(turn + 2);
            const float cosine[4] = {r.x, r.z, s.x, s.z}, sine[4] = {r.y, r.w, s.y, s.w};
            const bool low = at == (at & ~half);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                y[i] = y[i] * cosine[i] + (low ? -z[i] : z[i]) * sine[i];
            }
        }
        out(token, first + at, y, lane);
    }
};

struct Int8GeluTanh {
    static constexpr int kOutputsPerValue = 1;
    EncodeRows out;
    const float* bias;
    const float* balance;

    __device__ __forceinline__ void operator()(const float* row, int first, int token, int chunk,
                                               int lane) const {
        const int at   = first + chunk * 4;
        const float4 a = ops::load_vec<float4>(row + chunk * 4);
        const float4 b = ops::load_vec<float4>(bias + at), c = ops::load_vec<float4>(balance + at);
        const float y[4] = {gelu_tanh(a.x + b.x) * c.x, gelu_tanh(a.y + b.y) * c.y,
                            gelu_tanh(a.z + b.z) * c.z, gelu_tanh(a.w + b.w) * c.w};
        out(token, at, y, lane);
    }
};

// Outputs come in sixteens, eight of the gate and the same eight of the up projection.
struct Int8SwigluUp {
    static constexpr int kOutputsPerValue = 2;
    EncodeRows out;

    __device__ __forceinline__ void operator()(const float* row, int first, int token, int chunk,
                                               int lane) const {
        const int from   = (chunk >> 1) * 16 + (chunk & 1) * 4;
        const float4 a   = ops::load_vec<float4>(row + from),
                     b   = ops::load_vec<float4>(row + from + 8);
        const float y[4] = {silu(a.x) * b.x, silu(a.y) * b.y, silu(a.z) * b.z, silu(a.w) * b.w};
        out(token, first / 2 + chunk * 4, y, lane);
    }
};

// ---- attention ---------------------------------------------------------------------------------

struct Heads { // [tokens][stride], a head's D values together
    const __nv_bfloat16* data;
    int stride;
};

// What finishes an INT8 attention's rows (int8_attention.cuh).
struct Int8PlainHeads {
    Int8Rows out;
    int stride, rows;

    __device__ __forceinline__ void finish(int, int, float (&)[4]) const {}
};

struct Int8GatedHeads {
    Int8Rows out;
    int stride, rows;
    const __nv_bfloat16* gate;
    const float* balance;

    __device__ __forceinline__ void finish(int row, int at, float (&y)[4]) const {
        const uint2 bits = ops::load_vec<uint2>(gate + std::size_t(row) * stride + at);
        const float2 a = ops::bf16x2_bits_to_float2(bits.x), b = ops::bf16x2_bits_to_float2(bits.y);
        const float4 c = ops::load_vec<float4>(balance + at);
        y[0] *= a.x * c.x, y[1] *= a.y * c.y, y[2] *= b.x * c.z, y[3] *= b.y * c.w;
    }
};

struct StoreHeads {
    __nv_bfloat16* out;
    int stride;

    __device__ __forceinline__ void operator()(int row, int at, float a, float b) const {
        ops::store_vec(out + std::size_t(row) * stride + at, ops::pack_bf16x2(a, b));
    }
};

struct StoreGated {
    __nv_bfloat16* out;
    const __nv_bfloat16* gate;
    int stride;

    __device__ __forceinline__ void operator()(int row, int at, float a, float b) const {
        const std::size_t i = std::size_t(row) * stride + at;
        const float2 scale  = ops::bf16x2_bits_to_float2(ops::load_vec<std::uint32_t>(gate + i));
        ops::store_vec(out + i, ops::pack_bf16x2(a * scale.x, b * scale.y));
    }
};

template <int D, int Rows, int Threads>
__device__ __forceinline__ void stage_heads(__nv_bfloat16* dst, const Heads& heads, int column,
                                            int row0, int end, int tid) {
    constexpr int per_row = D / 8;
#pragma unroll 1
    for (int item = tid; item < Rows * per_row; item += Threads) {
        const int row = item / per_row, chunk = item - row * per_row;
        const bool live = row0 + row < end;
        const int at    = (chunk & ~7) | ((chunk & 7) ^ (row & 7)); // the rows' banks differ
        ops::cp_async_zfill<16, ops::Cache::cg>(
            &dst[row * D + at * 8],
            heads.data + std::size_t(live ? row0 + row : row0) * heads.stride + column + chunk * 8,
            live ? 16 : 0);
    }
}

// Online softmax over key tiles of Bc rows: a block holds Br queries of one head. Causal: a query
// at token t reads keys up to t, and `first` is the token of query row 0; otherwise the block
// index runs over the tiles of two spans whose rows see their own span only.
template <int D, int Queries, int KeyHeads, int Br, int Bc, bool Causal, class Store>
__global__ void __launch_bounds__(Br * 2, 2)
    attention_kernel(Heads q, Heads k, Heads v, int first, int count, int second_begin, int second,
                     Store store) {
    constexpr int Threads  = Br * 2;
    constexpr int QNt      = Bc / 8;
    constexpr int QKs      = D / 16;
    constexpr int PNt      = D / 8;
    constexpr int PKs      = Bc / 16;
    constexpr int RowBytes = D * 2;
    constexpr unsigned all = 0xffffffffu;
    const float scale      = __frsqrt_rn(float(D)) * ops::kLog2e;

    int q0, begin, end; // rows of q; keys [begin, end)
    if constexpr (Causal) {
        q0    = int(blockIdx.x) * Br;
        begin = 0;
        end   = first + min(q0 + Br, count);
    } else {
        const int tiles = (count + Br - 1) / Br;
        const int tile  = int(blockIdx.x);
        begin           = tile < tiles ? 0 : second_begin;
        end             = tile < tiles ? count : second_begin + second;
        q0              = begin + (tile < tiles ? tile : tile - tiles) * Br;
    }
    const int q_end = Causal ? count : end;
    const int head  = int(blockIdx.y);
    const int q_at  = head * D;
    const int kv_at = head / (Queries / KeyHeads) * D;
    const int tid   = int(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    extern __shared__ __align__(16) __nv_bfloat16 shared[];
    __nv_bfloat16* const q_s = shared;
    __nv_bfloat16* const k_s = q_s + Br * D;
    __nv_bfloat16* const v_s = k_s + Bc * D;

    const int gid = lane >> 2, lid = lane & 3, inner = lane & 7;
    const unsigned r = unsigned(inner) << 4;
    const unsigned q_lane =
        ops::smem_addr(q_s) + unsigned((warp * 16 + inner + ((lane >> 3) & 1) * 8) * RowBytes);
    const unsigned q_as   = unsigned(lane >> 4) << 4;
    const unsigned k_lane = ops::smem_addr(k_s) + unsigned((inner + (lane >> 4) * 8) * RowBytes);
    const unsigned k_as   = unsigned((lane >> 3) & 1) << 4;
    const unsigned v_lane =
        ops::smem_addr(v_s) + unsigned((inner + ((lane >> 3) & 1) * 8) * RowBytes);
    const unsigned v_as = unsigned(lane >> 4) << 4;
    const auto address  = [r](unsigned base, unsigned column, unsigned as) {
        return base + ((column | as) ^ r);
    };

    float acc[PNt][4] = {};
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0, l1 = 0;

    stage_heads<D, Br, Threads>(q_s, q, q_at, q0, q_end, tid);
    stage_heads<D, Bc, Threads>(k_s, k, kv_at, begin, end, tid);
    ops::cp_commit();

    const int tiles = (end - begin + Bc - 1) / Bc;
#pragma unroll 1
    for (int kb = 0; kb < tiles; ++kb) {
        const int key0 = begin + kb * Bc;
        ops::cp_wait<0>();
        __syncthreads();
        stage_heads<D, Bc, Threads>(v_s, v, kv_at, key0, end, tid);
        ops::cp_commit();

        float score[QNt][4] = {};
        unsigned a[2][4], b[2][QNt][2];
        const auto load = [&](int step, unsigned (&af)[4], unsigned (&bf)[QNt][2]) {
            const unsigned column = unsigned(step) << 5;
            ops::ldmatrix_x4(af[0], af[1], af[2], af[3], address(q_lane, column, q_as));
#pragma unroll
            for (int n = 0; n < QNt; n += 2) {
                ops::ldmatrix_x4(bf[n][0], bf[n][1], bf[n + 1][0], bf[n + 1][1],
                                 address(k_lane + unsigned(n * 8 * RowBytes), column, k_as));
            }
        };
        load(0, a[0], b[0]);
#pragma unroll
        for (int step = 0; step < QKs; ++step) {
            const int now = step & 1;
            if (step + 1 < QKs) { load(step + 1, a[now ^ 1], b[now ^ 1]); }
#pragma unroll
            for (int n = 0; n < QNt; ++n) {
                ops::mma_bf16(score[n][0], score[n][1], score[n][2], score[n][3], a[now][0],
                              a[now][1], a[now][2], a[now][3], b[now][n][0], b[now][n][1]);
            }
        }

        const int row0 = warp * 16 + gid, row1 = row0 + 8;
        // Causal rows see keys up to their own token; every row sees keys before `end` only.
        const int last0 = Causal ? min(first + q0 + row0 + 1, end) : end;
        const int last1 = Causal ? min(first + q0 + row1 + 1, end) : end;
        float high0 = -CUDART_INF_F, high1 = -CUDART_INF_F;
        if (key0 + Bc > (Causal ? first + q0 : end)) {
#pragma unroll
            for (int n = 0; n < QNt; ++n) {
                const int key = key0 + n * 8 + 2 * lid;
                if (key >= last0) { score[n][0] = -CUDART_INF_F; }
                if (key + 1 >= last0) { score[n][1] = -CUDART_INF_F; }
                if (key >= last1) { score[n][2] = -CUDART_INF_F; }
                if (key + 1 >= last1) { score[n][3] = -CUDART_INF_F; }
            }
        }
#pragma unroll
        for (int n = 0; n < QNt; ++n) {
            high0 = fmaxf(high0, fmaxf(score[n][0], score[n][1]));
            high1 = fmaxf(high1, fmaxf(score[n][2], score[n][3]));
        }
        high0 = warp_max<4>(high0, all);
        high1 = warp_max<4>(high1, all);
        // A row whose keys have all been read keeps its maximum.
        const float next0 = fmaxf(m0, high0), next1 = fmaxf(m1, high1);
        const float top0 = next0 * scale, top1 = next1 * scale;
        const float keep0 = ops::softmax_history_rescale(m0, scale, top0);
        const float keep1 = ops::softmax_history_rescale(m1, scale, top1);
        m0                = next0;
        m1                = next1;

        float sum0 = 0, sum1 = 0;
        unsigned p[PKs][4];
#pragma unroll
        for (int n = 0; n < QNt; ++n) {
            const auto weight = [scale](float s, float top) {
                return s > -CUDART_INF_F ? ops::exp2_approx(__fmaf_rn(s, scale, -top)) : 0.0f;
            };
            const float p00 = weight(score[n][0], top0), p01 = weight(score[n][1], top0);
            const float p10 = weight(score[n][2], top1), p11 = weight(score[n][3], top1);
            sum0 += p00 + p01;
            sum1 += p10 + p11;
            p[n >> 1][(n & 1) * 2]     = ops::pack_attention_p(p00, p01);
            p[n >> 1][(n & 1) * 2 + 1] = ops::pack_attention_p(p10, p11);
        }
        l0 = __fmaf_rn(l0, keep0, sum0);
        l1 = __fmaf_rn(l1, keep1, sum1);
#pragma unroll
        for (int n = 0; n < PNt; ++n) {
            acc[n][0] *= keep0;
            acc[n][1] *= keep0;
            acc[n][2] *= keep1;
            acc[n][3] *= keep1;
        }

        ops::cp_wait<0>();
        __syncthreads();
        if (kb + 1 < tiles) {
            stage_heads<D, Bc, Threads>(k_s, k, kv_at, key0 + Bc, end, tid);
            ops::cp_commit();
        }
        constexpr int loads = PKs * (PNt / 2);
        unsigned f[2][4];
        const auto load_v = [&](int i, unsigned (&vf)[4]) {
            ops::ldmatrix_x4_t(vf[0], vf[1], vf[2], vf[3],
                               address(v_lane + unsigned(i / (PNt / 2) * 16 * RowBytes),
                                       unsigned(i % (PNt / 2)) << 5, v_as));
        };
        load_v(0, f[0]);
#pragma unroll
        for (int i = 0; i < loads; ++i) {
            const int now = i & 1, step = i / (PNt / 2), n = i % (PNt / 2) * 2;
            if (i + 1 < loads) { load_v(i + 1, f[now ^ 1]); }
            ops::attention_pv_mma(acc[n][0], acc[n][1], acc[n][2], acc[n][3], p[step][0],
                                  p[step][1], p[step][2], p[step][3], f[now][0], f[now][1]);
            ops::attention_pv_mma(acc[n + 1][0], acc[n + 1][1], acc[n + 1][2], acc[n + 1][3],
                                  p[step][0], p[step][1], p[step][2], p[step][3], f[now][2],
                                  f[now][3]);
        }
    }

    const float inverse0 = __frcp_rn(warp_sum<4>(l0, all));
    const float inverse1 = __frcp_rn(warp_sum<4>(l1, all));
    const int row0 = q0 + warp * 16 + gid, row1 = row0 + 8;
#pragma unroll
    for (int n = 0; n < PNt; ++n) {
        const int at = q_at + n * 8 + 2 * lid;
        if (row0 < q_end) { store(row0, at, acc[n][0] * inverse0, acc[n][1] * inverse0); }
        if (row1 < q_end) { store(row1, at, acc[n][2] * inverse1, acc[n][3] * inverse1); }
    }
}

// ---- rows --------------------------------------------------------------------------------------

constexpr int kRowWarps = 4; // a block's warps, each with one row

__device__ __forceinline__ bool row_of_warp(int count, int& row) {
    row = int(blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    return row < count;
}

// Where a norm's values go, four at a time.
struct StoreFp32Rows {
    float* out;
    int width;

    __device__ __forceinline__ void operator()(int row, int at, const float (&y)[4], int) const {
        ops::store_vec(out + std::size_t(row) * width + at, make_float4(y[0], y[1], y[2], y[3]));
    }
};

struct StoreBf16Rows {
    __nv_bfloat16* out;
    int width;

    __device__ __forceinline__ void operator()(int row, int at, const float (&y)[4], int) const {
        store_bf16(out + std::size_t(row) * width + at, y);
    }
};

// A warp takes one row: each thread Width / 32 values in groups of four.
template <int Width, bool Centred, bool Affine, class Out>
__global__ void __launch_bounds__(kRowWarps * 32)
    row_norm_kernel(const float* __restrict__ x, const int* __restrict__ rows,
                    const float* __restrict__ weight, const float* __restrict__ bias, float eps,
                    Out out, int count) {
    constexpr int groups = Width / 128;
    static_assert(Width % 128 == 0);
    int row;
    if (!row_of_warp(count, row)) { return; }
    const int lane  = threadIdx.x & 31;
    const float* in = x + std::size_t(rows ? rows[row] : row) * Width;
    float4 value[groups];
    float sum = 0;
#pragma unroll
    for (int i = 0; i < groups; ++i) {
        value[i] = ops::load_vec<float4>(in + (i * 32 + lane) * 4);
        if constexpr (Centred) { sum += (value[i].x + value[i].y) + (value[i].z + value[i].w); }
    }
    const float mean = Centred ? warp_sum(sum) / float(Width) : 0.0f;
    float squares    = 0;
#pragma unroll
    for (int i = 0; i < groups; ++i) {
        value[i].x -= mean;
        value[i].y -= mean;
        value[i].z -= mean;
        value[i].w -= mean;
        squares += value[i].x * value[i].x + value[i].y * value[i].y + value[i].z * value[i].z +
                   value[i].w * value[i].w;
    }
    const float factor = __frsqrt_rn(warp_sum(squares) / float(Width) + eps);
#pragma unroll
    for (int i = 0; i < groups; ++i) {
        const int at = (i * 32 + lane) * 4;
        float y[4]   = {value[i].x * factor, value[i].y * factor, value[i].z * factor,
                        value[i].w * factor};
        if constexpr (Affine) {
            const float4 w = ops::load_vec<float4>(weight + at);
            y[0] *= w.x, y[1] *= w.y, y[2] *= w.z, y[3] *= w.w;
            if constexpr (Centred) {
                const float4 b = ops::load_vec<float4>(bias + at);
                y[0] += b.x, y[1] += b.y, y[2] += b.z, y[3] += b.w;
            }
        }
        out(row, at, y, lane);
    }
}

template <int Width, bool Centred, bool Affine, class Out>
void row_norm(const float* x, const int* rows, const float* weight, const float* bias, float eps,
              const Out& out, int count, cudaStream_t stream) {
    if (count <= 0) { return; }
    row_norm_kernel<Width, Centred, Affine, Out>
        <<<blocks_for(count, kRowWarps), kRowWarps * 32, 0, stream>>>(x, rows, weight, bias, eps,
                                                                      out, count);
    check_launch("norm");
}

__global__ void mix_positions_kernel(const float* __restrict__ table,
                                     const PositionMix* __restrict__ mix, float* __restrict__ out) {
    const PositionMix m = mix[blockIdx.x];
    for (int d = threadIdx.x; d < g::kVisionDim; d += blockDim.x) {
        float sum = 0;
        for (int i = 0; i < 4; ++i) {
            sum += m.weight[i] * table[std::size_t(m.row[i]) * g::kVisionDim + d];
        }
        out[std::size_t(blockIdx.x) * g::kVisionDim + d] = sum;
    }
}

constexpr int kEmbedThreads = 256;

__global__ void embed_tokens_kernel(const std::uint32_t* __restrict__ plan, EmbedInputs in,
                                    float* __restrict__ residual) {
    const std::uint32_t entry = plan[blockIdx.x];
    const auto source         = static_cast<EmbedSource>(entry >> 28);
    const std::size_t row     = entry & 0xfffffffu;
    const int at              = threadIdx.x * 4;
    float4 value              = make_float4(0, 0, 0, 0);
    const auto rows           = [&](const float* table) {
        return ops::load_vec<float4>(table + row * g::kHidden + at);
    };
    switch (source) {
    case EmbedSource::Text: {
        const uint2 bits = ops::load_vec<uint2>(in.text + row * g::kHidden + at);
        const float2 a = ops::bf16x2_bits_to_float2(bits.x), b = ops::bf16x2_bits_to_float2(bits.y);
        value = make_float4(a.x, a.y, b.x, b.y);
        break;
    }
    case EmbedSource::Screen:
        value = rows(in.screen);
        break;
    case EmbedSource::Fovea:
        value = rows(in.fovea);
        break;
    case EmbedSource::Head:
        value = rows(in.head_tokens);
        break;
    case EmbedSource::State: {
        float out[4];
        for (int i = 0; i < 4; ++i) {
            out[i] = in.state_bias[at + i];
            for (int j = 0; j < g::kStateDim; ++j) {
                out[i] += in.state_weight[(at + i) * g::kStateDim + j] *
                          in.states[row * g::kStateDim + j];
            }
        }
        value = make_float4(out[0], out[1], out[2], out[3]);
        break;
    }
    case EmbedSource::Zero:
        break;
    }
    ops::store_vec(residual + std::size_t(blockIdx.x) * g::kHidden + at, value);
}

__global__ void rotary_table_kernel(const int3* __restrict__ positions, RotaryAxes axes,
                                    float2* __restrict__ rotation, int count) {
    constexpr int pairs = g::kRotaryDim / 2;
    const int token     = int(blockIdx.x * blockDim.x + threadIdx.x) / pairs;
    const int i         = threadIdx.x % pairs;
    if (token >= count) { return; }
    const int3 p                = positions[token];
    const int at                = axes.axis[i] == 0 ? p.x : axes.axis[i] == 1 ? p.y : p.z;
    const float angle           = float(at) * axes.frequency[i];
    rotation[token * pairs + i] = make_float2(cosf(angle), sinf(angle));
}

// A thread takes eight channels of eight tokens, all its rows in flight at once: a loop over the
// tokens would wait for memory once a row.
constexpr int kConvRows = 8, kConvThreads = 256;

__global__ void __launch_bounds__(kConvThreads)
    gdn_convolution_kernel(const __nv_bfloat16* __restrict__ mixed,
                           const __nv_bfloat16* __restrict__ before,
                           const __nv_bfloat16* __restrict__ taps, __nv_bfloat16* __restrict__ q,
                           __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v) {
    constexpr int width = 3 * g::kGdnInner, stride = kGdnWidth, before_rows = 3;
    static_assert(g::kGdnInner == kConvThreads * 8 && kTile % kConvRows == 0);
    const int column         = threadIdx.x * 8;
    const int channel        = int(blockIdx.x) * g::kGdnInner + column;
    const int begin          = int(blockIdx.y) * kConvRows;
    __nv_bfloat16* const out = (blockIdx.x == 0   ? q
                                : blockIdx.x == 1 ? k
                                                  : v) +
                               std::size_t(begin) * g::kGdnInner + column;

    uint4 tap[4], row[before_rows + kConvRows];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        tap[i] = ops::load_vec<uint4>(taps + std::size_t(i) * width + channel);
    }
    const __nv_bfloat16* const at = mixed + std::size_t(begin) * stride + channel;
#pragma unroll
    for (int i = 0; i < before_rows; ++i) {
        if (begin > 0) {
            row[i] = ops::load_vec<uint4>(at - (before_rows - i) * stride);
        } else if (before != nullptr) {
            row[i] = ops::load_vec<uint4>(before + i * stride + channel);
        } else {
            row[i] = make_uint4(0, 0, 0, 0);
        }
    }
#pragma unroll
    for (int i = 0; i < kConvRows; ++i) {
        row[before_rows + i] = ops::load_vec<uint4>(at + i * stride);
    }
    const auto pair = [](const uint4& x, int i) {
        return ops::bf16x2_bits_to_float2(i == 0 ? x.x : i == 1 ? x.y : i == 2 ? x.z : x.w);
    };
#pragma unroll
    for (int token = 0; token < kConvRows; ++token) {
        unsigned y[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 sum = make_float2(0, 0);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 t = pair(tap[i], p), x = pair(row[token + i], p);
                sum.x = __fmaf_rn(t.x, x.x, sum.x);
                sum.y = __fmaf_rn(t.y, x.y, sum.y);
            }
            y[p] = ops::pack_bf16x2(silu(sum.x), silu(sum.y));
        }
        ops::store_vec(out + token * g::kGdnInner, make_uint4(y[0], y[1], y[2], y[3]));
    }
}

__device__ __forceinline__ float decay_gate(float x, float a_log, float dt_bias) {
    return -expf(a_log) * ops::softplus(x + dt_bias);
}

// A thread takes one head of one token.
__global__ void gdn_gates_kernel(const __nv_bfloat16* __restrict__ mixed,
                                 const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                 float* __restrict__ g_out, float* __restrict__ beta, int count) {
    constexpr int heads = g::kGdnHeads;
    const int i = blockIdx.x * blockDim.x + threadIdx.x, token = i / heads, head = i % heads;
    if (token >= count) { return; }
    const __nv_bfloat16* in = mixed + std::size_t(token) * kGdnWidth + 4 * g::kGdnInner + head;
    g_out[i]                = decay_gate(float(in[0]), a_log[head], dt_bias[head]);
    beta[i]                 = sigmoid(float(in[heads]));
}

// The gates' own product: `weight` holds their 32 rows, which a block stages at once. Sixteen lanes
// take one token, a lane one group of its inputs, whose dot products with every row the lanes then
// add up.
constexpr int kGateTokens = 8, kGateRows = 2 * g::kGdnHeads;

__global__ void __launch_bounds__(kGateTokens * 16)
    int8_gates_kernel(Int8Rows x, Int8Matrix weight, const float* __restrict__ a_log,
                      const float* __restrict__ dt_bias, float* __restrict__ g_out,
                      float* __restrict__ beta, int rows) {
    constexpr int heads = g::kGdnHeads, groups = g::kHidden / kGroup, words = kGroup / 16;
    constexpr int threads = kGateTokens * 16, vectors = kGateRows * g::kHidden / 16;
    static_assert(kGateRows == 32 && groups == 16 && kGateTokens % 2 == 0);
    __shared__ uint4 rows_s[vectors];
    const int tid = threadIdx.x, token = blockIdx.x * kGateTokens + (tid >> 4), group = tid & 15;
    const bool fine = token >= x.fine_from;
#pragma unroll 4
    for (int i = tid; i < vectors; i += threads) {
        ops::cp_async<16, ops::Cache::ca>(rows_s + i, weight.code + i * 16);
    }
    ops::cp_commit();
    uint4 code[words], rest[words];
#pragma unroll
    for (int i = 0; i < words; ++i) {
        const int at = group * kGroup + i * 16;
        code[i]      = ops::load_vec<uint4>(x.code + std::size_t(token) * g::kHidden + at);
        rest[i] =
            fine ? ops::load_vec<uint4>(x.fine + std::size_t(token - x.fine_from) * g::kHidden + at)
                 : make_uint4(0, 0, 0, 0);
    }
    const float scale = x.scale[std::size_t(group) * rows + token];
    ops::cp_wait<0>();
    __syncthreads();
    const auto dot = [](const uint4& a, const uint4& b, int sum) {
        sum = ops::pre_sm80::dp4a_s8(int(a.x), int(b.x), sum);
        sum = ops::pre_sm80::dp4a_s8(int(a.y), int(b.y), sum);
        sum = ops::pre_sm80::dp4a_s8(int(a.z), int(b.z), sum);
        return ops::pre_sm80::dp4a_s8(int(a.w), int(b.w), sum);
    };
    float sum[kGateRows];
#pragma unroll
    for (int row = 0; row < kGateRows; ++row) {
        int whole = 0, small = 0;
#pragma unroll
        for (int i = 0; i < words; ++i) {
            const uint4 w = rows_s[(row * groups + group) * words + i];
            whole         = dot(code[i], w, whole);
            small         = dot(rest[i], w, small);
        }
        sum[row] = __fmaf_rn(float(small), 1.0f / float(kFineSteps), float(whole)) * scale *
                   __half2float(weight.scale[row * groups + group]);
    }
    // Each exchange halves the rows a lane adds up; lane `group` ends with 2 group and 2 group + 1.
#pragma unroll
    for (int step = 8; step > 0; step >>= 1) {
        const bool upper = (group & step) != 0;
#pragma unroll
        for (int i = 0; i < 2 * step; ++i) {
            const float low = sum[i], high = sum[i + 2 * step];
            sum[i] = (upper ? high : low) + __shfl_xor_sync(0xffffffffu, upper ? low : high, step);
        }
    }
    const int head      = 2 * group % heads;
    const std::size_t i = std::size_t(token) * heads + head;
    if (group < 8) {
        g_out[i]     = decay_gate(sum[0], a_log[head], dt_bias[head]);
        g_out[i + 1] = decay_gate(sum[1], a_log[head + 1], dt_bias[head + 1]);
    } else {
        beta[i]     = sigmoid(sum[0]);
        beta[i + 1] = sigmoid(sum[1]);
    }
}

// A warp takes one head of one token, a thread four values.
template <class Out>
__global__ void __launch_bounds__(kRowWarps * 32)
    gdn_output_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ mixed,
                      const float* __restrict__ weight, float eps,
                      const float* __restrict__ balance, Out out) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * kRowWarps + (threadIdx.x >> 5);
    const std::size_t at   = std::size_t(row) * g::kGdnDim + lane * 4;
    const __nv_bfloat16* z = mixed + std::size_t(row / g::kGdnHeads) * kGdnWidth +
                             3 * g::kGdnInner + row % g::kGdnHeads * g::kGdnDim + lane * 4;
    const uint2 bits = ops::load_vec<uint2>(x + at), gate = ops::load_vec<uint2>(z);
    const float2 a = ops::bf16x2_bits_to_float2(bits.x), b = ops::bf16x2_bits_to_float2(bits.y);
    const auto gated = [](std::uint32_t bits) {
        const float2 value = ops::bf16x2_bits_to_float2(bits);
        return make_float2(silu(value.x), silu(value.y));
    };
    const float2 c = gated(gate.x), d = gated(gate.y);
    const float4 w     = ops::load_vec<float4>(weight + lane * 4);
    const float factor = __frsqrt_rn(
        warp_sum(a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y) / float(g::kGdnDim) + eps);
    float y[4]      = {a.x * factor * w.x * c.x, a.y * factor * w.y * c.y, b.x * factor * w.z * d.x,
                       b.y * factor * w.w * d.y};
    const int token = row / g::kGdnHeads, column = row % g::kGdnHeads * g::kGdnDim + lane * 4;
    if (balance != nullptr) {
        const float4 e = ops::load_vec<float4>(balance + column);
        y[0] *= e.x, y[1] *= e.y, y[2] *= e.z, y[3] *= e.w;
    }
    out(token, column, y, lane);
}

// A warp holds one head of 256 values, a thread eight: their rms-norm times `weight`, the first 64
// turned in pairs (i, i + 32), which lie in lanes four apart.
__device__ __forceinline__ void turn_head(float (&value)[8], const float* weight, float eps,
                                          const float2* rotation, int lane) {
    float squares = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { squares += value[i] * value[i]; }
    const float factor = __frsqrt_rn(warp_sum(squares) / float(g::kHeadDim) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) { value[i] *= factor * weight[lane * 8 + i]; }
    const bool turned = lane < 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float other = __shfl_xor_sync(0xffffffffu, value[i], 4);
        if (turned) {
            const float2 r = rotation[(lane & 3) * 8 + i];
            // first half: x cos - y sin; second half: y cos + x sin
            value[i] = value[i] * r.x + (lane < 4 ? -other : other) * r.y;
        }
    }
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* at, float (&value)[8]) {
    const uint4 bits   = ops::load_vec<uint4>(at);
    const float2 in[4] = {ops::bf16x2_bits_to_float2(bits.x), ops::bf16x2_bits_to_float2(bits.y),
                          ops::bf16x2_bits_to_float2(bits.z), ops::bf16x2_bits_to_float2(bits.w)};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        value[2 * i]     = in[i].x;
        value[2 * i + 1] = in[i].y;
    }
}

constexpr int kRotateWarps = g::kHeads + g::kKvHeads;

__global__ void __launch_bounds__(kRotateWarps * 32)
    attention_rotate_kernel(__nv_bfloat16* __restrict__ query, __nv_bfloat16* __restrict__ key,
                            const float* __restrict__ query_norm,
                            const float* __restrict__ key_norm, float eps,
                            const float2* __restrict__ rotation) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const std::size_t token = blockIdx.x;
    const bool is_query     = warp < g::kHeads;
    __nv_bfloat16* const at =
        (is_query ? query + (token * g::kHeads + warp) * g::kHeadDim
                  : key + (token * g::kKvHeads + warp - g::kHeads) * g::kHeadDim) +
        lane * 8;
    float value[8];
    load_bf16x8(at, value);
    turn_head(value, is_query ? query_norm : key_norm, eps, rotation + token * (g::kRotaryDim / 2),
              lane);
    ops::store_vec(
        at, make_uint4(ops::pack_bf16x2(value[0], value[1]), ops::pack_bf16x2(value[2], value[3]),
                       ops::pack_bf16x2(value[4], value[5]), ops::pack_bf16x2(value[6], value[7])));
}

// The same with INT8 results, the values' heads among them, each head one scale.
constexpr int kEncodeWarps = g::kHeads + 2 * g::kKvHeads;

__global__ void __launch_bounds__(kEncodeWarps * 32) attention_encode_kernel(
    const __nv_bfloat16* __restrict__ query, const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value, const float* __restrict__ query_norm,
    const float* __restrict__ key_norm, float eps, const float2* __restrict__ rotation,
    CodedHeads coded_query, CodedHeads coded_key, CodedHeads coded_value) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const std::size_t token       = blockIdx.x;
    const int kind                = warp < g::kHeads ? 0 : warp < g::kHeads + g::kKvHeads ? 1 : 2;
    const int head                = kind == 0 ? warp : (warp - g::kHeads) % g::kKvHeads;
    const __nv_bfloat16* const in = kind == 0 ? query : kind == 1 ? key : value;
    const CodedHeads out          = kind == 0 ? coded_query : kind == 1 ? coded_key : coded_value;
    const std::size_t at =
        (token * (kind == 0 ? g::kHeads : g::kKvHeads) + head) * g::kHeadDim + lane * 8;
    float x[8];
    load_bf16x8(in + at, x);
    if (kind != 2) {
        turn_head(x, kind == 0 ? query_norm : key_norm, eps, rotation + token * (g::kRotaryDim / 2),
                  lane);
    }
    float peak = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { peak = fmaxf(peak, fabsf(x[i])); }
    peak               = warp_max(peak);
    const float steps  = peak > 0 ? 127.0f / peak : 0.0f;
    const float low[4] = {x[0], x[1], x[2], x[3]}, high[4] = {x[4], x[5], x[6], x[7]};
    ops::store_vec(out.code + at, make_uint2(to_codes(low, steps), to_codes(high, steps)));
    if (lane == 0) { out.scale[std::size_t(head) * out.rows + token] = peak * (1.0f / 127.0f); }
}

// ---- heads -------------------------------------------------------------------------------------

__global__ void finish_keys_kernel(float* __restrict__ key, const float2* __restrict__ positions,
                                   const float* __restrict__ position_weight,
                                   const float* __restrict__ bias) {
    const int m  = threadIdx.x;
    float& value = key[std::size_t(blockIdx.x) * g::kPointerDim + m];
    if (positions != nullptr) {
        const float2 p = positions[blockIdx.x];
        value += position_weight[2 * m] * p.x + position_weight[2 * m + 1] * p.y;
    }
    value += bias[m];
}

__global__ void project_vector_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                      const float* __restrict__ bias, float* __restrict__ out,
                                      int inputs) {
    const int row = blockIdx.x;
    float sum     = 0;
    for (int i = threadIdx.x; i < inputs; i += 32) {
        sum += weight[std::size_t(row) * inputs + i] * x[i];
    }
    sum = warp_sum(sum);
    if (threadIdx.x == 0) { out[row] = sum + bias[row]; }
}

// A warp takes one key, a thread eight of its values.
__global__ void __launch_bounds__(kRowWarps * 32)
    pointer_scores_kernel(const float* __restrict__ pointer_query,
                          const float* __restrict__ prompt_queries, int prompts,
                          const float* __restrict__ keys, float* __restrict__ scores, int count) {
    int token;
    if (!row_of_warp(count, token)) { return; }
    const int at     = (threadIdx.x & 31) * 8;
    const float* row = keys + std::size_t(token) * g::kPointerDim + at;
    const float4 a = ops::load_vec<float4>(row), b = ops::load_vec<float4>(row + 4);
    float top = -CUDART_INF_F, sum = 0;
#pragma unroll 1
    for (int i = -1; i < prompts; ++i) {
        const float* query =
            (i < 0 ? pointer_query : prompt_queries + std::size_t(i) * g::kPointerDim) + at;
        const float4 c = ops::load_vec<float4>(query), d = ops::load_vec<float4>(query + 4);
        const float score = warp_sum(a.x * c.x + a.y * c.y + a.z * c.z + a.w * c.w + b.x * d.x +
                                     b.y * d.y + b.z * d.z + b.w * d.w) *
                            0.0625f;
        const float next = fmaxf(top, score);
        sum              = sum * expf(top - next) + expf(score - next);
        top              = next;
    }
    if ((threadIdx.x & 31) == 0) { scores[token] = top + logf(sum); }
}

} // namespace

// ---- launches ----------------------------------------------------------------------------------

void inverse_dct(const JpegImage& image, const std::uint32_t* blocks,
                 const std::uint32_t* coefficients, int block_count, std::uint8_t* samples,
                 cudaStream_t stream) {
    inverse_dct_kernel<<<blocks_for(block_count, kDctBlocks), kDctThreads, 0, stream>>>(
        image, blocks, coefficients, block_count, samples);
    check_launch("inverse DCT");
}

void samples_to_rgb(const JpegImage& image, const std::uint8_t* samples, uchar4* rgb,
                    cudaStream_t stream) {
    samples_to_rgb_kernel<<<blocks_for(image.width * image.height, 1024), 256, 0, stream>>>(
        image, samples, rgb);
    check_launch("colour conversion");
}

void resize(const uchar4* rgb, int image_w, int image_h, int x0, int y0,
            const ResizeTable& horizontal, const ResizeTable& vertical, uchar4* scratch,
            uchar4* out, cudaStream_t stream) {
    resize_rows_kernel<<<blocks_for(horizontal.outputs * vertical.inputs, 1024), 256, 0, stream>>>(
        rgb, image_w, image_h, x0, y0, horizontal, vertical.inputs, scratch);
    resize_columns_kernel<<<blocks_for(horizontal.outputs * vertical.outputs, 1024), 256, 0,
                            stream>>>(scratch, horizontal.outputs, vertical, out);
    check_launch("resize");
}

void patchify(const uchar4* earlier, const uchar4* newest, int rows, int cols,
              const __nv_bfloat16* values, __nv_bfloat16* patches, cudaStream_t stream) {
    patchify_kernel<<<rows * cols, 256, 0, stream>>>(earlier, newest, cols, values, patches);
    check_launch("patches");
}

void mix_positions(const float* table, const PositionMix* mix, int patches, float* out,
                   cudaStream_t stream) {
    mix_positions_kernel<<<patches, 256, 0, stream>>>(table, mix, out);
    check_launch("position table");
}

void embed_patches(const __nv_bfloat16* patches, const __nv_bfloat16* weight, const float* bias,
                   const float* positions, float* residual, int count, cudaStream_t stream) {
    product<g::kVisionDim, g::kPatchValues>(
        patches, weight, Each<PatchResidual>{{residual, bias, positions}}, count, stream);
}

// Calls `launch` with the store of a row's values in `out`'s kind.
template <class F>
void with_rows(const Rows& out, int width, int count, F&& launch) {
    if (out.bf16 != nullptr) {
        launch(StoreBf16Rows{out.bf16, width});
    } else {
        launch(EncodeRows{out.int8, width, tiled(count)});
    }
}

void vision_norm(const float* residual, const float* weight, const float* bias, const Rows& out,
                 int count, cudaStream_t stream) {
    with_rows(out, g::kVisionDim, count, [&](const auto& store) {
        row_norm<g::kVisionDim, true, true>(residual, nullptr, weight, bias, 1e-6f, store, count,
                                            stream);
    });
}

void vision_qkv(const Rows& x, const Matrix& weight, const float* bias, const float2* rotation,
                const Rows& qkv, int count, cudaStream_t stream) {
    constexpr int outputs = 3 * g::kVisionDim;
    if (weight.bf16 == nullptr) {
        int8_product<outputs, g::kVisionDim, false>(
            x.int8, weight.int8, Int8VisionQkv{{qkv.int8, outputs, tiled(count)}, bias, rotation},
            count, stream);
        check_launch("vision input");
        return;
    }
    product<outputs, g::kVisionDim, VisionQkv, g::kVisionHeadDim>(
        x.bf16, weight.bf16, VisionQkv{qkv.bf16, bias, rotation}, count, stream);
}

void vision_attention(const Rows& qkv, int first, int second_begin, int second, const Rows& out,
                      int count, cudaStream_t stream) {
    constexpr int d = g::kVisionHeadDim, heads = g::kVisionHeads, dim = g::kVisionDim;
    constexpr int br = 64;
    const dim3 grid(blocks_for(first, br) + blocks_for(second, br), heads);
    if (qkv.bf16 == nullptr) {
        constexpr int bc = 64;
        const int rows   = tiled(count);
        const auto part  = [&](int i) {
            return Int8Heads{qkv.int8.code + i * dim,
                             qkv.int8.scale + std::size_t(i) * heads * rows, 3 * dim, rows};
        };
        int8_attention_kernel<d, heads, heads, br, bc, 4, false, 0, Int8PlainHeads>
            <<<grid, br * 2, (br + 2 * bc) * d, stream>>>(
                part(0), part(1), part(2), 0, first, second_begin, second,
                Int8PlainHeads{out.int8, dim, rows}, Int8Parts{});
    } else {
        constexpr int bc = 128;
        attention_kernel<d, heads, heads, br, bc, false, StoreHeads>
            <<<grid, br * 2, (br + 2 * bc) * d * 2, stream>>>(
                Heads{qkv.bf16, 3 * dim}, Heads{qkv.bf16 + dim, 3 * dim},
                Heads{qkv.bf16 + 2 * dim, 3 * dim}, 0, first, second_begin, second,
                StoreHeads{out.bf16, dim});
    }
    check_launch("vision attention");
}

void vision_mlp_up(const Rows& x, const Matrix& weight, const float* bias, const float* balance,
                   const Rows& out, int count, cudaStream_t stream) {
    if (weight.bf16 == nullptr) {
        int8_product<g::kVisionWidth, g::kVisionDim, false>(
            x.int8, weight.int8,
            Int8GeluTanh{{out.int8, g::kVisionWidth, tiled(count)}, bias, balance}, count, stream);
        check_launch("vision MLP input");
        return;
    }
    product<g::kVisionWidth, g::kVisionDim>(
        x.bf16, weight.bf16, Each<GeluTanh>{{out.bf16, bias, g::kVisionWidth}}, count, stream);
}

void merger_up(const __nv_bfloat16* x, const __nv_bfloat16* weight, const float* bias,
               __nv_bfloat16* out, int count, cudaStream_t stream) {
    product<g::kMerged, g::kMerged>(x, weight, Each<GeluErf>{{out, bias, g::kMerged}}, count,
                                    stream);
}

void merger_down(const __nv_bfloat16* x, const __nv_bfloat16* weight, const float* bias, float* out,
                 int count, cudaStream_t stream) {
    product<g::kHidden, g::kMerged>(x, weight, Each<PlainBias>{{out, bias, g::kHidden}}, count,
                                    stream);
}

void embed_tokens(const std::uint32_t* plan, const EmbedInputs& inputs, float* residual, int count,
                  cudaStream_t stream) {
    embed_tokens_kernel<<<count, kEmbedThreads, 0, stream>>>(plan, inputs, residual);
    check_launch("token embedding");
}

void rotary_table(const int3* positions, const RotaryAxes& axes, float2* rotation, int count,
                  cudaStream_t stream) {
    rotary_table_kernel<<<blocks_for(count, 4), 4 * g::kRotaryDim / 2, 0, stream>>>(
        positions, axes, rotation, count);
    check_launch("rotary table");
}

void text_norm(const float* residual, const float* weight, float eps, const Rows& out, int count,
               cudaStream_t stream) {
    with_rows(out, g::kHidden, count, [&](const auto& store) {
        row_norm<g::kHidden, false, true>(residual, nullptr, weight, nullptr, eps, store, count,
                                          stream);
    });
}

void final_norm(const float* residual, const float* weight, float eps, float* out, int count,
                cudaStream_t stream) {
    row_norm<g::kHidden, false, true>(residual, nullptr, weight, nullptr, eps,
                                      StoreFp32Rows{out, g::kHidden}, count, stream);
}

void swiglu_up(const Rows& x, const Matrix& weight, const Rows& out, int count,
               cudaStream_t stream) {
    if (weight.bf16 == nullptr) {
        int8_product<2 * g::kWidth, g::kHidden, false>(
            x.int8, weight.int8, Int8SwigluUp{{out.int8, g::kWidth, tiled(count)}}, count, stream);
        check_launch("MLP input");
        return;
    }
    product<2 * g::kWidth, g::kHidden>(x.bf16, weight.bf16, SwigluUp{out.bf16}, count, stream);
}

void add_product(const Rows& x, const Matrix& weight, const float* bias, float* residual,
                 int outputs, int inputs, int count, cudaStream_t stream) {
    const auto run = [&]<int M, int K, bool Biased>() {
        if (outputs != M || inputs != K || (bias != nullptr) != Biased) { return false; }
        if (weight.bf16 == nullptr) {
            int8_product<M, K, K == g::kGdnInner>(x.int8, weight.int8, Int8Sum{residual, bias, M},
                                                  count, stream);
            check_launch("residual product");
        } else if constexpr (Biased) {
            product<M, K>(x.bf16, weight.bf16, Each<AddResidualBias>{{residual, bias, M}}, count,
                          stream);
        } else {
            product<M, K>(x.bf16, weight.bf16, Each<AddResidual>{{residual, M}}, count, stream);
        }
        return true;
    };
    static_assert(g::kGdnInner == g::kHeads * g::kHeadDim);
    if (!run.operator()<g::kHidden, g::kGdnInner, false>() &&
        !run.operator()<g::kHidden, g::kWidth, false>() &&
        !run.operator()<g::kVisionDim, g::kVisionDim, true>() &&
        !run.operator()<g::kVisionDim, g::kVisionWidth, true>()) {
        throw std::invalid_argument("dexter: no product of this shape");
    }
}

void add_product_norm(const Rows& x, const Matrix& weight, float* residual, int inputs,
                      const float* norm, float eps, float* squares, unsigned* made, const Rows& out,
                      int count, cudaStream_t stream) {
    const Int8SumNorm output{residual, norm, eps,
                             squares,  made, {out.int8, g::kHidden, tiled(count)}};
    if (inputs == g::kGdnInner) {
        int8_product<g::kHidden, g::kGdnInner, true>(x.int8, weight.int8, output, count, stream);
    } else if (inputs == g::kWidth) {
        int8_product<g::kHidden, g::kWidth, false>(x.int8, weight.int8, output, count, stream);
    } else {
        throw std::invalid_argument("dexter: no product of this shape");
    }
    check_launch("residual product and norm");
}

void gdn_input(const Rows& x, const Matrix& weight, __nv_bfloat16* mixed, int count,
               cudaStream_t stream) {
    product<kGdnWidth, g::kHidden>(x.bf16, weight.bf16, Bf16MmaContiguousOutput{mixed, kGdnWidth},
                                   count, stream);
}

void gdn_input(const Rows& x, const Matrix& weight, const float* a_log, const float* dt_bias,
               __nv_bfloat16* mixed, float* g_out, float* beta, int count, cudaStream_t stream) {
    // Apart from the gates' few rows the matrix is whole tiles.
    constexpr int wide = 4 * g::kGdnInner, gates = kGdnWidth - wide;
    static_assert(gates % 32 == 0 && 2 * g::kGdnHeads == 32);
    const Int8Matrix last{weight.int8.code + std::size_t(wide) * g::kHidden,
                          weight.int8.scale + std::size_t(wide) * (g::kHidden / kGroup)};
    int8_product<wide, g::kHidden, true>(x.int8, weight.int8, Int8Plain{mixed, kGdnWidth}, count,
                                         stream);
    int8_gates_kernel<<<blocks_for(count, kGateTokens), kGateTokens * 16, 0, stream>>>(
        x.int8, last, a_log, dt_bias, g_out, beta, tiled(count));
    check_launch("recurrent input");
}

void gdn_gates(const __nv_bfloat16* mixed, const float* a_log, const float* dt_bias, float* g_out,
               float* beta, int count, cudaStream_t stream) {
    gdn_gates_kernel<<<blocks_for(count * g::kGdnHeads, 256), 256, 0, stream>>>(
        mixed, a_log, dt_bias, g_out, beta, count);
    check_launch("recurrent gates");
}

void gdn_convolution(const __nv_bfloat16* mixed, const __nv_bfloat16* before,
                     const __nv_bfloat16* taps, __nv_bfloat16* q, __nv_bfloat16* k,
                     __nv_bfloat16* v, int count, cudaStream_t stream) {
    gdn_convolution_kernel<<<dim3(3, blocks_for(count, kConvRows)), kConvThreads, 0, stream>>>(
        mixed, before, taps, q, k, v);
    check_launch("convolution");
}

void gdn_output(const __nv_bfloat16* x, const __nv_bfloat16* mixed, const float* weight, float eps,
                const float* balance, const Rows& out, int count, cudaStream_t stream) {
    static_assert(g::kGdnHeads % kRowWarps == 0);
    with_rows(out, g::kGdnInner, count, [&](const auto& store) {
        gdn_output_kernel<<<count*(g::kGdnHeads / kRowWarps), kRowWarps * 32, 0, stream>>>(
            x, mixed, weight, eps, balance, store);
    });
    check_launch("recurrent output");
}

void attention_input(const Rows& x, const Matrix& weight, __nv_bfloat16* query, __nv_bfloat16* gate,
                     __nv_bfloat16* key, __nv_bfloat16* value, int count, cudaStream_t stream) {
    constexpr int outputs = 2 * (g::kHeads + g::kKvHeads) * g::kHeadDim;
    if (weight.bf16 == nullptr) {
        int8_product<outputs, g::kHidden, true>(
            x.int8, weight.int8, Int8AttentionInput{query, gate, key, value}, count, stream);
        check_launch("attention input");
        return;
    }
    product<outputs, g::kHidden>(x.bf16, weight.bf16,
                                 Each<AttentionInput>{{query, gate, key, value}}, count, stream);
}

void attention_rotate(__nv_bfloat16* query, __nv_bfloat16* key, const float* query_norm,
                      const float* key_norm, float eps, const float2* rotation, int count,
                      cudaStream_t stream) {
    attention_rotate_kernel<<<count, kRotateWarps * 32, 0, stream>>>(query, key, query_norm,
                                                                     key_norm, eps, rotation);
    check_launch("attention rotation");
}

void attention_encode(const __nv_bfloat16* query, const __nv_bfloat16* key,
                      const __nv_bfloat16* value, const float* query_norm, const float* key_norm,
                      float eps, const float2* rotation, const CodedHeads& coded_query,
                      const CodedHeads& coded_key, const CodedHeads& coded_value, int count,
                      cudaStream_t stream) {
    attention_encode_kernel<<<count, kEncodeWarps * 32, 0, stream>>>(
        query, key, value, query_norm, key_norm, eps, rotation, coded_query, coded_key,
        coded_value);
    check_launch("attention codes");
}

namespace {

constexpr int kWideHeads = g::kHeads * g::kHeadDim, kNarrowHeads = g::kKvHeads * g::kHeadDim;

// Calls `launch` with the tile of queries and keys of the causal attentions. Wide tiles stage 80 or
// 96 KiB a block; cards before Ampere allow 48 or 64.
template <int Br, int Bc, int ShortBr, int ShortBc, class F>
void with_causal_tile(F&& launch) {
    if (ops::current_device_tier() >= ops::DeviceTier::Ampere) {
        launch.template operator()<Br, Bc>();
    } else {
        launch.template operator()<ShortBr, ShortBc>();
    }
}

} // namespace

void causal_attention(const __nv_bfloat16* query, const __nv_bfloat16* key,
                      const __nv_bfloat16* value, const __nv_bfloat16* gate, __nv_bfloat16* out,
                      int first, int count, cudaStream_t stream) {
    with_causal_tile<64, 64, 32, 32>([&]<int Br, int Bc>() {
        constexpr int d = g::kHeadDim;
        constexpr auto kernel =
            attention_kernel<d, g::kHeads, g::kKvHeads, Br, Bc, true, StoreGated>;
        constexpr int shared = (Br + 2 * Bc) * d * 2;
        if constexpr (shared > 48 * 1024) { ninfer::raise_dynamic_shared_memory(kernel, shared); }
        kernel<<<dim3(blocks_for(count, Br), g::kHeads), Br * 2, shared, stream>>>(
            Heads{query, kWideHeads}, Heads{key, kNarrowHeads}, Heads{value, kNarrowHeads}, first,
            count, 0, 0, StoreGated{out, gate, kWideHeads});
    });
    check_launch("causal attention");
}

// A pass has few blocks of queries, so that keys are read in parts by blocks side by side. The
// parts are the same for every pass: a token's result does not depend on the pass it is in.
constexpr int kPartKeys = 3 * kKeyTile;

std::size_t attention_part_floats(int tokens, int count) {
    return std::size_t(blocks_for(tokens, kPartKeys)) * g::kHeads * std::size_t(tiled(count)) *
           (g::kHeadDim + 2);
}

void causal_attention(const CodedHeads& query, const CodedHeads& key, const CodedHeads& value,
                      const __nv_bfloat16* gate, const float* balance, const Int8Rows& out,
                      int first, int count, float* parts, cudaStream_t stream) {
    const auto heads = [](const CodedHeads& x, int stride) {
        return Int8Heads{x.code, x.scale, stride, x.rows};
    };
    with_causal_tile<64, kKeyTile, 32, 64>([&]<int Br, int Bc>() {
        constexpr int d       = g::kHeadDim;
        constexpr auto kernel = int8_attention_kernel<d, g::kHeads, g::kKvHeads, Br, Bc, 1, true,
                                                      kPartKeys / Bc, Int8GatedHeads>;
        constexpr int shared  = (Br + 2 * Bc) * d;
        if constexpr (shared > 48 * 1024) { ninfer::raise_dynamic_shared_memory(kernel, shared); }
        const int groups = blocks_for(first + count, kPartKeys), rows = tiled(count);
        const Int8GatedHeads store{out, kWideHeads, rows, gate, balance};
        const Int8Parts held{
            parts, reinterpret_cast<float2*>(parts + std::size_t(groups) * g::kHeads * rows * d),
            rows};
        kernel<<<dim3(blocks_for(count, Br), g::kHeads, groups), Br * 2, shared, stream>>>(
            heads(query, kWideHeads), heads(key, kNarrowHeads), heads(value, kNarrowHeads), first,
            count, 0, 0, store, held);
        int8_attention_merge_kernel<d, g::kHeads>
            <<<count, g::kHeads*(d / 4), 0, stream>>>(held, first, kPartKeys, store);
    });
    check_launch("causal attention");
}

void plain_norm(const float* x, const int* rows, int width, float* out, int count,
                cudaStream_t stream) {
    if (width == g::kHidden) {
        row_norm<g::kHidden, true, false>(x, rows, nullptr, nullptr, 1e-5f,
                                          StoreFp32Rows{out, width}, count, stream);
    } else if (width == 2 * g::kHidden) {
        row_norm<2 * g::kHidden, true, false>(x, rows, nullptr, nullptr, 1e-5f,
                                              StoreFp32Rows{out, width}, count, stream);
    } else {
        throw std::invalid_argument("dexter: no layer norm of this width");
    }
}

std::size_t pointer_split_floats() { return ops::f32_tile_split_floats(1, g::kHidden); }

void pointer_product(const float* x, const float* weight, float* out, int count, float* split,
                     cudaStream_t stream) {
    if (count <= 0) { return; }
    ops::F32TileBatch batch;
    batch.w[0]   = weight;
    batch.x[0]   = x;
    batch.out[0] = out;
    batch.count  = 1;
    ops::f32_tile_gemm(g::kPointerDim, count, g::kHidden, batch, g::kHidden, g::kPointerDim, split,
                       stream);
    check_launch("pointer product");
}

void finish_keys(float* key, const float2* positions, const float* position_weight,
                 const float* bias, int count, cudaStream_t stream) {
    if (count <= 0) { return; }
    finish_keys_kernel<<<count, g::kPointerDim, 0, stream>>>(key, positions, position_weight, bias);
    check_launch("pointer keys");
}

void add_bias(float* rows, const float* bias, int count, cudaStream_t stream) {
    finish_keys(rows, nullptr, nullptr, bias, count, stream);
}

void project_vector(const float* x, const float* weight, const float* bias, float* out, int outputs,
                    int inputs, cudaStream_t stream) {
    project_vector_kernel<<<outputs, 32, 0, stream>>>(x, weight, bias, out, inputs);
    check_launch("head projection");
}

void pointer_scores(const float* pointer_query, const float* prompt_queries, int prompts,
                    const float* keys, float* scores, int count, cudaStream_t stream) {
    pointer_scores_kernel<<<blocks_for(count, kRowWarps), kRowWarps * 32, 0, stream>>>(
        pointer_query, prompt_queries, prompts, keys, scores, count);
    check_launch("pointer scores");
}

} // namespace ninfer::models::dexter::kernels
