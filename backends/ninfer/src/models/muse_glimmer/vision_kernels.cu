#include "models/muse_glimmer/vision_kernels.h"

#include <cuda_bf16.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::models::muse_glimmer::vision_kernels {
namespace {

constexpr int kRowThreads = 256;
// Values of a row a thread holds: hidden up to 16 * kRowThreads.
constexpr int kRowValues = 16;

void check_launch(const char* what) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("muse_glimmer vision ") + what + ": " +
                                 cudaGetErrorString(status));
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

// Sum over the block (blockDim.x a multiple of 32); every thread gets the total.
__device__ float block_sum(float v) {
    __shared__ float partial[32];
    __shared__ float total;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) { partial[warp] = v; }
    __syncthreads();
    if (warp == 0) {
        float s = lane < int(blockDim.x >> 5) ? partial[lane] : 0.0f;
        s       = warp_sum(s);
        if (lane == 0) { total = s; }
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float e4m3_value(unsigned v) {
    const unsigned e = (v >> 3) & 15u, m = v & 7u;
    float f;
    if (e == 0) {
        f = float(m) * 0.001953125f; // m / 8 * 2^-6
    } else if (e == 15 && m == 7) {
        f = __int_as_float(0x7fc00000);
    } else {
        f = __int_as_float(int(((e + 120u) << 23) | (m << 20))); // (1 + m / 8) * 2^(e - 7)
    }
    return (v & 0x80u) ? -f : f;
}

__device__ __forceinline__ float e8m0_value(unsigned s) {
    if (s == 255u) { return __int_as_float(0x7fc00000); }
    return s == 0 ? __int_as_float(0x00400000) : __int_as_float(int(s << 23)); // 2^(s - 127)
}

__global__ void decode_mxfp8_kernel(const std::uint8_t* __restrict__ codes, std::int64_t code_row,
                                    const std::uint8_t* __restrict__ scales,
                                    std::int64_t scale_row, int rows, int k,
                                    __nv_bfloat16* __restrict__ out) {
    const std::int64_t quad  = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = std::int64_t(rows) * k / 4;
    if (quad >= total) { return; }
    const std::int64_t at = quad * 4;
    const int r = int(at / k), c = int(at % k);
    const unsigned word = *reinterpret_cast<const unsigned*>(codes + std::int64_t(r) * code_row + c);
    const float scale   = e8m0_value(scales[std::int64_t(r) * scale_row + c / 32]);
    const __nv_bfloat162 lo =
        __floats2bfloat162_rn(e4m3_value(word & 0xFFu) * scale, e4m3_value((word >> 8) & 0xFFu) * scale);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(e4m3_value((word >> 16) & 0xFFu) * scale,
                                                    e4m3_value(word >> 24) * scale);
    uint2 packed;
    packed.x = *reinterpret_cast<const unsigned*>(&lo);
    packed.y = *reinterpret_cast<const unsigned*>(&hi);
    *reinterpret_cast<uint2*>(out + std::int64_t(r) * k + c) = packed;
}

// The position rows' bilinear taps of one grid axis: the release computes them in FP32 with numpy,
// each operation rounded (no fused multiply-add).
struct Taps {
    int low = 0, high = 0;
    float frac = 0.0f;
    bool low_valid = false, high_valid = false;
};

__device__ __forceinline__ Taps axis_taps(int i, float scale, int size) {
    const float g = __fsub_rn(__fmul_rn(__fadd_rn(float(i), 0.5f), scale), 0.5f);
    const float f = floorf(g);
    Taps t;
    t.low        = int(f);
    t.high       = t.low + 1;
    t.frac       = __fsub_rn(g, f);
    t.low_valid  = t.low >= 0 && t.low < size;
    t.high_valid = t.high >= 0 && t.high < size;
    t.low        = min(max(t.low, 0), size - 1);
    t.high       = min(max(t.high, 0), size - 1);
    return t;
}

__global__ void embed_kernel(const float* __restrict__ proj, const __nv_bfloat16* __restrict__ table,
                             const std::int32_t* __restrict__ order, int grid_w, float scale_h,
                             float scale_w, int table_h, int table_w, int hidden,
                             const float* __restrict__ norm_weight,
                             const float* __restrict__ norm_bias, float eps, float* __restrict__ h) {
    const int r = blockIdx.x;
    const int p = order[r];
    const Taps th = axis_taps(p / grid_w, scale_h, table_h);
    const Taps tw = axis_taps(p % grid_w, scale_w, table_w);
    const float one_h = __fsub_rn(1.0f, th.frac), one_w = __fsub_rn(1.0f, tw.frac);
    const float weight[4] = {
        (th.low_valid && tw.low_valid) ? __fmul_rn(one_h, one_w) : 0.0f,
        (th.low_valid && tw.high_valid) ? __fmul_rn(one_h, tw.frac) : 0.0f,
        (th.high_valid && tw.low_valid) ? __fmul_rn(th.frac, one_w) : 0.0f,
        (th.high_valid && tw.high_valid) ? __fmul_rn(th.frac, tw.frac) : 0.0f,
    };
    const std::int64_t index[4] = {
        std::int64_t(th.low) * table_w + tw.low, std::int64_t(th.low) * table_w + tw.high,
        std::int64_t(th.high) * table_w + tw.low, std::int64_t(th.high) * table_w + tw.high};
    float v[kRowValues];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kRowValues; ++j) {
        const int c = threadIdx.x + j * kRowThreads;
        v[j]        = 0.0f;
        if (c < hidden) {
            float pos = 0.0f;
#pragma unroll
            for (int tap = 0; tap < 4; ++tap) {
                pos = __fadd_rn(pos, __fmul_rn(__bfloat162float(table[index[tap] * hidden + c]),
                                               weight[tap]));
            }
            v[j] = proj[std::int64_t(p) * hidden + c] + __bfloat162float(__float2bfloat16_rn(pos));
            sum += v[j];
        }
    }
    const float mean = block_sum(sum) / float(hidden);
    float sq         = 0.0f;
#pragma unroll
    for (int j = 0; j < kRowValues; ++j) {
        const int c = threadIdx.x + j * kRowThreads;
        if (c < hidden) { sq += (v[j] - mean) * (v[j] - mean); }
    }
    const float inv = rsqrtf(block_sum(sq) / float(hidden) + eps);
#pragma unroll
    for (int j = 0; j < kRowValues; ++j) {
        const int c = threadIdx.x + j * kRowThreads;
        if (c < hidden) {
            h[std::int64_t(r) * hidden + c] = (v[j] - mean) * inv * norm_weight[c] + norm_bias[c];
        }
    }
}

__global__ void layer_norm_kernel(const float* x, const float* __restrict__ w,
                                  const float* __restrict__ b, int hidden, float eps,
                                  __nv_bfloat16* __restrict__ out, float* f32,
                                  const std::int32_t* __restrict__ scatter) {
    const int r = blockIdx.x;
    const float* row = x + std::int64_t(r) * hidden;
    float v[kRowValues];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kRowValues; ++j) {
        const int c = threadIdx.x + j * kRowThreads;
        v[j]        = c < hidden ? row[c] : 0.0f;
        sum += v[j];
    }
    const float mean = block_sum(sum) / float(hidden);
    float sq         = 0.0f;
#pragma unroll
    for (int j = 0; j < kRowValues; ++j) {
        const int c = threadIdx.x + j * kRowThreads;
        if (c < hidden) { sq += (v[j] - mean) * (v[j] - mean); }
    }
    const float inv          = rsqrtf(block_sum(sq) / float(hidden) + eps);
    const std::int64_t to    = std::int64_t(scatter != nullptr ? scatter[r] : r) * hidden;
#pragma unroll
    for (int j = 0; j < kRowValues; ++j) {
        const int c = threadIdx.x + j * kRowThreads;
        if (c >= hidden) { continue; }
        const float y = (v[j] - mean) * inv * w[c] + b[c];
        if (out != nullptr) { out[to + c] = __float2bfloat16_rn(y); }
        if (f32 != nullptr) { f32[to + c] = y; }
    }
}

__global__ void qkv_rope_kernel(const float* __restrict__ qkv, const float* __restrict__ q_bias,
                                const float* __restrict__ k_bias, const float* __restrict__ v_bias,
                                const std::int32_t* __restrict__ order, int first, int rows,
                                int grid_w, int hidden, int head_dim,
                                const float* __restrict__ inv_freq, __nv_bfloat16* __restrict__ out) {
    const int half  = head_dim / 2;
    const int pairs = 3 * (hidden / 2);
    const std::int64_t at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= std::int64_t(rows) * pairs) { return; }
    const int r = int(at / pairs), slot = int(at % pairs);
    const int part = slot / (hidden / 2), within = slot % (hidden / 2);
    const int head = within / half, i = within % half;
    const int j0 = head * head_dim + i, j1 = j0 + half;
    const float* bias = part == 0 ? q_bias : part == 1 ? k_bias : v_bias;
    const std::int64_t base = std::int64_t(r) * 3 * hidden + std::int64_t(part) * hidden;
    const float x0 = qkv[base + j0] + bias[j0];
    const float x1 = qkv[base + j1] + bias[j1];
    if (part == 2) {
        out[base + j0] = __float2bfloat16_rn(x0);
        out[base + j1] = __float2bfloat16_rn(x1);
        return;
    }
    const int p       = order[first + r];
    const int quarter = head_dim / 4;
    const float angle = i < quarter ? __fmul_rn(float(p % grid_w + 1), inv_freq[i])
                                    : __fmul_rn(float(p / grid_w + 1), inv_freq[i - quarter]);
    float s, c;
    sincosf(angle, &s, &c);
    out[base + j0] = __float2bfloat16_rn(x0 * c - x1 * s);
    out[base + j1] = __float2bfloat16_rn(x1 * c + x0 * s);
}

__global__ void residual_kernel(float* __restrict__ h, const float* __restrict__ y,
                                const float* __restrict__ bias, std::int64_t quads, int hidden) {
    const std::int64_t at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= quads) { return; }
    const int c = int(at * 4 % hidden);
    float4 v       = reinterpret_cast<float4*>(h)[at];
    const float4 d = reinterpret_cast<const float4*>(y)[at];
    const float4 b = *reinterpret_cast<const float4*>(bias + c);
    v.x += d.x + b.x;
    v.y += d.y + b.y;
    v.z += d.z + b.z;
    v.w += d.w + b.w;
    reinterpret_cast<float4*>(h)[at] = v;
}

__global__ void gelu_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                            std::int64_t n, int width, __nv_bfloat16* __restrict__ out) {
    const std::int64_t at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= n) { return; }
    float v = x[at];
    if (bias != nullptr) { v += bias[at % width]; }
    out[at] = __float2bfloat16_rn(0.5f * v * (1.0f + erff(v * 0.70710678118654752440f)));
}

__global__ void merge_kernel(const float* __restrict__ h, int grid_w, int pool, int cells_w,
                             int hidden, std::int64_t n, __nv_bfloat16* __restrict__ out) {
    const std::int64_t at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= n) { return; }
    const int width = 4 * hidden;
    const int t = int(at / width), f = int(at % width);
    const int c = f / 4, s = f % 4;
    const int y = 2 * (t / cells_w) + s / 2, x = 2 * (t % cells_w) + s % 2;
    float sum = 0.0f;
    for (int a = 0; a < pool; ++a) {
        for (int b = 0; b < pool; ++b) {
            const std::int64_t row = std::int64_t(y * pool + a) * grid_w + x * pool + b;
            sum += __bfloat162float(__float2bfloat16_rn(h[row * hidden + c]));
        }
    }
    out[at] = __float2bfloat16_rn(sum / float(pool * pool));
}

__global__ void overlay_kernel(float* __restrict__ h, const __nv_bfloat16* __restrict__ rows,
                               std::int64_t n) {
    const std::int64_t at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at < n) { h[at] = __bfloat162float(rows[at]); }
}

} // namespace

void decode_mxfp8(const std::uint8_t* codes, std::int64_t code_row, const std::uint8_t* scales,
                  std::int64_t scale_row, int rows, int k, __nv_bfloat16* out,
                  cudaStream_t stream) {
    if (rows <= 0 || k <= 0 || k % 32 != 0) {
        throw std::invalid_argument("muse_glimmer vision decode_mxfp8: invalid shape");
    }
    const std::int64_t quads = std::int64_t(rows) * k / 4;
    decode_mxfp8_kernel<<<blocks_for(quads, 256), 256, 0, stream>>>(codes, code_row, scales,
                                                                    scale_row, rows, k, out);
    check_launch("decode_mxfp8");
}

void embed(const float* proj, const __nv_bfloat16* table, const std::int32_t* order, int grid_h,
           int grid_w, int table_h, int table_w, int hidden, const float* norm_weight,
           const float* norm_bias, float eps, float* h, cudaStream_t stream) {
    if (grid_h <= 0 || grid_w <= 0 || hidden > kRowValues * kRowThreads) {
        throw std::invalid_argument("muse_glimmer vision embed: invalid shape");
    }
    // As the release: np.float32(table / grid), the quotient in double.
    const auto scale_h = float(double(table_h) / double(grid_h));
    const auto scale_w = float(double(table_w) / double(grid_w));
    embed_kernel<<<unsigned(grid_h * grid_w), kRowThreads, 0, stream>>>(
        proj, table, order, grid_w, scale_h, scale_w, table_h, table_w, hidden, norm_weight,
        norm_bias, eps, h);
    check_launch("embed");
}

void layer_norm(const float* x, const float* w, const float* b, int rows, int hidden, float eps,
                __nv_bfloat16* out, float* f32, const std::int32_t* scatter, cudaStream_t stream) {
    if (rows <= 0) { return; }
    if (hidden > kRowValues * kRowThreads) {
        throw std::invalid_argument("muse_glimmer vision layer_norm: hidden too wide");
    }
    layer_norm_kernel<<<unsigned(rows), kRowThreads, 0, stream>>>(x, w, b, hidden, eps, out, f32,
                                                                  scatter);
    check_launch("layer_norm");
}

void qkv_rope(const float* qkv, const float* q_bias, const float* k_bias, const float* v_bias,
              const std::int32_t* order, int first, int rows, int grid_w, int hidden, int head_dim,
              const float* inv_freq, __nv_bfloat16* out, cudaStream_t stream) {
    if (rows <= 0) { return; }
    if (head_dim % 4 != 0 || hidden % head_dim != 0) {
        throw std::invalid_argument("muse_glimmer vision qkv_rope: invalid head width");
    }
    const std::int64_t n = std::int64_t(rows) * 3 * (hidden / 2);
    qkv_rope_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(qkv, q_bias, k_bias, v_bias, order,
                                                            first, rows, grid_w, hidden, head_dim,
                                                            inv_freq, out);
    check_launch("qkv_rope");
}

void residual(float* h, const float* y, const float* bias, int rows, int hidden,
              cudaStream_t stream) {
    if (rows <= 0) { return; }
    if (hidden % 4 != 0) {
        throw std::invalid_argument("muse_glimmer vision residual: hidden % 4 != 0");
    }
    const std::int64_t quads = std::int64_t(rows) * hidden / 4;
    residual_kernel<<<blocks_for(quads, 256), 256, 0, stream>>>(h, y, bias, quads, hidden);
    check_launch("residual");
}

void gelu(const float* x, const float* bias, int rows, int width, __nv_bfloat16* out,
          cudaStream_t stream) {
    if (rows <= 0) { return; }
    const std::int64_t n = std::int64_t(rows) * width;
    gelu_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, bias, n, width, out);
    check_launch("gelu");
}

void merge(const float* h, int grid_h, int grid_w, int pool, int hidden, __nv_bfloat16* out,
           cudaStream_t stream) {
    if (pool <= 0 || grid_h % (2 * pool) != 0 || grid_w % (2 * pool) != 0) {
        throw std::invalid_argument("muse_glimmer vision merge: the grid is not whole cells");
    }
    const int cells_w    = grid_w / (2 * pool);
    const std::int64_t n = std::int64_t(grid_h / (2 * pool)) * cells_w * 4 * hidden;
    merge_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(h, grid_w, pool, cells_w, hidden, n, out);
    check_launch("merge");
}

void overlay(float* h, const __nv_bfloat16* rows, int count, int hidden, cudaStream_t stream) {
    if (count <= 0) { return; }
    const std::int64_t n = std::int64_t(count) * hidden;
    overlay_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(h, rows, n);
    check_launch("overlay");
}

} // namespace ninfer::models::muse_glimmer::vision_kernels
