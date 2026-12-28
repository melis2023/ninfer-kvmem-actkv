#include "models/muse_glimmer/kernels.h"
#include "core/fractional_q4.cuh"

#include "core/pdl_arch.cuh"
#include "ops/common/rope_angle.cuh"
#include "ops/kv_cache/row128_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::models::muse_glimmer::kernels {
namespace {

__global__ void stage_host_kv_kernel(HostKvStageArgs a) {
    std::int64_t cells = a.cells;
    std::int64_t first = a.from_cell;
    if (a.positions != nullptr) {
        cells = 0;
        for (int row = 0; row < a.rows; ++row) {
            const std::int64_t position = a.positions[row];
            cells = max(cells, position + 1);
        }
    }
    first = max(std::int64_t(0), min(first, cells));
    if (cells <= first) { return; }
    constexpr std::int64_t kWordsPerCell = 128 / 8;
    const std::int64_t cell_words = (cells - first) * kWordsPerCell;
    const std::int64_t total_words = cell_words * a.heads;
    const std::int64_t stride = std::int64_t(gridDim.x) * blockDim.x;
    const auto copy_word = [&](std::int64_t i) {
        const std::int64_t head = i / cell_words;
        const std::int64_t within = i % cell_words;
        const std::int64_t cell = first + within / kWordsPerCell;
        const std::int64_t word = within % kWordsPerCell;
        const std::int64_t src = head * a.src_slots * (a.head_dim / 8) + cell * (a.head_dim / 8) + word;
        const std::int64_t dst = head * a.dst_slots * (a.head_dim / 8) + cell * (a.head_dim / 8) + word;
        reinterpret_cast<uint4*>(a.k_dst)[dst] = reinterpret_cast<const uint4*>(a.k_src)[src];
        reinterpret_cast<uint4*>(a.v_dst)[dst] = reinterpret_cast<const uint4*>(a.v_src)[src];
    };
    // Match PR #3996's four-vector software pipeline: each lane issues four independent coalesced
    // Host-VMM reads before moving to the next grid stride, reducing address/loop overhead on the
    // PCIe-bound copy while keeping the cell-major layout understood by Muse's attention kernel.
    std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < total_words; i += 4 * stride) {
        copy_word(i);
        copy_word(i + stride);
        copy_word(i + 2 * stride);
        copy_word(i + 3 * stride);
    }
    for (; i < total_words; i += stride) { copy_word(i); }
}

void check_launch(const char* what) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("muse_glimmer ") + what + ": " +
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

// Sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets the total.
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

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* p, float4 v) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 w;
    w.x = *reinterpret_cast<const unsigned*>(&lo);
    w.y = *reinterpret_cast<const unsigned*>(&hi);
    *reinterpret_cast<uint2*>(p) = w;
}
__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
__device__ __forceinline__ float4 mul4(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
__device__ __forceinline__ float4 scale4(float4 a, float s) {
    return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}
__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
__device__ __forceinline__ float4 sub_scaled4(float4 a, float4 b, float s) {
    return make_float4(a.x - s * b.x, a.y - s * b.y, a.z - s * b.z, a.w - s * b.w);
}

// A row kernel's thread holds float4s i, i + T, i + 2T and i + 3T of its row (T threads, hidden
// = 16 T).
constexpr int kRowSteps = 4;

int row_threads(int hidden) {
    if (hidden % 512 != 0 || hidden > 16384) {
        throw std::invalid_argument("muse_glimmer row kernels: the width must be whole 512-value "
                                    "steps, at most 16384");
    }
    return hidden / 16;
}

__device__ __forceinline__ void load_row(const float* row, float4 (&v)[kRowSteps]) {
#pragma unroll
    for (int s = 0; s < kRowSteps; ++s) {
        v[s] = reinterpret_cast<const float4*>(row)[threadIdx.x + s * blockDim.x];
    }
}

__device__ __forceinline__ void load_gain(const float* w, float4 (&g)[kRowSteps]) {
#pragma unroll
    for (int s = 0; s < kRowSteps; ++s) {
        g[s] = w != nullptr ? reinterpret_cast<const float4*>(w)[threadIdx.x + s * blockDim.x]
                            : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
}

__device__ __forceinline__ float sum_squares(const float4 (&v)[kRowSteps]) {
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < kRowSteps; ++k) { s += dot4(v[k], v[k]); }
    return s;
}

// Writes rms_norm(v) * g as BF16 and/or FP32 rows.
__device__ __forceinline__ void store_normed(const float4 (&v)[kRowSteps],
                                             const float4 (&g)[kRowSteps], float inv,
                                             __nv_bfloat16* out, float* f32) {
#pragma unroll
    for (int s = 0; s < kRowSteps; ++s) {
        const int i    = threadIdx.x + s * blockDim.x;
        const float4 y = mul4(scale4(v[s], inv), g[s]);
        if (out != nullptr) { store_bf16x4(out + 4 * i, y); }
        if (f32 != nullptr) { reinterpret_cast<float4*>(f32)[i] = y; }
    }
}

// ---- Stored token rows ---------------------------------------------------------------------------

__device__ __forceinline__ float e2m1(unsigned nibble) {
    constexpr float kValues[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kValues[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

// E4M3 (fn): subnormals m 2^-9, normals (8 + m) 2^(e - 10); the scales hold no NaN.
__device__ __forceinline__ float e4m3(unsigned byte) {
    const int e = int(byte >> 3) & 15, m = int(byte & 7u);
    const float v = e == 0 ? ldexpf(float(m), -9) : ldexpf(float(8 + m), e - 10);
    return (byte & 0x80u) ? -v : v;
}

// The K16M128x4 byte of row `row`'s scale of 16-value group `group` (nvfp4_codec.cuh).
__device__ __forceinline__ std::int64_t scale_byte(int row, int group, int k) {
    const int tile = row >> 7, r = row & 127;
    return (std::int64_t(tile) * (k / 64) + group / 4) * 512 + (r & 31) * 16 + (r >> 5) * 4 +
           (group & 3);
}

// Group g of a row: its 16 values, decoded.
__device__ __forceinline__ void decode_group(const TokenRows& table, int id, int g,
                                             float (&out)[16]) {
    if (table.bf16) {
        const uint4 words[2] = {
            reinterpret_cast<const uint4*>(table.codes)[(std::int64_t(id) * table.k + 16 * g) / 8],
            reinterpret_cast<const uint4*>(table.codes)[(std::int64_t(id) * table.k + 16 * g) / 8 +
                                                        1]};
        const auto* values = reinterpret_cast<const __nv_bfloat16*>(words);
#pragma unroll
        for (int j = 0; j < 16; ++j) { out[j] = __bfloat162float(values[j]); }
        return;
    }
    if (table.fractional) {
        const auto* blocks = reinterpret_cast<const FractionalQ4Block*>(table.codes);
        const auto& block = blocks[std::int64_t(id) * (table.k / 256) + g / 16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned byte = block.codes[8 * (g % 16) + j];
            out[2 * j] = __bfloat162float(block.value(byte & 15));
            out[2 * j + 1] = __bfloat162float(block.value(byte >> 4));
        }
        return;
    }
    const uint2 word = *reinterpret_cast<const uint2*>(table.codes + std::int64_t(id) * (table.k / 2) +
                                                       8 * g);
    const float sc = e4m3(table.scales[scale_byte(id, g, table.k)]) * table.inverse_divisor;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned byte = ((j < 4 ? word.x : word.y) >> (8 * (j & 3))) & 0xFFu;
        out[2 * j]          = e2m1(byte & 15u) * sc;
        out[2 * j + 1]      = e2m1(byte >> 4) * sc;
    }
}

// Block t: token t's row, thread i its 16-value group i (k / 16 threads), decoded once for the
// norm's sum and the rows written.
__global__ void embed_kernel(TokenRows table, const std::int32_t* __restrict__ ids, float eps,
                             float* __restrict__ h, __nv_bfloat16* __restrict__ raw) {
    ninfer::pdl::arch_enter_glue();
    const int t = blockIdx.x, k = table.k, g = threadIdx.x;
    float v[16];
    decode_group(table, ids[t], g, v);
    float inv = 1.0f;
    if (h != nullptr) {
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) { sq += v[j] * v[j]; }
        inv = rsqrtf(block_sum(sq) / float(k) + eps);
    }
    const std::int64_t row = std::int64_t(t) * k;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 x = make_float4(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);
        if (h != nullptr) { reinterpret_cast<float4*>(h + row + 16 * g)[q] = scale4(x, inv); }
        if (raw != nullptr) { store_bf16x4(raw + row + 16 * g + 4 * q, x); }
    }
}

// ---- Rows ---------------------------------------------------------------------------------------

__global__ void rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                int hidden, float eps, __nv_bfloat16* __restrict__ out,
                                float* __restrict__ f32) {
    ninfer::pdl::arch_enter_glue();
    const std::int64_t row = std::int64_t(blockIdx.x) * hidden;
    float4 v[kRowSteps], g[kRowSteps];
    load_row(x + row, v);
    // The gain is loaded before the reduction, whose barriers would hold the load behind it.
    load_gain(w, g);
    const float inv = rsqrtf(block_sum(sum_squares(v)) / float(hidden) + eps);
    store_normed(v, g, inv, out != nullptr ? out + row : nullptr,
                 f32 != nullptr ? f32 + row : nullptr);
}

// Block i: row rows[i]; thread j the row's float4s j, j + T, ...
__global__ void scatter_rows_kernel(const float* __restrict__ src,
                                    const std::int32_t* __restrict__ rows, int hidden,
                                    float* __restrict__ h) {
    ninfer::pdl::arch_enter_glue();
    const float4* in = reinterpret_cast<const float4*>(src + std::int64_t(blockIdx.x) * hidden);
    float4* out      = reinterpret_cast<float4*>(h + std::int64_t(rows[blockIdx.x]) * hidden);
    for (int j = threadIdx.x; j < hidden / 4; j += blockDim.x) { out[j] = in[j]; }
}

template <bool Lora>
__global__ void tail_kernel(TailArgs a) {
    ninfer::pdl::arch_enter_glue();
    const std::int64_t row = std::int64_t(blockIdx.x) * a.hidden;
    float4 y[kRowSteps], g[kRowSteps];
    load_row(a.y + row, y);
    load_gain(a.post_norm, g);
    if constexpr (Lora) {
        const auto& edit    = a.lora;
        const float* scales = edit.scales + edit.sequences[blockIdx.x] * edit.adapters;
        // Every projection uses the same original output. Adapter edits add.
        float4 original[kRowSteps];
#pragma unroll
        for (int s = 0; s < kRowSteps; ++s) { original[s] = y[s]; }
        for (int i = 0; i < edit.count; ++i) {
            const float scale = scales[edit.owners[i]];
            if (scale == 0.0f) { continue; }
            float4 d[kRowSteps];
            load_row(edit.vectors + i * a.hidden, d);
            float dy = 0.0f;
#pragma unroll
            for (int s = 0; s < kRowSteps; ++s) { dy += dot4(d[s], original[s]); }
            const float c = scale * block_sum(dy);
#pragma unroll
            for (int s = 0; s < kRowSteps; ++s) { y[s] = sub_scaled4(y[s], d[s], c); }
        }
    } else if (a.direction != nullptr) {
        float4 d[kRowSteps];
        load_row(a.direction, d);
        float dy = 0.0f;
#pragma unroll
        for (int s = 0; s < kRowSteps; ++s) { dy += dot4(d[s], y[s]); }
        const float c = a.strength * block_sum(dy);
#pragma unroll
        for (int s = 0; s < kRowSteps; ++s) { y[s] = sub_scaled4(y[s], d[s], c); }
    }
    const float inv = rsqrtf(block_sum(sum_squares(y)) / float(a.hidden) + a.post_eps);
    float4 h[kRowSteps];
    load_row(a.h + row, h);
#pragma unroll
    for (int s = 0; s < kRowSteps; ++s) {
        h[s] = add4(h[s], mul4(scale4(y[s], inv), g[s]));
        reinterpret_cast<float4*>(a.h + row)[threadIdx.x + s * blockDim.x] = h[s];
    }
    if (a.next_out == nullptr && a.next_f32 == nullptr) { return; }
    load_gain(a.next_norm, g);
    const float next = rsqrtf(block_sum(sum_squares(h)) / float(a.hidden) + a.next_eps);
    store_normed(h, g, next, a.next_out != nullptr ? a.next_out + row : nullptr,
                 a.next_f32 != nullptr ? a.next_f32 + row : nullptr);
}

// Block (t, head): Hq query heads then Hkv key/value heads; 64 threads, thread i the pair
// (i, i + 64).
constexpr int kD = 128;

__global__ void qkv_post_kernel(QkvArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int t      = blockIdx.x;
    const int head   = blockIdx.y;
    constexpr int half = kD / 2;
    const int i      = threadIdx.x;
    const int stride = 2 * (a.query_heads + a.kv_heads) * kD;
    const float* row = a.qkvg + std::int64_t(t) * stride;
    float c = 1.0f, s = 0.0f;
    if (a.inv_freq != nullptr) {
        ninfer::ops::rope_sincos(float(a.positions[t]), a.inv_freq[i], &s, &c);
    }
    if (head < a.query_heads) {
        const float* x  = row + head * kD;
        const float x0  = x[i], x1 = x[i + half];
        const float inv = rsqrtf(block_sum(x0 * x0 + x1 * x1) / float(kD) + a.eps) * a.q_scale;
        const float n0 = x0 * inv, n1 = x1 * inv;
        float* q    = a.q_out + (std::int64_t(t) * a.query_heads + head) * kD;
        q[i]        = n0 * c - n1 * s;
        q[i + half] = n1 * c + n0 * s;
        return;
    }
    const int kh     = head - a.query_heads;
    const float* k   = row + (a.query_heads + kh) * kD;
    const float* v   = row + (a.query_heads + a.kv_heads + kh) * kD;
    const float k0   = k[i], k1 = k[i + half];
    const float kinv = rsqrtf(block_sum(k0 * k0 + k1 * k1) / float(kD) + a.eps);
    const float n0 = k0 * kinv, n1 = k1 * kinv;
    const int sequence = a.sequences != nullptr ? a.sequences[t] : a.sequence;
    const int stored   = (a.slots != nullptr ? a.slots[t] : a.positions[t]) + a.slot_offset;
    const int slot     = a.ring != 0 ? stored % a.ring : stored;
    const std::int64_t at = std::int64_t(sequence) * a.seq_stride +
                            std::int64_t(kh) * a.head_stride + std::int64_t(slot) * kD;
    a.k_cache[at + i]        = __float2half(n0 * c - n1 * s);
    a.k_cache[at + i + half] = __float2half(n1 * c + n0 * s);
    a.v_cache[at + i]        = __float2half(v[i]);
    a.v_cache[at + i + half] = __float2half(v[i + half]);
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__global__ void gate_kernel(GateArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int t = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= a.width) { return; }
    const std::int64_t at = std::int64_t(t) * a.width + j;
    const float x = a.attn != nullptr ? a.attn[at] : __bfloat162float(a.attn_bf16[at]);
    const float g = a.qkvg[std::int64_t(t) * a.qkvg_stride + a.gate + j];
    a.out[at]     = __float2bfloat16(x * sigmoid(g));
}

__global__ void build_mask_kernel(__half* mask, int tokens, int slots, int first, int ring,
                                  int window, const std::int32_t* __restrict__ starts, int shared) {
    ninfer::pdl::arch_enter_glue();
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (s >= slots) { return; }
    const int query = first + t;
    bool visible    = false;
    if (starts != nullptr && t >= shared) {
        const int base = first + shared;
        const int own  = first + starts[t];
        const int last = first + tokens - 1;
        const int p    = ring == 0 ? s : s <= last ? s + ((last - s) / ring) * ring : -1;
        if (p >= 0 && p < base) {
            visible = ring == 0 || p > query - (own - base) - window;
        } else if (p >= own && p <= query) {
            visible = ring == 0 || p > query - window;
        }
    } else if (ring == 0) {
        visible = s <= query;
    } else {
        const int last = first + tokens - 1;
        if (s <= last) {
            const int p = s + ((last - s) / ring) * ring; // latest position in slot s
            visible     = p <= query && p > query - window;
        }
    }
    mask[std::int64_t(t) * slots + s] = visible ? __float2half(0.0f) : __float2half(-INFINITY);
}

__global__ void build_route_mask_kernel(__half* mask, int tokens, int slots,
                                        const std::int32_t* __restrict__ route) {
    ninfer::pdl::arch_enter_glue();
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (s >= slots) { return; }
    const int visible = route[0] + t;
    mask[std::int64_t(t) * slots + s] = s < visible ? __float2half(0.0f) : __float2half(-INFINITY);
}

__global__ void ring_copy_kernel(RingCopyArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int p = a.begin + blockIdx.x, h = blockIdx.y;
    const std::int64_t src = h * a.src_head_stride + std::int64_t(p % a.src_ring) * a.head_dim;
    const std::int64_t dst = h * a.dst_head_stride + std::int64_t(p % a.dst_ring) * a.head_dim;
    for (int w = threadIdx.x; w < a.head_dim / 8; w += blockDim.x) {
        reinterpret_cast<uint4*>(a.dst_k + dst)[w] = reinterpret_cast<const uint4*>(a.src_k + src)[w];
        reinterpret_cast<uint4*>(a.dst_v + dst)[w] = reinterpret_cast<const uint4*>(a.src_v + src)[w];
    }
}

__global__ void f32_to_bf16_kernel(const float* in, __nv_bfloat16* out, std::int64_t n) {
    ninfer::pdl::arch_enter_glue();
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = __float2bfloat16(in[i]); }
}

__global__ void swiglu_kernel(const float* __restrict__ x, int width,
                              __nv_bfloat16* __restrict__ out) {
    ninfer::pdl::arch_enter_glue();
    const int t = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= width) { return; }
    const float* row = x + std::int64_t(t) * 2 * width;
    const float g = row[r], u = row[width + r];
    out[std::int64_t(t) * width + r] = __float2bfloat16(g / (1.0f + expf(-g)) * u);
}

__global__ void softcap_kernel(const float* __restrict__ plane, int stride, int vocab,
                               float multiplier, float cap, __nv_bfloat16* __restrict__ out) {
    ninfer::pdl::arch_enter_glue();
    const int c = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab) { return; }
    const float x = plane[std::int64_t(c) * stride + i] * multiplier;
    out[std::int64_t(c) * vocab + i] = __float2bfloat16(cap * tanhf(x / cap));
}

// ---- Decode attention ---------------------------------------------------------------------------
// Width 128, sixteen query heads per KV head: block (row, kv head, split) of sixteen warps, warp h
// the group's query head h. A tile's 16 keys and values pass through shared memory once for all
// sixteen heads (the first 256 threads load the keys, the others the values); lane l holds
// dimensions [4 l, 4 l + 4), and every warp keeps its own online softmax.
constexpr int kGroup         = 16;
constexpr int kDecodeThreads = 32 * kGroup;
constexpr int kTile          = 16;

__device__ __forceinline__ int decode_active_splits(int keys, int splits) {
    return min(splits, max(1, (keys + kTile - 1) / kTile));
}

template <int Width>
__device__ __forceinline__ void key_exchange(float (&v)[16], int lane) {
    const bool upper = (lane & (2 * Width)) != 0;
#pragma unroll
    for (int i = 0; i < Width; ++i) {
        const float send = upper ? v[i] : v[i + Width];
        const float keep = upper ? v[i + Width] : v[i];
        v[i]             = keep + __shfl_xor_sync(0xFFFFFFFFu, send, 2 * Width);
    }
}

// The sums of 16 per-lane values over the warp: lanes 2j and 2j + 1 end with key
// (lane & 16 ? 8 : 0) + (lane & 8 ? 4 : 0) + (lane & 4 ? 2 : 0) + (lane & 2 ? 1 : 0).
__device__ __forceinline__ float key_reduce16(float (&v)[16], int lane) {
    key_exchange<8>(v, lane);
    key_exchange<4>(v, lane);
    key_exchange<2>(v, lane);
    key_exchange<1>(v, lane);
    return v[0] + __shfl_xor_sync(0xFFFFFFFFu, v[0], 1);
}

__device__ __forceinline__ const std::uint8_t* row_codes(const KvPlaneView& p, int sequence,
                                                         int head, int slot) {
    return p.codes + sequence * p.code_seq + head * p.code_head + std::int64_t(slot) * p.code_row;
}

__device__ __forceinline__ const std::uint8_t* row_scales(const KvPlaneView& p, int sequence,
                                                          int head, int slot) {
    return p.scales + sequence * p.scale_seq + head * p.scale_head +
           std::int64_t(slot) * p.scale_row;
}

// The paired grid owns exactly those splits with the same keys in both rows. A second
// grid handles the two causal tails and pairs that straddle a change of split size.
enum class SplitRows { Single, Pair, Remainder };

template <KvCoding KC, KvCoding VC, SplitRows Mode = SplitRows::Single, bool Tree = false>
__launch_bounds__(kDecodeThreads) __global__ void decode_attention_kernel(DecodeAttentionArgs a) {
    ninfer::pdl::arch_enter();
    constexpr int kRows = Mode == SplitRows::Pair ? 2 : 1;
    const int b        = blockIdx.x * kRows;
    const int kv_head  = blockIdx.y;
    const int split    = blockIdx.z;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int position = a.positions[b];
    const int sequence = a.sequences[b];
    const int lo_all   = a.ring != 0 ? max(0, position - a.window + 1) : 0;
    const int n_all    = a.route
                             ? (a.route_gathered ? a.route[0] + (position - a.positions[0])
                                                 : a.route[0])
                             : position + 1 - lo_all;
    const int active   = decode_active_splits(n_all, a.splits);
    if (split >= active) { return; }
    const int chunk = ((n_all + active - 1) / active + kTile - 1) / kTile * kTile;
    const int lo    = lo_all + split * chunk;
    const int hi    = min(lo_all + n_all, lo + chunk);

    if constexpr (Mode != SplitRows::Single) {
        const int peer = b ^ 1;
        bool shared    = false;
        if (peer < a.batch && a.sequences[peer] == sequence) {
            int keys = a.positions[peer] + 1;
            if (a.route) {
                keys = a.route_gathered ? a.route[0] + (a.positions[peer] - a.positions[0])
                                        : a.route[0];
            }
            const int n    = decode_active_splits(keys, a.splits);
            const int span = ((keys + n - 1) / n + kTile - 1) / kTile * kTile;
            shared = split < n && chunk == span && hi == min(keys, lo + span);
        }
        if (shared != (Mode == SplitRows::Pair)) { return; }
    }

    __shared__ __align__(16) __half k_s[kTile][kD];
    __shared__ __align__(16) __half v_s[kTile][kD];

    const int head = kv_head * kGroup + warp;
    struct Query {
        float q[4], acc[4] = {};
        float m = -INFINITY, l = 0.0f;
    };
    const auto load = [&](int row) {
        Query x;
        const float4 q = *reinterpret_cast<const float4*>(
            a.q + (std::int64_t(row) * a.query_heads + head) * kD + 4 * lane);
        x.q[0] = q.x * a.scale;
        x.q[1] = q.y * a.scale;
        x.q[2] = q.z * a.scale;
        x.q[3] = q.w * a.scale;
        return x;
    };
    Query first = load(b), second;
    if constexpr (kRows == 2) { second = load(b + 1); }

    const std::int64_t base =
        std::int64_t(sequence) * a.seq_stride + std::int64_t(kv_head) * a.head_stride;
    // One 16-byte word per thread and tile: threads [0, 256) the keys', [256, 512) the values',
    // row w / 16, word w % 16 of w = thread % 256.
    constexpr int kWords = kD / 8;
    static_assert(kTile * kWords * 2 == kDecodeThreads, "one word per thread");
    const bool values = threadIdx.x >= kTile * kWords;
    const int w = threadIdx.x % (kTile * kWords);
    const int r = w / kWords, c = w % kWords;
    uint4 next = make_uint4(0, 0, 0, 0);
    const auto fetch = [&](int tile, int count) {
        next = make_uint4(0, 0, 0, 0);
        if (r < count) {
            int p = tile + r;
            if (a.route && !a.route_gathered) {
                const int selected = a.route[0] - (position % 4 + 1);
                if (selected < position - position % 4) {
                    p = p < selected ? a.route[1 + p / 4] * 4 + p % 4
                                     : position - position % 4 + (p - selected);
                }
            }
            if constexpr (Tree) {
                // Keep the chain's logical positions and split boundaries. Only remap
                // the new tokens, whose physical rows need not be consecutive.
                const int start = a.positions[0];
                if (p > start) {
                    unsigned bits = a.paths[b];
                    for (int n = p - start; n > 0; --n) { bits &= bits - 1; }
                    p = start + __ffs(bits) - 1;
                }
            }
            const int slot = a.ring != 0 ? p % a.ring : p;
            if (!values) {
                if constexpr (KC == KvCoding::F16) {
                    next = *reinterpret_cast<const uint4*>(a.k_cache + base +
                                                           std::int64_t(slot) * kD + c * 8);
                } else {
                    next = ops::kv128::chunk_bits<KC>(row_codes(a.k_plane, sequence, kv_head, slot),
                                                      row_scales(a.k_plane, sequence, kv_head, slot),
                                                      c);
                }
            } else {
                if constexpr (VC == KvCoding::F16) {
                    next = *reinterpret_cast<const uint4*>(a.v_cache + base +
                                                           std::int64_t(slot) * kD + c * 8);
                } else {
                    next = ops::kv128::chunk_bits<VC>(row_codes(a.v_plane, sequence, kv_head, slot),
                                                      row_scales(a.v_plane, sequence, kv_head, slot),
                                                      c);
                }
            }
        }
    };
    const int lane_key = ((lane & 16) ? 8 : 0) + ((lane & 8) ? 4 : 0) + ((lane & 4) ? 2 : 0) +
                         ((lane & 2) ? 1 : 0);
    if (lo < hi) { fetch(lo, min(kTile, hi - lo)); }
    for (int tile = lo; tile < hi; tile += kTile) {
        const int count = min(kTile, hi - tile);
        if (!values) {
            if constexpr (KC == KvCoding::F16) {
                *reinterpret_cast<uint4*>(&k_s[r][c * 8]) = next;
            } else {
                *reinterpret_cast<uint4*>(&k_s[r][c * 8]) = ops::kv128::chunk_decode<KC>(next);
            }
        } else {
            if constexpr (VC == KvCoding::F16) {
                *reinterpret_cast<uint4*>(&v_s[r][c * 8]) = next;
            } else {
                *reinterpret_cast<uint4*>(&v_s[r][c * 8]) = ops::kv128::chunk_decode<VC>(next);
            }
        }
        __syncthreads();
        if (tile + kTile < hi) { fetch(tile + kTile, min(kTile, hi - tile - kTile)); }
        float part[kTile], other[kTile];
#pragma unroll
        for (int kk = 0; kk < kTile; ++kk) {
            const uint2 word = *reinterpret_cast<const uint2*>(&k_s[kk][4 * lane]);
            const float2 f0  = __half22float2(*reinterpret_cast<const __half2*>(&word.x));
            const float2 f1  = __half22float2(*reinterpret_cast<const __half2*>(&word.y));
            const auto dot = [&](const Query& x) {
                return x.q[0] * f0.x + x.q[1] * f0.y + x.q[2] * f1.x + x.q[3] * f1.y;
            };
            part[kk] = dot(first);
            if constexpr (kRows == 2) { other[kk] = dot(second); }
        }
        const auto update = [&](Query& x, float (&dots)[kTile]) {
            const float score = key_reduce16(dots, lane);
            const float sc    = lane_key < count ? score : -INFINITY;
            float m_tile      = sc;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, o));
            }
            const float m_new = fmaxf(x.m, m_tile);
            const float scale = expf(x.m - m_new);
            const float p     = lane_key < count ? expf(sc - m_new) : 0.0f;
            x.l = x.l * scale + 0.5f * warp_sum(p); // two lanes per probability
            x.m = m_new;
#pragma unroll
            for (int j = 0; j < 4; ++j) { x.acc[j] *= scale; }
            return p;
        };
        const float p = update(first, part);
        float p2 = 0.0f;
        if constexpr (kRows == 2) { p2 = update(second, other); }
#pragma unroll
        for (int kk = 0; kk < kTile; ++kk) {
            const int src = ((kk & 8) ? 16 : 0) | ((kk & 4) ? 8 : 0) | ((kk & 2) ? 4 : 0) |
                            ((kk & 1) ? 2 : 0);
            const float pk = __shfl_sync(0xFFFFFFFFu, p, src);
            float pk2 = 0.0f;
            if constexpr (kRows == 2) { pk2 = __shfl_sync(0xFFFFFFFFu, p2, src); }
            const uint2 word = *reinterpret_cast<const uint2*>(&v_s[kk][4 * lane]);
            const float2 f0  = __half22float2(*reinterpret_cast<const __half2*>(&word.x));
            const float2 f1  = __half22float2(*reinterpret_cast<const __half2*>(&word.y));
            const auto add = [&](Query& x, float weight) {
                x.acc[0] += weight * f0.x;
                x.acc[1] += weight * f0.y;
                x.acc[2] += weight * f1.x;
                x.acc[3] += weight * f1.y;
            };
            add(first, pk);
            if constexpr (kRows == 2) { add(second, pk2); }
        }
        __syncthreads();
    }
    // Partials: [B][Hq][splits] rows of D, then [B][Hq][splits] (m, l) pairs.
    const std::int64_t rows = std::int64_t(a.batch) * a.query_heads * a.splits;
    const auto store = [&](const Query& x, int index) {
        const auto row = (std::int64_t(index) * a.query_heads + head) * a.splits + split;
        *reinterpret_cast<float4*>(a.partial + row * kD + 4 * lane) =
            make_float4(x.acc[0], x.acc[1], x.acc[2], x.acc[3]);
        if (lane == 0) {
            a.partial[rows * kD + 2 * row]     = x.m;
            a.partial[rows * kD + 2 * row + 1] = x.l;
        }
    };
    store(first, b);
    if constexpr (kRows == 2) { store(second, b + 1); }
}

// Block (head, row): merges one query head's splits, thread d the output's dimension d, and gates
// it. M = max_s m_s, l = sum_s l_s exp(m_s - M).
constexpr int kCombineThreads = kD; // at least the largest split count

__global__ void decode_combine_kernel(DecodeAttentionArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int head = blockIdx.x, b = blockIdx.y;
    const int d    = threadIdx.x;
    const std::int64_t rows  = std::int64_t(a.batch) * a.query_heads * a.splits;
    const std::int64_t first = (std::int64_t(b) * a.query_heads + head) * a.splits;
    const int position = a.positions[b];
    const int lo_all   = a.ring != 0 ? max(0, position - a.window + 1) : 0;
    const int n_all    = a.route
                             ? (a.route_gathered ? a.route[0] + (position - a.positions[0])
                                                 : a.route[0])
                             : position + 1 - lo_all;
    const int active   = decode_active_splits(n_all, a.splits);
    __shared__ float weight[kCombineThreads];
    __shared__ float max_s, inv_l;
    const int s0   = threadIdx.x;
    const float ms = s0 < active ? a.partial[rows * kD + 2 * (first + s0)] : -INFINITY;
    float m        = ms;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o)); }
    if ((threadIdx.x & 31) == 0) { weight[threadIdx.x >> 5] = m; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float all = -INFINITY;
        for (int w = 0; w < int(blockDim.x >> 5); ++w) { all = fmaxf(all, weight[w]); }
        max_s = all;
    }
    __syncthreads();
    const float w_s = ms != -INFINITY ? expf(ms - max_s) : 0.0f;
    const float l_s = w_s != 0.0f ? a.partial[rows * kD + 2 * (first + s0) + 1] * w_s : 0.0f;
    const float l   = block_sum(l_s);
    weight[threadIdx.x] = w_s;
    if (threadIdx.x == 0) { inv_l = 1.0f / l; }
    __syncthreads();
    float o = 0.0f;
    for (int s = 0; s < active; ++s) {
        const float w = weight[s];
        if (w != 0.0f) { o += a.partial[(first + s) * kD + d] * w; }
    }
    const int j   = head * kD + d;
    const float g = a.gate[std::int64_t(b) * a.gate_stride + j];
    a.out[std::int64_t(b) * a.query_heads * kD + j] = __float2bfloat16(o * inv_l * sigmoid(g));
}

// ---- Quantized KV planes ------------------------------------------------------------------------

constexpr int kStoreWarps = 4; // warps per block, one (row, head) each

template <KvCoding C>
__launch_bounds__(kStoreWarps * 32) __global__ void kv_store_kernel(KvStoreArgs a) {
    ninfer::pdl::arch_enter_glue();
    __shared__ float scratch[kStoreWarps][kD]; // Nvfp4G16's encoder: a warp's row
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int unit = blockIdx.x * kStoreWarps + warp;
    if (unit >= a.rows * a.heads) { return; }
    const int head     = unit % a.heads;
    const int r        = unit / a.heads;
    const int slot     = a.dst_slots != nullptr ? a.dst_slots[r] : a.dst_first + r;
    const int sequence = a.sequences != nullptr ? a.sequences[r] : a.sequence;
    const __half* src  = a.src + head * a.src_head_stride + std::int64_t(a.src_first + r) * kD;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { x[i] = __half2float(src[lane + 32 * i]); }
    if (a.dst.rotated) {
        ops::kv128::hadamard128(x, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) { x[i] = __fmul_rn(x[i], ops::kv128::kRotatedRowScale); }
    }
    ops::kv128::encode_row<C>(x, const_cast<std::uint8_t*>(row_codes(a.dst, sequence, head, slot)),
                              const_cast<std::uint8_t*>(row_scales(a.dst, sequence, head, slot)),
                              lane, scratch[warp]);
}

template <KvCoding C>
__global__ void kv_load_kernel(KvLoadArgs a) {
    ninfer::pdl::arch_enter();
    constexpr int kChunks = kD / 8;
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t n = std::int64_t(a.end - a.begin) * a.heads * kChunks;
    if (i >= n) { return; }
    const int c    = int(i % kChunks);
    const int head = int(i / kChunks % a.heads);
    const int row  = int(i / kChunks / a.heads);
    const int slot = a.begin + row;
    const int dst_slot = a.dst_begin >= 0 ? a.dst_begin + row : slot;
    *reinterpret_cast<uint4*>(a.dst + head * a.dst_head_stride + std::int64_t(dst_slot) * kD + 8 * c) =
        ops::kv128::chunk_word<C>(row_codes(a.src, a.sequence, head, slot),
                                  row_scales(a.src, a.sequence, head, slot), c);
}

} // namespace

void stage_host_kv(const HostKvStageArgs& args, cudaStream_t stream) {
    if (args.positions == nullptr && args.cells <= args.from_cell) { return; }
    if (!args.k_src || !args.v_src || !args.k_dst || !args.v_dst ||
        (args.positions == nullptr && args.cells <= 0) ||
        (args.positions != nullptr && args.rows <= 0) || args.heads <= 0 || args.head_dim != 128 ||
        args.src_slots <= 0 || args.dst_slots <= 0 ||
        args.dst_slots < args.src_slots) {
        throw std::invalid_argument("muse_glimmer stage_host_kv: invalid staging parameters");
    }
    // Every CTA computes the small row-position maximum; the copy itself remains parallel and
    // graph replay reads the positions written for this invocation.
    const std::int64_t max_cells = args.positions != nullptr ? args.dst_slots : args.cells;
    const std::int64_t words = std::max<std::int64_t>(0, max_cells - args.from_cell) *
                               args.heads * args.head_dim / 8;
    const int blocks = std::max(1, std::min(256, int((words + 1023) / 1024)));
    stage_host_kv_kernel<<<blocks, 256, 0, stream>>>(args);
    check_launch("stage_host_kv");
}

void embed(const TokenRows& table, const std::int32_t* ids, int tokens, float eps, float* h,
           __nv_bfloat16* raw, cudaStream_t stream) {
    if (tokens <= 0) { return; }
    ninfer::pdl::launch_arch(tokens, row_threads(table.k), 0, stream, embed_kernel, table, ids,
                             eps, h, raw);
    check_launch("embed");
}

void rms_norm(const float* x, const float* w, int hidden, int tokens, float eps,
              __nv_bfloat16* out, float* f32, cudaStream_t stream) {
    if (tokens <= 0) { return; }
    ninfer::pdl::launch_arch(tokens, row_threads(hidden), 0, stream, rms_norm_kernel, x, w, hidden,
                             eps, out, f32);
    check_launch("rms_norm");
}

void scatter_rows(const float* src, const std::int32_t* rows, int count, int hidden, float* h,
                  cudaStream_t stream) {
    if (count <= 0) { return; }
    ninfer::pdl::launch_arch(count, 256, 0, stream, scatter_rows_kernel, src, rows, hidden, h);
    check_launch("scatter_rows");
}

__global__ void gather_bf16_rows_kernel(const __nv_bfloat16* __restrict__ src,
                                        const std::int32_t* __restrict__ ids,
                                        __nv_bfloat16* __restrict__ dst, int values) {
    ninfer::pdl::arch_enter_glue();
    const int row = blockIdx.x;
    const uint4* in = reinterpret_cast<const uint4*>(src + std::int64_t(ids[row]) * values);
    uint4* out      = reinterpret_cast<uint4*>(dst + std::int64_t(row) * values);
    const int chunks = values / 8;
    for (int j = threadIdx.x; j < chunks; j += blockDim.x) { out[j] = in[j]; }
}

void gather_bf16_rows(const __nv_bfloat16* src, const std::int32_t* ids, __nv_bfloat16* dst,
                      int rows, int values, cudaStream_t stream) {
    if (rows <= 0) { return; }
    if (values <= 0 || values % 8 != 0) {
        throw std::invalid_argument("gather_bf16_rows: values must be a positive multiple of 8");
    }
    ninfer::pdl::launch_arch(rows, 128, 0, stream, gather_bf16_rows_kernel, src, ids, dst, values);
    check_launch("gather_bf16_rows");
}

__global__ void mask_invalid_logit_rows_kernel(float* logits, const std::int32_t* valid, int rows,
                                               int columns) {
    ninfer::pdl::arch_enter();
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || valid[r] != 0) { return; }
    for (int c = 0; c < columns; ++c) {
        logits[std::int64_t(c) * rows + r] = -INFINITY;
    }
}

void mask_invalid_logit_rows(float* logits, const std::int32_t* valid, int rows, int columns,
                             cudaStream_t stream) {
    if (rows <= 0 || columns <= 0) { return; }
    ninfer::pdl::launch_arch((rows + 255) / 256, 256, 0, stream, mask_invalid_logit_rows_kernel,
                             logits, valid, rows, columns);
    check_launch("mask_invalid_logit_rows");
}

void tail(const TailArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0) { return; }
    if (args.lora.count) {
        ninfer::pdl::launch_arch(args.tokens, row_threads(args.hidden), 0, stream,
                                 tail_kernel<true>, args);
    } else {
        ninfer::pdl::launch_arch(args.tokens, row_threads(args.hidden), 0, stream,
                                 tail_kernel<false>, args);
    }
    check_launch("tail");
}

void qkv_post(const QkvArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0) { return; }
    const dim3 grid(args.tokens, args.query_heads + args.kv_heads, 1);
    ninfer::pdl::launch_arch(grid, kD / 2, 0, stream, qkv_post_kernel, args);
    check_launch("qkv_post");
}

void gate(const GateArgs& args, cudaStream_t stream) {
    if (args.tokens <= 0) { return; }
    const dim3 grid(blocks_for(args.width, 256), args.tokens, 1);
    ninfer::pdl::launch_arch(grid, 256, 0, stream, gate_kernel, args);
    check_launch("gate");
}

void build_mask(__half* mask, int tokens, int slots, int first, int ring, int window,
                cudaStream_t stream, const std::int32_t* starts, int shared) {
    const dim3 grid(blocks_for(slots, 256), tokens, 1);
    ninfer::pdl::launch_arch(grid, 256, 0, stream, build_mask_kernel, mask, tokens, slots, first,
                             ring, window, starts, shared);
    check_launch("build_mask");
}

void build_route_mask(__half* mask, int tokens, int slots, const std::int32_t* route,
                      cudaStream_t stream) {
    const dim3 grid(blocks_for(slots, 256), tokens, 1);
    ninfer::pdl::launch_arch(grid, 256, 0, stream, build_route_mask_kernel, mask, tokens, slots,
                             route);
    check_launch("build_route_mask");
}

void ring_copy(const RingCopyArgs& a, cudaStream_t stream) {
    if (a.end <= a.begin) { return; }
    if (a.head_dim % 8 != 0) { throw std::invalid_argument("muse_glimmer ring_copy: head width"); }
    ninfer::pdl::launch_arch(dim3(a.end - a.begin, a.kv_heads, 1), 64, 0, stream, ring_copy_kernel,
                             a);
    check_launch("ring_copy");
}

void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream) {
    if (n <= 0) { return; }
    ninfer::pdl::launch_arch(blocks_for(n, 256), 256, 0, stream, f32_to_bf16_kernel, in, out, n);
    check_launch("f32_to_bf16");
}

void swiglu(const float* x, int tokens, int width, __nv_bfloat16* out, cudaStream_t stream) {
    if (tokens <= 0) { return; }
    const dim3 grid(blocks_for(width, 256), tokens, 1);
    ninfer::pdl::launch_arch(grid, 256, 0, stream, swiglu_kernel, x, width, out);
    check_launch("swiglu");
}

void softcap(const float* plane, int stride, int vocab, int columns, float multiplier, float cap,
             __nv_bfloat16* out, cudaStream_t stream) {
    if (columns <= 0) { return; }
    const dim3 grid(blocks_for(vocab, 256), columns, 1);
    ninfer::pdl::launch_arch(grid, 256, 0, stream, softcap_kernel, plane, stride, vocab,
                             multiplier, cap, out);
    check_launch("softcap");
}

std::size_t decode_attention_workspace_floats(int batch, int query_heads, int splits) {
    const std::size_t rows = std::size_t(batch) * query_heads * splits;
    return rows * kD + 2 * rows;
}

// A thread owns one vector of one head in a single plane for the entire path.
// The source rows increase strictly, so an earlier write cannot overwrite a later read.
__global__ void compact_tree_kernel(TreeCommit a) {
    ninfer::pdl::arch_enter();
    const auto& layer = a.layers[blockIdx.x];
    const int h = blockIdx.y / 2;
    auto* plane = (blockIdx.y & 1 ? layer.values : layer.keys) + h * layer.stride;
    auto* vectors = reinterpret_cast<uint4*>(plane) + threadIdx.x;
    for (int i = 1; i < a.count; ++i) {
        if (a.path[i] == i) { continue; }
        int dst = a.base + i, src = a.base + a.path[i];
        if (layer.ring) {
            dst %= layer.ring;
            src %= layer.ring;
        }
        vectors[dst * (kD / 8)] = vectors[src * (kD / 8)];
    }
}

void compact_tree(const TreeCommit& args, cudaStream_t stream) {
    ninfer::pdl::launch_arch(dim3(args.blocks, 2 * args.heads), kD / 8, 0, stream,
                             compact_tree_kernel, args);
    check_launch("compact_tree");
}

void decode_attention(const DecodeAttentionArgs& args, cudaStream_t stream) {
    if (args.query_heads != kGroup * args.kv_heads || args.gate == nullptr || args.splits < 1 ||
        args.splits > kCombineThreads) {
        throw std::invalid_argument("muse_glimmer decode attention: sixteen query heads per KV "
                                    "head, a gate and 1..128 splits");
    }
    if (args.batch <= 0) { return; }
    const dim3 grid(args.batch, args.kv_heads, args.splits);
    const KvCoding kc = args.k_plane.coding, vc = args.v_plane.coding;
    if (args.paths) {
        if (kc != KvCoding::F16 || vc != KvCoding::F16 || args.batch > 32) {
            throw std::invalid_argument("tree attention needs F16 and at most 32 rows");
        }
        ninfer::pdl::launch_arch(grid, kDecodeThreads, 0, stream,
            decode_attention_kernel<KvCoding::F16, KvCoding::F16, SplitRows::Single, true>, args);
    } else if (kc == KvCoding::F16 && vc == KvCoding::F16) {
        if (args.pair_rows && args.batch >= 2) {
            const dim3 pairs(args.batch / 2, args.kv_heads, args.splits);
            ninfer::pdl::launch_arch(
                pairs, kDecodeThreads, 0, stream,
                decode_attention_kernel<KvCoding::F16, KvCoding::F16, SplitRows::Pair>, args);
            ninfer::pdl::launch_arch(
                grid, kDecodeThreads, 0, stream,
                decode_attention_kernel<KvCoding::F16, KvCoding::F16, SplitRows::Remainder>, args);
        } else {
            ninfer::pdl::launch_arch(
                grid, kDecodeThreads, 0, stream,
                decode_attention_kernel<KvCoding::F16, KvCoding::F16>, args);
        }
    } else if (args.ring != 0) {
        throw std::invalid_argument("muse_glimmer decode attention: quantized planes are linear "
                                    "caches");
    } else if (kc == KvCoding::Int8G64 && vc == KvCoding::Int8G64) {
        constexpr auto code = KvCoding::Int8G64;
        if (args.pair_rows && args.batch >= 2) {
            const dim3 pairs(args.batch / 2, args.kv_heads, args.splits);
            ninfer::pdl::launch_arch(pairs, kDecodeThreads, 0, stream,
                                     decode_attention_kernel<code, code, SplitRows::Pair>, args);
            ninfer::pdl::launch_arch(grid, kDecodeThreads, 0, stream,
                                     decode_attention_kernel<code, code, SplitRows::Remainder>, args);
        } else {
            ninfer::pdl::launch_arch(grid, kDecodeThreads, 0, stream,
                                     decode_attention_kernel<code, code>, args);
        }
    } else if (kc == KvCoding::Int8G64 && vc == KvCoding::Int4G32) {
        ninfer::pdl::launch_arch(grid, kDecodeThreads, 0, stream,
                                 decode_attention_kernel<KvCoding::Int8G64, KvCoding::Int4G32>,
                                 args);
    } else if (kc == KvCoding::Lloyd4 && vc == KvCoding::Int4G32) {
        ninfer::pdl::launch_arch(grid, kDecodeThreads, 0, stream,
                                 decode_attention_kernel<KvCoding::Lloyd4, KvCoding::Int4G32>,
                                 args);
    } else if (kc == KvCoding::Fp8Row && vc == KvCoding::Fp8Row) {
        ninfer::pdl::launch_arch(grid, kDecodeThreads, 0, stream,
                                 decode_attention_kernel<KvCoding::Fp8Row, KvCoding::Fp8Row>,
                                 args);
    } else if (kc == KvCoding::Nvfp4G16 && vc == KvCoding::Nvfp4G16) {
        ninfer::pdl::launch_arch(grid, kDecodeThreads, 0, stream,
                                 decode_attention_kernel<KvCoding::Nvfp4G16, KvCoding::Nvfp4G16>,
                                 args);
    } else if (kc == KvCoding::Fp8Row && vc == KvCoding::Nvfp4G16) {
        ninfer::pdl::launch_arch(grid, kDecodeThreads, 0, stream,
                                 decode_attention_kernel<KvCoding::Fp8Row, KvCoding::Nvfp4G16>,
                                 args);
    } else if (kc == KvCoding::Mxfp8 && vc == KvCoding::Mxfp8) {
        ninfer::pdl::launch_arch(grid, kDecodeThreads, 0, stream,
                                 decode_attention_kernel<KvCoding::Mxfp8, KvCoding::Mxfp8>, args);
    } else if (kc == KvCoding::Int4E8 && vc == KvCoding::Int4G32) {
        ninfer::pdl::launch_arch(grid, kDecodeThreads, 0, stream,
                                 decode_attention_kernel<KvCoding::Int4E8, KvCoding::Int4G32>,
                                 args);
    } else if (kc == KvCoding::RootE8 && vc == KvCoding::Int4G32) {
        ninfer::pdl::launch_arch(grid, kDecodeThreads, 0, stream,
                                 decode_attention_kernel<KvCoding::RootE8, KvCoding::Int4G32>,
                                 args);
    } else {
        throw std::invalid_argument("muse_glimmer decode attention: no kernel for these KV "
                                    "codings");
    }
    check_launch("decode_attention");
    ninfer::pdl::launch_arch(dim3(args.query_heads, args.batch, 1), kCombineThreads, 0, stream,
                             decode_combine_kernel, args);
    check_launch("decode_combine");
}

void kv_store(const KvStoreArgs& args, cudaStream_t stream) {
    const int units = args.rows * args.heads;
    if (units <= 0) { return; }
    const dim3 grid((units + kStoreWarps - 1) / kStoreWarps), block(kStoreWarps * 32);
    switch (args.dst.coding) {
    case KvCoding::Int8G64:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::Int8G64>, args);
        break;
    case KvCoding::Int4G32:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::Int4G32>, args);
        break;
    case KvCoding::Lloyd4:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::Lloyd4>, args);
        break;
    case KvCoding::Mxfp8:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::Mxfp8>, args);
        break;
    case KvCoding::Fp8Row:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::Fp8Row>, args);
        break;
    case KvCoding::Nvfp4G16:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::Nvfp4G16>, args);
        break;
    case KvCoding::Int4E8:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::Int4E8>, args);
        break;
    case KvCoding::RootE8:
        ninfer::pdl::launch_arch(grid, block, 0, stream, kv_store_kernel<KvCoding::RootE8>, args);
        break;
    default: throw std::invalid_argument("muse_glimmer kv_store: not a Muse Glimmer plane coding");
    }
    check_launch("kv_store");
}

void kv_load(const KvLoadArgs& args, cudaStream_t stream) {
    const std::int64_t n = std::int64_t(args.end - args.begin) * args.heads * (kD / 8);
    if (n <= 0) { return; }
    const unsigned grid = blocks_for(n, 256);
    switch (args.src.coding) {
    case KvCoding::Int8G64:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::Int8G64>, args);
        break;
    case KvCoding::Int4G32:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::Int4G32>, args);
        break;
    case KvCoding::Lloyd4:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::Lloyd4>, args);
        break;
    case KvCoding::Mxfp8:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::Mxfp8>, args);
        break;
    case KvCoding::Fp8Row:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::Fp8Row>, args);
        break;
    case KvCoding::Nvfp4G16:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::Nvfp4G16>, args);
        break;
    case KvCoding::Int4E8:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::Int4E8>, args);
        break;
    case KvCoding::RootE8:
        ninfer::pdl::launch_arch(grid, 256, 0, stream, kv_load_kernel<KvCoding::RootE8>, args);
        break;
    default: throw std::invalid_argument("muse_glimmer kv_load: not a Muse Glimmer plane coding");
    }
    check_launch("kv_load");
}

__global__ void gather_kv_kernel(GatherKvArgs a) {
    const int p_out = blockIdx.x * 8 + (threadIdx.x >> 4);
    const int c     = threadIdx.x & 15;
    const int head  = blockIdx.y;
    const int n_all = a.preload ? min(a.coarse_pages[0], a.coarse_tokens) : a.route[0];
    if (p_out >= n_all) { return; }
    const int position = a.preload ? 0 : a.positions[0];
    const int selected = n_all - (position % 4 + 1);
    int src_pos = p_out;
    if (selected < position - position % 4) {
        src_pos = p_out < selected ? a.route[1 + p_out / 4] * 4 + p_out % 4
                                   : position - position % 4 + (p_out - selected);
    }
    if (a.preload) src_pos = a.coarse_pages[1 + p_out / 4] * 4 + p_out % 4;
    const bool local = a.local_k && src_pos < min(a.coarse_pages[0], a.coarse_tokens);
    const auto* src_k = local ? a.local_k : a.src_k;
    const auto* src_v = local ? a.local_v : a.src_v;
    const std::int64_t src_off =
        std::int64_t(head) * (local ? std::int64_t(a.coarse_tokens) * kD : a.src_head_stride) +
        std::int64_t(src_pos) * kD + c * 8;
    const std::int64_t dst_off =
        std::int64_t(head) * a.dst_head_stride + std::int64_t(p_out) * kD + c * 8;
    *reinterpret_cast<uint4*>(a.dst_k + dst_off) = *reinterpret_cast<const uint4*>(src_k + src_off);
    *reinterpret_cast<uint4*>(a.dst_v + dst_off) = *reinterpret_cast<const uint4*>(src_v + src_off);
}

void gather_kv(const GatherKvArgs& args, cudaStream_t stream) {
    if (args.max_tokens <= 0 || args.kv_heads <= 0) { return; }
    const dim3 grid((args.max_tokens + 7) / 8, args.kv_heads, 1);
    ninfer::pdl::launch_arch(grid, 128, 0, stream, gather_kv_kernel, args);
    check_launch("gather_kv");
}

template <KvCoding KC, KvCoding VC>
__global__ void gather_quant_kv_kernel(GatherQuantKvArgs a) {
    const int p_out = blockIdx.x * 8 + (threadIdx.x >> 4);
    const int c     = threadIdx.x & 15;
    const int head  = blockIdx.y;
    const int n_all = a.route[0];
    if (p_out >= n_all) { return; }
    const int position = a.positions[0];
    const int selected = n_all - (position % 4 + 1);
    int src_pos = p_out;
    if (selected < position - position % 4) {
        src_pos = p_out < selected ? a.route[1 + p_out / 4] * 4 + p_out % 4
                                   : position - position % 4 + (p_out - selected);
    }
    const uint4 kw = ops::kv128::chunk_word<KC>(
        row_codes(a.k_plane, 0, head, src_pos),
        row_scales(a.k_plane, 0, head, src_pos), c);
    const uint4 vw = ops::kv128::chunk_word<VC>(
        row_codes(a.v_plane, 0, head, src_pos),
        row_scales(a.v_plane, 0, head, src_pos), c);
    const std::int64_t dst_off =
        std::int64_t(head) * a.dst_head_stride + std::int64_t(p_out) * kD + c * 8;
    *reinterpret_cast<uint4*>(a.dst_k + dst_off) = kw;
    *reinterpret_cast<uint4*>(a.dst_v + dst_off) = vw;
}

template <KvCoding KC, KvCoding VC>
void launch_gather_quant_kv(const GatherQuantKvArgs& args, const dim3& grid, cudaStream_t stream) {
    ninfer::pdl::launch_arch(grid, 128, 0, stream, gather_quant_kv_kernel<KC, VC>, args);
}

template <KvCoding KC>
void launch_gather_quant_v(const GatherQuantKvArgs& args, const dim3& grid, cudaStream_t stream) {
    switch (args.v_plane.coding) {
    case KvCoding::Int8G64: launch_gather_quant_kv<KC, KvCoding::Int8G64>(args, grid, stream); break;
    case KvCoding::Int4G32: launch_gather_quant_kv<KC, KvCoding::Int4G32>(args, grid, stream); break;
    case KvCoding::Lloyd4: launch_gather_quant_kv<KC, KvCoding::Lloyd4>(args, grid, stream); break;
    case KvCoding::Mxfp8: launch_gather_quant_kv<KC, KvCoding::Mxfp8>(args, grid, stream); break;
    case KvCoding::Fp8Row: launch_gather_quant_kv<KC, KvCoding::Fp8Row>(args, grid, stream); break;
    case KvCoding::Nvfp4G16:
        launch_gather_quant_kv<KC, KvCoding::Nvfp4G16>(args, grid, stream);
        break;
    case KvCoding::Int4E8: launch_gather_quant_kv<KC, KvCoding::Int4E8>(args, grid, stream); break;
    case KvCoding::RootE8: launch_gather_quant_kv<KC, KvCoding::RootE8>(args, grid, stream); break;
    default: throw std::invalid_argument("muse_glimmer gather_quant_kv: invalid V coding");
    }
}

void gather_quant_kv(const GatherQuantKvArgs& args, cudaStream_t stream) {
    if (args.max_tokens <= 0 || args.kv_heads <= 0) { return; }
    const dim3 grid((args.max_tokens + 7) / 8, args.kv_heads, 1);
    switch (args.k_plane.coding) {
    case KvCoding::Int8G64:
        launch_gather_quant_v<KvCoding::Int8G64>(args, grid, stream);
        break;
    case KvCoding::Int4G32:
        launch_gather_quant_v<KvCoding::Int4G32>(args, grid, stream);
        break;
    case KvCoding::Lloyd4:
        launch_gather_quant_v<KvCoding::Lloyd4>(args, grid, stream);
        break;
    case KvCoding::Mxfp8:
        launch_gather_quant_v<KvCoding::Mxfp8>(args, grid, stream);
        break;
    case KvCoding::Fp8Row:
        launch_gather_quant_v<KvCoding::Fp8Row>(args, grid, stream);
        break;
    case KvCoding::Nvfp4G16:
        launch_gather_quant_v<KvCoding::Nvfp4G16>(args, grid, stream);
        break;
    case KvCoding::Int4E8:
        launch_gather_quant_v<KvCoding::Int4E8>(args, grid, stream);
        break;
    case KvCoding::RootE8:
        launch_gather_quant_v<KvCoding::RootE8>(args, grid, stream);
        break;
    default: throw std::invalid_argument("muse_glimmer gather_quant_kv: invalid K coding");
    }
    check_launch("gather_quant_kv");
}

__device__ __forceinline__ void gather_route_quant_row(const KvPlaneView& src,
                                                       const KvPlaneView& dst, int head,
                                                       int src_pos, int dst_pos, int c) {
    const std::uint8_t* src_codes  = row_codes(src, 0, head, src_pos);
    const std::uint8_t* src_scales = row_scales(src, 0, head, src_pos);
    std::uint8_t* dst_codes  = const_cast<std::uint8_t*>(row_codes(dst, 0, head, dst_pos));
    std::uint8_t* dst_scales = const_cast<std::uint8_t*>(row_scales(dst, 0, head, dst_pos));
    if (c < 8) {
        *reinterpret_cast<uint4*>(dst_codes + c * 16) =
            *reinterpret_cast<const uint4*>(src_codes + c * 16);
    }
    if (c == 0) {
        *reinterpret_cast<unsigned*>(dst_scales) = *reinterpret_cast<const unsigned*>(src_scales);
    }
}

__global__ void gather_route_quant_kernel(GatherRouteQuantArgs a) {
    ninfer::pdl::arch_enter_glue();
    const int p_out = blockIdx.x * 16 + (threadIdx.x >> 3);
    const int c     = threadIdx.x & 7;
    const int head  = blockIdx.y;
    const int n_all = a.route[0];
    if (p_out >= n_all) { return; }
    const int position = a.positions[0];
    const int selected = n_all - (position % 4 + 1);
    int src_pos = p_out;
    if (selected < position - position % 4) {
        src_pos = p_out < selected ? a.route[1 + p_out / 4] * 4 + p_out % 4
                                   : position - position % 4 + (p_out - selected);
    }
    gather_route_quant_row(a.k_src, a.k_dst, head, src_pos, p_out, c);
    gather_route_quant_row(a.v_src, a.v_dst, head, src_pos, p_out, c);
}

void gather_route_quant(const GatherRouteQuantArgs& args, cudaStream_t stream) {
    if (args.max_tokens <= 0 || args.kv_heads <= 0) { return; }
    if (args.k_src.coding != KvCoding::Int8G64 || args.v_src.coding != KvCoding::Int8G64 ||
        args.k_dst.coding != KvCoding::Int8G64 || args.v_dst.coding != KvCoding::Int8G64) {
        throw std::invalid_argument("muse_glimmer gather_route_quant needs Int8G64 planes");
    }
    const dim3 grid((args.max_tokens + 15) / 16, args.kv_heads, 1);
    ninfer::pdl::launch_arch(grid, 128, 0, stream, gather_route_quant_kernel, args);
    check_launch("gather_route_quant");
}

__global__ void sum64_quant_slots_kernel(KvPlaneView plane, float* sums, int slot0,
                                         int first_block, int rows, int H) {
    const int b           = first_block + int(blockIdx.x);
    const int h           = int(blockIdx.y);
    const int d           = int(threadIdx.x);
    const int slot_block  = slot0 + int(blockIdx.x) * 64;
    const int first_pos   = b * 64;
    const int end         = min((b + 1) * 64, rows);
    const int group       = d / 64;
    float sum             = 0.0f;
    for (int i = first_pos; i < end; ++i) {
        const int slot = slot_block + (i - first_pos);
        const std::int8_t code =
            reinterpret_cast<const std::int8_t*>(row_codes(plane, 0, h, slot))[d];
        const __half scale = reinterpret_cast<const __half*>(row_scales(plane, 0, h, slot))[group];
        sum += float(code) * __half2float(scale);
    }
    sums[(std::size_t(blockIdx.x) * H + h) * 128 + d] = sum;
}

void mean_k_sum_blocks_slots_quant(const KvPlaneView& k_plane, float* sums, int slot0,
                                   int first_block, int blocks, int rows, int heads,
                                   cudaStream_t stream) {
    if (blocks <= 0) { return; }
    if (k_plane.coding != KvCoding::Int8G64) {
        throw std::invalid_argument("mean_k_sum_blocks_slots_quant needs an Int8G64 plane");
    }
    sum64_quant_slots_kernel<<<dim3(blocks, heads), 128, 0, stream>>>(k_plane, sums, slot0,
                                                                     first_block, rows, heads);
    check_launch("mean_k_sum_blocks_slots_quant");
}

__global__ void rotate_k_rows_kernel(__half* k, const int* slots, int rows, int kv_heads,
                                     std::int64_t head_stride) {
    const int row  = blockIdx.x;
    const int head = blockIdx.y;
    if (row >= rows) { return; }
    const int lane = threadIdx.x;
    const int slot = slots[row];
    __half* base = k + std::int64_t(head) * head_stride + std::int64_t(slot) * kD;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { x[i] = __half2float(base[lane + 32 * i]); }
    ops::kv128::hadamard128(x, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        base[lane + 32 * i] =
            __float2half_rn(__fmul_rn(x[i], ops::kv128::kRotatedRowScale));
    }
}

void rotate_k_rows(__half* k, const int* slots, int rows, int kv_heads,
                   std::int64_t head_stride, cudaStream_t stream) {
    if (rows <= 0 || kv_heads <= 0) { return; }
    rotate_k_rows_kernel<<<dim3(rows, kv_heads), 32, 0, stream>>>(k, slots, rows, kv_heads,
                                                                  head_stride);
    check_launch("rotate_k_rows");
}

__global__ void capture_decode_q_kernel(const float* q, float* out, const int* positions, int rows,
                                        int q_floats, int ring_slots) {
    const int r = int(blockIdx.y);
    if (r >= rows) { return; }
    const int slot = ring_slots > 0 ? positions[r] % ring_slots : r;
    const float* src = q + std::size_t(r) * q_floats;
    float* dst       = out + std::size_t(slot) * q_floats;
    for (int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); i < q_floats;
         i += int(blockDim.x) * int(gridDim.x)) {
        dst[i] = src[i];
    }
}

void capture_decode_q(const float* q, float* out, const int* positions, int rows, int q_floats,
                      int ring_slots, cudaStream_t stream) {
    if (!q || !out || rows <= 0 || q_floats <= 0) { return; }
    const int blocks = (q_floats + 255) / 256;
    capture_decode_q_kernel<<<dim3(blocks, rows), 256, 0, stream>>>(q, out, positions, rows,
                                                                    q_floats, ring_slots);
    check_launch("capture_decode_q");
}

__global__ void commit_decode_q_kernel(const float* temp, float* ring, int layers, int kept,
                                       int start_position, int ring_slots, int temp_rows,
                                       int q_floats) {
    const int r = int(blockIdx.x);
    const int layer = int(blockIdx.y);
    if (r >= kept || layer >= layers) { return; }
    const int slot = (start_position + r) % ring_slots;
    const float* src =
        temp + (std::size_t(layer) * std::size_t(temp_rows) + std::size_t(r)) * q_floats;
    float* dst = ring + (std::size_t(layer) * std::size_t(ring_slots) + std::size_t(slot)) *
                           std::size_t(q_floats);
    for (int i = int(threadIdx.x); i < q_floats; i += int(blockDim.x)) { dst[i] = src[i]; }
}

void commit_decode_q(const float* temp, float* ring, int layers, int kept, int start_position,
                     int ring_slots, int temp_rows, int q_floats, cudaStream_t stream) {
    if (!temp || !ring || layers <= 0 || kept <= 0 || ring_slots <= 0 || temp_rows <= 0 ||
        q_floats <= 0) {
        return;
    }
    commit_decode_q_kernel<<<dim3(kept, layers), 256, 0, stream>>>(
        temp, ring, layers, kept, start_position, ring_slots, temp_rows, q_floats);
    check_launch("commit_decode_q");
}

} // namespace ninfer::models::muse_glimmer::kernels

#include "mean_k.cuh"

namespace ninfer::models::muse_glimmer::kernels {
void mean_k_sum_blocks(const __half* k, float* sums, int first_block, int blocks, int rows,
                       int heads, int stride, cudaStream_t stream) {
    glimmer_mean::sum_blocks(reinterpret_cast<const half*>(k), sums, first_block, blocks, rows,
                             heads, stride, stream);
}
void mean_k_sum_blocks_stage(const __half* k, float* sums, int src_block_base, int first_block,
                             int blocks, int rows, int heads, int stride, cudaStream_t stream) {
    glimmer_mean::sum_blocks_stage(reinterpret_cast<const half*>(k), sums, src_block_base,
                                   first_block, blocks, rows, heads, stride, stream);
}
void mean_k_sum_blocks_slots(const __half* k, float* sums, int slot0, int first_block, int blocks,
                             int rows, int heads, std::int64_t stride, cudaStream_t stream) {
    glimmer_mean::sum_blocks_slots(reinterpret_cast<const half*>(k), sums, slot0, first_block,
                                   blocks, rows, heads, stride, stream);
}
const int* mean_k_route(int* ids, const int* pos, int budget, int reserve, cudaStream_t stream) {
    return glimmer_mean::route(ids, pos, budget, reserve, stream);
}
} // namespace ninfer::models::muse_glimmer::kernels
