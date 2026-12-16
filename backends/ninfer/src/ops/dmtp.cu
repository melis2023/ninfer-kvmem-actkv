#include "ninfer/ops/dmtp.h"
#include "core/device_launch.h"
#include "ops/common/rope_angle.cuh"

#include <cuda_bf16.h>
#include <cmath>

namespace ninfer::ops::dmtp {
namespace {

using B = __nv_bfloat16;

B* data(const Tensor& t) { return static_cast<B*>(t.data); }

__device__ float bf(float x) { return float(B(x)); }

__device__ float sig(float x) { return 1.f / (1.f + expf(-x)); }

__device__ float sum(float v) {
    for (int i = 16; i; i /= 2) v += __shfl_xor_sync(0xffffffff, v, i);
    return v;
}

__global__ void norm(B* x, B* g, B* y) {
    constexpr int w = 2048, rows = 4;
    int r   = blockIdx.x;
    int b   = r * w;
    float v = 0;
    for (int i = threadIdx.x; i < w; i += 256) {
        float a = x[b + i];
        v       = fmaf(a, a, v);
    }
    __shared__ float a[8];
    v = sum(v);
    if (threadIdx.x % 32 == 0) a[threadIdx.x / 32] = v;
    __syncthreads();
    int lane = threadIdx.x % 32;
    float f  = rsqrtf(sum(lane < 8 ? a[lane] : 0.f) / w + 1e-6f);
    for (int i = threadIdx.x; i < w; i += 256)
        y[b + i] = B(float(x[b + i]) * f * (1.f + float(g[(r % rows) * w + i])));
}

__global__ void repeat4(B* x, B* residual, B* y) {
    int i   = blockIdx.x * 256 + threadIdx.x;
    int col = i / 8192, j = i % 2048;
    y[i] = col == 1 ? B(float(x[col * 2048 + j]) + float(residual[j])) : x[col * 2048 + j];
}

__global__ void silu(B* x) {
    int i   = blockIdx.x * 256 + threadIdx.x;
    float a = float(x[i]) * .25f;
    x[i]    = B(a * sig(a));
}

__global__ void mix_streams(B* x, B* gate, B* out) {
    int i   = blockIdx.x * 256 + threadIdx.x;
    float z = 0;
    for (int c = 0; c < 4; c++) {
        int j = (i / 2048) * 8192 + c * 2048 + i % 2048;
        z += bf(bf(sig(gate[j])) * float(x[j]));
    }
    out[i] = B(z * .25f);
}

__global__ void conv(B* x, B* y, B* base, B* coeff, int phase) {
    int i = blockIdx.x * 256 + threadIdx.x, t = i / 2048, j = i % 2048;
    int h = phase * 4096 + j, p = t * 512 + phase * 256 + j / 16;
    float z = bf(float(x[i]) * bf(float(base[h]) + float(coeff[p])));
    if (t) z += bf(float(x[i - 2048]) * bf(float(base[h + 2048]) + float(coeff[p + 128])));
    y[i] = B(z);
}

__global__ void add(B* x, B* y, B* g, bool mlp) {
    int i   = blockIdx.x * 256 + threadIdx.x;
    float a = y[(i / 8192) * 2048 + i % 2048];
    if (mlp) a = fminf(1000.f, fmaxf(-1000.f, a));
    x[i] = B(float(x[i]) + bf(a * bf(2 * sig(.25f * float(g[i / 2048])))));
}

__global__ void gateact(B* a, B* b) {
    int i = blockIdx.x * 256 + threadIdx.x;
    a[i]  = B(float(a[i]) * sig(a[i]) * float(b[i]));
}

__global__ void prepare_ids(const int* pair, int stride, int* ids) {
    int t  = threadIdx.x;
    ids[t] = t < 2 ? pair[t * stride] : 248279 + t;
}

__global__ void scatter_ids(const int* drafts, int* result, int stride) {
    result[threadIdx.x * stride] = drafts[threadIdx.x];
}

struct History {
    B *k, *v;
    int pitch, capacity;

    __device__ int offset(int lane, int head, int position) const {
        return ((lane * 2 + head) * pitch + position % capacity) * 256;
    }
};

History view(const CyclicKVCacheLayerView& cache) {
    return {data(cache.k), data(cache.v), int(cache.padded_capacity), int(cache.capacity)};
}

__device__ void rotate_pair(B* destination, const B* source, int p, int i) {
    float c, s;
    rope_sincos(float(p), powf(1e7f, -float(i) / 32.f), &s, &c);
    float a = source[i], b = source[i + 32];
    destination[i]      = B(a * c - b * s);
    destination[i + 32] = B(a * s + b * c);
}

__global__ void commit(History cache, const B* k, const B* v, const int* positions,
                       const int* counts, const int* lanes, int width) {
    int col = blockIdx.x / 2, head = blockIdx.x % 2, row = col / width, t = col % width;
    if (t >= counts[row] || t + cache.capacity < counts[row]) return;
    int pos = positions[col], i = threadIdx.x;
    int dst = cache.offset(lanes[row], head, pos), src = blockIdx.x * 256;
    if (i < 32) rotate_pair(cache.k + dst, k + src, pos, i);
    if (i >= 64) cache.k[dst + i] = k[src + i];
    cache.v[dst + i] = v[src + i];
}

__global__ void rotate_block(B* query, B* key, const int* frontier) {
    int h = blockIdx.x % 18, col = blockIdx.x / 18;
    B* x = h < 16 ? query + (col * 16 + h) * 256 : key + (col * 2 + h - 16) * 256;
    rotate_pair(x, x, *frontier + col, threadIdx.x);
}

// A warp reduces each dot product. Eight warps split the visible keys, then merge
// their online softmax sums with one common maximum. Every warp sees a temporary key.
__global__ void attend(History history, const B* query, const B* keys, const B* values,
                       const B* gate, const int* frontier, const int* lane, bool window, B* out) {
    int warp = threadIdx.x / 32, i = threadIdx.x % 32, h = blockIdx.x % 16 / 8;
    int base = blockIdx.x * 256, n = *frontier;
    int first   = window ? max(0, n + int(blockIdx.x / 16) - 2048) : 0;
    float total = 0, m = -INFINITY, z[8] = {}, q[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) q[j] = query[base + j * 32 + i];
    for (int t = first + warp; t < n + 8; t += 8) {
        int offset     = t < n ? history.offset(*lane, h, t) : ((t - n) * 2 + h) * 256;
        const B* key   = (t < n ? history.k : keys) + offset;
        const B* value = (t < n ? history.v : values) + offset;
        float score    = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) score += float(key[j * 32 + i]) * q[j];
        score    = sum(score) * .0625f;
        float mx = fmaxf(m, score), old = expf(m - mx), p = expf(score - mx);
        total = total * old + p;
        m     = mx;
#pragma unroll
        for (int j = 0; j < 8; ++j) z[j] = z[j] * old + p * float(value[j * 32 + i]);
    }
    __shared__ float maxima[8], totals[8], partial[8][256];
    if (!i) {
        maxima[warp] = m;
        totals[warp] = total;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) partial[warp][j * 32 + i] = z[j];
    __syncthreads();
    float mx = maxima[0];
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, maxima[w]);
    float num = 0, den = 0;
    for (int w = 0; w < 8; ++w) {
        float factor = expf(maxima[w] - mx);
        num += factor * partial[w][threadIdx.x];
        den += factor * totals[w];
    }
    int at  = base + threadIdx.x;
    out[at] = B(bf(num / den) * bf(sig(float(gate[at]))));
}
} // namespace

void tokens(const int* pair, int stride, Tensor& ids, cudaStream_t stream) {
    prepare_ids<<<1, 8, 0, stream>>>(pair, stride, static_cast<int*>(ids.data));
    CUDA_CHECK(cudaGetLastError());
}

void expand(const Tensor& embeddings, const Tensor& residual, Tensor& state, cudaStream_t stream) {
    repeat4<<<256, 256, 0, stream>>>(data(embeddings), data(residual), data(state));
    CUDA_CHECK(cudaGetLastError());
}

void normalize_streams(const Tensor& state, const Tensor& gain, Tensor& normalized,
                       cudaStream_t stream) {
    norm<<<32, 256, 0, stream>>>(data(state), data(gain), data(normalized));
    CUDA_CHECK(cudaGetLastError());
}

void activate(Tensor& low, cudaStream_t stream) {
    silu<<<8, 256, 0, stream>>>(data(low));
    CUDA_CHECK(cudaGetLastError());
}

void mix(const Tensor& normalized, const Tensor& gate, Tensor& mixed, cudaStream_t stream) {
    mix_streams<<<64, 256, 0, stream>>>(data(normalized), data(gate), data(mixed));
    CUDA_CHECK(cudaGetLastError());
}

void convolve(const Tensor& input, const Tensor& base, const Tensor& coefficients, int phase,
              Tensor& output, cudaStream_t stream) {
    conv<<<64, 256, 0, stream>>>(data(input), data(output), data(base), data(coefficients), phase);
    CUDA_CHECK(cudaGetLastError());
}

void inject(Tensor& state, const Tensor& branch, const Tensor& scales, bool clip,
            cudaStream_t stream) {
    add<<<256, 256, 0, stream>>>(data(state), data(branch), data(scales), clip);
    CUDA_CHECK(cudaGetLastError());
}

void swiglu(Tensor& gate, const Tensor& up, cudaStream_t stream) {
    gateact<<<16, 256, 0, stream>>>(data(gate), data(up));
    CUDA_CHECK(cudaGetLastError());
}

void append(const Tensor& keys, const Tensor& values, const Tensor& positions, const Tensor& counts,
            const Tensor& lanes, const CyclicKVCacheLayerView& cache, cudaStream_t stream) {
    commit<<<2 * positions.ne[0] * positions.ne[1], 256, 0, stream>>>(
        view(cache), data(keys), data(values), static_cast<int*>(positions.data),
        static_cast<int*>(counts.data), static_cast<int*>(lanes.data), positions.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

void attention(Tensor& query, Tensor& keys, const Tensor& values, const Tensor& gate,
               const CyclicKVCacheLayerView& cache, const int* frontier, const int* lane,
               bool window, Tensor& out, cudaStream_t stream) {
    rotate_block<<<8 * 18, 32, 0, stream>>>(data(query), data(keys), frontier);
    attend<<<128, 256, 0, stream>>>(view(cache), data(query), data(keys), data(values), data(gate),
                                    frontier, lane, window, data(out));
    CUDA_CHECK(cudaGetLastError());
}

void store(const Tensor& drafts, int* result, int stride, int count, cudaStream_t stream) {
    scatter_ids<<<1, count, 0, stream>>>(static_cast<const int*>(drafts.data), result, stride);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::dmtp
