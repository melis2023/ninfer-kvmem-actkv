#pragma once

// Glimmer-side helpers for KVMem legacy retrieval: Mean-K key sums, decode route extension and
// causal page masking. Scoring itself is kvmem::PageSoftmaxCuda over kvmem::RawKvStore.
#include <cuda_fp16.h>
#include <math_constants.h>

namespace glimmer_mean {
__global__ void sum64(const half* k, float* sums, int first_block, int rows, int H, int stride) {
    const int b = first_block + int(blockIdx.x), h = int(blockIdx.y), d = int(threadIdx.x);
    float sum = 0;
    const int end = min((b + 1) * 64, rows);
    for (int i = b * 64; i < end; i++) sum += __half2float(k[h * stride + i * 128 + d]);
    sums[(size_t(blockIdx.x) * H + h) * 128 + d] = sum;
}

inline void sum_blocks(const half* k, float* sums, int first_block, int blocks, int rows, int H,
                       int stride, cudaStream_t st) {
    if (blocks <= 0) return;
    sum64<<<dim3(blocks, H), 128, 0, st>>>(k, sums, first_block, rows, H, stride);
}

// Windowed staging: stage row 0 is logical block src_block_base. `sums` is already offset to the
// first logical block; rows are clipped to the absolute token frontier.
__global__ void sum64_stage(const half* k, float* sums, int src_block_base, int first_block,
                            int rows, int H, int stride) {
    const int block = first_block + int(blockIdx.x);
    const int h = int(blockIdx.y), d = int(threadIdx.x);
    const int src_base = (block - src_block_base) * 64;
    const int end = min((block + 1) * 64, rows) - src_block_base * 64;
    float sum = 0;
    for (int i = src_base; i < end; i++)
        sum += __half2float(k[h * stride + size_t(i) * 128 + d]);
    sums[(size_t(blockIdx.x) * H + h) * 128 + d] = sum;
}

inline void sum_blocks_stage(const half* k, float* sums, int src_block_base, int first_block,
                             int blocks, int rows, int H, int stride, cudaStream_t st) {
    if (blocks <= 0) return;
    sum64_stage<<<dim3(blocks, H), 128, 0, st>>>(k, sums, src_block_base, first_block, rows, H,
                                                 stride);
}

// Resident-tail variant: block `first_block`'s rows start at slot `slot0` and advance one slot per
// token. `stride` is the resident head stride (in half elements).
__global__ void sum64_slots(const half* k, float* sums, int slot0, int first_block, int rows,
                            int H, std::int64_t stride) {
    const int b = first_block + int(blockIdx.x), h = int(blockIdx.y), d = int(threadIdx.x);
    const int first_pos = b * 64;
    const int slot_block = slot0 + (b - first_block) * 64;
    float sum = 0;
    const int end = min((b + 1) * 64, rows);
    for (int i = first_pos; i < end; i++)
        sum += __half2float(k[std::int64_t(h) * stride +
                             std::int64_t(slot_block + (i - first_pos)) * 128 + d]);
    sums[(size_t(blockIdx.x) * H + h) * 128 + d] = sum;
}

inline void sum_blocks_slots(const half* k, float* sums, int slot0, int first_block, int blocks,
                             int rows, int H, std::int64_t stride, cudaStream_t st) {
    if (blocks <= 0) return;
    sum64_slots<<<dim3(blocks, H), 128, 0, st>>>(k, sums, slot0, first_block, rows, H, stride);
}

// Route format matches gather: sorted groups of four, then the implicit current partial group.
__global__ void extend(int* ids, const int* position, int budget, int reserve) {
    const int t = *position;
    const int base = ids[1 + (budget + reserve) / 4];
    const int keep = min(base, budget);
    const int first = max(base, (t / 4) * 4 + 4 - reserve);
    for (int i = threadIdx.x; i < (t - first) / 4; i += blockDim.x)
        ids[1 + keep / 4 + i] = first / 4 + i;
    if (threadIdx.x == 0) ids[0] = keep + t - first + 1;
}

inline const int* route(int* ids, const int* pos, int budget, int reserve, cudaStream_t st) {
    extend<<<1, 128, 0, st>>>(ids, pos, budget, reserve);
    return ids;
}

// One warp per causal page. Keep the softmax normalizer separate for every Q head.
__global__ void page_lse(const half* k, const float* q, float* out, int first, int offset, int H,
                         int Q, int stride, int pages) {
    int b = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, h = blockIdx.y,
        r = blockIdx.z;
    if (b >= pages) return;
    int row = offset + r * 32;
    float mx = -CUDART_INF_F, z = 0;
    for (int t = b * 64; t < min(b * 64 + 64, first + row + 1); ++t) {
        float dot = 0;
        for (int d = lane; d < 128; d += 32)
            dot += q[(row * Q + h) * 128 + d] *
                   __half2float(k[size_t(h / (Q / H)) * stride + t * 128 + d]);
        for (int s = 16; s; s >>= 1) dot += __shfl_down_sync(0xffffffff, dot, s);
        if (!lane) {
            dot *= rsqrtf(128.f);
            float m = fmaxf(mx, dot);
            z = z * expf(mx - m) + expf(dot - m);
            mx = m;
        }
    }
    if (!lane) out[(r * Q + h) * pages + b] = z ? mx + logf(z) : -CUDART_INF_F;
}

inline void sample(const half* k, const float* q, float* out, int first, int offset, int H, int Q,
                   int stride, int pages, int rows, cudaStream_t stream) {
    page_lse<<<dim3((pages + 3) / 4, Q, rows), 128, 0, stream>>>(k, q, out, first, offset, H, Q,
                                                                 stride, pages);
}

__global__ void hide_cold(half* mask, const unsigned char* visible, int width, int prefix) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < prefix && !visible[t / 64]) mask[size_t(blockIdx.y) * width + t] = __float2half(-CUDART_INF_F);
}
inline void filter(half* mask, const unsigned char* visible, int width, int prefix, int rows,
                   cudaStream_t stream) {
    if (prefix) hide_cold<<<dim3((prefix + 255) / 256, rows), 256, 0, stream>>>(mask, visible, width, prefix);
}
} // namespace glimmer_mean
