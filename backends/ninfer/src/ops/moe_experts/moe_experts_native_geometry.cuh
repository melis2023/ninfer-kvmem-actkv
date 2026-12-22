// The geometry-dependent part of moe_experts_native.cu, included once per implemented geometry
// inside a namespace that defines kHidden and kWidth. There are top + 1 slots (the shared expert's
// slot after the routed ones). Everything else comes from the including file's anonymous
// namespace.

int tile_capacity(int tokens, int top) { return (tokens * top + kMmaColumns - 1) / kMmaColumns + kMaxExperts; }
__global__ void scatter_routes(const int* ids, int count, RouteGroups groups) {
    const int top = groups.top;
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const int e = ids[i];
    if (e < 0) { return; }
    const int at = groups.offsets[e] + atomicAdd(groups.cursors + e, 1);
    groups.pairs[at] = i + i / top; // leave a shared slot after each token
}

template <QType Format, bool Shared, bool Middle, bool Fused>
__global__ void grouped_mma(const signed char* q, const float* scales, const Weight* first,
                            const Weight* second, RouteGroups groups, int tokens, float* output) {
    const int top = groups.top;
    constexpr int K = Middle ? kHidden : kWidth;
    constexpr int N = Middle ? kWidth : kHidden;
    constexpr int row_tiles = N / 64;
    const int tile = int(blockIdx.x) / row_tiles;
    if constexpr (Shared) {
        if (tile >= (tokens + kMmaColumns - 1) / kMmaColumns) { return; }
    } else {
        if (tile >= *groups.total_tiles) { return; }
    }
    const int2 selected = Shared ? make_int2(0, tile * kMmaColumns) : groups.tiles[tile];
    __shared__ int pairs[kMmaColumns];
    if (threadIdx.x < kMmaColumns) {
        const int at = selected.y + threadIdx.x;
        if constexpr (Shared) {
            pairs[threadIdx.x] = at < tokens ? at * (top + 1) + top : -1;
        } else {
            pairs[threadIdx.x] = at < groups.offsets[selected.x] + groups.counts[selected.x]
                ? groups.pairs[at] : -1;
        }
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, gid = lane / 4, quarter = lane % 4;
    const int row = (int(blockIdx.x) % row_tiles) * 64 + (threadIdx.x / 32) * 16 + gid;
    float a[kMmaColumns / 8][4] = {}, b[kMmaColumns / 8][4] = {};
    for (int group = 0; group < K / 32; ++group) {
        const int column = group * 32 + quarter * 8;
        float w0, w1, unused;
        const unsigned a0 = packed_four<Format, K>(first[selected.x], row, column, w0);
        const unsigned a1 = packed_four<Format, K>(first[selected.x], row + 8, column, w1);
        const unsigned a2 = packed_four<Format, K>(first[selected.x], row, column + 4, unused);
        const unsigned a3 = packed_four<Format, K>(first[selected.x], row + 8, column + 4, unused);
        unsigned b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        float u0 = 0, u1 = 0;
        if constexpr (Fused) {
            b0 = packed_four<Format, K>(second[selected.x], row, column, u0);
            b1 = packed_four<Format, K>(second[selected.x], row + 8, column, u1);
            b2 = packed_four<Format, K>(second[selected.x], row, column + 4, unused);
            b3 = packed_four<Format, K>(second[selected.x], row + 8, column + 4, unused);
        }
#pragma unroll
        for (int nt = 0; nt < kMmaColumns / 8; ++nt) {
            if (pairs[nt * 8] < 0) { continue; }
            const int load_pair = pairs[nt * 8 + gid];
            const int pair0 = pairs[nt * 8 + quarter * 2], pair1 = pairs[nt * 8 + quarter * 2 + 1];
            const int load_input = Middle ? load_pair / (top + 1) : load_pair;
            const int input0 = Middle ? pair0 / (top + 1) : pair0;
            const int input1 = Middle ? pair1 / (top + 1) : pair1;
            unsigned x0 = 0, x1 = 0;
            if (load_pair >= 0) {
                const auto* x = reinterpret_cast<const unsigned*>(q + std::int64_t(load_input) * K + column);
                x0 = x[0]; x1 = x[1];
            }
            const float xs0 = pair0 < 0 ? 0 : scales[std::int64_t(input0) * (K / 32) + group];
            const float xs1 = pair1 < 0 ? 0 : scales[std::int64_t(input1) * (K / 32) + group];
            int sums[4] = {};
            mma_s8(sums[0], sums[1], sums[2], sums[3], a0, a1, a2, a3, x0, x1);
            a[nt][0] = fmaf(float(sums[0]), w0 * xs0, a[nt][0]);
            a[nt][1] = fmaf(float(sums[1]), w0 * xs1, a[nt][1]);
            a[nt][2] = fmaf(float(sums[2]), w1 * xs0, a[nt][2]);
            a[nt][3] = fmaf(float(sums[3]), w1 * xs1, a[nt][3]);
            if constexpr (Fused) {
                int upper[4] = {};
                mma_s8(upper[0], upper[1], upper[2], upper[3], b0, b1, b2, b3, x0, x1);
                b[nt][0] = fmaf(float(upper[0]), u0 * xs0, b[nt][0]);
                b[nt][1] = fmaf(float(upper[1]), u0 * xs1, b[nt][1]);
                b[nt][2] = fmaf(float(upper[2]), u1 * xs0, b[nt][2]);
                b[nt][3] = fmaf(float(upper[3]), u1 * xs1, b[nt][3]);
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < kMmaColumns / 8; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int pair = pairs[nt * 8 + quarter * 2 + i % 2];
            if (pair < 0) { continue; }
            float result = a[nt][i];
            if constexpr (Fused) { result = result / (1.0f + expf(-result)) * b[nt][i]; }
            output[std::int64_t(pair) * N + row + (i / 2) * 8] = result;
        }
    }
}

template <QType Format, bool Shared, bool Middle, bool Fused>
void launch_grouped(const signed char* q, const float* scales, const Weight* first,
                     const Weight* second, RouteGroups groups, int tokens, float* output,
                     cudaStream_t stream) {
    constexpr int rows = Middle ? kWidth : kHidden;
    const int tiles = Shared ? (tokens + kMmaColumns - 1) / kMmaColumns : groups.capacity;
    grouped_mma<Format, Shared, Middle, Fused><<<tiles * (rows / 64), 128, 0, stream>>>(
        q, scales, first, second, groups, tokens, output);
    CUDA_CHECK(cudaGetLastError());
}

// Integer weight codes are exactly representable in BF16. Keep their FP16 scales outside
// each 32-value dot product instead of rounding the dequantized weights to BF16.
template <QType Format, bool Shared, bool Middle, bool Fused>
__global__ void grouped_a16(const void* input, const Weight* first, const Weight* second,
                            RouteGroups groups, int tokens, float* output) {
    const int top = groups.top;
    constexpr int K = Middle ? kHidden : kWidth;
    constexpr int N = Middle ? kWidth : kHidden;
    constexpr int row_tiles = N / 64;
    const int tile = int(blockIdx.x) / row_tiles;
    if constexpr (Shared) {
        if (tile >= (tokens + kMmaColumns - 1) / kMmaColumns) { return; }
    } else {
        if (tile >= *groups.total_tiles) { return; }
    }
    const int2 selected = Shared ? make_int2(0, tile * kMmaColumns) : groups.tiles[tile];
    __shared__ int pairs[kMmaColumns];
    if (threadIdx.x < kMmaColumns) {
        const int at = selected.y + threadIdx.x;
        if constexpr (Shared) {
            pairs[threadIdx.x] = at < tokens ? at * (top + 1) + top : -1;
        } else {
            pairs[threadIdx.x] = at < groups.offsets[selected.x] + groups.counts[selected.x]
                ? groups.pairs[at] : -1;
        }
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, gid = lane / 4, quarter = lane % 4;
    const int row = (int(blockIdx.x) % row_tiles) * 64 + (threadIdx.x / 32) * 16 + gid;
    float a[kMmaColumns / 8][4] = {}, b[kMmaColumns / 8][4] = {};
    for (int group = 0; group < K / 32; ++group) {
        float sums[kMmaColumns / 8][4] = {}, upper[kMmaColumns / 8][4] = {};
        float w0 = 1, w1 = 1, u0 = 1, u1 = 1, unused;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int column = group * 32 + half * 16 + quarter * 2;
            const unsigned a0 = weight_pair<Format, K>(first[selected.x], row, column, w0);
            const unsigned a1 = weight_pair<Format, K>(first[selected.x], row + 8, column, w1);
            const unsigned a2 = weight_pair<Format, K>(first[selected.x], row, column + 8, unused);
            const unsigned a3 = weight_pair<Format, K>(first[selected.x], row + 8, column + 8, unused);
            unsigned b0 = 0, b1 = 0, b2 = 0, b3 = 0;
            if constexpr (Fused) {
                b0 = weight_pair<Format, K>(second[selected.x], row, column, u0);
                b1 = weight_pair<Format, K>(second[selected.x], row + 8, column, u1);
                b2 = weight_pair<Format, K>(second[selected.x], row, column + 8, unused);
                b3 = weight_pair<Format, K>(second[selected.x], row + 8, column + 8, unused);
            }
#pragma unroll
            for (int nt = 0; nt < kMmaColumns / 8; ++nt) {
                if (pairs[nt * 8] < 0) { continue; }
                const int pair = pairs[nt * 8 + gid];
                unsigned x0 = 0, x1 = 0, l0 = 0, l1 = 0;
                if (pair >= 0) {
                    const int source = Middle ? pair / (top + 1) : pair;
                    const auto at = std::int64_t(source) * K + column;
                    activation_pair<Middle>(input, at, x0, l0);
                    activation_pair<Middle>(input, at + 8, x1, l1);
                }
                mma_bf16(sums[nt][0], sums[nt][1], sums[nt][2], sums[nt][3],
                         a0, a1, a2, a3, x0, x1);
                if constexpr (!Middle) {
                    mma_bf16(sums[nt][0], sums[nt][1], sums[nt][2], sums[nt][3],
                             a0, a1, a2, a3, l0, l1);
                }
                if constexpr (Fused) {
                    mma_bf16(upper[nt][0], upper[nt][1], upper[nt][2], upper[nt][3],
                             b0, b1, b2, b3, x0, x1);
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < kMmaColumns / 8; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[nt][i] = fmaf(sums[nt][i], i < 2 ? w0 : w1, a[nt][i]);
                if constexpr (Fused) {
                    b[nt][i] = fmaf(upper[nt][i], i < 2 ? u0 : u1, b[nt][i]);
                }
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < kMmaColumns / 8; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int pair = pairs[nt * 8 + quarter * 2 + i % 2];
            if (pair < 0) { continue; }
            float result = a[nt][i];
            if constexpr (Fused) { result = result / (1.0f + expf(-result)) * b[nt][i]; }
            output[std::int64_t(pair) * N + row + (i / 2) * 8] = result;
        }
    }
}

template <QType Format, bool Shared, bool Middle, bool Fused>
void launch_grouped_a16(const void* input, const Weight* first, const Weight* second,
                         RouteGroups groups, int tokens, float* output, cudaStream_t stream) {
    constexpr int rows = Middle ? kWidth : kHidden;
    const int tiles = Shared ? (tokens + kMmaColumns - 1) / kMmaColumns : groups.capacity;
    grouped_a16<Format, Shared, Middle, Fused><<<tiles * (rows / 64), 128, 0, stream>>>(
        input, first, second, groups, tokens, output);
    CUDA_CHECK(cudaGetLastError());
}

// The FP8 E4M3 tensor-core form of the grouped MMA (moe_experts_native.cu's grouped_mma is the
// integer one). The weights are row-scaled E4M3 (one BF16 scale per output row,
// fp8_e4m3fn_row_bf16) and the activation is E4M3 with one FP32 scale per 32-value group
// (quantize_groups_e4m3): both feed the plain m16n8k32 e4m3 MMA, whose fragment layout is the s8
// one (ops/common/mma.cuh), so the weight/activation fragment loads below are grouped_mma's
// unchanged. The MMA accumulates in FP32; the epilogue applies the per-row weight scale and the
// per-group activation scale in FP32, exactly as grouped_mma applies its integer scales. sm_89 and
// 120a images run this: mma_fp8_e4m3 traps on every other one, and the host dispatch
// (moe_experts_native.cu) keeps the FP8 bank off those cards.
template <bool Shared, bool Middle, bool Fused>
__global__ void grouped_e4m3(const unsigned char* q, const float* scales, const Weight* first,
                             const Weight* second, RouteGroups groups, int tokens, float* output) {
    constexpr int K = Middle ? kHidden : kWidth;
    constexpr int N = Middle ? kWidth : kHidden;
    constexpr int row_tiles = N / 64;
    const int tile = int(blockIdx.x) / row_tiles;
    if constexpr (Shared) {
        if (tile >= (tokens + kMmaColumns - 1) / kMmaColumns) { return; }
    } else {
        if (tile >= *groups.total_tiles) { return; }
    }
    const int2 selected = Shared ? make_int2(0, tile * kMmaColumns) : groups.tiles[tile];
    __shared__ int pairs[kMmaColumns];
    if (threadIdx.x < kMmaColumns) {
        const int at = selected.y + threadIdx.x;
        if constexpr (Shared) {
            pairs[threadIdx.x] = at < tokens ? at * (groups.top + 1) + groups.top : -1;
        } else {
            pairs[threadIdx.x] = at < groups.offsets[selected.x] + groups.counts[selected.x]
                ? groups.pairs[at] : -1;
        }
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, gid = lane / 4, quarter = lane % 4;
    const int row = (int(blockIdx.x) % row_tiles) * 64 + (threadIdx.x / 32) * 16 + gid;
    float a[kMmaColumns / 8][4] = {}, b[kMmaColumns / 8][4] = {};
    for (int group = 0; group < K / 32; ++group) {
        const int column = group * 32 + quarter * 8;
        // One E4M3 code per byte; four consecutive K values per 32-bit fragment register.
        const auto* codes0 = static_cast<const unsigned char*>(first[selected.x].qdata)
                             + std::int64_t(row) * K + column;
        const auto* codes1 = static_cast<const unsigned char*>(first[selected.x].qdata)
                             + std::int64_t(row + 8) * K + column;
        const unsigned a0 = *reinterpret_cast<const unsigned*>(codes0);
        const unsigned a1 = *reinterpret_cast<const unsigned*>(codes1);
        const unsigned a2 = *reinterpret_cast<const unsigned*>(codes0 + 4);
        const unsigned a3 = *reinterpret_cast<const unsigned*>(codes1 + 4);
        unsigned b0 = 0, b1 = 0, b2 = 0, b3 = 0;
        if constexpr (Fused) {
            const auto* codes2 = static_cast<const unsigned char*>(second[selected.x].qdata)
                                 + std::int64_t(row) * K + column;
            const auto* codes3 = static_cast<const unsigned char*>(second[selected.x].qdata)
                                 + std::int64_t(row + 8) * K + column;
            b0 = *reinterpret_cast<const unsigned*>(codes2);
            b1 = *reinterpret_cast<const unsigned*>(codes3);
            b2 = *reinterpret_cast<const unsigned*>(codes2 + 4);
            b3 = *reinterpret_cast<const unsigned*>(codes3 + 4);
        }
        const __nv_bfloat16* wscale = static_cast<const __nv_bfloat16*>(first[selected.x].scales);
        const float w0 = __bfloat162float(wscale[row]);
        const float w1 = __bfloat162float(wscale[row + 8]);
        float u0 = 0, u1 = 0;
        if constexpr (Fused) {
            const __nv_bfloat16* uscale =
                static_cast<const __nv_bfloat16*>(second[selected.x].scales);
            u0 = __bfloat162float(uscale[row]);
            u1 = __bfloat162float(uscale[row + 8]);
        }
#pragma unroll
        for (int nt = 0; nt < kMmaColumns / 8; ++nt) {
            if (pairs[nt * 8] < 0) { continue; }
            const int load_pair = pairs[nt * 8 + gid];
            const int pair0 = pairs[nt * 8 + quarter * 2], pair1 = pairs[nt * 8 + quarter * 2 + 1];
            const int load_input = Middle ? load_pair / (groups.top + 1) : load_pair;
            const int input0 = Middle ? pair0 / (groups.top + 1) : pair0;
            const int input1 = Middle ? pair1 / (groups.top + 1) : pair1;
            unsigned x0 = 0, x1 = 0;
            if (load_pair >= 0) {
                const auto* x =
                    reinterpret_cast<const unsigned*>(q + std::int64_t(load_input) * K + column);
                x0 = x[0]; x1 = x[1];
            }
            const float xs0 = pair0 < 0 ? 0 : scales[std::int64_t(input0) * (K / 32) + group];
            const float xs1 = pair1 < 0 ? 0 : scales[std::int64_t(input1) * (K / 32) + group];
            // Each 32-value group's E4M3 x E4M3 products are exact in FP32 (at most seven
            // significand bits). Accumulate the group into a fresh zeroed tile, scale it by the
            // group's activation scale and the row's weight scale, then fold it into the running
            // FP32 accumulator -- grouped_mma's integer structure with an FP32 MMA. Feeding the
            // running accumulator back into the next group's MMA (which accumulates D = A*B + C)
            // would multiply it by every later group's scale; the fresh tile prevents that.
            float sums[4] = {};
            mma_fp8_e4m3(sums[0], sums[1], sums[2], sums[3], a0, a1, a2, a3, x0, x1);
            a[nt][0] = fmaf(sums[0], w0 * xs0, a[nt][0]);
            a[nt][1] = fmaf(sums[1], w0 * xs1, a[nt][1]);
            a[nt][2] = fmaf(sums[2], w1 * xs0, a[nt][2]);
            a[nt][3] = fmaf(sums[3], w1 * xs1, a[nt][3]);
            if constexpr (Fused) {
                float upper[4] = {};
                mma_fp8_e4m3(upper[0], upper[1], upper[2], upper[3], b0, b1, b2, b3, x0, x1);
                b[nt][0] = fmaf(upper[0], u0 * xs0, b[nt][0]);
                b[nt][1] = fmaf(upper[1], u0 * xs1, b[nt][1]);
                b[nt][2] = fmaf(upper[2], u1 * xs0, b[nt][2]);
                b[nt][3] = fmaf(upper[3], u1 * xs1, b[nt][3]);
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < kMmaColumns / 8; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int pair = pairs[nt * 8 + quarter * 2 + i % 2];
            if (pair < 0) { continue; }
            float result = a[nt][i];
            if constexpr (Fused) { result = result / (1.0f + expf(-result)) * b[nt][i]; }
            output[std::int64_t(pair) * N + row + (i / 2) * 8] = result;
        }
    }
}

template <bool Shared, bool Middle, bool Fused>
void launch_grouped_e4m3(const unsigned char* q, const float* scales, const Weight* first,
                         const Weight* second, RouteGroups groups, int tokens, float* output,
                         cudaStream_t stream) {
    constexpr int rows = Middle ? kWidth : kHidden;
    const int tiles = Shared ? (tokens + kMmaColumns - 1) / kMmaColumns : groups.capacity;
    grouped_e4m3<Shared, Middle, Fused><<<tiles * (rows / 64), 128, 0, stream>>>(
        q, scales, first, second, groups, tokens, output);
    CUDA_CHECK(cudaGetLastError());
}

template <QType Format, bool A8, bool Shared>
__global__ void middle_kernel(int top, const __nv_bfloat16* m, const int* ids, const Weight* gate,
                             const Weight* up, const signed char* q, const float* scales,
                             float* middle) {
    const int row = int(blockIdx.x) * kWarps + int(threadIdx.x) / 32;
    const int slot = Shared ? top : int(blockIdx.y), token = int(blockIdx.z);
    const int expert = Shared ? 0 : ids[token * top + slot];
    const auto* x = m + std::int64_t(token) * kHidden;
    if (expert < 0) {
        if ((threadIdx.x & 31) == 0) {
            middle[(std::int64_t(token) * (top + 1) + slot) * kWidth + row] = 0;
        }
        return;
    }
    const auto* codes = q ? q + std::int64_t(token) * kHidden : nullptr;
    const auto* xs = scales ? scales + std::int64_t(token) * (kHidden / 32) : nullptr;
    const float g = dot<Format, kHidden, A8>(gate[expert], row, x, codes, xs, threadIdx.x & 31);
    const float u = dot<Format, kHidden, A8>(up[expert], row, x, codes, xs, threadIdx.x & 31);
    if ((threadIdx.x & 31) == 0) {
        middle[(std::int64_t(token) * (top + 1) + slot) * kWidth + row] =
            g / (1.0f + expf(-g)) * u;
    }
}

template <QType Format, bool A8, bool Shared>
__global__ void down_kernel(int top, const int* ids, const Weight* down, const float* middle,
                           const signed char* q, const float* scales, float* products) {
    const int row = int(blockIdx.x) * kWarps + int(threadIdx.x) / 32;
    const int slot = Shared ? top : int(blockIdx.y), token = int(blockIdx.z);
    const int expert = Shared ? 0 : ids[token * top + slot];
    const std::int64_t pair = std::int64_t(token) * (top + 1) + slot;
    if (expert < 0) {
        if ((threadIdx.x & 31) == 0) { products[pair * kHidden + row] = 0; }
        return;
    }
    const float sum = dot<Format, kWidth, A8>(down[expert], row, middle + pair * kWidth,
        q ? q + pair * kWidth : nullptr, scales ? scales + pair * (kWidth / 32) : nullptr,
        threadIdx.x & 31);
    if ((threadIdx.x & 31) == 0) { products[pair * kHidden + row] = sum; }
}

template <QType Format, bool A8, bool Shared>
__global__ void projection_kernel(int top, const __nv_bfloat16* m, const int* ids, const Weight* bank,
                                 const signed char* q, const float* scales, float* output) {
    const int row = int(blockIdx.x) * kWarps + int(threadIdx.x) / 32;
    const int slot = Shared ? top : int(blockIdx.y), token = int(blockIdx.z);
    const int expert = Shared ? 0 : ids[token * top + slot];
    if (expert < 0) {
        if ((threadIdx.x & 31) == 0) {
            output[(std::int64_t(token) * (top + 1) + slot) * kWidth + row] = 0;
        }
        return;
    }
    const float sum = dot<Format, kHidden, A8>(bank[expert], row,
        m + std::int64_t(token) * kHidden, q ? q + std::int64_t(token) * kHidden : nullptr,
        scales ? scales + std::int64_t(token) * (kHidden / 32) : nullptr, threadIdx.x & 31);
    if ((threadIdx.x & 31) == 0) {
        output[(std::int64_t(token) * (top + 1) + slot) * kWidth + row] = sum;
    }
}

template <bool Shared>
__global__ void activate_middle(int top, float* gate, const float* up, int tokens) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    const int slots = Shared ? 1 : top;
    if (i >= tokens * slots * kWidth) { return; }
    const int token = i / (slots * kWidth), slot = Shared ? top : i / kWidth % top;
    const std::int64_t at = (std::int64_t(token) * (top + 1) + slot) * kWidth + i % kWidth;
    const float g = gate[at];
    gate[at] = g / (1.0f + expf(-g)) * up[at];
}

template <QType Format, bool Shared>
void launch_projection(const Tensor& m, const Tensor& ids, const NativeExpertTable& bank,
                       const signed char* q, const float* scales, float* output,
                       RouteGroups groups, cudaStream_t stream) {
    const int top = ids.ne[0];
    if (!bank.integer_a8 && m.ne[1] >= kMmaTokens) {
        return launch_grouped_a16<Format, Shared, true, false>(
            m.data, bank.experts, nullptr, groups, m.ne[1], output, stream);
    }
    if constexpr (Format != QType::BF16) {
        if (bank.integer_a8 && m.ne[1] >= kMmaTokens) {
            return launch_grouped<Format, Shared, true, false>(
                q, scales, bank.experts, nullptr, groups, m.ne[1], output, stream);
        }
    }
    const dim3 grid(kWidth / kWarps, Shared ? 1 : top, m.ne[1]);
    if (bank.integer_a8) {
        projection_kernel<Format, true, Shared><<<grid, kWarps * 32, 0, stream>>>(top,
            static_cast<const __nv_bfloat16*>(m.data), static_cast<const int*>(ids.data),
            bank.experts, q, scales, output);
    } else {
        projection_kernel<Format, false, Shared><<<grid, kWarps * 32, 0, stream>>>(top,
            static_cast<const __nv_bfloat16*>(m.data), static_cast<const int*>(ids.data),
            bank.experts, nullptr, nullptr, output);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool Shared>
void dispatch_projection(const Tensor& m, const Tensor& ids, const NativeExpertTable& bank,
                         const signed char* q, const float* scales, float* output,
                         RouteGroups groups, cudaStream_t stream) {
#define PROJECTION_CASE(qtype) case QType::qtype: \
    return launch_projection<QType::qtype, Shared>(m, ids, bank, q, scales, output, groups, stream)
    switch (bank.format) {
        PROJECTION_CASE(BF16);
        PROJECTION_CASE(Q2_G64_FP16);
        PROJECTION_CASE(Q4_G64_FP16);
        PROJECTION_CASE(Q5_G64_FP16);
        PROJECTION_CASE(Q6_G64_FP16);
        PROJECTION_CASE(Q8_G32_FP16);
        default: throw std::invalid_argument("moe_experts_native: unsupported projection format");
    }
#undef PROJECTION_CASE
}

__global__ void merge_kernel(int top, const float* products, const float* weights, const float* shared,
                            const unsigned char* parts, std::int64_t count, float* y) {
    const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    const std::int64_t token = i / kHidden, row = i % kHidden;
    float sum = 0;
#pragma unroll
    for (int slot = 0; slot < (top + 1); ++slot) {
        if (slot < top && parts && !parts[token * top + slot]) { continue; }
        if (slot == top && shared == nullptr) { continue; }
        const float scale = slot == top ? shared[token] : weights[token * top + slot];
        sum = fmaf(scale, products[(token * (top + 1) + slot) * kHidden + row], sum);
    }
    y[i] = sum;
}

template <QType Format, bool Shared>
void launch_bank(const Tensor& m, const Tensor& ids, const NativeExpertTable& gate,
                 const NativeExpertTable& up, const NativeExpertTable& down, float* middle,
                 float* products, const signed char* input_q, const float* input_scales,
                 signed char* middle_q, float* middle_scales, RouteGroups groups,
                 cudaStream_t stream, bool middle_pass) {
    const int top = ids.ne[0];
    // The FP8 E4M3 tensor-core form: row-scaled E4M3 weights x E4M3 activations, the plain m16n8k32
    // MMA on sm_89 or its block-scaled form on 120a. Its weights are not row-split integer codes,
    // so the grouped/grouped_a16/scalar paths below (which read them through packed_four) do not
    // apply; the E4M3 kernel reads the codes and the per-row BF16 scales directly. Only tokens >=
    // kMmaTokens reach here with an E4M3 bank (run() keeps a smaller call on the scalar path, which
    // dequantizes the weights). An e4m3_a16 bank skips this: grouped_a16 widens its codes exactly
    // to BF16 in the fragment load and folds the row scale in the FP32 accumulator, on every
    // target.
    if (m.ne[1] >= kMmaTokens) {
        if (!gate.e4m3_a16 && middle_pass && gate.format == QType::FP8_E4M3FN_ROW_BF16) {
            return launch_grouped_e4m3<Shared, true, true>(
                reinterpret_cast<const unsigned char*>(input_q), input_scales, gate.experts,
                up.experts, groups, m.ne[1], middle, stream);
        }
        if (!down.e4m3_a16 && !middle_pass && down.format == QType::FP8_E4M3FN_ROW_BF16) {
            return launch_grouped_e4m3<Shared, false, false>(
                reinterpret_cast<const unsigned char*>(middle_q), middle_scales, down.experts,
                nullptr, groups, m.ne[1], products, stream);
        }
    }
    if (m.ne[1] >= kMmaTokens) {
        if (middle_pass && !gate.integer_a8) {
            return launch_grouped_a16<Format, Shared, true, true>(
                m.data, gate.experts, up.experts, groups, m.ne[1], middle, stream);
        }
        if (!middle_pass && !down.integer_a8) {
            return launch_grouped_a16<Format, Shared, false, false>(
                middle, down.experts, nullptr, groups, m.ne[1], products, stream);
        }
    }
    if constexpr (Format != QType::BF16) {
        if (m.ne[1] >= kMmaTokens) {
            if (middle_pass && gate.integer_a8) {
                return launch_grouped<Format, Shared, true, true>(
                    input_q, input_scales, gate.experts, up.experts, groups, m.ne[1], middle, stream);
            }
            if (!middle_pass && down.integer_a8) {
                return launch_grouped<Format, Shared, false, false>(
                    middle_q, middle_scales, down.experts, nullptr, groups, m.ne[1], products, stream);
            }
        }
    }
    const dim3 grid(middle_pass ? kWidth / kWarps : kHidden / kWarps, Shared ? 1 : top, m.ne[1]);
    if (middle_pass) {
        if (gate.integer_a8) {
            middle_kernel<Format, true, Shared><<<grid, kWarps * 32, 0, stream>>>(top,
                static_cast<const __nv_bfloat16*>(m.data), static_cast<const int*>(ids.data),
                gate.experts, up.experts, input_q, input_scales, middle);
        } else {
            middle_kernel<Format, false, Shared><<<grid, kWarps * 32, 0, stream>>>(top,
                static_cast<const __nv_bfloat16*>(m.data), static_cast<const int*>(ids.data),
                gate.experts, up.experts, nullptr, nullptr, middle);
        }
    } else if (down.integer_a8) {
        down_kernel<Format, true, Shared><<<grid, kWarps * 32, 0, stream>>>(top,
            static_cast<const int*>(ids.data), down.experts, middle, middle_q, middle_scales, products);
    } else {
        down_kernel<Format, false, Shared><<<grid, kWarps * 32, 0, stream>>>(top,
            static_cast<const int*>(ids.data), down.experts, middle, nullptr, nullptr, products);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool Shared>
void dispatch(const Tensor& m, const Tensor& ids, const NativeExpertTable& gate,
              const NativeExpertTable& up, const NativeExpertTable& down, float* middle,
              float* products, const signed char* input_q, const float* input_scales,
              signed char* middle_q, float* middle_scales, RouteGroups groups,
              cudaStream_t stream, bool middle_pass) {
    const int top = ids.ne[0];
    if (middle_pass && (gate.format != up.format || gate.integer_a8 != up.integer_a8)) {
        // The split-projection path dequantizes its weights on the scalar dot, which reads the
        // row-split integer layouts; an FP8 E4M3 bank is not one. Mixed-format gate/up is a
        // conversion-time configuration this kernel does not qualify: refuse it rather than read
        // the codes wrongly.
        if (gate.format == QType::FP8_E4M3FN_ROW_BF16 || up.format == QType::FP8_E4M3FN_ROW_BF16) {
            throw std::invalid_argument(
                "moe_experts_native: mixed-format gate/up does not support FP8 E4M3 experts");
        }
        dispatch_projection<Shared>(m, ids, gate, input_q, input_scales, middle, groups, stream);
        // Down products are not live until both middle passes finish. Reuse their storage.
        dispatch_projection<Shared>(m, ids, up, input_q, input_scales, products, groups, stream);
        const int count = m.ne[1] * (Shared ? 1 : top) * kWidth;
        activate_middle<Shared><<<(count + 255) / 256, 256, 0, stream>>>(top, middle, products, m.ne[1]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const QType format = middle_pass ? gate.format : down.format;
#define NATIVE_CASE(qtype) case QType::qtype: \
    return launch_bank<QType::qtype, Shared>(m, ids, gate, up, down, middle, products, input_q, \
                                      input_scales, middle_q, middle_scales, groups, stream, middle_pass)
    switch (format) {
        NATIVE_CASE(BF16);
        NATIVE_CASE(Q2_G64_FP16);
        NATIVE_CASE(Q4_G64_FP16);
        NATIVE_CASE(Q5_G64_FP16);
        NATIVE_CASE(Q6_G64_FP16);
        NATIVE_CASE(Q8_G32_FP16);
        NATIVE_CASE(FP8_E4M3FN_ROW_BF16);
        default: throw std::invalid_argument("moe_experts_native: unsupported format");
    }
#undef NATIVE_CASE
}


std::size_t workspace_bytes(int tokens, int top) {
    require(top >= 1 && top <= kMaxExpertsPerToken, "invalid route count");
    require(tokens > 0 && tokens <= 65535, "tokens must be in [1,65535]");
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::I32, {top, tokens}); // optional CPU/GPU route selection
    (void)layout.alloc(DType::FP32, {kWidth, (top + 1), tokens});
    (void)layout.alloc(DType::FP32, {kHidden, (top + 1), tokens});
    (void)layout.alloc(DType::I8, {kHidden, tokens});
    (void)layout.alloc(DType::FP32, {kHidden / 32, tokens});
    (void)layout.alloc(DType::I8, {kWidth, (top + 1), tokens});
    (void)layout.alloc(DType::FP32, {kWidth / 32, (top + 1), tokens});
    if (tokens >= kMmaTokens) {
        (void)layout.alloc(DType::I32, {kMaxExperts * 3 + 1});
        (void)layout.alloc(DType::I32, {tokens * top});
        (void)layout.alloc(DType::I32, {tile_capacity(tokens, top) * 2});
    }
    return layout.peak_bytes(1);
}

void run(const Tensor& m, const Tensor& ids, const Tensor& weights, const Tensor* shared,
         const NativeMoeWeights& banks, const Tensor* parts, WorkspaceArena& workspace, Tensor& y,
         cudaStream_t stream) {
    const int top = ids.ne[0];
    const int tokens = m.ne[1];
    require(tokens > 0 && tokens <= 65535 && shaped(m, DType::BF16, kHidden, tokens),
            "m must be BF16 [hidden,tokens], tokens in [1,65535]");
    require(top >= 1 && top <= kMaxExpertsPerToken, "invalid route count");
    require(shaped(ids, DType::I32, top, tokens) && shaped(weights, DType::FP32, top, tokens),
            "route ids and weights must be contiguous I32/FP32 [top-k,tokens]");
    require(!parts || shaped(*parts, DType::U8, top, tokens), "parts must be U8 [top-k,tokens]");
    require((shared == nullptr || shaped(*shared, DType::FP32, tokens, 1)) &&
                shaped(y, DType::FP32, kHidden, tokens),
            "shared/output must be FP32 [tokens]/[hidden,tokens]");
    require(banks.experts >= top && banks.experts <= 512, "expert count must be in [top-k,512]");
    for (const auto* bank : {&banks.gate, &banks.up, &banks.down}) { validate(*bank); }
    if (shared != nullptr) {
        for (const auto* bank : {&banks.shared_gate, &banks.shared_up, &banks.shared_down}) {
            validate(*bank);
        }
    }
    // An FP8 E4M3 bank on the A8 route quantizes its activation to E4M3 (amax/448, one FP32 scale
    // per 32-value group); an integer A8 bank quantizes to int8 (amax/127). Either may drive the
    // activation. An e4m3_a16 bank widens its codes exactly in the fragment load and reads the
    // BF16/FP32 activations directly, so it never drives quantization -- and the wide-call guard
    // below must not demand the E4M3 MMA image for it either: the A16 route is the portable
    // fallback for cards without that image.
    const bool input_e4m3 =
        (banks.gate.format == QType::FP8_E4M3FN_ROW_BF16 && !banks.gate.e4m3_a16) ||
        (banks.up.format == QType::FP8_E4M3FN_ROW_BF16 && !banks.up.e4m3_a16) ||
        (shared != nullptr &&
         ((banks.shared_gate.format == QType::FP8_E4M3FN_ROW_BF16 && !banks.shared_gate.e4m3_a16) ||
          (banks.shared_up.format == QType::FP8_E4M3FN_ROW_BF16 && !banks.shared_up.e4m3_a16)));
    const bool middle_e4m3 =
        (banks.down.format == QType::FP8_E4M3FN_ROW_BF16 && !banks.down.e4m3_a16) ||
        (shared != nullptr && banks.shared_down.format == QType::FP8_E4M3FN_ROW_BF16 &&
         !banks.shared_down.e4m3_a16);
    if (tokens >= kMmaTokens && (input_e4m3 || middle_e4m3)) {
        detail::require_fp8_a8_card();
    }
    auto scope = workspace.scope();
    Tensor selected = ids;
    if (parts) {
        selected = workspace.alloc(DType::I32, {top, tokens});
        select_parts<<<(tokens * top + 255) / 256, 256, 0, stream>>>(
            static_cast<const int*>(ids.data), static_cast<const unsigned char*>(parts->data),
            tokens * top, static_cast<int*>(selected.data));
        CUDA_CHECK(cudaGetLastError());
    }
    Tensor middle = workspace.alloc(DType::FP32, {kWidth, (top + 1), tokens});
    Tensor products = workspace.alloc(DType::FP32, {kHidden, (top + 1), tokens});
    Tensor iq = workspace.alloc(DType::I8, {kHidden, tokens});
    Tensor is = workspace.alloc(DType::FP32, {kHidden / 32, tokens});
    Tensor mq = workspace.alloc(DType::I8, {kWidth, (top + 1), tokens});
    Tensor ms = workspace.alloc(DType::FP32, {kWidth / 32, (top + 1), tokens});
    auto* middle_p = static_cast<float*>(middle.data);
    auto* products_p = static_cast<float*>(products.data);
    auto* input_q = static_cast<signed char*>(iq.data);
    auto* input_scales = static_cast<float*>(is.data);
    auto* middle_q = static_cast<signed char*>(mq.data);
    auto* middle_scales = static_cast<float*>(ms.data);
    if (parts && tokens >= kMmaTokens) {
        // Grouped kernels visit only included pairs; quantization also visits the excluded
        // middle rows. Initialize those rows without dereferencing any excluded weight.
        CUDA_CHECK(cudaMemsetAsync(middle_p, 0, std::size_t(kWidth) * (top + 1) * tokens * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(products_p, 0, std::size_t(kHidden) * (top + 1) * tokens * sizeof(float), stream));
    }
    RouteGroups groups;
    if (tokens >= kMmaTokens) {
        Tensor metadata = workspace.alloc(DType::I32, {kMaxExperts * 3 + 1});
        Tensor pairs = workspace.alloc(DType::I32, {tokens * top});
        Tensor tiles = workspace.alloc(DType::I32, {tile_capacity(tokens, top) * 2});
        auto* data = static_cast<int*>(metadata.data);
        groups = {data, data + kMaxExperts, data + 2 * kMaxExperts, data + 3 * kMaxExperts,
                  static_cast<int*>(pairs.data), static_cast<int2*>(tiles.data), tile_capacity(tokens, top), top};
        CUDA_CHECK(cudaMemsetAsync(groups.counts, 0, kMaxExperts * sizeof(int), stream));
        count_routes<<<(tokens * top + 255) / 256, 256, 0, stream>>>(
            static_cast<const int*>(selected.data), tokens * top, groups.counts);
        plan_groups<<<1, kMaxExperts, 0, stream>>>(groups, banks.experts);
        scatter_routes<<<(tokens * top + 255) / 256, 256, 0, stream>>>(
            static_cast<const int*>(selected.data), tokens * top, groups);
        CUDA_CHECK(cudaGetLastError());
    }
    const bool input_a8 = input_e4m3 || banks.gate.integer_a8 || banks.up.integer_a8 ||
        (shared != nullptr && (banks.shared_gate.integer_a8 || banks.shared_up.integer_a8));
    if (input_a8) {
        const int groups = tokens * (kHidden / 32);
        if (input_e4m3) {
            quantize_groups_e4m3<__nv_bfloat16, kHidden>
                <<<(groups + kWarps - 1) / kWarps, kWarps * 32, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(m.data), tokens,
                    reinterpret_cast<unsigned char*>(input_q), input_scales);
        } else {
            quantize_groups<__nv_bfloat16, kHidden>
                <<<(groups + kWarps - 1) / kWarps, kWarps * 32, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(m.data), tokens, input_q, input_scales);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    dispatch<false>(m, selected, banks.gate, banks.up, banks.down, middle_p, products_p,
                    input_q, input_scales, middle_q, middle_scales, groups, stream, true);
    if (shared != nullptr) {
        dispatch<true>(m, ids, banks.shared_gate, banks.shared_up, banks.shared_down, middle_p,
                       products_p, input_q, input_scales, middle_q, middle_scales, groups, stream,
                       true);
    }
    if (middle_e4m3 || banks.down.integer_a8 ||
        (shared != nullptr && banks.shared_down.integer_a8)) {
        const int groups = tokens * (top + 1) * (kWidth / 32);
        if (middle_e4m3) {
            quantize_groups_e4m3<float, kWidth>
                <<<(groups + kWarps - 1) / kWarps, kWarps * 32, 0, stream>>>(
                    middle_p, tokens * (top + 1), reinterpret_cast<unsigned char*>(middle_q),
                    middle_scales);
        } else {
            quantize_groups<float, kWidth>
                <<<(groups + kWarps - 1) / kWarps, kWarps * 32, 0, stream>>>(
                    middle_p, tokens * (top + 1), middle_q, middle_scales);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    dispatch<false>(m, selected, banks.gate, banks.up, banks.down, middle_p, products_p,
                    input_q, input_scales, middle_q, middle_scales, groups, stream, false);
    if (shared != nullptr) {
        dispatch<true>(m, ids, banks.shared_gate, banks.shared_up, banks.shared_down, middle_p,
                       products_p, input_q, input_scales, middle_q, middle_scales, groups, stream,
                       false);
    }
    const std::int64_t count = std::int64_t(kHidden) * tokens;
    merge_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(top, products_p,
        static_cast<const float*>(weights.data),
        shared != nullptr ? static_cast<const float*>(shared->data) : nullptr,
        parts ? static_cast<const unsigned char*>(parts->data) : nullptr, count,
        static_cast<float*>(y.data));
    CUDA_CHECK(cudaGetLastError());
}
