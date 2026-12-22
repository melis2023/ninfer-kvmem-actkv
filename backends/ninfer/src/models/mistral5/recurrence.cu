// The recurrent mixer over a prompt chunk: its causal convolutions in time segments, then its
// three Householder updates a token as one scan through the tokens.
//
// A token turns a head's state S [value][key] into S <- g S, then three times
// S <- S + b (v - S k) k^T / |k|. With k' = k / |k|, the r-th update's coefficient
// c_r = b_r (v_r - g S k'_r - sum_{u<r} c_u k'_u . k'_r) needs the state only through g S k'_r, so
// record_kernel first finds every token's decay, gates, inverse norms and the inner products of its
// keys, and scan_kernel takes each row of the state through the tokens with three dot products and
// one pass of updates a token. All of it is FP32, as the one-token-at-a-time delta_kernel.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/common/device_multiprocessors.h"
#include "ops/common/memory.cuh"

#include <algorithm>
#include <cstdint>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kSegment = 64;

// The raw rows before each segment of [history | x], and the last three of it: what a segment's
// first tokens convolve with, taken before the segments overwrite x.
template <int Dim>
__global__ void boundary_kernel(const B* x, const B* past, B* edges, int n) {
    const int begin = min(int(blockIdx.x) * kSegment, n), row = begin - 3 + int(blockIdx.y);
    const auto* from =
        reinterpret_cast<const unsigned*>(row < 0 ? past + (row + 3) * Dim : x + row * Dim);
    auto* to = reinterpret_cast<unsigned*>(edges + (3 * blockIdx.x + blockIdx.y) * Dim);
    for (int i = threadIdx.x; i < Dim / 2; i += blockDim.x) { to[i] = from[i]; }
}

// Block (c, s): 512 channels of segment s, eight tokens of raw rows read ahead of their outputs.
template <int Dim>
__global__ void segment_kernel(B* x, Weight weights, const B* edges, B* past, int n) {
    constexpr int kAhead = 8;
    const int pair = blockIdx.x * 256 + threadIdx.x, segment = blockIdx.y;
    if (pair >= Dim / 2) { return; }
    const int first = segment * kSegment, last = min(n, first + kSegment);
    const auto* edge = reinterpret_cast<const unsigned*>(edges) + pair;
    float2 w[4], u[3];
    const uint4 bits = static_cast<const uint4*>(weights)[pair]; // channel 2 pair, then 2 pair + 1
    const float2 a = pair_of(bits.x), b = pair_of(bits.y), c = pair_of(bits.z), d = pair_of(bits.w);
    w[0] = {a.x, c.x}, w[1] = {a.y, c.y}, w[2] = {b.x, d.x}, w[3] = {b.y, d.y};
#pragma unroll
    for (int i = 0; i < 3; ++i) { u[i] = pair_of(edge[(3 * segment + i) * (Dim / 2)]); }
    auto* rows = reinterpret_cast<unsigned*>(x) + pair;
    for (int t = first; t < last; t += kAhead) {
        unsigned raw[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            raw[i] = t + i < last ? rows[std::int64_t(t + i) * (Dim / 2)] : 0;
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const float2 z = pair_of(raw[i]);
            const float p  = w[0].x * u[0].x + w[1].x * u[1].x + w[2].x * u[2].x + w[3].x * z.x;
            const float q  = w[0].y * u[0].y + w[1].y * u[1].y + w[2].y * u[2].y + w[3].y * z.y;
            if (t + i < last) {
                rows[std::int64_t(t + i) * (Dim / 2)] = pack(p * sigmoid(p), q * sigmoid(q));
            }
            u[0] = u[1], u[1] = u[2], u[2] = z;
        }
    }
    if (last == n) {
        const int end = (n + kSegment - 1) / kSegment;
        auto* out     = reinterpret_cast<unsigned*>(past) + pair;
#pragma unroll
        for (int i = 0; i < 3; ++i) { out[i * (Dim / 2)] = edge[(3 * end + i) * (Dim / 2)]; }
    }
}

// A token's decay, sigmoid gates and inverse key norms, the inner products of its normalized
// keys and its query's output factor: warp (token, head), four keys a lane.
struct Record {
    float decay, b0, b1, b2, i0, i1, i2, g01, g02, g12, qn, pad;
};
static_assert(sizeof(Record) == 48);

template <class G>
__global__ void record_kernel(Delta d, Weight a_log, Weight dt, Record* records, int n) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (w >= n * G::heads) { return; }
    const int h = w % G::heads;
    float k[3][4], q[4], sums[7] = {};
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const auto* from = reinterpret_cast<const uint2*>(d.k + (std::int64_t(w) * 3 + r) * key);
        const uint2 bits = from[lane];
        const float2 a = pair_of(bits.x), b = pair_of(bits.y);
        k[r][0] = a.x, k[r][1] = a.y, k[r][2] = b.x, k[r][3] = b.y;
    }
    {
        const uint2 bits = reinterpret_cast<const uint2*>(d.q + std::int64_t(w) * key)[lane];
        const float2 a = pair_of(bits.x), b = pair_of(bits.y);
        q[0] = a.x, q[1] = a.y, q[2] = b.x, q[3] = b.y;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sums[0] += k[0][i] * k[0][i], sums[1] += k[1][i] * k[1][i], sums[2] += k[2][i] * k[2][i];
        sums[3] += k[0][i] * k[1][i], sums[4] += k[0][i] * k[2][i], sums[5] += k[1][i] * k[2][i];
        sums[6] += q[i] * q[i];
    }
#pragma unroll
    for (float& s : sums) { s = warp_sum(s); }
    if (lane) { return; }
    Record r;
    r.decay = decay_of<G>(get(d.decay, w), get(a_log, h), get(dt, h));
    r.b0 = sigmoid(get(d.beta, 3 * w)), r.b1 = sigmoid(get(d.beta, 3 * w + 1));
    r.b2 = sigmoid(get(d.beta, 3 * w + 2));
    r.i0 = rsqrtf(sums[0] + 1e-6f), r.i1 = rsqrtf(sums[1] + 1e-6f), r.i2 = rsqrtf(sums[2] + 1e-6f);
    r.g01 = sums[3] * r.i0 * r.i1, r.g02 = sums[4] * r.i0 * r.i2, r.g12 = sums[5] * r.i1 * r.i2;
    r.qn = rsqrtf(key * (sums[6] + 1e-6f)), r.pad = 0.f;
    records[w] = r;
}

// Block (head, Rows rows of its state): kLanes lanes a row, lane l keeping keys 4 (l + kLanes j)
// + e. kStage tokens at a time wait in shared memory as FP32 (their keys, query, the block's
// targets and their record). The next stage arrives in registers, or directly in shared
// memory for 16 rows on SM120. Each thread consumes its own copies before reusing its slots.
// A token's output is reduced with the next token's dot products.
constexpr int kLanes = 8, kStage = 8, kKeys = key / kLanes;

template <int Rows>
struct Stage {
    float k[kStage][3][key], q[kStage][key], v[kStage][3][Rows];
    Record record[kStage];
};

template <class G, int Rows>
__global__ void __launch_bounds__(Rows* kLanes)
    scan_kernel(Delta d, const Record* records, float* state, int n) {
    constexpr int heads = G::heads, kThreads = Rows * kLanes, kTargets = Rows / 8;
    constexpr int kUnits = 3 * key / 8 + key / 8 + 3 * kTargets + sizeof(Record) / 16; // 16 bytes
    constexpr int kLoads = (kStage * kUnits + kThreads - 1) / kThreads;
    static_assert(Rows % 8 == 0 && sizeof(Stage<Rows>) * 2 <= 48 * 1024);
    __shared__ __align__(16) Stage<Rows> stages[2];
    const int h = blockIdx.x, first = blockIdx.y * Rows, tid = threadIdx.x;
    const int l = tid % kLanes, at = tid / kLanes, row = first + at;
    float s[kKeys];
    auto* own = reinterpret_cast<float4*>(state + (std::int64_t(h) * value + row) * key);
#pragma unroll
    for (int j = 0; j < kKeys / 4; ++j) {
        const float4 f = own[l + kLanes * j];
        s[4 * j] = f.x, s[4 * j + 1] = f.y, s[4 * j + 2] = f.z, s[4 * j + 3] = f.w;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
    constexpr bool kAsync = Rows == 16;
#else
    constexpr bool kAsync = false;
#endif
    constexpr int kSlots = kAsync ? kStage * kUnits : 1;
    static_assert(sizeof(Stage<Rows>) * 2 + sizeof(uint4) * kSlots <= 48 * 1024);
    __shared__ uint4 pending[kSlots];
    uint4 loads[kLoads];
    const auto fetch = [&](int stage) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int unit = i * kThreads + tid, j = unit / kUnits, u = unit % kUnits;
            const int t    = stage * kStage + j;
            if constexpr (!kAsync) { loads[i] = make_uint4(0, 0, 0, 0); }
            if (unit >= kStage * kUnits || t >= n) { continue; }
            const std::int64_t th = std::int64_t(t) * heads + h;
            const uint4* from;
            if (u < 3 * key / 8) {
                from = reinterpret_cast<const uint4*>(d.k + th * 3 * key) + u;
            } else if (u < 4 * key / 8) {
                from = reinterpret_cast<const uint4*>(d.q + th * key) + (u - 3 * key / 8);
            } else if (const int x = u - 4 * key / 8; x < 3 * kTargets) {
                const B* targets = d.v + (3 * th + x / kTargets) * value + first;
                from = reinterpret_cast<const uint4*>(targets) + x % kTargets;
            } else {
                from = reinterpret_cast<const uint4*>(records + th) + (x - 3 * kTargets);
            }
            if constexpr (kAsync) {
                ops::cp_async<16, ops::Cache::cg>(pending + unit, from);
            } else {
                loads[i] = *from;
            }
        }
    };
    const auto put = [&](Stage<Rows>& z, int stage) {
        if constexpr (kAsync) {
            ops::cp_commit();
            ops::cp_wait<0>();
        }
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int unit = i * kThreads + tid, j = unit / kUnits, u = unit % kUnits;
            if (unit >= kStage * kUnits) { continue; }
            if constexpr (kAsync) {
                if (stage * kStage + j >= n) { continue; }
            }
            const uint4 w = kAsync ? pending[unit] : loads[i];
            float* to;
            if (u < 3 * key / 8) {
                to = &z.k[j][0][0] + 8 * u;
            } else if (u < 4 * key / 8) {
                to = &z.q[j][0] + 8 * (u - 3 * key / 8);
            } else if (const int x = u - 4 * key / 8; x < 3 * kTargets) {
                to = &z.v[j][x / kTargets][0] + 8 * (x % kTargets);
            } else {
                reinterpret_cast<uint4*>(&z.record[j])[x - 3 * kTargets] = w;
                continue;
            }
            const float2 a = pair_of(w.x), b = pair_of(w.y), c = pair_of(w.z), e = pair_of(w.w);
            reinterpret_cast<float4*>(to)[0] = make_float4(a.x, a.y, b.x, b.y);
            reinterpret_cast<float4*>(to)[1] = make_float4(c.x, c.y, e.x, e.y);
        }
    };
    float o = 0.f, factor = 0.f; // the last token's unreduced output and its factor
    const auto write = [&](int t) {
        if (l == 0) {
            d.out[(std::int64_t(t) * heads + h) * value + row] = __float2bfloat16_rn(o * factor);
        }
    };
    const auto step = [&](const Stage<Rows>& z, int j, int t) {
        float k0[kKeys], k1[kKeys], k2[kKeys], a0 = 0.f, a1 = 0.f, a2 = 0.f;
#pragma unroll
        for (int i = 0; i < kKeys / 4; ++i) {
            const float4 x = reinterpret_cast<const float4*>(z.k[j][0])[l + kLanes * i];
            const float4 y = reinterpret_cast<const float4*>(z.k[j][1])[l + kLanes * i];
            const float4 w = reinterpret_cast<const float4*>(z.k[j][2])[l + kLanes * i];
            k0[4 * i] = x.x, k0[4 * i + 1] = x.y, k0[4 * i + 2] = x.z, k0[4 * i + 3] = x.w;
            k1[4 * i] = y.x, k1[4 * i + 1] = y.y, k1[4 * i + 2] = y.z, k1[4 * i + 3] = y.w;
            k2[4 * i] = w.x, k2[4 * i + 1] = w.y, k2[4 * i + 2] = w.z, k2[4 * i + 3] = w.w;
        }
#pragma unroll
        for (int i = 0; i < kKeys; ++i) {
            a0 = fmaf(k0[i], s[i], a0), a1 = fmaf(k1[i], s[i], a1), a2 = fmaf(k2[i], s[i], a2);
        }
#pragma unroll
        for (int m = 1; m < kLanes; m *= 2) {
            a0 += __shfl_xor_sync(0xffffffff, a0, m), a1 += __shfl_xor_sync(0xffffffff, a1, m);
            a2 += __shfl_xor_sync(0xffffffff, a2, m), o += __shfl_xor_sync(0xffffffff, o, m);
        }
        if (t > 0) { write(t - 1); }
        const Record& r = z.record[j];
        const float d0 = r.decay * a0 * r.i0, d1 = r.decay * a1 * r.i1, d2 = r.decay * a2 * r.i2;
        const float c0 = r.b0 * (z.v[j][0][at] - d0);
        const float c1 = r.b1 * (z.v[j][1][at] - fmaf(c0, r.g01, d1));
        const float c2 = r.b2 * (z.v[j][2][at] - fmaf(c1, r.g12, fmaf(c0, r.g02, d2)));
        const float e0 = c0 * r.i0, e1 = c1 * r.i1, e2 = c2 * r.i2;
#pragma unroll
        for (int i = 0; i < kKeys; ++i) {
            s[i] = fmaf(e2, k2[i], fmaf(e1, k1[i], fmaf(e0, k0[i], r.decay * s[i])));
        }
        o = 0.f;
#pragma unroll
        for (int i = 0; i < kKeys / 4; ++i) {
            const float4 x = reinterpret_cast<const float4*>(z.q[j])[l + kLanes * i];
            o = fmaf(x.x, s[4 * i], o), o = fmaf(x.y, s[4 * i + 1], o);
            o = fmaf(x.z, s[4 * i + 2], o), o = fmaf(x.w, s[4 * i + 3], o);
        }
        factor = r.qn;
    };
    fetch(0);
    put(stages[0], 0);
    __syncthreads();
    for (int stage = 0; stage * kStage < n; ++stage) {
        fetch(stage + 1);
        const auto& z = stages[stage & 1];
#pragma unroll 1
        for (int j = 0, t = stage * kStage; j < kStage && t < n; ++j, ++t) { step(z, j, t); }
        put(stages[(stage + 1) & 1], stage + 1);
        __syncthreads();
    }
#pragma unroll
    for (int m = 1; m < kLanes; m *= 2) { o += __shfl_xor_sync(0xffffffff, o, m); }
    write(n - 1);
#pragma unroll
    for (int j = 0; j < kKeys / 4; ++j) {
        own[l + kLanes * j] = make_float4(s[4 * j], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3]);
    }
}

template <int Dim>
B* convolve(B* x, Weight weights, B* past, B* edges, int n, cudaStream_t stream) {
    const int segments = (n + kSegment - 1) / kSegment;
    boundary_kernel<Dim><<<dim3(segments + 1, 3), 256, 0, stream>>>(x, past, edges, n);
    segment_kernel<Dim>
        <<<dim3((Dim / 2 + 255) / 256, segments), 256, 0, stream>>>(x, weights, edges, past, n);
    return edges + std::int64_t(3 * (segments + 1)) * Dim;
}

} // namespace

template <class G>
std::size_t span_workspace_bytes(int n) {
    const std::size_t segments = (n + kSegment - 1) / kSegment;
    return 256 + std::max(std::size_t(history<G>) * (segments + 1) * sizeof(B),
                          std::size_t(n) * G::heads * sizeof(Record));
}

template <class G>
void delta_spans(const Layer& l, Delta d, B* conv, float* state, void* workspace, int n,
                 cudaStream_t stream) {
    constexpr int q = G::heads * key, k = 3 * q, v = 3 * G::heads * value;
    const auto base = (reinterpret_cast<std::uintptr_t>(workspace) + 255) / 256 * 256;
    B* edges        = reinterpret_cast<B*>(base);
    edges           = convolve<q>(d.q, l.q_conv, conv, edges, n, stream);
    edges           = convolve<k>(d.k, l.k_conv, conv + 3 * q, edges, n, stream);
    (void)convolve<v>(d.v, l.v_conv, conv + 3 * (q + k), edges, n, stream);
    auto* records = reinterpret_cast<Record*>(base);
    record_kernel<G><<<(n * G::heads + 7) / 8, 256, 0, stream>>>(d, l.a_log, l.dt, records, n);
    // 16 rows a block while those blocks fit on the SMs at once; 32 when they would not, which
    // halves what the blocks stage.
    const int sms = ops::detail::current_device_multiprocessors(80);
    if (G::heads * (value / 16) <= sms) {
        scan_kernel<G, 16>
            <<<dim3(G::heads, value / 16), 16 * kLanes, 0, stream>>>(d, records, state, n);
    } else {
        scan_kernel<G, 32>
            <<<dim3(G::heads, value / 32), 32 * kLanes, 0, stream>>>(d, records, state, n);
    }
    CUDA_CHECK(cudaGetLastError());
}

template std::size_t span_workspace_bytes<Nano>(int);
template std::size_t span_workspace_bytes<Flash>(int);
template void delta_spans<Nano>(const Layer&, Delta, B*, float*, void*, int, cudaStream_t);
template void delta_spans<Flash>(const Layer&, Delta, B*, float*, void*, int, cudaStream_t);

} // namespace ninfer::models::mistral5::kernels
