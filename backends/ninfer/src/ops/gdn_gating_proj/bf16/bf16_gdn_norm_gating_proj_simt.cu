#include "core/weight.h"
#include "ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_kernels.h"
#include "core/device_launch.h"
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/hadamard_transform.cuh"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/q8_1_value.cuh"

#include <cuda_bf16.h>

#include <cstddef>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
// Each head computes both control dots and the complete norm. RMS scaling can be
// applied after the dots; h is independently rounded from the full normalized input.
// Rotate writes h already in the rotated basis of the input projection that consumes it: the head
// CTAs of the first D / 1024 heads each transform one 1024-block of every token in their tile from
// the same BF16 values the unrotated route stores. Quantize also writes h, in either basis, as the
// GGUF vector products' q8 activation (gguf::Q8Sink of gguf::vector_activation_bytes(D, tokens)).
// D, H: the 27B's 5120 rows and 48 heads, or the 35B-A3B's 2048 and 32.
template <int D, int H, int Tile, int Threads, bool Rotate, bool Quantize = false>
__global__ __launch_bounds__(Threads) void gdn_norm_gating_simt(
    const __nv_bfloat16* x, const __nv_bfloat16* nw, const __nv_bfloat16* aw,
    const __nv_bfloat16* bw, const float* alog, const float* bias, const __nv_bfloat16* signs,
    __nv_bfloat16* h, float* g, float* beta, int tokens, float eps, gguf::Q8Sink q8) {
    pdl::enter();
    constexpr int Warps = Threads / 32;
    static_assert(D % 8 == 0);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, head = blockIdx.x,
              first = blockIdx.y * Tile;
    float aa[Tile]{}, bb[Tile]{}, ss[Tile]{};
    for (int base = tid * 8; base < D; base += Threads * 8) {
        const int4 av = load_vec<int4>(aw + head * D + base),
                   bv = load_vec<int4>(bw + head * D + base), nv = load_vec<int4>(nw + base);
        const auto* ap = reinterpret_cast<const unsigned*>(&av);
        const auto* bp = reinterpret_cast<const unsigned*>(&bv);
        const auto* np = reinterpret_cast<const unsigned*>(&nv);
#pragma unroll
        for (int t = 0; t < Tile; ++t) {
            if (first + t >= tokens) continue;
            const int4 xv  = load_vec<int4>(x + std::int64_t(first + t) * D + base);
            const auto* xp = reinterpret_cast<const unsigned*>(&xv);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 a = bf16x2_bits_to_float2(ap[p]), b = bf16x2_bits_to_float2(bp[p]);
                const float2 n = bf16x2_bits_to_float2(np[p]), v = bf16x2_bits_to_float2(xp[p]);
                const float z0 = v.x * (1.0f + n.x), z1 = v.y * (1.0f + n.y);
                aa[t] = fmaf(a.x, z0, aa[t]);
                aa[t] = fmaf(a.y, z1, aa[t]);
                bb[t] = fmaf(b.x, z0, bb[t]);
                bb[t] = fmaf(b.y, z1, bb[t]);
                ss[t] = fmaf(v.x, v.x, ss[t]);
                ss[t] = fmaf(v.y, v.y, ss[t]);
            }
        }
    }
    __shared__ float partial[3][Tile][Warps], inverse[Tile];
#pragma unroll
    for (int t = 0; t < Tile; ++t) {
        aa[t] = warp_reduce_sum(aa[t]);
        bb[t] = warp_reduce_sum(bb[t]);
        ss[t] = warp_reduce_sum(ss[t]);
        if (lane == 0) {
            partial[0][t][warp] = aa[t];
            partial[1][t][warp] = bb[t];
            partial[2][t][warp] = ss[t];
        }
    }
    __syncthreads();
    if (tid < Tile) {
        float a = 0, b = 0, s = 0;
#pragma unroll
        for (int w = 0; w < Warps; ++w) {
            a += partial[0][tid][w];
            b += partial[1][tid][w];
            s += partial[2][tid][w];
        }
        const float inv = rsqrtf(s / D + eps);
        inverse[tid]    = inv;
        if (first + tid < tokens) {
            const auto i = std::int64_t(first + tid) * H + head;
            g[i]         = -expf(alog[head]) * softplus(a * inv + bias[head]);
            beta[i]      = sigmoid(b * inv);
        }
    }
    __syncthreads();
    if constexpr (Rotate) {
        // Four warps per (token, 1024-block): the tile's tokens in rounds of Warps / 4, every warp
        // entering the quarter transform's barriers in each round.
        constexpr int kGroups = Warps / kHadamardQuarterWarps;
        __shared__ HadamardQuarterShared transform[kGroups];
        const int group   = warp / kHadamardQuarterWarps;
        const int quarter = warp % kHadamardQuarterWarps;
        if (head >= D / kHadamardTransformBlock) { return; }
        const int block_base = head * kHadamardTransformBlock;
#pragma unroll
        for (int round = 0; round < (Tile + kGroups - 1) / kGroups; ++round) {
            const int t = round * kGroups + group;
            if (t < Tile && first + t < tokens) {
                const std::int64_t row = std::int64_t(first + t) * D;
                const int offset       = block_base + quarter * kWarpSize * 8 + lane * 8;
                float xv[8];
                float nv[8];
                hadamard_unpack8(load_vec<uint4>(x + row + offset), xv);
                hadamard_unpack8(load_vec<uint4>(nw + offset), nv);
                float v[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v[j] = __bfloat162float(__float2bfloat16_rn(xv[j] * inverse[t] * (1 + nv[j])));
                }
                hadamard_quarter_forward_store<Quantize>(v, signs + block_base,
                                                         h + row + block_base, transform[group],
                                                         quarter, lane, [] { __syncthreads(); },
                                                         q8, first + t, block_base);
            } else {
                __syncthreads();
                __syncthreads();
            }
        }
        return;
    }
    // Disjoint, pair-aligned h slices across the H heads avoid a separate norm kernel. Quantize
    // gives each head whole 32-value blocks instead (64 pairs: the 27B's first 40 heads, the 35B's
    // first 16), every lane of its two warps holding a pair: a value's BF16 h is the same either way.
    constexpr int PairsPerHead = Quantize ? 64 : (D / 2 + H - 1) / H;
    static_assert(!Quantize || (Threads >= PairsPerHead && PairsPerHead * H >= D / 2));
    const int pair = head * PairsPerHead + tid;
    if (tid < PairsPerHead && pair < D / 2) {
        const float2 n = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(nw)[pair]);
#pragma unroll
        for (int t = 0; t < Tile; ++t)
            if (first + t < tokens) {
                const auto i   = std::int64_t(first + t) * (D / 2) + pair;
                const float2 v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(x)[i]);
                const __nv_bfloat162 out = __floats2bfloat162_rn(v.x * inverse[t] * (1 + n.x),
                                                                 v.y * inverse[t] * (1 + n.y));
                reinterpret_cast<__nv_bfloat162*>(h)[i] = out;
                if constexpr (Quantize) {
                    const float2 q = __bfloat1622float2(out);
                    q8.pair(q.x, q.y, 2 * pair, first + t);
                }
            }
    }
}

template <int D, int H, int ThreadsPerToken>
void launch_norm_gating_simt(const Tensor& x, const Tensor& norm_weight, float eps, Tensor& h,
                             const Weight& a_weight, const Weight& b_weight, const Tensor& alog,
                             const Tensor& bias, Tensor& g, Tensor& beta, const Tensor* signs,
                             cudaStream_t stream, void* vector_input, bool transposed) {
    const auto q8 = gguf::make_q8_sink(vector_input, D, x.ne[1], transposed);
    const auto launch = [&]<int T, int Threads>() {
        const auto run = [&]<bool Rotate, bool Q = false>() {
            CUDA_CHECK(pdl::launch_consumer(
                {dim3(H, (x.ne[1] + T - 1) / T), dim3(Threads), 0, stream},
                gdn_norm_gating_simt<D, H, T, Threads, Rotate, Q>,
                static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const __nv_bfloat16*>(norm_weight.data),
                static_cast<const __nv_bfloat16*>(a_weight.qdata),
                static_cast<const __nv_bfloat16*>(b_weight.qdata),
                static_cast<const float*>(alog.data), static_cast<const float*>(bias.data),
                Rotate ? static_cast<const __nv_bfloat16*>(signs->data) : nullptr,
                static_cast<__nv_bfloat16*>(h.data), static_cast<float*>(g.data),
                static_cast<float*>(beta.data), x.ne[1], eps, q8));
        };
        const bool quantize = vector_input != nullptr;
        if (signs != nullptr) {
            quantize ? run.template operator()<true, true>() : run.template operator()<true>();
        } else {
            quantize ? run.template operator()<false, true>() : run.template operator()<false>();
        }
    };
    const int tokens = x.ne[1];
    if constexpr (ThreadsPerToken == 512) {
        if (tokens <= 2)
            launch.template operator()<1, 512>();
        else if (tokens <= 14)
            launch.template operator()<2, 512>();
        else if (tokens <= 28)
            launch.template operator()<2, 256>();
        else
            launch.template operator()<4, 256>();
    } else {
        if (tokens <= 2)
            launch.template operator()<1, 256>();
        else
            launch.template operator()<2, 256>();
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void bf16_gdn_norm_gating_proj_27_launch(const Tensor& x, const Tensor& norm_weight, float eps,
                                         Tensor& h, const Weight& a_weight, const Weight& b_weight,
                                         const Tensor& alog, const Tensor& bias, Tensor& g,
                                         Tensor& beta, const Tensor* signs, cudaStream_t stream,
                                         void* vector_input, bool transposed) {
    launch_norm_gating_simt<5120, 48, 512>(x, norm_weight, eps, h, a_weight, b_weight, alog, bias,
                                           g, beta, signs, stream, vector_input, transposed);
}

void bf16_gdn_norm_gating_proj_35_launch(const Tensor& x, const Tensor& norm_weight, float eps,
                                         Tensor& h, const Weight& a_weight, const Weight& b_weight,
                                         const Tensor& alog, const Tensor& bias, Tensor& g,
                                         Tensor& beta, const Tensor* signs, cudaStream_t stream,
                                         void* vector_input, bool transposed) {
    launch_norm_gating_simt<2048, 32, 256>(x, norm_weight, eps, h, a_weight, b_weight, alog, bias,
                                           g, beta, signs, stream, vector_input, transposed);
}
} // namespace ninfer::ops::detail
