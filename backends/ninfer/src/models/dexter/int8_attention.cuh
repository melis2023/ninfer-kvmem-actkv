#pragma once

// Softmax attention over INT8 heads: one scale per token and head for q, k and v.
//
// The scores are exact integer sums times two scales. A query's probabilities times the keys'
// value scales, rounded to unsigned codes with a scale per kGroup keys, multiply the value codes.

#include "models/dexter/activations.cuh"
#include "models/dexter/int8_product.cuh"
#include "ops/common/math.cuh"
#include "ops/common/mma_u8s8.cuh"
#include "ops/common/warp.cuh"

#include <math_constants.h>

namespace ninfer::models::dexter::kernels {

struct Int8Heads {
    const std::int8_t* code; // [tokens][stride], a head's D codes together
    const float* scale;      // [heads][rows], finite up to the key tile's end
    int stride, rows;
};

// What blocks that each read a part of the keys leave for int8_attention_merge_kernel.
struct Int8Parts {
    float* sums;    // [parts][heads][rows][D], the values times the part's weights
    float2* weight; // [parts][heads][rows]: the log2 of the part's unit, and its weights' sum in it
    int rows;
};

// Online softmax over key tiles of Bc rows: a block holds Br queries of one head, a warp sixteen of
// them. Causal: a query at token t reads keys up to t, and `first` is the token of query row 0;
// otherwise the block index runs over the tiles of two spans whose rows see their own span only.
// The output is an INT8 activation, a group's scale per kGroup columns; store.finish(row, at, y)
// finishes four neighbouring values. With PartTiles, causal only, blockIdx.z is the part of the
// keys, that many tiles of them, and the output goes to `parts`.
template <int D, int Queries, int KeyHeads, int Br, int Bc, int Blocks, bool Causal, int PartTiles,
          class Store>
__global__ void __launch_bounds__(Br * 2, Blocks)
    int8_attention_kernel(Int8Heads q, Int8Heads k, Int8Heads v, int first, int count,
                          int second_begin, int second, Store store, Int8Parts parts) {
    constexpr int Threads = Br * 2, Chunks = D / 16, Steps = D / 32;
    constexpr int KeyTiles = Bc / 8, KeySteps = Bc / 32, Groups = Bc / kGroup;
    constexpr unsigned all = 0xffffffffu;
    static_assert(Bc % kGroup == 0 && D % kGroup == 0 && D * 127 * 127 < (1 << 22) &&
                  kGroup * 255 * 127 < (1 << 22));
    static_assert(Causal || PartTiles == 0);

    int q0, begin, end; // rows of q; keys [begin, end)
    if constexpr (Causal) {
        q0    = int(blockIdx.x) * Br;
        begin = 0;
        end   = first + min(q0 + Br, count);
        if constexpr (PartTiles > 0) {
            begin = int(blockIdx.z) * PartTiles * Bc;
            if (begin >= end) { return; }
            end = min(end, begin + PartTiles * Bc);
        }
    } else {
        const int tiles = (count + Br - 1) / Br;
        const int tile  = int(blockIdx.x);
        begin           = tile < tiles ? 0 : second_begin;
        end             = tile < tiles ? count : second_begin + second;
        q0              = begin + (tile < tiles ? tile : tile - tiles) * Br;
    }
    const int q_end = Causal ? count : end;
    const int head = int(blockIdx.y), kv_head = head / (Queries / KeyHeads);
    const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3, inner = lane & 7;

    extern __shared__ __align__(16) std::uint8_t shared[];
    std::int8_t* const q_s = reinterpret_cast<std::int8_t*>(shared);
    std::int8_t* const k_s = q_s + Br * D;
    std::int8_t* const v_s = k_s + Bc * D;
    const auto place       = [](int row, int chunk) { // the rows' banks differ
        return row * D + (chunk ^ (row & (min(Chunks, 8) - 1))) * 16;
    };
    const auto stage = [&](std::int8_t* to, int rows, const Int8Heads& heads, int at, int row0,
                           int stop) {
#pragma unroll 1
        for (int i = tid; i < rows * Chunks; i += Threads) {
            const int row = i / Chunks, chunk = i - row * Chunks;
            const bool live = row0 + row < stop;
            ops::cp_async_zfill<16, ops::Cache::cg>(
                to + place(row, chunk),
                heads.code + std::size_t(live ? row0 + row : row0) * heads.stride + at * D +
                    chunk * 16,
                live ? 16 : 0);
        }
    };
    stage(q_s, Br, q, head, q0, q_end);
    stage(k_s, Bc, k, kv_head, begin, end);
    ops::cp_commit();
    ops::cp_wait<0>();
    __syncthreads();

    const int row0 = warp * 16 + gid, row1 = row0 + 8; // of the block
    unsigned a[Steps][4];
#pragma unroll
    for (int step = 0; step < Steps; ++step) {
        ops::ldmatrix_x4(a[step][0], a[step][1], a[step][2], a[step][3],
                         ops::smem_addr(q_s + place(warp * 16 + inner + ((lane >> 3) & 1) * 8,
                                                    step * 2 + (lane >> 4))));
    }
    // A score times its row's unit is the log2 of a probability. The unit of a query of zeros is
    // not zero: a hidden key's score is -infinity.
    const auto unit = [&](int row) {
        const float scale = __frsqrt_rn(float(D)) * ops::kLog2e;
        const float own = q0 + row < q_end ? q.scale[std::size_t(head) * q.rows + q0 + row] : 0.0f;
        return fmaxf(scale * own, 1e-30f);
    };
    const float unit0 = unit(row0), unit1 = unit(row1);
    const float* const k_scale = k.scale + std::size_t(kv_head) * k.rows + 2 * lid;
    const float* const v_scale = v.scale + std::size_t(kv_head) * v.rows + 2 * lid;

    float acc[Chunks][2][4] = {}; // [chunk of 16 dims][even, odd ones]
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0, l1 = 0;
    const int tiles = (end - begin + Bc - 1) / Bc;
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
        const int key0 = begin + tile * Bc;
        stage(v_s, Bc, v, kv_head, key0, end);
        ops::cp_commit();

        const float2* const k_scales = reinterpret_cast<const float2*>(k_scale + key0);
        const float2* const v_scales = reinterpret_cast<const float2*>(v_scale + key0);
        float score[KeyTiles][4];
        {
            int part[KeyTiles][4];
#pragma unroll
            for (int n = 0; n < KeyTiles; ++n) {
#pragma unroll
                for (int c = 0; c < 4; ++c) { part[n][c] = kIntegerBits; }
            }
#pragma unroll
            for (int step = 0; step < Steps; ++step) {
#pragma unroll
                for (int n = 0; n < KeyTiles; n += 2) {
                    unsigned b[4];
                    ops::ldmatrix_x4(b[0], b[1], b[2], b[3],
                                     ops::smem_addr(k_s + place(n * 8 + inner + (lane >> 4) * 8,
                                                                step * 2 + ((lane >> 3) & 1))));
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        ops::mma_s8(part[n + i][0], part[n + i][1], part[n + i][2], part[n + i][3],
                                    a[step][0], a[step][1], a[step][2], a[step][3], b[2 * i],
                                    b[2 * i + 1]);
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < KeyTiles; ++n) {
                // One multiply-add a score: the base's product rounds off less than one step.
                const float2 s    = k_scales[n * 4];
                const float2 base = make_float2(-kIntegerBase * s.x, -kIntegerBase * s.y);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    score[n][c] = __fmaf_rn(__int_as_float(part[n][c]), c & 1 ? s.y : s.x,
                                            c & 1 ? base.y : base.x);
                }
            }
        }
        // Causal rows see keys up to their own token; every row sees keys before `end` only.
        if (key0 + Bc > (Causal ? first + q0 : end)) {
            const int last0 = Causal ? min(first + q0 + row0 + 1, end) : end;
            const int last1 = Causal ? min(first + q0 + row1 + 1, end) : end;
#pragma unroll
            for (int n = 0; n < KeyTiles; ++n) {
                const int key = key0 + n * 8 + 2 * lid;
                if (key >= last0) { score[n][0] = -CUDART_INF_F; }
                if (key + 1 >= last0) { score[n][1] = -CUDART_INF_F; }
                if (key >= last1) { score[n][2] = -CUDART_INF_F; }
                if (key + 1 >= last1) { score[n][3] = -CUDART_INF_F; }
            }
        }
        float high0 = -CUDART_INF_F, high1 = -CUDART_INF_F;
#pragma unroll
        for (int n = 0; n < KeyTiles; ++n) {
            high0 = fmaxf(high0, fmaxf(score[n][0], score[n][1]));
            high1 = fmaxf(high1, fmaxf(score[n][2], score[n][3]));
        }
        const float top0  = fmaxf(m0, ops::warp_max<4>(high0, all) * unit0);
        const float top1  = fmaxf(m1, ops::warp_max<4>(high1, all) * unit1);
        const float keep0 = exp2_flushed(m0 - top0), keep1 = exp2_flushed(m1 - top1);
        m0 = top0;
        m1 = top1;

        // The probabilities as codes: p[k step][row, key half].
        unsigned p[KeySteps][4];
        float p_scale[Groups][2];
        float sum0 = 0, sum1 = 0;
#pragma unroll
        for (int group = 0; group < Groups; ++group) {
            constexpr int in_group = kGroup / 8;
            float peak0 = 0, peak1 = 0;
#pragma unroll
            for (int i = 0; i < in_group; ++i) {
                const int n    = group * in_group + i;
                const float2 s = v_scales[n * 4];
                float* const x = score[n];
                x[0]           = exp2_flushed(__fmaf_rn(x[0], unit0, -top0));
                x[1]           = exp2_flushed(__fmaf_rn(x[1], unit0, -top0));
                x[2]           = exp2_flushed(__fmaf_rn(x[2], unit1, -top1));
                x[3]           = exp2_flushed(__fmaf_rn(x[3], unit1, -top1));
                sum0 += x[0] + x[1];
                sum1 += x[2] + x[3];
                x[0] *= s.x, x[1] *= s.y, x[2] *= s.x, x[3] *= s.y;
                peak0 = fmaxf(peak0, fmaxf(x[0], x[1]));
                peak1 = fmaxf(peak1, fmaxf(x[2], x[3]));
            }
            peak0              = ops::warp_max<4>(peak0, all);
            peak1              = ops::warp_max<4>(peak1, all);
            p_scale[group][0]  = peak0 * (1.0f / 255.0f);
            p_scale[group][1]  = peak1 * (1.0f / 255.0f);
            const float steps0 = peak0 > 0 ? 255.0f / peak0 : 0.0f;
            const float steps1 = peak1 > 0 ? 255.0f / peak1 : 0.0f;
#pragma unroll
            for (int i = 0; i < in_group; ++i) {
                if (i & 1) { continue; }
                const int n = group * in_group + i, half = (n >> 1) & 1;
                const float low[4]  = {score[n][0], score[n][1], score[n + 1][0], score[n + 1][1]};
                const float high[4] = {score[n][2], score[n][3], score[n + 1][2], score[n + 1][3]};
                p[n / 4][2 * half]  = to_codes(low, steps0);
                p[n / 4][2 * half + 1] = to_codes(high, steps1);
            }
        }
        l0 = __fmaf_rn(l0, keep0, sum0);
        l1 = __fmaf_rn(l1, keep1, sum1);

        ops::cp_wait<0>();
        __syncthreads();
        if (tile + 1 < tiles) {
            stage(k_s, Bc, k, kv_head, key0 + Bc, end);
            ops::cp_commit();
        }
#pragma unroll
        for (int chunk = 0; chunk < Chunks; ++chunk) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[chunk][0][c] *= c < 2 ? keep0 : keep1;
                acc[chunk][1][c] *= c < 2 ? keep0 : keep1;
            }
#pragma unroll
            for (int group = 0; group < Groups; ++group) {
                constexpr int in_group = kGroup / 32;
                int even[4], odd[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) { even[c] = odd[c] = kIntegerBits; }
#pragma unroll
                for (int i = 0; i < in_group; ++i) {
                    const int step = group * in_group + i;
                    // Thread (gid, lid) holds codes 2 gid and 2 gid + 1 of keys 2 lid and
                    // 2 lid + 1 of each eight, the pairs `p` holds too.
                    unsigned b[4];
                    ops::ldmatrix_x4_t(b[0], b[1], b[2], b[3],
                                       ops::smem_addr(v_s + place(step * 32 + lane, chunk)));
                    const unsigned* const codes = p[step];
                    ops::mma_u8s8(even[0], even[1], even[2], even[3], codes[0], codes[1], codes[2],
                                  codes[3], __byte_perm(b[0], b[1], 0x6420),
                                  __byte_perm(b[2], b[3], 0x6420));
                    ops::mma_u8s8(odd[0], odd[1], odd[2], odd[3], codes[0], codes[1], codes[2],
                                  codes[3], __byte_perm(b[0], b[1], 0x7531),
                                  __byte_perm(b[2], b[3], 0x7531));
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float scale = p_scale[group][c >> 1];
                    acc[chunk][0][c] =
                        __fmaf_rn(__int_as_float(even[c]) - kIntegerBase, scale, acc[chunk][0][c]);
                    acc[chunk][1][c] =
                        __fmaf_rn(__int_as_float(odd[c]) - kIntegerBase, scale, acc[chunk][1][c]);
                }
            }
        }
        ops::cp_wait<0>();
        __syncthreads();
    }

    if constexpr (PartTiles > 0) {
        l0 = ops::warp_sum<4>(l0, all);
        l1 = ops::warp_sum<4>(l1, all);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = q0 + (half ? row1 : row0), c = 2 * half;
            // A row before the part has none of its keys.
            if (row >= q_end || first + row < begin) { continue; }
            const std::size_t at =
                (std::size_t(blockIdx.z) * Queries + head) * parts.rows + std::size_t(row);
#pragma unroll
            for (int i = 0; i < Chunks; ++i) {
                ops::store_vec(
                    parts.sums + at * D + i * 16 + 4 * lid,
                    make_float4(acc[i][0][c], acc[i][1][c], acc[i][0][c + 1], acc[i][1][c + 1]));
            }
            if (lid == 0) { parts.weight[at] = half ? make_float2(m1, l1) : make_float2(m0, l0); }
        }
        return;
    }

    // A row's sum stays positive: its own token is among its keys. The queries' place in shared
    // memory collects the codes, so that rows leave in whole vectors.
    const float inverse0       = __frcp_rn(ops::warp_sum<4>(l0, all));
    const float inverse1       = __frcp_rn(ops::warp_sum<4>(l1, all));
    constexpr int group_chunks = kGroup / 16;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int local = half ? row1 : row0, row = q0 + local;
        const bool live     = row < q_end;
        const float inverse = half ? inverse1 : inverse0;
#pragma unroll
        for (int group = 0; group < D / kGroup; ++group) {
            float y[group_chunks][4], peak = 0;
#pragma unroll
            for (int i = 0; i < group_chunks; ++i) {
                const auto& x = acc[group * group_chunks + i];
                const int c   = 2 * half;
                y[i][0]       = x[0][c] * inverse;
                y[i][1]       = x[1][c] * inverse;
                y[i][2]       = x[0][c + 1] * inverse;
                y[i][3]       = x[1][c + 1] * inverse;
                if (live) { store.finish(row, head * D + group * kGroup + i * 16 + 4 * lid, y[i]); }
#pragma unroll
                for (int j = 0; j < 4; ++j) { peak = fmaxf(peak, fabsf(y[i][j])); }
            }
            peak              = ops::warp_max<4>(peak, all);
            const float steps = live && peak > 0 ? 127.0f / peak : 0.0f;
#pragma unroll
            for (int i = 0; i < group_chunks; ++i) {
                const int at = group * kGroup + i * 16 + 4 * lid;
                *reinterpret_cast<std::uint32_t*>(q_s + local * D + at) = to_codes(y[i], steps);
                if (live && row >= store.out.fine_from) {
                    ops::store_vec(store.out.fine +
                                       std::size_t(row - store.out.fine_from) * store.stride +
                                       head * D + at,
                                   row >= store.out.fine_first ? to_fine_codes(y[i], steps) : 0u);
                }
            }
            if (lid == 0 && live) {
                store.out.scale[std::size_t(head * D / kGroup + group) * store.rows + row] =
                    peak * (1.0f / 127.0f);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = tid; i < Br * Chunks; i += Threads) {
        const int row = i / Chunks, at = (i - row * Chunks) * 16;
        if (q0 + row < q_end) {
            ops::store_vec(store.out.code + std::size_t(q0 + row) * store.stride + head * D + at,
                           ops::load_vec<uint4>(q_s + row * D + at));
        }
    }
}

// Adds the parts of `part_keys` keys up: a block makes one token, two warps a head, a lane four
// values.
template <int D, int Queries, class Store>
__global__ void __launch_bounds__(Queries*(D / 4))
    int8_attention_merge_kernel(Int8Parts parts, int first, int part_keys, Store store) {
    static_assert(D % 128 == 0);
    const int row = int(blockIdx.x), lane = int(threadIdx.x) & 31;
    const int column = int(threadIdx.x) * 4, head = column / D, at = column % D;
    const int count  = (first + row) / part_keys + 1;
    const auto place = [&](int part) {
        return (std::size_t(part) * Queries + head) * parts.rows + std::size_t(row);
    };
    float top = -CUDART_INF_F;
#pragma unroll 1
    for (int part = 0; part < count; ++part) { top = fmaxf(top, parts.weight[place(part)].x); }
    float sum = 0, y[4] = {};
#pragma unroll 1
    for (int part = 0; part < count; ++part) {
        const std::size_t i = place(part);
        const float2 w      = parts.weight[i];
        const float4 x      = ops::load_vec<float4>(parts.sums + i * D + at);
        const float by      = exp2_flushed(w.x - top);
        sum                 = __fmaf_rn(w.y, by, sum);
        y[0]                = __fmaf_rn(x.x, by, y[0]);
        y[1]                = __fmaf_rn(x.y, by, y[1]);
        y[2]                = __fmaf_rn(x.z, by, y[2]);
        y[3]                = __fmaf_rn(x.w, by, y[3]);
    }
    const float inverse = __frcp_rn(sum);
#pragma unroll
    for (int i = 0; i < 4; ++i) { y[i] *= inverse; }
    store.finish(row, column, y);
    encode_group(store.out, store.stride, store.rows, row, column, y, lane);
}

} // namespace ninfer::models::dexter::kernels
