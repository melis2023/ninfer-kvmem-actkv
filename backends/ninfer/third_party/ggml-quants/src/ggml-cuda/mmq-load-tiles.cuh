#pragma once

#include "ternary.cuh"
#include "tq.cuh"
#include "tq1_g.cuh" // NInfer: Loyal Puli TQ1_G decode

#include "vecdotq.cuh"

#include "mmq.cuh"

// NInfer: llama.cpp signs a grid row's bytes with __vcmpne4 and __vsub4, which NVIDIA GPUs since
// Maxwell emulate in about a dozen integer instructions, half of a tile's unpacking. These give the
// same bytes in five.
// The bytes of `g` whose bit is set in the low nibble of `bits`, negated. No grid has a zero byte,
// so a byte's increment never carries into the next.
static __device__ __forceinline__ int ggml_cuda_mmq_negate(const uint32_t g, const uint32_t bits) {
    const uint32_t ones = ((bits & 0x0F) * 0x00204081u) & 0x01010101u;
    return int((g ^ (ones * 0xFFu)) + ones);
}

// Seven stored signs and the eighth that makes their number even (unpack_ksigns' byte). Bits past
// the eighth are the caller's to ignore, as ggml_cuda_mmq_negate does.
static __device__ __forceinline__ uint32_t ggml_cuda_mmq_ksigns(const uint32_t v) {
    return v ^ ((__popc(v & 0xFF) & 1) << 7);
}

// NInfer: a loader reads its blocks through a reader. `ggml_cuda_mmq_direct` loads each word where
// it is unpacked. The tile loop's read-ahead form (mmq.cuh, ggml_cuda_mmq_ahead_words) runs the same
// loader twice: `fetch` starts the loads into registers a step ahead and unpacks nothing, `take`
// finds the words there in the same order.
struct ggml_cuda_mmq_direct {
    static constexpr bool unpacks = true, shared_grid = true, integer_factors = false;
    __device__ __forceinline__ int      b2(const void * x, const int i) { return get_int_b2(x, i); }
    __device__ __forceinline__ uint32_t u32(const void * x)             { return *(const uint32_t *) x; }
    __device__ __forceinline__ uint32_t u16(const void * x)             { return *(const uint16_t *) x; }
    __device__ __forceinline__ uint32_t u8(const void * x)              { return *(const uint8_t *) x; }
};

struct ggml_cuda_mmq_fetch {
    static constexpr bool unpacks = false, shared_grid = true, integer_factors = false;
    uint32_t * words;
    int n = 0;
    __device__ __forceinline__ explicit ggml_cuda_mmq_fetch(uint32_t * words) : words(words) {}
    __device__ __forceinline__ int      b2(const void * x, const int i) { return words[n++] = get_int_b2(x, i); }
    __device__ __forceinline__ uint32_t u32(const void * x)             { return words[n++] = *(const uint32_t *) x; }
    __device__ __forceinline__ uint32_t u16(const void * x)             { return words[n++] = *(const uint16_t *) x; }
    __device__ __forceinline__ uint32_t u8(const void * x)              { return words[n++] = *(const uint8_t *) x; }
};

struct ggml_cuda_mmq_take {
    static constexpr bool unpacks = true, shared_grid = true, integer_factors = false;
    const uint32_t * words;
    int n = 0;
    __device__ __forceinline__ explicit ggml_cuda_mmq_take(const uint32_t * words) : words(words) {}
    __device__ __forceinline__ int      b2(const void *, const int) { return int(words[n++]); }
    __device__ __forceinline__ uint32_t u32(const void *)           { return words[n++]; }
    __device__ __forceinline__ uint32_t u16(const void *)           { return words[n++]; }
    __device__ __forceinline__ uint32_t u8(const void *)            { return words[n++]; }
};

// The same reader for a kernel that leaves the codebook in global memory.
template <class Reader> struct ggml_cuda_mmq_global_grid : Reader {
    using Reader::Reader;
    static constexpr bool shared_grid = false;
};

// The same reader for a tile whose 16-value scales d f / 8 stay apart as the block's FP16 word d above
// the integer factor f (ggml_cuda_mmq_scale): the product of an activation with one scale per 128 values
// adds up in INT32 (ggml_cuda_mmq_vec_dot_q8_0_16_q8_1_mma).
template <class Reader> struct ggml_cuda_mmq_integer_factors : Reader {
    using Reader::Reader;
    static constexpr bool integer_factors = true;
};

static __device__ __forceinline__ float ggml_cuda_mmq_half(const uint32_t bits) {
    return __half2float(__ushort_as_half((unsigned short) bits));
}

// The scale `scale` = d factor / 8 of 16 values as the reader's tile keeps it.
template <class Reader>
static __device__ __forceinline__ float ggml_cuda_mmq_scale(const uint32_t d_bits, const int factor, const float scale) {
    if constexpr (Reader::integer_factors) {
        return __uint_as_float((d_bits << 16) | (factor & 0xFFFF));
    } else {
        return scale;
    }
}

// The bytes of `v` less the bytes of `c`, for bytes under 128 (__vsubss4 is emulated).
static __device__ __forceinline__ int ggml_cuda_mmq_sub4(const uint32_t v, const uint32_t c) {
    return int(((v | 0x80808080u) - c) ^ 0x80808080u);
}

// NInfer: a grid format unpacks from a copy of its codebook in shared memory, behind the weight tile:
// thirty-two lanes' lookups in global memory wait on the L1 cache's tags, a third of a 16-column
// tile's time on an RTX 3090. The kernels copy it once a block (ggml_cuda_mmq_fill_grid).
template <ggml_type type> static __device__ __forceinline__ const void * ggml_cuda_mmq_grid_table() {
    if constexpr (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M) { return iq1s_grid_gpu; }
    else if constexpr (type == GGML_TYPE_IQ2_XXS)                     { return iq2xxs_grid; }
    else if constexpr (type == GGML_TYPE_IQ2_XS)                      { return iq2xs_grid; }
    else if constexpr (type == GGML_TYPE_IQ2_S)                       { return iq2s_grid; }
    else if constexpr (type == GGML_TYPE_IQ3_XXS)                     { return iq3xxs_grid; }
    else if constexpr (type == GGML_TYPE_IQ3_S)                       { return iq3s_grid; }
    else if constexpr (ggml_cuda_type_is_tq(type))                    { return tq_lut_i8; }
    else if constexpr (type == GGML_TYPE_T3_2)                        { return t3_2_grid; }
    else                                                              { return nullptr; }
}

template <ggml_type type, int J, bool fallback, bool experts = false>
static __device__ __forceinline__ void ggml_cuda_mmq_fill_grid(int * tile_x) {
    constexpr int nthreads = ggml_cuda_mmq_get_nthreads(type, J, fallback);
    constexpr int words    = ggml_cuda_mmq_grid_bytes(type, J, experts) / int(sizeof(uint2));
    if constexpr (words > 0) {
        uint2 * dst       = (uint2 *) (tile_x + ggml_cuda_mmq_get_tile_x_ints<type, J, fallback>());
        const uint2 * src = (const uint2 *) ggml_cuda_mmq_grid_table<type>();
        for (int i = threadIdx.y*ggml_cuda_get_physical_warp_size() + threadIdx.x; i < words; i += nthreads) {
            dst[i] = src[i];
        }
    }
}

template <ggml_type type, int J, bool fallback, class Reader>
static __device__ __forceinline__ auto ggml_cuda_mmq_grid(const int * tile_x) {
    const void * grid = tile_x + ggml_cuda_mmq_get_tile_x_ints<type, J, fallback>();
    if constexpr (!Reader::shared_grid || ggml_cuda_mmq_grid_bytes(type, J, false) == 0) { grid = ggml_cuda_mmq_grid_table<type>(); }
    if constexpr (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S) {
        return (const uint2 *) grid;
    } else {
        return (const uint32_t *) grid;
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q1_0(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + 2*MMQ_TILE_NE_K);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q8_0, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int blocks_per_iter = MMQ_ITER_K / QK1_0;
    constexpr int threads_per_row = blocks_per_iter * QI1_0;
    constexpr int nrows = warp_size / threads_per_row;
    constexpr int scale_entries_per_block = QK1_0 / QK8_1;
    constexpr int scale_entries_per_row = blocks_per_iter * scale_entries_per_block;

    const int txi  = threadIdx.x % threads_per_row;
    const int kbx  = txi / QI1_0;
    const int kqsx = txi % QI1_0;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q1_0 * bxi = (const block_q1_0 *) x + kbx0 + i*stride + kbx;
        const int16_t    * qxi = (const int16_t *) bxi->qs + kqsx * 2;

        const int dst_offset = kbx*(scale_entries_per_block*QI8_0) + kqsx*QI8_0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int q  = qxi[j];

            // unpack crumbs into nibble indices
            const int n0 = __byte_perm(0x11100100, 0x11100100, q >> 0); // [0, 1, 4, 5] [ 8,  9, 12, 13]
            const int n1 = __byte_perm(0x11100100, 0x11100100, q >> 2); // [2, 3, 6, 7] [10, 11, 14, 15]
            // unpack nibbles into byte values
            const int s0 = __byte_perm(0x01FF, 0x01FF, n0 >>  0);
            const int s1 = __byte_perm(0x01FF, 0x01FF, n1 >>  0);
            const int s2 = __byte_perm(0x01FF, 0x01FF, n0 >> 16);
            const int s3 = __byte_perm(0x01FF, 0x01FF, n1 >> 16);
            // unshuffle values
            const int v0 = __byte_perm(s0, s1, 0x5410);
            const int v1 = __byte_perm(s0, s1, 0x7632);
            const int v2 = __byte_perm(s2, s3, 0x5410);
            const int v3 = __byte_perm(s2, s3, 0x7632);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride           + dst_offset + j*4+0] = v0;
            x_qs[i*sram_stride           + dst_offset + j*4+1] = v1;
            x_qs[i*sram_stride           + dst_offset + j*4+2] = v2;
            x_qs[i*sram_stride           + dst_offset + j*4+3] = v3;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + dst_offset + j*4+0] = v0;
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + dst_offset + j*4+1] = v1;
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + dst_offset + j*4+2] = v2;
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + dst_offset + j*4+3] = v3;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        }
    }

    const int ksx = threadIdx.x % scale_entries_per_row;
    const int scale_block = ksx / scale_entries_per_block;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps) {
        int i = i0 + threadIdx.y;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q1_0 * bxi = (const block_q1_0 *) x + kbx0 + i*stride + scale_block;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride                           + ksx] = bxi->d;
#else
        x_df[i*(2*MMQ_TILE_NE_K/QI8_0) + i/(QI8_0/2) + ksx] = bxi->d;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q2_0(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + 2*MMQ_TILE_NE_K);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q8_0, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int blocks_per_iter = MMQ_ITER_K / QK2_0;
    constexpr int threads_per_row = blocks_per_iter * QI2_0;
    constexpr int nrows = warp_size / threads_per_row;
    constexpr int scale_entries_per_block = QK2_0 / QK8_1;
    constexpr int scale_entries_per_row = blocks_per_iter * scale_entries_per_block;

    const int txi  = threadIdx.x % threads_per_row;
    const int kbx  = txi / QI2_0;
    const int kqsx = txi % QI2_0;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q2_0 * bxi = (const block_q2_0 *) x + kbx0 + i*stride + kbx;
        const int16_t    * qxi = (const int16_t *) bxi->qs + kqsx * 4;

        const int dst_offset = kbx*(scale_entries_per_block*QI8_0) + kqsx*QI8_0;

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q  = qxi[j];

#if defined(GGML_USE_HIP)
            const uint32_t qx_indices = (q & 0x03) | ((q & 0x0C) << 6) | ((q & 0x30) << 12) | ((q & 0xC0) << 18);
            const uint32_t qy_bits    = q >> 8;
            const uint32_t qy_indices = (qy_bits & 0x03) | ((qy_bits & 0x0C) << 6) | ((qy_bits & 0x30) << 12) | ((qy_bits & 0xC0) << 18);
            const int qx = __builtin_amdgcn_perm(0x020100FF, 0x020100FF, qx_indices);
            const int qy = __builtin_amdgcn_perm(0x020100FF, 0x020100FF, qy_indices);
#else
            // unpack even and odd crumbs into byte values
            const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
            const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
            // unshuffle values
            const int qx = __byte_perm(qe, qo, 0x5140);
            const int qy = __byte_perm(qe, qo, 0x7362);
#endif // defined(GGML_USE_HIP)

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride           + dst_offset + j*2+0] = qx;
            x_qs[i*sram_stride           + dst_offset + j*2+1] = qy;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + dst_offset + j*2+0] = qx;
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + dst_offset + j*2+1] = qy;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        }
    }

    const int ksx = threadIdx.x % scale_entries_per_row;
    const int scale_block = ksx / scale_entries_per_block;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps) {
        int i = i0 + threadIdx.y;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q2_0 * bxi = (const block_q2_0 *) x + kbx0 + i*stride + scale_block;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride                           + ksx] = bxi->d;
#else
        x_df[i*(2*MMQ_TILE_NE_K/QI8_0) + i/(QI8_0/2) + ksx] = bxi->d;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }
}

// NInfer: Unpack one PTQ1_0 block (128 ternary weights + 1 fp16 scale) across 8 consecutive lanes.
// Lanes 0-3 unpack qs[0..15] (words 0..19), lanes 4-5 unpack qs[16..23] (words 20..29),
// lanes 6-7 unpack qh[0..1] (words 30..31), and lane 6 extracts bxi->d directly from packed >> 16.
template <bool use_mma_layout>
static __device__ __forceinline__ void ggml_cuda_mmq_unpack_ptq1_0_block(
        const block_ptq1_0 * __restrict__ bxi,
        int   * __restrict__ row,
        float * __restrict__ x_df,
        const int i,
        const int kbx,
        const int lane,
        const int sram_stride) {
    static_assert(sizeof(block_ptq1_0) == 28, "PTQ1_0 block must be 28 bytes (7 x uint32)");

    // Lanes 0..5 load qs[0..23]; lanes 6 and 7 both load word 6 ({qh0, qh1, half d}) via broadcast.
    const uint32_t packed = get_int_b4(bxi->qs, lane < 7 ? lane : 6);

    if (lane == 6) {
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(packed >> 16)));
        if constexpr (use_mma_layout) {
            // The MMA product reads one scale per 128 values.
            x_df[i*sram_stride + kbx] = d;
        } else {
            // Non-MMA dp4a path reuses Q8_0 vec_dot, which expects 4 identical scales per 128-value block.
            float * df_dst = x_df + i*(2*MMQ_TILE_NE_K/QI8_0) + i/(QI8_0/2) + kbx*(QK_PTQ1_0/QK8_1);
#pragma unroll
            for (int s = 0; s < QK_PTQ1_0/QK8_1; ++s) {
                df_dst[s] = d;
            }
        }
    }

    uint32_t v_lo = __byte_perm(packed, 0, 0x4140); // bytes 0, 1 in 16-bit lanes
    uint32_t v_hi = __byte_perm(packed, 0, 0x4342); // bytes 2, 3 in 16-bit lanes

    const bool full_lane  = lane < 6;
    const int  dst_base   = lane < 4 ? lane : 16 + lane; // lanes 4, 5 -> words 20, 21
    const int  dst_stride = lane < 4 ? 4 : 2;

    int q[4] = {};
#pragma unroll
    for (int t = 0; t < 5; ++t) {
        // Fold +0x7F into each high byte via IMAD (0x7F00 + 3*b in [0x7F00, 0x81FD]: no carry across lanes),
        // then XOR 0x80 maps {0x7F, 0x80, 0x81} -> {0xFF, 0x00, 0x01} = {-1, 0, +1} without a separate ADD.
        const uint32_t w_lo = v_lo * 3u + 0x7F007F00u;
        const uint32_t w_hi = v_hi * 3u + 0x7F007F00u;
        if (t < 4) {
            v_lo = w_lo & 0x00FF00FFu;
            v_hi = w_hi & 0x00FF00FFu;
        }
        const int qt = static_cast<int>(__byte_perm(w_lo, w_hi, 0x7531) ^ 0x80808080u);
        if (full_lane) {
            row[dst_base + t*dst_stride] = qt;
        } else if (t < 4) {
            q[t] = qt;
        }
    }

    // Lanes 6 & 7 both walked {qh0, qh1} in v_lo (bytes 0, 1 of q[0..3]):
    // lane 6 writes elements 120..123 (word 30), lane 7 writes elements 124..127 (word 31) in 1 STS.
    if (!full_lane) {
        row[24 + lane] = lane == 6 ? __byte_perm(q[0], q[1], 0x5410)
                                   : __byte_perm(q[2], q[3], 0x5410);
    }
}

// NInfer: PTQ1_0 (ggml-org/llama.cpp#29676). Single-pass tile loader (no separate scale pass).
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_ptq1_0(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(TURING_MMA_AVAILABLE)
    constexpr bool use_mma_layout = true;
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + 2*MMQ_TILE_NE_K);
    constexpr int row_stride = sram_stride;
#else
    constexpr bool use_mma_layout = false;
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q8_0, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
    constexpr int row_stride = 2*MMQ_TILE_NE_K + 1;
#endif // defined(TURING_MMA_AVAILABLE)

    constexpr int blocks_per_iter   = MMQ_ITER_K / QK_PTQ1_0;
    constexpr int threads_per_block = 8;
    constexpr int nrows_single      = warp_size / threads_per_block;

    // Pair warps across stride-2 rows (e.g. warp 2k -> {0,2,4,6}, warp 2k+1 -> {1,3,5,7}) and iterate
    // kbx=0..1 inside. For any ldmatrix-aligned sram_stride % 8 == 4, row bases hit {0, 24, 16, 8} mod 32,
    // so adjacent blocks no longer write the same shared-memory banks in one instruction.
    if constexpr (nwarps % 2 == 0 && I >= nrows_single*nwarps && I % (nrows_single*nwarps) == 0) {
        const int sub            = threadIdx.x / threads_per_block;
        const int lane           = threadIdx.x % threads_per_block;
        const int warp_row_group = (threadIdx.y / 2)*(2*nrows_single) + (threadIdx.y % 2);

#pragma unroll
        for (int i0 = 0; i0 < I; i0 += nrows_single*nwarps) {
            int i = i0 + warp_row_group + sub*2;
            if (fallback) {
                i = min(i, i_max);
            }

            const block_ptq1_0 * bxi_row  = (const block_ptq1_0 *) x + kbx0 + i*stride;
            int                * row_base = x_qs + i*row_stride;

#pragma unroll
            for (int kbx = 0; kbx < blocks_per_iter; ++kbx) {
                ggml_cuda_mmq_unpack_ptq1_0_block<use_mma_layout>(
                    bxi_row + kbx, row_base + kbx*(QK_PTQ1_0/4), x_df, i, kbx, lane, sram_stride);
            }
        }
    } else {
        constexpr int threads_per_row = blocks_per_iter * threads_per_block;
        constexpr int nrows           = warp_size / threads_per_row;

        const int txi  = threadIdx.x % threads_per_row;
        const int kbx  = txi / threads_per_block;
        const int lane = txi % threads_per_block;

#pragma unroll
        for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
            int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;
            if (fallback) {
                i = min(i, i_max);
            }

            const block_ptq1_0 * bxi = (const block_ptq1_0 *) x + kbx0 + i*stride + kbx;
            int                * row = x_qs + i*row_stride + kbx*(QK_PTQ1_0/4);

            ggml_cuda_mmq_unpack_ptq1_0_block<use_mma_layout>(
                bxi, row, x_df, i, kbx, lane, sram_stride);
        }
    }
}

// NInfer: Loyal Puli TQ1_G: 256 ternary values in a 58-byte block (tq1_g.cuh). A thread decodes
// one 16-value chunk (chunk c of block b) into four int8x4 words and its gain*scale factor, the
// same decode as the vector kernel's tq1g::slice. The MMA layout stores words 0..63 in value
// order and 16 float factors at x_df[i*sram_stride + c] (the q8_0_16 form: one scale per 16
// values); the dp4a layout follows MMQ_DP4A_TXS_Q8_0_16.
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_tq1_g(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    static_assert(QK_TQ1_G == MMQ_ITER_K, "TQ1_G blocks are one 256-value step");

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int row_stride = sram_stride;
    int   * x_qs = x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_TQ1_G, I);
    constexpr int row_stride = 2*MMQ_TILE_NE_K + 1;
    int   * x_qs = x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif

    constexpr int threads_per_row = 16; // one thread a 16-value chunk
    constexpr int nrows = warp_size / threads_per_row;
    const int chunk = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;
        if (fallback) {
            i = min(i, i_max);
        }

        const block_tq1_g * bxi = (const block_tq1_g *) x + kbx0 + i*stride;
        const uint8_t * b = (const uint8_t *) bxi;
        uint32_t w[4];
        // Branchless across the 16 chunk lanes of a row: chunk < 10 reads bytes 0..15 (even) or
        // 16..31 (odd) with digit chunk/2; 10..14 reads bytes 32..47 with digit chunk-10; chunk 15
        // uses qh bytes 48..51 with digits 0..3.
        const bool low      = chunk < 10;
        const bool qh       = chunk == 15;
        const int  off      = low ? 16 * (chunk & 1) : 32;
        uint32_t q[4];
        tq1_g::load16(b + off, q);
        const uint32_t qh_word = tq1_g::u32_a2(b + 48);
        const uint32_t p0      = tq1_g::pow3(low ? (chunk >> 1) : chunk - 10);
        const uint32_t qp[4]   = {1u, 3u, 9u, 27u};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t p = qh ? qp[j] : p0;
            w[j] = tq1_g::digit_signed_p(qh ? qh_word : q[j], p);
        }
        const uint32_t gb = b[52 + (chunk >> 2)];
        const float sc    = tq1_g::kScale[b[56 + (chunk >> 3)]];
        const float factor = __fmul_rn(tq1_g::gain(int((gb >> (2 * (chunk & 3))) & 3u)), sc);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*row_stride + 4*chunk + 0] = w[0];
        x_qs[i*row_stride + 4*chunk + 1] = w[1];
        x_qs[i*row_stride + 4*chunk + 2] = w[2];
        x_qs[i*row_stride + 4*chunk + 3] = w[3];
        x_df[i*row_stride + chunk] = factor;
#else
        x_qs[i*row_stride + 4*chunk + 0] = w[0];
        x_qs[i*row_stride + 4*chunk + 1] = w[1];
        x_qs[i*row_stride + 4*chunk + 2] = w[2];
        x_qs[i*row_stride + 4*chunk + 3] = w[3];
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + chunk] = factor;
#endif
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q4_0(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + 2*MMQ_TILE_NE_K);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q4_0, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR4_0);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx  = txi / QI4_0;
    const int kqsx = txi % QI4_0;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_0 * bxi = (const block_q4_0 *) x + kbx0 + i*stride + kbx;
        const int qs0 = get_int_b2(bxi->qs, kqsx);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + kbx*(2*QI4_0) + kqsx + 0]     = __vsubss4((qs0 >> 0) & 0x0F0F0F0F, 0x08080808);
        x_qs[i*sram_stride + kbx*(2*QI4_0) + kqsx + QI4_0] = __vsubss4((qs0 >> 4) & 0x0F0F0F0F, 0x08080808);
#else
        x_qs[i*(MMQ_TILE_NE_K + 1) + txi] = qs0;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI4_0;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_0 * bxi = (const block_q4_0 *) x + kbx0 + i*stride + kbxd;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride                     + kbxd] = bxi->d;
#else
        x_df[i*(MMQ_TILE_NE_K/QI4_0) + i/QI4_0 + kbxd] = bxi->d;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q4_1(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    half2 * x_dm = (half2 *) (x_qs + 2*MMQ_TILE_NE_K);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q4_1, I);
    int   * x_qs = (int   *)  x_tile;
    half2 * x_dm = (half2 *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)  || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR4_1);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx  = txi / QI4_1;
    const int kqsx = txi % QI4_1;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_1 * bxi = (const block_q4_1 *) x + kbx0 + i*stride + kbx;
        const int qs0 = get_int_b4(bxi->qs, kqsx);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + kbx*(2*QI4_1) + kqsx + 0]     = (qs0 >> 0) & 0x0F0F0F0F;
        x_qs[i*sram_stride + kbx*(2*QI4_1) + kqsx + QI4_1] = (qs0 >> 4) & 0x0F0F0F0F;
#else
        x_qs[i*(MMQ_TILE_NE_K + 1) + txi] = qs0;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI4_1;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_1 * bxi = (const block_q4_1 *) x + kbx0 + i*stride + kbxd;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_dm[i*sram_stride                     + kbxd] = bxi->dm;
#else
        x_dm[i*(MMQ_TILE_NE_K/QI4_1) + i/QI4_1 + kbxd] = bxi->dm;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q5_0(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q5_0, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR5_0);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx  = txi / QI5_0;
    const int kqsx = txi % QI5_0;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_0 * bxi = (const block_q5_0 *) x + kbx0 + i*stride + kbx;

        const int ql = get_int_b2(bxi->qs, kqsx);
        const int qh = get_int_b2(bxi->qh, 0) >> (4 * kqsx);

        int qs0 = (ql >>  0)   & 0x0F0F0F0F;
        qs0    |= (qh <<  4)   & 0x00000010;  // 0 ->  4
        qs0    |= (qh << 11)   & 0x00001000;  // 1 -> 12
        qs0    |= (qh << 18)   & 0x00100000;  // 2 -> 20
        qs0    |= (qh << 25)   & 0x10000000;  // 3 -> 28
        qs0     = __vsubss4(qs0, 0x10101010); // subtract 16

        int qs1 = (ql >>  4)   & 0x0F0F0F0F;
        qs1    |= (qh >> 12)   & 0x00000010;  // 16 ->  4
        qs1    |= (qh >>  5)   & 0x00001000;  // 17 -> 12
        qs1    |= (qh <<  2)   & 0x00100000;  // 18 -> 20
        qs1    |= (qh <<  9)   & 0x10000000;  // 19 -> 28
        qs1     = __vsubss4(qs1, 0x10101010); // subtract 16

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + kbx*(2*QI5_0) + kqsx + 0]     = qs0;
        x_qs[i*sram_stride + kbx*(2*QI5_0) + kqsx + QI5_0] = qs1;
#else
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + kbx*(2*QI5_0) + kqsx + 0]     = qs0;
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + kbx*(2*QI5_0) + kqsx + QI5_0] = qs1;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI5_0;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_0 * bxi = (const block_q5_0 *) x + kbx0 + i*stride + kbxd;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride                     + kbxd] = bxi->d;
#else
        x_df[i*(MMQ_TILE_NE_K/QI5_0) + i/QI5_0 + kbxd] = bxi->d;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)  || defined(AMD_WMMA_AVAILABLE)
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q5_1(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    half2 * x_dm = (half2 *) (x_qs + 2*MMQ_TILE_NE_K);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q5_1, I);
    int   * x_qs = (int   *)  x_tile;
    half2 * x_dm = (half2 *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR5_1);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx  = txi / QI5_1;
    const int kqsx = txi % QI5_1;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_1 * bxi = (const block_q5_1 *) x + kbx0 + i*stride + kbx;

        const int ql = get_int_b4(bxi->qs, kqsx);
        const int qh = get_int_b4(bxi->qh, 0) >> (4 * kqsx);

        int qs0 = (ql >>  0) & 0x0F0F0F0F;
        qs0    |= (qh <<  4) & 0x00000010; // 0 ->  4
        qs0    |= (qh << 11) & 0x00001000; // 1 -> 12
        qs0    |= (qh << 18) & 0x00100000; // 2 -> 20
        qs0    |= (qh << 25) & 0x10000000; // 3 -> 28

        int qs1 = (ql >>  4) & 0x0F0F0F0F;
        qs1    |= (qh >> 12) & 0x00000010; // 16 ->  4
        qs1    |= (qh >>  5) & 0x00001000; // 17 -> 12
        qs1    |= (qh <<  2) & 0x00100000; // 18 -> 20
        qs1    |= (qh <<  9) & 0x10000000; // 19 -> 28

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + kbx*(2*QI5_1) + kqsx + 0]     = qs0;
        x_qs[i*sram_stride + kbx*(2*QI5_1) + kqsx + QI5_1] = qs1;
#else
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + kbx*(2*QI5_1) + kqsx + 0]     = qs0;
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + kbx*(2*QI5_1) + kqsx + QI5_1] = qs1;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI5_1;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_1 * bxi = (const block_q5_1 *) x + kbx0 + i*stride + kbxd;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_dm[i*sram_stride                     + kbxd] = bxi->dm;
#else
        x_dm[i*(MMQ_TILE_NE_K/QI5_1) + i/QI5_1 + kbxd] = bxi->dm;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q8_0(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_tile + 2*MMQ_TILE_NE_K);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q8_0, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    // MMQ_ITER_K / (4 * QR8_0) == 64 required. but NV has only 32 threads per warp
    constexpr int threads_per_row = 32;
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx  = txi / QI8_0;
    const int kqsx = txi % QI8_0;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q8_0 * bxi = (const block_q8_0 *) x + kbx0 + i*stride + kbx;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + 0             + txi] = get_int_b2(bxi[0].qs,                   kqsx);
        x_qs[i*sram_stride + MMQ_TILE_NE_K + txi] = get_int_b2(bxi[MMQ_TILE_NE_K/QI8_0].qs, kqsx);
#else
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + 0             + txi] = get_int_b2(bxi[0].qs,                   kqsx);
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + MMQ_TILE_NE_K + txi] = get_int_b2(bxi[MMQ_TILE_NE_K/QI8_0].qs, kqsx);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }

    constexpr int blocks_per_tile_x_row = 2*MMQ_TILE_NE_K / QI8_0;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q8_0 * bxi = (const block_q8_0 *) x + kbx0 + i*stride + kbxd;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride                           + kbxd] = bxi->d;
#else
        x_df[i*(2*MMQ_TILE_NE_K/QI8_0) + i/(QI8_0/2) + kbxd] = bxi->d;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }
}

// ---------------------------------------------------------------------------------------------

template <ggml_type type, int J, bool fallback, class Reader> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q2_K(
        Reader rd, const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    half2 * x_dm = (half2 *) (x_qs + 2*MMQ_TILE_NE_K);
    constexpr bool use_mma_layout = true;
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q2_K, I);
    int   * x_qs = (int   *)  x_tile;
    half2 * x_dm = (half2 *) (x_qs + txs.qs);
    constexpr bool use_mma_layout = false;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / (8 * QR2_K); // 8
    constexpr int nrows           = warp_size / threads_per_row;
    const int kqsx                = threadIdx.x & (threads_per_row - 1);
    const int row_in_warp         = threadIdx.x / threads_per_row;

    constexpr bool interleave_rows = use_mma_layout && (sram_stride % 8 == 4) && (nwarps % 2 == 0);
    const int row_offset = interleave_rows
        ? ((threadIdx.y & ~1) * nrows + (threadIdx.y & 1) + 2 * row_in_warp)
        : (threadIdx.y * nrows + row_in_warp);

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        const int i = i0 + row_offset;
        if constexpr (I % (nrows*nwarps) != 0) {
            if (i >= I) { continue; }
        }
        const int i_src = fallback ? min(i, i_max) : i;

        const block_q2_K * bxi = (const block_q2_K *) x + kbx0 + i_src*stride;

        const int      x_ql_0  = rd.b2(bxi->qs, kqsx);
        const int      x_ql_1  = rd.b2(bxi->qs, kqsx + 8);
        const int      sc_m_0  = rd.u8(bxi->scales + kqsx);
        const int      sc_m_1  = rd.u8(bxi->scales + kqsx + 8);
        const uint32_t dm_bits = rd.u32(&bxi->dm);
        if constexpr (!Reader::unpacks) { continue; }
        half2 dm;
        memcpy(&dm, &dm_bits, sizeof(dm));

        const int qs_row = use_mma_layout ? i*sram_stride : i*(2*MMQ_TILE_NE_K + 1);
#pragma unroll
        for (int l = 0; l < QR2_K; ++l) {
            x_qs[qs_row +      l*8 + kqsx] = (x_ql_0 >> (2*l)) & 0x03030303;
            x_qs[qs_row + 32 + l*8 + kqsx] = (x_ql_1 >> (2*l)) & 0x03030303;
        }

#ifdef FAST_FP16_AVAILABLE
        const half2 x_dm_0 = __hmul2(dm, make_half2(sc_m_0 & 0x0F, sc_m_0 >> 4));
        const half2 x_dm_1 = __hmul2(dm, make_half2(sc_m_1 & 0x0F, sc_m_1 >> 4));
#else
        const float2 bxi_dmf = __half22float2(dm);
        const half2 x_dm_0 = make_half2(bxi_dmf.x*(sc_m_0 & 0x0F), bxi_dmf.y*(sc_m_0 >> 4));
        const half2 x_dm_1 = make_half2(bxi_dmf.x*(sc_m_1 & 0x0F), bxi_dmf.y*(sc_m_1 >> 4));
#endif // FAST_FP16_AVAILABLE

        const int dm_row = use_mma_layout ? i*sram_stride : i*(MMQ_TILE_NE_K + 1);
        x_dm[dm_row + kqsx]     = x_dm_0;
        x_dm[dm_row + kqsx + 8] = x_dm_1;
    }
}

template <ggml_type type, int J, bool fallback, class Reader> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q3_K(
        Reader rd, const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
    constexpr bool use_mma_layout = true;
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q3_K, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
    int   * x_sc = (int   *) (x_df + txs.dm);
    constexpr bool use_mma_layout = false;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / (8 * QR3_K); // 8
    constexpr int nrows           = warp_size / threads_per_row;
    const int kqsx                = threadIdx.x & (threads_per_row - 1);
    const int row_in_warp         = threadIdx.x / threads_per_row;

    constexpr bool interleave_rows = use_mma_layout && (sram_stride % 8 == 4) && (nwarps % 2 == 0);
    const int row_offset = interleave_rows
        ? ((threadIdx.y & ~1) * nrows + (threadIdx.y & 1) + 2 * row_in_warp)
        : (threadIdx.y * nrows + row_in_warp);

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        const int i = i0 + row_offset;
        if constexpr (I % (nrows*nwarps) != 0) {
            if (i >= I) { continue; }
        }
        const int i_src = fallback ? min(i, i_max) : i;

        const block_q3_K * bxi = (const block_q3_K *) x + kbx0 + i_src*stride;

        const uint32_t x_ql_0 = (uint32_t) rd.b2(bxi->qs, kqsx);
        const uint32_t x_ql_1 = (uint32_t) rd.b2(bxi->qs, kqsx + 8);
        const uint32_t x_qh   = (uint32_t) rd.b2(bxi->hmask, kqsx);
        if constexpr (!Reader::unpacks) { continue; }

        const uint32_t qh_inv = ~x_qh;
        const int qs_row = use_mma_layout ? i*sram_stride : i*(2*MMQ_TILE_NE_K + 1);

#pragma unroll
        for (int l = 0; l < QR3_K; ++l) {
            const uint32_t ql_0 = (x_ql_0 >> (2*l)) & 0x03030303u;
            const uint32_t ql_1 = (x_ql_1 >> (2*l)) & 0x03030303u;
            const uint32_t qh_0 = (qh_inv >> (l    )) & 0x01010101u;
            const uint32_t qh_1 = (qh_inv >> (l + 4)) & 0x01010101u;
            // Exact 4x int8 sign-extension: 0x00..0x03 + {0, 0xFC} = {0..+3, -4..-1}, zero inter-byte carry.
            x_qs[qs_row +      l*8 + kqsx] = (int) (ql_0 + qh_0 * 0xFCu);
            x_qs[qs_row + 32 + l*8 + kqsx] = (int) (ql_1 + qh_1 * 0xFCu);
        }
    }

    constexpr int rows_per_warp = warp_size / 4;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*rows_per_warp) {
        const int i = i0 + threadIdx.y*rows_per_warp + threadIdx.x/4;
        if constexpr (I % (nwarps*rows_per_warp) != 0) {
            if (i >= I) { continue; }
        }
        const int i_src = fallback ? min(i, i_max) : i;

        const block_q3_K * bxi = (const block_q3_K *) x + kbx0 + i_src*stride;
        const int ksc = threadIdx.x % 4;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        const uint32_t lo0    = rd.u8(bxi->scales + ksc);
        const uint32_t lo1    = rd.u8(bxi->scales + ksc + 4);
        const uint32_t hi     = rd.u8(bxi->scales + ksc + 8);
        const uint32_t d_bits = rd.u16(&bxi->d);
        if constexpr (!Reader::unpacks) { continue; }

        const float d   = ggml_cuda_mmq_half(d_bits);
        const int   sc0 = (int) ((lo0 & 0x0Fu) | (((hi >> 0) & 0x03u) << 4)) - 32;
        const int   sc1 = (int) ((lo1 & 0x0Fu) | (((hi >> 2) & 0x03u) << 4)) - 32;
        const int   sc2 = (int) ((lo0 >> 4   ) | (((hi >> 4) & 0x03u) << 4)) - 32;
        const int   sc3 = (int) ((lo1 >> 4   ) | (((hi >> 6) & 0x03u) << 4)) - 32;

        const int row_base = i*sram_stride;
        x_df[row_base + ksc +  0] = ggml_cuda_mmq_scale<Reader>(d_bits, 8*sc0, d*sc0);
        x_df[row_base + ksc +  4] = ggml_cuda_mmq_scale<Reader>(d_bits, 8*sc1, d*sc1);
        x_df[row_base + ksc +  8] = ggml_cuda_mmq_scale<Reader>(d_bits, 8*sc2, d*sc2);
        x_df[row_base + ksc + 12] = ggml_cuda_mmq_scale<Reader>(d_bits, 8*sc3, d*sc3);
#else
        const int ksc_low = ksc % (QI3_K/8);
        const int shift_low = 4 * (ksc / (QI3_K/8));
        const int scales_low = rd.b2(bxi->scales, ksc_low);
        const int scales_high = rd.b2(bxi->scales, QI3_K/8);
        if constexpr (!Reader::unpacks) { continue; }
        const int sc_low = (scales_low >> shift_low) & 0x0F0F0F0F;
        const int shift_high = 2 * ksc;
        const int sc_high = ((scales_high >> shift_high) << 4) & 0x30303030;
        const int sc = ggml_cuda_mmq_sub4(sc_low | sc_high, 0x20202020);
        x_sc[i*(MMQ_TILE_NE_K/8) + i/8 + ksc] = sc;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }

#if !(defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE))
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*warp_size) {
        int i = (i0 + threadIdx.y*warp_size + threadIdx.x) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q3_K * bxi = (const block_q3_K *) x + kbx0 + i*stride;

        const float d = ggml_cuda_mmq_half(rd.u16(&bxi->d));
        if constexpr (!Reader::unpacks) { continue; }
        x_df[i] = d;
    }
#endif // !(defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)) || defined(AMD_WMMA_AVAILABLE)
}

static __device__ __forceinline__ int unpack_scales_q45_K(const int * scales, const int ksc) {
    // scale arrangement after the following two lines:
    //   - ksc == 0: sc0, sc1, sc2, sc3
    //   - ksc == 1: sc4, sc5, sc6, sc7
    //   - ksc == 2:  m0,  m1,  m2,  m3
    //   - ksc == 3:  m4,  m5,  m6,  m7
    return ((scales[(ksc%2) + (ksc!=0)] >> (4 * (ksc & (ksc/2)))) & 0x0F0F0F0F) | // lower 4 bits
           ((scales[ksc/2]              >> (2 * (ksc % 2)))       & 0x30303030);  // upper 2 bits
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q4_K(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    half2 * x_dm = (half2 *) (x_qs + 2*MMQ_TILE_NE_K);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q4_K, I);
    int   * x_qs = (int   *)  x_tile;
    half2 * x_dm = (half2 *) (x_qs + txs.qs);
    int   * x_sc = (int   *) (x_dm + txs.dm);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR4_K);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_K * bxi = (const block_q4_K *) x + kbx0 + i*stride;
        const int qs0 = get_int_b4(bxi->qs, txi);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + 16*(txi/8) + txi % 8 + 0] = (qs0 >> 0) & 0x0F0F0F0F;
        x_qs[i*sram_stride + 16*(txi/8) + txi % 8 + 8] = (qs0 >> 4) & 0x0F0F0F0F;
#else
        x_qs[i*(MMQ_TILE_NE_K + 1) + txi] = qs0;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int rows_per_warp = warp_size / 2;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*rows_per_warp) {
#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        // Need if on AMD instead of % because warp_size == 64
        // This causes double work and throughput loss (MI300X)
        // H100 loses about 100 t/s with 'if' condition over '%'
        int i = i0 + threadIdx.y*rows_per_warp + threadIdx.x/2;
        if (i < I) {
#else
        int i = (i0 + threadIdx.y*rows_per_warp + threadIdx.x/2) % I;
        {
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            if (fallback) {
                i = min(i, i_max);
            }

            const block_q4_K * bxi = (const block_q4_K *) x + kbx0 + i*stride;

            const int * scales = (const int *) bxi->scales;
            const int ksc = threadIdx.x % 2;

            const int sc32 = unpack_scales_q45_K(scales, ksc + 0);
            const int  m32 = unpack_scales_q45_K(scales, ksc + 2);

            const uint8_t * sc8 = (const uint8_t *) &sc32;
            const uint8_t *  m8 = (const uint8_t *)  &m32;

            const half2 dm = bxi->dm * make_half2(1.0f, -1.0f);

    #pragma unroll
            for (int l = 0; l < sizeof(int); ++l) {
                x_dm[i*sram_stride + sizeof(int)*ksc + l] = dm*make_half2(sc8[l], m8[l]);
            }
        }
    }
#else
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*warp_size) {
        int i = (i0 + threadIdx.y*warp_size + threadIdx.x) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_K * bxi = (const block_q4_K *) x + kbx0 + i*stride;

        x_dm[i] = bxi->dm;
    }
    constexpr int rows_per_warp = warp_size / 4;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*rows_per_warp) {
        int i = (i0 + threadIdx.y*rows_per_warp + threadIdx.x/(MMQ_TILE_NE_K/8)) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q4_K * bxi = (const block_q4_K *) x + kbx0 + i*stride + (threadIdx.x % (MMQ_TILE_NE_K/8)) / (QI4_K/8);

        const int * scales = (const int *) bxi->scales;

        const int ksc = threadIdx.x % (MMQ_TILE_NE_K/8);
        const int scales8 = unpack_scales_q45_K(scales, ksc);

        x_sc[i*(MMQ_TILE_NE_K/8) + i/8 + ksc] = scales8;
    }
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q5_K(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    half2 * x_dm = (half2 *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q5_K, I);
    int   * x_qs = (int   *)  x_tile;
    half2 * x_dm = (half2 *) (x_qs + txs.qs);
    int   * x_sc = (int   *) (x_dm + txs.dm);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR5_K);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_K * bxi = (const block_q5_K *) x + kbx0 + i*stride;
        const int ky = QR5_K*txi;

        const int ql = get_int_b4(bxi->qs, txi);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;

        const int qh = get_int_b4(bxi->qh, txi % (QI5_K/4));
        const int qh0 = ((qh >> (2 * (txi / (QI5_K/4)) + 0)) << 4) & 0x10101010;
        const int qh1 = ((qh >> (2 * (txi / (QI5_K/4)) + 1)) << 4) & 0x10101010;

        const int kq0 = ky - ky % (QI5_K/2) + txi % (QI5_K/4) + 0;
        const int kq1 = ky - ky % (QI5_K/2) + txi % (QI5_K/4) + QI5_K/4;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + kq0] = ql0 | qh0;
        x_qs[i*sram_stride + kq1] = ql1 | qh1;
#else
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + kq0] = ql0 | qh0;
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + kq1] = ql1 | qh1;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    constexpr int rows_per_warp = warp_size / 2;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*rows_per_warp) {
#if defined(AMD_MFMA_AVAILABLE)
        // Need if on AMD instead of % because warp_size == 64
        // This causes double work and throughput loss (MI300X)
        // H100 loses about 100 t/s with 'if' condition over '%'
        int i = i0 + threadIdx.y*rows_per_warp + threadIdx.x/2;
        if (i < I) {
#else
        int i = (i0 + threadIdx.y*rows_per_warp + threadIdx.x/2) % I;
        {
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            if (fallback) {
                i = min(i, i_max);
            }

            const block_q5_K * bxi = (const block_q5_K *) x + kbx0 + i*stride;

            const int * scales = (const int *) bxi->scales;
            const int ksc = threadIdx.x % 2;

            const int sc32 = unpack_scales_q45_K(scales, ksc + 0);
            const int  m32 = unpack_scales_q45_K(scales, ksc + 2);

            const uint8_t * sc8 = (const uint8_t *) &sc32;
            const uint8_t *  m8 = (const uint8_t *)  &m32;

            const half2 dm = bxi->dm * make_half2(1.0f, -1.0f);

#pragma unroll
            for (int l = 0; l < int(sizeof(int)); ++l) {
                x_dm[i*sram_stride + sizeof(int)*ksc + l] = dm*make_half2(sc8[l], m8[l]);
            }
        }
    }
#else
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*warp_size) {
        int i = (i0 + threadIdx.y*warp_size + threadIdx.x) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_K * bxi = (const block_q5_K *) x + kbx0 + i*stride;

        x_dm[i] = bxi->dm;
    }

    constexpr int rows_per_warp = warp_size / 4;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*rows_per_warp) {
        int i = (i0 + threadIdx.y*rows_per_warp + threadIdx.x/(MMQ_TILE_NE_K/8)) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q5_K * bxi = (const block_q5_K *) x + kbx0 + i*stride;

        const int * scales = (const int *) bxi->scales;

        const int ksc = threadIdx.x % (MMQ_TILE_NE_K/8);
        const int scales8 = unpack_scales_q45_K(scales, ksc);

        x_sc[i*(MMQ_TILE_NE_K/8) + i/8 + ksc] = scales8;
    }
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
}

template <ggml_type type, int J, bool fallback, class Reader> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_q6_K(
        Reader rd, const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
    int   * x_sc = (int   *) (x_df + MMQ_TILE_NE_K/QI6_K);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q6_K, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
    int   * x_sc = (int   *) (x_df + txs.dm);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR6_K);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q6_K * bxi = (const block_q6_K *) x + kbx0 + i*stride;

        const int ql = rd.b2(bxi->ql, txi);
        const int ql0 = (ql >> 0) & 0x0F0F0F0F;
        const int ql1 = (ql >> 4) & 0x0F0F0F0F;

        const int qh = rd.b2(bxi->qh, (QI6_K/4) * (txi / (QI6_K/2)) + txi % (QI6_K/4));
        if constexpr (!Reader::unpacks) { continue; }
        const int qh0 = ((qh >> ((txi & 0x08) >> 2)) << 4) & 0x30303030;
        const int qh1 =  (qh >> ((txi & 0x08) >> 2))       & 0x30303030;

        const int kq0 = 2*txi - txi % (QI6_K/2) + 0;
        const int kq1 = 2*txi - txi % (QI6_K/2) + QI6_K/2;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + kq0] = ggml_cuda_mmq_sub4(ql0 | qh0, 0x20202020);
        x_qs[i*sram_stride + kq1] = ggml_cuda_mmq_sub4(ql1 | qh1, 0x20202020);
#else
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + kq0] = ggml_cuda_mmq_sub4(ql0 | qh0, 0x20202020);
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + kq1] = ggml_cuda_mmq_sub4(ql1 | qh1, 0x20202020);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*warp_size) {
#if defined(TURING_MMA_AVAILABLE)
        // NInfer: a tile of I = 128 rows in 256 threads: the upper four warps would store every scale again.
        if constexpr (ggml_cuda_mmq_q6_K_lean(J)) {
            if (i0 + threadIdx.y*warp_size + threadIdx.x >= I) { continue; }
        }
#endif
        int i = (i0 + threadIdx.y*warp_size + threadIdx.x) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q6_K * bxi = (const block_q6_K *) x + kbx0 + i*stride;
        const float d = ggml_cuda_mmq_half(rd.u16(&bxi->d));
        if constexpr (!Reader::unpacks) { continue; }

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride]                     = d;
#else
        x_df[i*(MMQ_TILE_NE_K/QI6_K) + i/QI6_K] = d;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }

    constexpr int rows_per_warp = warp_size / 4;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps*rows_per_warp) {
        int i = (i0 + threadIdx.y*rows_per_warp + threadIdx.x/(MMQ_TILE_NE_K/8)) % I;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_q6_K * bxi = (const block_q6_K *) x + kbx0 + i*stride + (threadIdx.x % (MMQ_TILE_NE_K/8)) / 4;
        const int scales = rd.b2(bxi->scales, threadIdx.x % (MMQ_TILE_NE_K/8));
        if constexpr (!Reader::unpacks) { continue; }

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_sc[i*sram_stride + threadIdx.x%4] = scales;
#else
        x_sc[i*(MMQ_TILE_NE_K/8) + i/8 + threadIdx.x%(MMQ_TILE_NE_K/8)] = scales;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }
}

// ---------------------------------------------------------------------------------------------

// NInfer: whether the IQ1/IQ2 loaders store in the bank-free order (warp pairs interleaved, each
// thread's four grid slots rotated by its group of four lanes).
template <ggml_type type>
static __device__ __forceinline__ constexpr bool ggml_cuda_mmq_iq_interleaves() {
#if __CUDA_ARCH__ < 750
    return false;
#elif __CUDA_ARCH__ >= 890
    return type != GGML_TYPE_IQ1_S;
#else
    return true;
#endif
}

template <ggml_type type>
static __device__ __forceinline__ int ggml_cuda_mmq_iq_group() {
    if constexpr (ggml_cuda_mmq_iq_interleaves<type>()) {
        return (threadIdx.x >> 2) & 3;
    } else {
        return 0;
    }
}

// Warp-pair interleaved row index within one outer step (nwarps * 4 rows):
// even warp -> {0, 4, 2, 6}, odd warp -> {1, 5, 3, 7}.
// Eliminates 100% of STS bank conflicts on x_df/x_ds (stride 76 STS.32 & stride 84 STS.64)
// and pairs with cyclic slot = (l + grp) & 3 for 0-conflict x_qs STS.64 on any stride % 8 == 4.
template <ggml_type type, int warp_size, int nwarps, int nrows>
static __device__ __forceinline__ int ggml_cuda_mmq_iq_row_in_step() {
    const int r = threadIdx.x / (warp_size / nrows);
    if constexpr (ggml_cuda_mmq_iq_interleaves<type>() && warp_size == 32 && nwarps % 2 == 0 && nrows == 4) {
        return (threadIdx.y & ~1) * nrows + (((r & 1) << 2) | (r & 2) | (threadIdx.y & 1));
    } else {
        return threadIdx.y * nrows + r;
    }
}

static __device__ __forceinline__ uint2 ggml_cuda_mmq_rot64_16(const uint2 v, const int grp) {
    const uint32_t x0   = (grp & 2) ? v.y : v.x;
    const uint32_t y0   = (grp & 2) ? v.x : v.y;
    const uint32_t sh16 = (grp & 1) << 4;
    return make_uint2(__funnelshift_r(x0, y0, sh16), __funnelshift_r(y0, x0, sh16));
}

static __device__ __forceinline__ uint32_t ggml_cuda_mmq_rot28_7(const uint32_t aux32, const int grp) {
    const uint32_t s28 = aux32 & 0x0FFFFFFFu;
    return __funnelshift_r(s28 | (s28 << 28), s28 >> 4, grp * 7);
}

template <int sram_stride>
static __device__ __forceinline__ void ggml_cuda_mmq_st_qs2(int * x_qs, const int idx, const int v0, const int v1) {
    if constexpr (sram_stride % 2 == 0) {
        *(int2 *)(x_qs + idx) = make_int2(v0, v1);
    } else {
        x_qs[idx + 0] = v0;
        x_qs[idx + 1] = v1;
    }
}

template <int sram_stride>
static __device__ __forceinline__ void ggml_cuda_mmq_st_df2(float * x_df, const int idx, const float s0, const float s1) {
    if constexpr (sram_stride % 2 == 0) {
        *(float2 *)(x_df + idx) = make_float2(s0, s1);
    } else {
        x_df[idx + 0] = s0;
        x_df[idx + 1] = s1;
    }
}

template <ggml_type type, int J, bool fallback, class Reader> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq1_s(
        Reader rd, const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    half2 * x_ds = (half2 *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ3_S, I);
    int   * x_qs = (int   *)  x_tile;
    half2 * x_ds = (half2 *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    const auto * grid_rows = ggml_cuda_mmq_grid<type, J, fallback, Reader>(x_tile);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR1_S);
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx        = threadIdx.x % threads_per_row;
    const int grp         = ggml_cuda_mmq_iq_group<type>();
    const int rot8        = grp * 8;
    const int row_in_step = ggml_cuda_mmq_iq_row_in_step<type, warp_size, nwarps, nrows>();

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + row_in_step;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq1_s * bxi = (const block_iq1_s *) x + kbx0 + i*stride;

        const uint32_t qs_packed = uint32_t(rd.b2(bxi->qs, kqsx));
        const uint32_t qh        = rd.u16(bxi->qh + kqsx);
        const float    d         = ggml_cuda_mmq_half(rd.u16(&bxi->d));
        if constexpr (!Reader::unpacks) { continue; }

        const float d1q   = d * (((qh >> 11) & 0x0E) + 1);
        const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_ds[i*sram_stride             + kqsx] = make_half2(d1q, d1q*delta);
        const int base_qs = i*sram_stride + 8*kqsx;
#else
        x_ds[i*(MMQ_TILE_NE_K/4) + i/4 + kqsx] = make_half2(d1q, d1q*delta);
        const int base_qs = i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

        const uint32_t qs_rot = __funnelshift_r(qs_packed, qs_packed, rot8);
        const uint32_t qh12   = qh & 0x0FFFu;
        const uint32_t qh_rot = (qh12 | (qh12 << 12)) >> (grp * 3);

    #pragma unroll
        for (int l = 0; l < QR1_S/2; ++l) {
            const int slot      = (l + grp) & 3;
            const uint32_t idx  = ((qs_rot >> (8*l)) & 0xFFu) | (((qh_rot >> (3*l)) & 0x07u) << 8);
            const uint32_t grid = grid_rows[idx];

            const int grid0 = int((grid >> 0) & 0x0F0F0F0Fu);
            const int grid1 = int((grid >> 4) & 0x0F0F0F0Fu);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            ggml_cuda_mmq_st_qs2<sram_stride>(x_qs, base_qs + 2*slot, grid0, grid1);
#else
            x_qs[base_qs + 2*slot + 0] = grid0;
            x_qs[base_qs + 2*slot + 1] = grid1;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        }
    }
}

// NInfer: IQ1_M, which llama.cpp multiplies on MMVQ only, tiled as IQ2_S. A 32-value sub-block's
// four grid rows of eight values g in {-1, 0, 1} shifted by -/+1/8 (bit 3 of the row's qh nibble)
// are stored as the int8 values 8g -/+ 1, and each 16 values' scale as d (2s + 1) / 8: the integers
// and scales of NInfer's vector kernel (Decoder<GGML_TYPE_IQ1_M>, ggml_bridge_vec.cuh). The two
// routes differ in the activation's scale per 32 values (binary16 there, FP32 in this D4 layout)
// and in the order of their FP32 sums.
template <ggml_type type, int J, bool fallback, class Reader> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq1_m(
        Reader rd, const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ1_M, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    const auto * grid_rows = ggml_cuda_mmq_grid<type, J, fallback, Reader>(x_tile);

    constexpr int threads_per_row = MMQ_ITER_K / 32; // one 32-value sub-block each
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx        = threadIdx.x % threads_per_row;
    const int grp         = ggml_cuda_mmq_iq_group<type>();
    const int rot8        = grp * 8;
    const int row_in_step = ggml_cuda_mmq_iq_row_in_step<type, warp_size, nwarps, nrows>();

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + row_in_step;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq1_m * bxi = (const block_iq1_m *) x + kbx0 + i*stride;

        const uint32_t qs_packed = uint32_t(rd.b2(bxi->qs, kqsx)); // 56-byte blocks: 2-byte aligned
        const uint32_t qh        = rd.u16(bxi->qh + 2*kqsx);
        uint16_t sc[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) { sc[l] = rd.u16(bxi->scales + 2*l); }
        if constexpr (!Reader::unpacks) { continue; }

        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        const float d   = __half2float(scale.f16);
        const int   tmp = sc[kqsx/2] >> (6*(kqsx%2));
        const float d0  = d * float(2*(tmp & 7) + 1) * 0.125f;
        const float d1  = d * float(2*((tmp >> 3) & 7) + 1) * 0.125f;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        ggml_cuda_mmq_st_df2<sram_stride>(x_df, i*sram_stride + 2*kqsx, d0, d1);
        const int base_qs = i*sram_stride + 8*kqsx;
#else
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+0] = d0;
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+1] = d1;
        const int base_qs = i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

        const uint32_t qs_rot = __funnelshift_r(qs_packed, qs_packed, rot8);
        const uint32_t qh_rot = (qh | (qh << 16)) >> (grp * 4);

#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int slot        = (l + grp) & 3;
            const uint32_t qhl    = qh_rot >> (4*l);
            const uint32_t grid   = grid_rows[((qs_rot >> (8*l)) & 0xFFu) | ((qhl & 0x07u) << 8)];
            const uint32_t offset = (qhl & 0x08u) ? 0x09090909u : 0x07070707u;
            const int v0          = int(((((grid & 0x0F0F0F0Fu) << 3) | 0x80808080u) - offset) ^ 0x80808080u);
            const int v1          = int((((((grid >> 4) & 0x0F0F0F0Fu) << 3) | 0x80808080u) - offset) ^ 0x80808080u);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            ggml_cuda_mmq_st_qs2<sram_stride>(x_qs, base_qs + 2*slot, v0, v1);
#else
            x_qs[base_qs + 2*slot + 0] = v0;
            x_qs[base_qs + 2*slot + 1] = v1;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        }
    }
}

template <ggml_type type, int J, bool fallback, class Reader> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_xxs(
        Reader rd, const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ2_XXS, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    const auto * grid_rows = ggml_cuda_mmq_grid<type, J, fallback, Reader>(x_tile);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR2_XXS)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx        = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int grp         = ggml_cuda_mmq_iq_group<type>();
    const int rot8        = grp * 8;
    const int row_in_step = ggml_cuda_mmq_iq_row_in_step<type, warp_size, nwarps, nrows>();

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + row_in_step;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq2_xxs * bxi = (const block_iq2_xxs *) x + kbx0 + i*stride;

        const uint32_t q2    = uint32_t(rd.b2(bxi->qs, 2*kqsx+0));
        const uint32_t aux32 = uint32_t(rd.b2(bxi->qs, 2*kqsx+1));
        const float    d     = ggml_cuda_mmq_half(rd.u16(&bxi->d));
        if constexpr (!Reader::unpacks) { continue; }

        const int ls = aux32 >> 27 | 1; // (scale * 2 + 1)
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride             + kqsx] = d * ls / 8; // (d * scale + d / 2) / 4
        const int base_qs = i*sram_stride + 8*kqsx;
#else
        x_df[i*(MMQ_TILE_NE_K/4) + i/4 + kqsx] = d * ls / 8; // (d * scale + d / 2) / 4
        const int base_qs = i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)  || defined(AMD_WMMA_AVAILABLE)

        const uint32_t q2_rot  = __funnelshift_r(q2, q2, rot8);
        const uint32_t aux_rot = ggml_cuda_mmq_rot28_7(aux32, grp);

#pragma unroll
        for (int l = 0; l < QR2_XXS; ++l) {
            const int slot       = (l + grp) & 3;
            const uint2 grid_pos = grid_rows[(q2_rot >> (8*l)) & 0xFFu];
            const uint32_t signs = ggml_cuda_mmq_ksigns(aux_rot >> (7 * l));

            const int grid0 = ggml_cuda_mmq_negate(grid_pos.x, signs);
            const int grid1 = ggml_cuda_mmq_negate(grid_pos.y, signs >> 4);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            ggml_cuda_mmq_st_qs2<sram_stride>(x_qs, base_qs + 2*slot, grid0, grid1);
#else
            x_qs[base_qs + 2*slot + 0] = grid0;
            x_qs[base_qs + 2*slot + 1] = grid1;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        }
    }
}

template <ggml_type type, int J, bool fallback, class Reader> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_xs(
        Reader rd, const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ2_XS, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    const auto * grid_rows = ggml_cuda_mmq_grid<type, J, fallback, Reader>(x_tile);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR2_XS)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx        = threadIdx.x % threads_per_row;
    const int grp         = ggml_cuda_mmq_iq_group<type>();
    const int row_in_step = ggml_cuda_mmq_iq_row_in_step<type, warp_size, nwarps, nrows>();

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + row_in_step;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq2_xs * bxi = (const block_iq2_xs *) x + kbx0 + i*stride;

        const uint2 q2_packed = make_uint2(uint32_t(rd.b2(bxi->qs, 2*kqsx+0)), uint32_t(rd.b2(bxi->qs, 2*kqsx+1)));
        const int      ls     = rd.u8(bxi->scales + kqsx);
        const uint32_t d_bits = rd.u16(&bxi->d);
        if constexpr (!Reader::unpacks) { continue; }

        const float d  = ggml_cuda_mmq_half(d_bits);
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        const float s0 = ggml_cuda_mmq_scale<Reader>(d_bits, 2*(ls & 0x0F) + 1, ((ls &  0x0F)*d + d/2)/4);
        const float s1 = ggml_cuda_mmq_scale<Reader>(d_bits, 2*(ls >>   4) + 1, ((ls >>    4)*d + d/2)/4);
        ggml_cuda_mmq_st_df2<sram_stride>(x_df, i*sram_stride + 2*kqsx, s0, s1);
        const int base_qs = i*sram_stride + 8*kqsx;
#else
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+0] = ((ls &  0x0F)*d + d/2)/4;
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+1] = ((ls >>    4)*d + d/2)/4;
        const int base_qs = i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

        const uint2 q2_rot = ggml_cuda_mmq_rot64_16(q2_packed, grp);

    #pragma unroll
        for (int l = 0; l < QR2_XS; ++l) {
            const int slot       = (l + grp) & 3;
            const uint32_t q2w   = (l < 2) ? q2_rot.x : q2_rot.y;
            const uint32_t q2l   = (q2w >> ((l & 1) * 16)) & 0xFFFFu;
            const uint2 grid_pos = grid_rows[q2l & 0x1FFu];
            const uint32_t signs = ggml_cuda_mmq_ksigns(q2l >> 9);

            const int grid_l = ggml_cuda_mmq_negate(grid_pos.x, signs);
            const int grid_h = ggml_cuda_mmq_negate(grid_pos.y, signs >> 4);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            ggml_cuda_mmq_st_qs2<sram_stride>(x_qs, base_qs + 2*slot, grid_l, grid_h);
#else
            x_qs[base_qs + 2*slot + 0] = grid_l;
            x_qs[base_qs + 2*slot + 1] = grid_h;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        }
    }
}

template <ggml_type type, int J, bool fallback, class Reader> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq2_s(
        Reader rd, const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ2_S, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    const auto * grid_rows = ggml_cuda_mmq_grid<type, J, fallback, Reader>(x_tile);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR2_S)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx        = threadIdx.x % threads_per_row;
    const int grp         = ggml_cuda_mmq_iq_group<type>();
    const int rot8        = grp * 8;
    const int row_in_step = ggml_cuda_mmq_iq_row_in_step<type, warp_size, nwarps, nrows>();

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + row_in_step;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq2_s * bxi = (const block_iq2_s *) x + kbx0 + i*stride;

        const uint32_t qs_packed       = uint32_t(rd.b2(bxi->qs, kqsx));
        const uint32_t qh              = rd.u8(bxi->qh + kqsx);
        const uint32_t signs_packed_32 = uint32_t(rd.b2(bxi->qs, QK_K/32 + kqsx));
        const int      ls              = rd.u8(bxi->scales + kqsx);
        const uint32_t d_bits          = rd.u16(&bxi->d);
        if constexpr (!Reader::unpacks) { continue; }

        const float d = ggml_cuda_mmq_half(d_bits);
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        const float s0 = ggml_cuda_mmq_scale<Reader>(d_bits, 2*(ls & 0x0F) + 1, ((ls &  0x0F)*d + d/2)/4);
        const float s1 = ggml_cuda_mmq_scale<Reader>(d_bits, 2*(ls >>   4) + 1, ((ls >>    4)*d + d/2)/4);
        ggml_cuda_mmq_st_df2<sram_stride>(x_df, i*sram_stride + 2*kqsx, s0, s1);
        const int base_qs = i*sram_stride + 8*kqsx;
#else
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+0] = ((ls &  0x0F)*d + d/2)/4;
        x_df[i*(2*MMQ_TILE_NE_K*2/QI8_0) + i/(QI8_0/4) + 2*kqsx+1] = ((ls >>    4)*d + d/2)/4;
        const int base_qs = i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

        const uint32_t qs_rot    = __funnelshift_r(qs_packed, qs_packed, rot8);
        const uint32_t signs_rot = __funnelshift_r(signs_packed_32, signs_packed_32, rot8);
        const uint32_t qh8       = qh & 0xFFu;
        const uint32_t qh_rot    = (qh8 | (qh8 << 8)) >> (grp * 2);

#pragma unroll
        for (int l = 0; l < QR2_S; ++l) {
            const int slot       = (l + grp) & 3;
            const uint32_t idx   = ((qs_rot >> (8*l)) & 0xFFu) | ((qh_rot << (8 - 2*l)) & 0x300u);
            const uint2 grid_pos = grid_rows[idx];
            const uint32_t s8    = (signs_rot >> (8*l)) & 0xFFu;

            const int grid_l = ggml_cuda_mmq_negate(grid_pos.x, s8);
            const int grid_h = ggml_cuda_mmq_negate(grid_pos.y, s8 >> 4);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            ggml_cuda_mmq_st_qs2<sram_stride>(x_qs, base_qs + 2*slot, grid_l, grid_h);
#else
            x_qs[base_qs + 2*slot + 0] = grid_l;
            x_qs[base_qs + 2*slot + 1] = grid_h;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        }
    }
}

template <ggml_type type, int J, bool fallback, class Reader> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq3_xxs(
        Reader rd, const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ3_XXS, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    const auto * grid_rows = ggml_cuda_mmq_grid<type, J, fallback, Reader>(x_tile);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR3_XXS)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq3_xxs * bxi = (const block_iq3_xxs *) x + kbx0 + i*stride;

        int2 q3_packed;
        q3_packed.x = rd.b2(bxi->qs, 2*kqsx+0);
        q3_packed.y = rd.b2(bxi->qs, 2*kqsx+1);
        const uint8_t * q3 = (const uint8_t *) &q3_packed;
        const uint32_t aux32 = rd.b2(bxi->qs, QK_K/16 + kqsx);
        const float d = ggml_cuda_mmq_half(rd.u16(&bxi->d));
        if constexpr (!Reader::unpacks) { continue; }

#pragma unroll
        for (int l = 0; l < QR3_XXS; ++l) {
            const int2 grid_pos = make_int2(grid_rows[q3[2*l+0]], grid_rows[q3[2*l+1]]);
            const uint32_t signs = ggml_cuda_mmq_ksigns(aux32 >> (7*l));

            const int grid_l = ggml_cuda_mmq_negate(grid_pos.x, signs);
            const int grid_h = ggml_cuda_mmq_negate(grid_pos.y, signs >> 4);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride + 8*kqsx + (2*l + 0)] = grid_l;
            x_qs[i*sram_stride + 8*kqsx + (2*l + 1)] = grid_h;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l + 0)] = grid_l;
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l + 1)] = grid_h;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        }

        const int ls = aux32 >> 28;
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride             + kqsx] = (ls*d + d/2)/2;
#else
        x_df[i*(MMQ_TILE_NE_K/4) + i/4 + kqsx] = (ls*d + d/2)/2;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }
}

template <ggml_type type, int J, bool fallback, class Reader> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq3_s(
        Reader rd, const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ3_S, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    const auto * grid_rows = ggml_cuda_mmq_grid<type, J, fallback, Reader>(x_tile);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR3_S)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq3_s * bxi = (const block_iq3_s *) x + kbx0 + i*stride;

        int2 qs_packed;
        qs_packed.x = rd.b2(bxi->qs, 2*kqsx+0);
        qs_packed.y = rd.b2(bxi->qs, 2*kqsx+1);
        const uint8_t * qs        = (const uint8_t *) &qs_packed;

        const int qh = rd.u8(bxi->qh + kqsx);

        const int       signs_packed_32 = rd.b2(bxi->signs, kqsx);
        const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;

        const int scales = rd.u8(bxi->scales + kqsx/2);
        const float d = ggml_cuda_mmq_half(rd.u16(&bxi->d));
        if constexpr (!Reader::unpacks) { continue; }

#pragma unroll
        for (int l = 0; l < QR3_S; ++l) {
            const int2 grid_pos = make_int2(
                grid_rows[qs[2*l+0] | ((qh << (8 - 2*l)) & 0x100)],
                grid_rows[qs[2*l+1] | ((qh << (7 - 2*l)) & 0x100)]);

            const int grid_l = ggml_cuda_mmq_negate(grid_pos.x, signs_packed_8[l]);
            const int grid_h = ggml_cuda_mmq_negate(grid_pos.y, signs_packed_8[l] >> 4);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride + 8*kqsx + (2*l+0)] = grid_l;
            x_qs[i*sram_stride + 8*kqsx + (2*l+1)] = grid_h;
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l+0)] = grid_l;
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l+1)] = grid_h;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        }

        const int ls = 1 + 2*((scales >> (((2*kqsx) << 1) & 0x04)) & 0x0F);
#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride             + kqsx] = ls*d;
#else
        x_df[i*(MMQ_TILE_NE_K/4) + i/4 + kqsx] = ls*d;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq4_xs(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ4_XS, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR4_XS);
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq4_xs * bxi = (const block_iq4_xs *) x + kbx0 + i*stride;

        const int aux_q4 = get_int_b4(bxi->qs, kqsx);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int k0 = 8 * (kqsx / 4) + kqsx % 4;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + k0 + 0] = v.x;
        x_qs[i*sram_stride + k0 + 4] = v.y;
#else
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + k0 + 0] = v.x;
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + k0 + 4] = v.y;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }

    constexpr int rows_per_warp = warp_size / 8;
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / (MMQ_TILE_NE_K/4);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq4_xs * bxi = (const block_iq4_xs *) x + kbx0 + i*stride;

        const float d = __half2float(bxi->d);

        const int ls = ((bxi->scales_l[(threadIdx.x % 8)/2] >> (4*(threadIdx.x % 2))) & 0x0F)
            | (((bxi->scales_h >> (2*(threadIdx.x % 8))) & 0x03) << 4);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride             + threadIdx.x % 8] = d * (ls - 32);
#else
        x_df[i*(MMQ_TILE_NE_K/4) + i/4 + threadIdx.x % 8] = d * (ls - 32);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_iq4_nl(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ4_NL, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR4_NL);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx  = txi / QI4_NL;
    const int kqsx = txi % QI4_NL;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq4_nl * bxi = (const block_iq4_nl *) x + kbx0 + i*stride + kbx;

        const int aux_q4 = get_int_b2(bxi->qs, kqsx);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
        const int k0 = kbx * (2 * QI4_NL) + kqsx;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + k0 + 0]      = v.x;
        x_qs[i*sram_stride + k0 + QI4_NL] = v.y;
#else
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + k0 + 0]      = v.x;
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + k0 + QI4_NL] = v.y;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI4_NL;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_iq4_nl * bxi = (const block_iq4_nl *) x + kbx0 + i*stride + kbxd;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride                       + kbxd] = __half2float(bxi->d);
#else
        x_df[i*(MMQ_TILE_NE_K/QI4_NL) + i/QI4_NL + kbxd] = __half2float(bxi->d);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }
}

// ---------------------------------------------------------------------------------------------

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_mxfp4(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_MXFP4, I);
    int   * x_qs = (int   *)  x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR_MXFP4);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx  = txi / QI_MXFP4;
    const int kqsx = txi % QI_MXFP4;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);

        if (fallback) {
            i = min(i, i_max);
        }

        const block_mxfp4 * bxi = (const block_mxfp4 *) x + kbx0 + i*stride + kbx;

        const int aux_q4 = get_int_b1(bxi->qs, kqsx);
        const int2 v = get_int_from_table_16(aux_q4, kvalues_mxfp4);
        const int k0 = kbx * (2 * QI_MXFP4) + kqsx;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_qs[i*sram_stride + k0 + 0]        = v.x;
        x_qs[i*sram_stride + k0 + QI_MXFP4] = v.y;
#else
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + k0 + 0]        = v.x;
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + k0 + QI_MXFP4] = v.y;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE)  || defined(AMD_WMMA_AVAILABLE)
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI_MXFP4;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_mxfp4 * bxi = (const block_mxfp4 *) x + kbx0 + i*stride + kbxd;

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        x_df[i*sram_stride                           + kbxd] = ggml_cuda_e8m0_to_fp32(bxi->e)*0.5f;
#else
        x_df[i*(MMQ_TILE_NE_K/QI_MXFP4) + i/QI_MXFP4 + kbxd] = ggml_cuda_e8m0_to_fp32(bxi->e)*0.5f;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_mxfp4_fp4(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q4) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q4);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q4);

    int *      x_qs = (int *) x_tile;
    uint32_t * x_sc = (uint32_t *) (x_qs + 2 * MMQ_TILE_NE_K);

    const int txi = threadIdx.x;

    constexpr int iter_k = ggml_cuda_mmq_get_K_vram(type, J, fallback, GGML_PREC_Q4);

    constexpr int threads_per_row = iter_k / QK_MXFP4;  // each thread processes 1 block
    constexpr int rows_per_warp   = warp_size / threads_per_row;
    const int     kbx             = txi % threads_per_row;
    const int     row_in_warp     = txi / threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += rows_per_warp * nwarps) {
        int i = i0 + threadIdx.y * rows_per_warp + row_in_warp;

        if constexpr (fallback) {
            i = min(i, i_max);
        }

        const block_mxfp4 * bxi = (const block_mxfp4 *) x + kbx0 + i * stride + kbx;

        // quantize_mxfp4_mmq permutes nibbles to match the quantized format
        const int k0 = kbx * 4;
        memcpy(x_qs + i*sram_stride + k0, bxi->qs, 16);

        // Load E8M0 scales: pack 2 consecutive scales into one uint32
        if (kbx % 2 == 0) {
            uint32_t e = bxi->e;
            e |= ((bxi + 1)->e << 8);
            x_sc[i*sram_stride + kbx / 2] = e;
        }
    }
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1 = GGML_PREC_Q8> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_nvfp4(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kb0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback, prec_src1);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
    int   * x_qs = (int   *) x_tile;
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_NVFP4, I);
    int   * x_qs = (int   *) x_tile;
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)

    constexpr int threads_per_row = MMQ_ITER_K / QK_NVFP4;
    constexpr int rows_per_warp = warp_size / threads_per_row;
    const int kbx = threadIdx.x % threads_per_row;
    const int row_in_warp = threadIdx.x / threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += rows_per_warp * nwarps) {
        int i = i0 + threadIdx.y * rows_per_warp + row_in_warp;

        if constexpr (fallback) {
            i = min(i, i_max);
        }

        const block_nvfp4 * bxi = (const block_nvfp4 *) x + kb0 + i * stride + kbx;
        const uint32_t * __restrict__ src_qs = reinterpret_cast<const uint32_t *>(bxi->qs);
        const int kqs = 16 * kbx;
        const int ksc = 4 * kbx;

#pragma unroll
        for (int sub = 0; sub < QK_NVFP4 / QK_NVFP4_SUB; ++sub) {
            const int2 q0 = get_int_from_table_16(src_qs[2 * sub + 0], kvalues_mxfp4);
            const int2 q1 = get_int_from_table_16(src_qs[2 * sub + 1], kvalues_mxfp4);

#if defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
            x_qs[i*sram_stride + kqs + 4 * sub + 0] = q0.x;
            x_qs[i*sram_stride + kqs + 4 * sub + 1] = q1.x;
            x_qs[i*sram_stride + kqs + 4 * sub + 2] = q0.y;
            x_qs[i*sram_stride + kqs + 4 * sub + 3] = q1.y;
            x_df[i*sram_stride + ksc + sub] = ggml_cuda_ue4m3_to_fp32(bxi->d[sub]);
#else
            x_qs[i * (2 * MMQ_TILE_NE_K + 1) + kqs + 4 * sub + 0] = q0.x;
            x_qs[i * (2 * MMQ_TILE_NE_K + 1) + kqs + 4 * sub + 1] = q1.x;
            x_qs[i * (2 * MMQ_TILE_NE_K + 1) + kqs + 4 * sub + 2] = q0.y;
            x_qs[i * (2 * MMQ_TILE_NE_K + 1) + kqs + 4 * sub + 3] = q1.y;
            x_df[i * (2 * MMQ_TILE_NE_K * 2 / QI_NVFP4) + i / (QK_NVFP4_SUB / QI_NVFP4) + ksc + sub] = ggml_cuda_ue4m3_to_fp32(bxi->d[sub]);
#endif // defined(AMD_MFMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
        }
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_nvfp4_nvfp4(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps          = ggml_cuda_mmq_get_nthreads(type, J, fallback, GGML_PREC_Q4) / warp_size;
    constexpr int I               = ggml_cuda_mmq_get_I(type, J, fallback, GGML_PREC_Q4);
    constexpr int iter_k          = ggml_cuda_mmq_get_K_vram(type, J, fallback, GGML_PREC_Q4);
    constexpr int threads_per_row = iter_k / QK_NVFP4; // each thread processes 1 block
    constexpr int rows_per_warp   = warp_size / threads_per_row;
    constexpr int sram_stride     = ggml_cuda_mmq_get_sram_stride(type, J, fallback, GGML_PREC_Q4);

    uint32_t * x_u32 = (uint32_t *) x_tile;

    const int txi = threadIdx.x;
    const int kbx = txi % threads_per_row;
    const int row_in_warp = txi / threads_per_row;

    const block_nvfp4 * bxi_base = (const block_nvfp4 *) x + kbx0 + kbx;
    uint32_t * x_u32_scale = x_u32 + 64 + kbx;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += rows_per_warp * nwarps) {
        int i = i0 + threadIdx.y * rows_per_warp + row_in_warp;

        if constexpr (fallback) {
            i = min(i, i_max);
        }

        const block_nvfp4 * bxi = bxi_base + i * stride;

        const uint32_t * src_qs = reinterpret_cast<const uint32_t *>(bxi->qs);

#pragma unroll
        for (int sub = 0; sub < QK_NVFP4 / QK_NVFP4_SUB; ++sub) {
            x_u32[i*sram_stride + 8*kbx + 2 * sub + 0] = src_qs[2 * sub + 0];
            x_u32[i*sram_stride + 8*kbx + 2 * sub + 1] = src_qs[2 * sub + 1];
        }

        x_u32_scale[i*sram_stride] = get_int_b4(bxi->d, 0);
    }
}

// NInfer: the loaders that take a reader.
static constexpr __host__ __device__ bool ggml_cuda_mmq_has_reader(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:  return true;
        default:               return false;
    }
}

// Whether the tile loop of J columns reads a step ahead: the forms that were no slower on six cards
// from a Tesla P40 to an RTX 5090. The registers of the words ahead cost some tiles a block a
// multiprocessor, most of all routed experts before Blackwell; Q6_K, and Q2_K in 128 columns, lost up
// to a third.
static constexpr __device__ bool ggml_cuda_mmq_reads_ahead(const ggml_type type, const int J, const bool experts) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    constexpr bool blackwell = true;
#else
    constexpr bool blackwell = false;
#endif
#if defined(__CUDA_ARCH__)
    constexpr bool pascal = __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA;
    constexpr bool volta  = !pascal && __CUDA_ARCH__ < GGML_CUDA_CC_TURING;
    constexpr bool ampere = __CUDA_ARCH__ > GGML_CUDA_CC_TURING && !blackwell; // and Ada
#else
    constexpr bool pascal = false, volta = false, ampere = false;
#endif
    switch (type) {
        case GGML_TYPE_Q2_K:    return J <= (pascal ? 32 : 64);
        case GGML_TYPE_Q3_K:    return (!blackwell || experts) && J >= 128;
        case GGML_TYPE_Q6_K:    return false;
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:   return !(experts ? pascal || ((ampere || (volta && type == GGML_TYPE_IQ1_M)) && J == 32) : blackwell && J >= 128);
        case GGML_TYPE_IQ2_XXS: return !(experts ? pascal || (volta && J == 64) : volta && J == 32);
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:   return !(experts ? pascal || (volta && J == 64) || (ampere && J == 16) : volta && J == 32);
        default:                return false;
    }
}

// The words a thread reads for one weight tile of I rows.
static constexpr __host__ __device__ int ggml_cuda_mmq_ahead_words(const ggml_type type, const int I, const int nthreads) {
    const auto rows = [&](const int threads_per_row) { return (I*threads_per_row + nthreads - 1) / nthreads; };
    switch (type) {
        case GGML_TYPE_Q2_K:    return 5*rows(8);
        case GGML_TYPE_Q3_K:    return 3*rows(8) + 4*rows(4) + rows(1);
        case GGML_TYPE_Q6_K:    return 2*rows(32) + rows(4) + rows(1);
        case GGML_TYPE_IQ1_S:   return 3*rows(8);
        case GGML_TYPE_IQ1_M:   return 6*rows(8);
        case GGML_TYPE_IQ2_XXS: return 3*rows(8);
        case GGML_TYPE_IQ2_XS:  return 4*rows(8);
        case GGML_TYPE_IQ2_S:   return 5*rows(8);
        case GGML_TYPE_IQ3_XXS: return 4*rows(8);
        case GGML_TYPE_IQ3_S:   return 6*rows(8);
        default:                return 1;
    }
}

// The trellis types: a warp unpacks two rows of 256 values, a thread the 16 values of one lane. A
// block's values share one scale, stored per 32 values as the tile's layout has it.
template <ggml_type type, int J, bool fallback, class Reader> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_tq(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    typedef typename tq_block_info<type>::block_t block_t;
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

    int   * x_qs = (int   *)  x_tile;
#if defined(TURING_MMA_AVAILABLE)
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(type, I);
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(TURING_MMA_AVAILABLE)

    const uint16_t * lut = (const uint16_t *) ggml_cuda_mmq_grid<type, J, fallback, Reader>(x_tile);

    constexpr int threads_per_row = (MMQ_ITER_K / QK_TQK) * TQ_LANES;
    static_assert(warp_size % threads_per_row == 0, "bad warp size");
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;
    const int kbx  = kqsx / TQ_LANES;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        const block_t * bxi = (const block_t *) x + kbx0 + i*stride + kbx;

        int q[TQ_STEPS_LANE];
        tq_lane_codes<type>(bxi->qs, kqsx % TQ_LANES, lut, q);

#pragma unroll
        for (int k = 0; k < TQ_STEPS_LANE; ++k) {
#if defined(TURING_MMA_AVAILABLE)
            x_qs[i*sram_stride + 4*kqsx + k] = q[k];
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 4*kqsx + k] = q[k];
#endif // defined(TURING_MMA_AVAILABLE)
        }

        if (kqsx % 2 == 0) {
            const float d = ggml_cuda_mmq_half(*(const uint16_t *) &bxi->d) * TQ_LUT_I8_SCALE;
#if defined(TURING_MMA_AVAILABLE)
            x_df[i*sram_stride             + kqsx/2] = d;
#else
            x_df[i*(MMQ_TILE_NE_K/4) + i/4 + kqsx/2] = d;
#endif // defined(TURING_MMA_AVAILABLE)
        }
    }
}

// T3_2 experts, some of them P5_1 (ternary.cuh): a warp unpacks four rows of 256 values, a thread the 32 values
// of one slice. kbx0 and stride count 256-value steps; x keeps the expert's mark.
template <ggml_type type, int J, bool fallback, class Reader> static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_t3_2(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    constexpr int warp_size   = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps      = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I           = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int sram_stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);

    int   * x_qs = (int   *)  x_tile;
#if defined(TURING_MMA_AVAILABLE)
    float * x_df = (float *) (x_qs + MMQ_TILE_NE_K*2);
#else
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(type, I);
    float * x_df = (float *) (x_qs + txs.qs);
#endif // defined(TURING_MMA_AVAILABLE)

    const float * grid = (const float *) ggml_cuda_mmq_grid<type, J, fallback, Reader>(x_tile);

    constexpr int threads_per_row = MMQ_ITER_K / 32;
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

    // The rows follow each other in whole blocks, so a slice's number in the expert finds it.
    const bool      five = ((uintptr_t) x & T3_2_FIVE_LEVELS) != 0;
    const uint8_t * rows = (const uint8_t *) x - (five ? 1 : 0);

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * nrows) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;

        if (fallback) {
            i = min(i, i_max);
        }

        int   q[8];
        float d;
        ggml_cuda_t3_2_slice(rows, 8*(kbx0 + i*stride) + kqsx, five, grid, q, d);

#pragma unroll
        for (int k = 0; k < 8; ++k) {
#if defined(TURING_MMA_AVAILABLE)
            x_qs[i*sram_stride + 8*kqsx + k] = q[k];
#else
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + k] = q[k];
#endif // defined(TURING_MMA_AVAILABLE)
        }

#if defined(TURING_MMA_AVAILABLE)
        x_df[i*sram_stride             + kqsx] = d;
#else
        x_df[i*(MMQ_TILE_NE_K/4) + i/4 + kqsx] = d;
#endif // defined(TURING_MMA_AVAILABLE)
    }
}

template <ggml_type type, int J, bool fallback, class Reader> static __device__ __forceinline__ void ggml_cuda_mmq_read_tiles(
        Reader rd, const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    if constexpr (type == GGML_TYPE_Q2_K) { ggml_cuda_mmq_load_tiles_q2_K<type, J, fallback>(rd, x, x_tile, kbx0, i_max, stride); }
    else if constexpr (type == GGML_TYPE_Q3_K) { ggml_cuda_mmq_load_tiles_q3_K<type, J, fallback>(rd, x, x_tile, kbx0, i_max, stride); }
    else if constexpr (type == GGML_TYPE_Q6_K) { ggml_cuda_mmq_load_tiles_q6_K<type, J, fallback>(rd, x, x_tile, kbx0, i_max, stride); }
    else if constexpr (type == GGML_TYPE_IQ1_S) { ggml_cuda_mmq_load_tiles_iq1_s<type, J, fallback>(rd, x, x_tile, kbx0, i_max, stride); }
    else if constexpr (type == GGML_TYPE_IQ1_M) { ggml_cuda_mmq_load_tiles_iq1_m<type, J, fallback>(rd, x, x_tile, kbx0, i_max, stride); }
    else if constexpr (type == GGML_TYPE_IQ2_XXS) { ggml_cuda_mmq_load_tiles_iq2_xxs<type, J, fallback>(rd, x, x_tile, kbx0, i_max, stride); }
    else if constexpr (type == GGML_TYPE_IQ2_XS) { ggml_cuda_mmq_load_tiles_iq2_xs<type, J, fallback>(rd, x, x_tile, kbx0, i_max, stride); }
    else if constexpr (type == GGML_TYPE_IQ2_S) { ggml_cuda_mmq_load_tiles_iq2_s<type, J, fallback>(rd, x, x_tile, kbx0, i_max, stride); }
    else if constexpr (type == GGML_TYPE_IQ3_XXS) { ggml_cuda_mmq_load_tiles_iq3_xxs<type, J, fallback>(rd, x, x_tile, kbx0, i_max, stride); }
    else if constexpr (type == GGML_TYPE_IQ3_S) { ggml_cuda_mmq_load_tiles_iq3_s<type, J, fallback>(rd, x, x_tile, kbx0, i_max, stride); }
    else if constexpr (ggml_cuda_type_is_tq(type)) { ggml_cuda_mmq_load_tiles_tq<type, J, fallback, Reader>(x, x_tile, kbx0, i_max, stride); }
    else if constexpr (type == GGML_TYPE_T3_2) { ggml_cuda_mmq_load_tiles_t3_2<type, J, fallback, Reader>(x, x_tile, kbx0, i_max, stride); }
}

template <ggml_type type, int J, bool fallback, class Reader = ggml_cuda_mmq_direct>
static __device__ __forceinline__ void ggml_cuda_mmq_load_tiles_direct(
        const char * __restrict__ x, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    ggml_cuda_mmq_read_tiles<type, J, fallback>(Reader(), x, x_tile, kbx0, i_max, stride);
}
