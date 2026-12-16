// ninfer::ops - a decode call's NVFP4 expert banks on the BF16 tensor cores (contract in
// include/ninfer/ops/moe_experts.h, the kernels' in moe_experts_nvfp4_tc.h).
//
// An NVFP4 weight is an E2M1 code times its sub-block's E4M3 scale: three significant bits times
// four, so the product is a BF16 value exactly. A thread decodes the weights it owns to BF16 pairs
// and feeds them to mma.m16n8k16 with BF16 inputs and FP32 accumulation. Each lane owns whole
// 64-value blocks of two rows (block b belongs to lane b % 4 within its group). Each MMA operand
// pair holds the two values of one stored code byte. The input and middle use the same order.
// Changing the pairing changes how the tensor cores round the sum. Without native FP4-to-BF16 conversion,
// the decoder scales BF16 weights by 2^-9 and the kernels multiply the sums by 2^9.
#include "moe_experts_nvfp4_tc.h"

#include "core/device_launch.h"
#include "core/pdl_arch.cuh"
#include "ops/common/fixed_point.cuh"
#include "ops/common/silu.h"
#include "ops/linear/fp8/fp8_a16_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

constexpr int kTokens     = 8;  // a decode call's
constexpr int kSlots      = 128; // eight tokens of up to sixteen routes, pair ids 0..127
constexpr int kBlockBytes = 36; // an NVFP4 block: four scale bytes, 32 code bytes
constexpr int kUpWarps    = 4;
constexpr int kUpRows     = 8; // middle rows a block: its gate rows and its up rows
constexpr int kDownWarps  = 8;
constexpr int kDownRows   = 16;

// Half blocks (32 values of each of its two rows) a thread takes of rows of k values.
template <int K>
inline constexpr int kHalves = 2 * ((K / 64 + 3) / 4);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ void mma_bf16(float (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                         std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                         std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
                 "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One half block of a thread's two rows. A dead half (past the row's blocks) has zero scales.
struct FragW {
    std::uint32_t wa[4], wb[4]; // code words of the lane's first and second row
    std::uint32_t sa, sb;       // their two scale bytes
};

// Loads of stored weights, issued where they are written: a kernel reads its first weights ahead
// of its grid dependency wait (core/pdl_arch.cuh). `At` is the instruction's own byte offset.
template <int At>
__device__ __forceinline__ std::uint32_t weight_u32(const std::uint8_t* p) {
    std::uint32_t v;
    asm volatile("ld.global.u32 %0, [%1+%2];" : "=r"(v) : "l"(p), "n"(At));
    return v;
}

template <int At>
__device__ __forceinline__ std::uint32_t weight_u16(const std::uint8_t* p) {
    std::uint16_t v;
    asm volatile("ld.global.u16 %0, [%1+%2];" : "=h"(v) : "l"(p), "n"(At));
    return v;
}

// A half block of a row as stored: its code bytes and its scale bytes.
struct StoredHalf {
    const std::uint8_t *codes, *scales;
    __device__ __forceinline__ StoredHalf(const std::uint8_t* block, int h)
        : codes(block + 4 + 16 * h), scales(block + 2 * h) {}
    template <int At>
    __device__ __forceinline__ std::uint32_t code() const {
        return weight_u32<At>(codes);
    }
    template <int At>
    __device__ __forceinline__ std::uint32_t scale() const {
        return weight_u16<At>(scales);
    }
};

// The same of a row copied to shared memory.
struct StagedHalf {
    const std::uint8_t *codes, *scales;
    __device__ __forceinline__ StagedHalf(const std::uint8_t* block, int h)
        : codes(block + 4 + 16 * h), scales(block + 2 * h) {}
    template <int At>
    __device__ __forceinline__ std::uint32_t code() const {
        return *reinterpret_cast<const std::uint32_t*>(codes + At);
    }
    template <int At>
    __device__ __forceinline__ std::uint32_t scale() const {
        return *reinterpret_cast<const std::uint16_t*>(scales + At);
    }
};

// The half block `At` bytes past a thread's first one, or that block's second half (`H`).
template <int At, int H = 0, class Half>
__device__ __forceinline__ void load_weights(FragW& f, const Half& a, const Half& b) {
    constexpr int kCodes = At + 16 * H;
    f.sa    = a.template scale<At + 2 * H>();
    f.sb    = b.template scale<At + 2 * H>();
    f.wa[0] = a.template code<kCodes>(), f.wb[0] = b.template code<kCodes>();
    f.wa[1] = a.template code<kCodes + 4>(), f.wb[1] = b.template code<kCodes + 4>();
    f.wa[2] = a.template code<kCodes + 8>(), f.wb[2] = b.template code<kCodes + 8>();
    f.wa[3] = a.template code<kCodes + 12>(), f.wb[3] = b.template code<kCodes + 12>();
}

// Half q of lane-in-group t, half q % 2 of block t + 4 (q / 2), of two rows of K values given at
// their block t.
template <int K, int q, class Half>
__device__ __forceinline__ void load_half(FragW& f, const std::uint8_t* row_a,
                                          const std::uint8_t* row_b, int t) {
    constexpr int kBlocks = K / 64, kAt = 4 * (q >> 1) * kBlockBytes;
    if constexpr (4 * (q >> 1) + 3 < kBlocks) {
        load_weights<kAt, (q & 1)>(f, Half(row_a, 0), Half(row_b, 0));
    } else {
        const int past = t + 4 * (q >> 1) - (kBlocks - 1);
        const int back = past > 0 ? past * kBlockBytes : 0;
        load_weights<kAt, (q & 1)>(f, Half(row_a - back, 0), Half(row_b - back, 0));
        if (past > 0) { f.sa = f.sb = 0u; }
    }
}

template <int K, class Half>
__device__ __forceinline__ void load_halves(FragW (&w)[kHalves<K>], const std::uint8_t* row_a,
                                            const std::uint8_t* row_b, int t) {
    load_half<K, 0, Half>(w[0], row_a, row_b, t);
    load_half<K, 1, Half>(w[1], row_a, row_b, t);
    load_half<K, 2, Half>(w[2], row_a, row_b, t);
    load_half<K, 3, Half>(w[3], row_a, row_b, t);
    if constexpr (kHalves<K> > 4) {
        static_assert(kHalves<K> == 6);
        load_half<K, 4, Half>(w[4], row_a, row_b, t);
        load_half<K, 5, Half>(w[5], row_a, row_b, t);
    }
}

// A staged copy's load: read-only data past the L1 cache on sm_90+ (256-byte L2 fetches).
__device__ __forceinline__ uint4 stage_load(const std::uint8_t* from) {
#    if __CUDA_ARCH__ >= 900
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(from));
    return v;
#    else
    return __ldg(reinterpret_cast<const uint4*>(from));
#    endif
}

// A half block of a column's inputs: 32 values, pairs in code-byte order; zeros when not `live`.
__device__ __forceinline__ void load_inputs(std::uint32_t (&out)[16], const std::uint32_t* from,
                                            bool live) {
#    pragma unroll
    for (int v = 0; v < 16; ++v) { out[v] = 0u; }
    if (live) {
        const auto* xp = reinterpret_cast<const uint4*>(from);
#    pragma unroll
        for (int v = 0; v < 4; ++v) {
            const uint4 quad = xp[v];
            out[4 * v] = quad.x, out[4 * v + 1] = quad.y, out[4 * v + 2] = quad.z,
                    out[4 * v + 3] = quad.w;
        }
    }
}

// The 32 weights of a half block as 16 BF16 pairs: code byte p's two values times the scale of
// its sub-block (bytes 0 .. 7 the first scale, 8 .. 15 the second).
// Use the same capability check for the conversion and its scale correction.
#    if NINFER_NATIVE_FP8_FP4_PAIR_CVT
__device__ __forceinline__ void decode_half(const std::uint32_t (&words)[4], std::uint32_t scales,
                                            std::uint32_t (&out)[16]) {
    std::uint32_t pair;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"(static_cast<std::uint16_t>(scales)));
    const float2 scale = __half22float2(*reinterpret_cast<const __half2*>(&pair));
    const __nv_bfloat162 first  = __float2bfloat162_rn(scale.x);
    const __nv_bfloat162 second = __float2bfloat162_rn(scale.y);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        std::uint32_t codes[4];
        asm("{\n"
            ".reg .b8 b0, b1, b2, b3;\n"
            "mov.b32 {b0, b1, b2, b3}, %4;\n"
            "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
            "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
            "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
            "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
            "}"
            : "=r"(codes[0]), "=r"(codes[1]), "=r"(codes[2]), "=r"(codes[3])
            : "r"(words[w]));
        const __nv_bfloat162 scale2 = w < 2 ? first : second;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat162 value =
                __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&codes[i]), scale2);
            out[4 * w + i] = *reinterpret_cast<const std::uint32_t*>(&value);
        }
    }
}
#    else
// A code's magnitude bits at [8:6] and its sign at [15] read as BF16 are the E2M1 value times
// 2^-126, its subnormals included. The scale operand carries 2^117 (2^126 would pass BF16's range),
// so each decoded weight is scaled by 2^-9. kSumFold restores the sum after the tensor-core
// product. Adding 0x7E00 carries a code's sign bit into bit 15, and the mask keeps its magnitude.
__device__ __forceinline__ __nv_bfloat162 bf16_pair(std::uint32_t bits) {
    return *reinterpret_cast<const __nv_bfloat162*>(&bits);
}

// The scale bytes' seven bits at [10:4] read as BF16 are the E4M3 values times 2^-120, subnormals
// included: 2^237 in two exact steps.
__device__ __forceinline__ __nv_bfloat162 scale_pair(std::uint32_t scales) {
    const std::uint32_t bits = ((scales << 4) & 0x000007F0u) | ((scales << 12) & 0x07F00000u);
    return __hmul2_rn(__hmul2_rn(bf16_pair(bits), bf16_pair(0x7B807B80u)), bf16_pair(0x7A007A00u));
}

__device__ __forceinline__ void decode_half(const std::uint32_t (&words)[4], std::uint32_t scales,
                                            std::uint32_t (&out)[16]) {
    const __nv_bfloat162 both = scale_pair(scales);
    __nv_bfloat162 first, second;
    first.x = first.y = both.x;
    second.x = second.y = both.y;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::uint32_t byte  = words[w] >> (8 * i);
            const std::uint32_t codes = (byte & 0x0Fu) | ((byte & 0xF0u) << 12);
            const std::uint32_t bits  = ((codes << 6) + 0x7E007E00u) & 0x81C081C0u;
            const __nv_bfloat162 value = __hmul2_rn(bf16_pair(bits), w < 2 ? first : second);
            out[4 * w + i] = *reinterpret_cast<const std::uint32_t*>(&value);
        }
    }
}
#    endif

// A half block's eight products: lane (g, t) holds rows g and g + 8 and column g; product i takes
// its code bytes 2 i and 2 i + 1 and the inputs' same pairs.
__device__ __forceinline__ void mma_frag(const FragW& f, const std::uint32_t (&x)[16],
                                         float (&d)[4]) {
    std::uint32_t a[16], b[16];
    decode_half(f.wa, f.sa, a);
    decode_half(f.wb, f.sb, b);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        mma_bf16(d, a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1], x[2 * i], x[2 * i + 1]);
    }
}

#endif // __CUDA_ARCH__ >= 800

#if NINFER_NATIVE_FP8_FP4_PAIR_CVT
constexpr float kSumFold = 1.0f;
#else
constexpr float kSumFold = 512.0f;
#endif

__global__ void nvfp4_tc_prep_kernel(Nvfp4TcPrepArgs p) {
    ninfer::pdl::arch_enter();
    const int threads = int(gridDim.x * blockDim.x);
    const int index   = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int half    = p.k / 2;
    for (int i = index; i < p.tokens * half; i += threads) {
        const int token = i / half, pair = i % half;
        const int value = 64 * (pair / 32) + 16 * ((pair % 32) / 8) + pair % 8;
        const auto* x   = reinterpret_cast<const std::uint16_t*>(p.m) + std::int64_t(token) * p.k;
        p.permuted[i]   = std::uint32_t(x[value]) | (std::uint32_t(x[value + 8]) << 16);
    }
    if (p.zero != nullptr) {
        for (int i = index; i < p.zero_count; i += threads) { p.zero[i] = 0; }
    }
}

// Where the up kernel stores middle row r.
__device__ __forceinline__ int permuted_row(int r) { return (r & ~15) | (2 * (r & 7) + ((r >> 3) & 1)); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// The slots of one expert, as a warp's lanes found them: bit y of four words for slot y.
struct SlotSet {
    std::uint32_t a = 0, b = 0, c = 0, d = 0;
    // The pair of token `token`, or -1.
    __device__ __forceinline__ int pair(int token, int per_token) const {
        const int at            = token * per_token;
        const std::uint32_t low = at < 32 ? a : at < 64 ? b : at < 96 ? c : d;
        const std::uint32_t top = at < 32 ? b : at < 64 ? c : at < 96 ? d : 0u;
        const std::uint32_t own =
            __funnelshift_rc(low, top, at & 31) & ((1u << per_token) - 1u);
        return own != 0u ? at + 31 - __clz(own) : -1;
    }
};

#endif

// Staged: a block's threads copy its rows to shared memory 16 bytes each (a warp's instruction
// four whole cache lines), every load of a thread in flight before its first store, and read their
// halves from there. Read as stored, a warp's instruction takes 128 bytes from sixteen lines of
// eight rows.
template <int K, bool Staged>
__launch_bounds__(kUpWarps * 32, 6) __global__ void nvfp4_tc_up_kernel(Nvfp4TcUpArgs p) {
    // The router's ids are whole behind the wait; the down kernel may then become resident and
    // read its weights (it waits for this grid before it reads the middles).
    ninfer::pdl::arch_wait_release();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(K / 64 % 4 == 0 && kHalves<K> % kUpWarps == 0, "every half is a thread's");
    constexpr int kIters     = kHalves<K> / kUpWarps;
    constexpr int kRow       = K / 64 * kBlockBytes;             // a row's bytes
    constexpr int kNext      = kUpWarps / 2 * 4 * kBlockBytes;   // between a thread's halves
    constexpr int kNextInput = kUpWarps / 2 * 4 * 32;            // the same in input pairs
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int slot = blockIdx.y, tokens = p.slots / p.per_token;
    // The slot serves its expert when no earlier slot holds it. Every warp finds the expert's
    // slots for itself: no thread waits for another warp.
    int expert = -1;
    SlotSet set;
    {
        std::int32_t id[4] = {-1, -1, -1, -1};
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (lane + 32 * i < p.slots) { id[i] = p.ids[lane + 32 * i]; }
        }
        expert = __shfl_sync(0xFFFFFFFFu, slot < 32 ? id[0] : slot < 64 ? id[1] :
                                           slot < 96 ? id[2] : id[3], slot & 31);
        if (expert < 0) { return; }
        set.a = __ballot_sync(0xFFFFFFFFu, id[0] == expert);
        set.b = __ballot_sync(0xFFFFFFFFu, id[1] == expert);
        set.c = __ballot_sync(0xFFFFFFFFu, id[2] == expert);
        set.d = __ballot_sync(0xFFFFFFFFu, id[3] == expert);
        const std::uint32_t below = (1u << (slot & 31)) - 1u;
        const std::uint32_t earlier = slot < 32   ? set.a & below
                                      : slot < 64 ? set.a | (set.b & below)
                                                  : slot < 96 ? set.a | set.b | (set.c & below)
                                                  : set.a | set.b | set.c | (set.d & below);
        if (earlier != 0u) { return; }
    }
    // A staged row takes one vector more than its own, which puts the eight rows of a warp's lanes
    // in eight banks.
    constexpr int kVectors = kRow / 16, kStride = kVectors + 1;
    static_assert(!Staged || kRow % 128 == 0, "staged rows are whole bank cycles");
    __shared__ uint4 stage[Staged ? 2 * kUpRows * kStride : 1];
    __shared__ float sums[Staged ? 1 : kUpWarps][32][4];
    const int row   = blockIdx.x * kUpRows + g;
    const bool live = g < tokens && set.pair(g, p.per_token) >= 0;
    // A thread's first half block: half warp % 2 of block t + 4 (warp / 2).
    const int block = t + 4 * (warp >> 1), h = warp & 1;
    const std::uint32_t* x = p.permuted + std::int64_t(g) * (K / 2) + 32 * block + 16 * h;
    // Every half of the thread's rows is in flight before the first product.
    FragW w[kIters];
    std::uint32_t next[16];
    const auto take = [&](const auto& gate, const auto& up) {
        load_weights<0>(w[0], gate, up);
        load_weights<kNext>(w[1], gate, up);
        load_weights<2 * kNext>(w[2], gate, up);
        load_weights<3 * kNext>(w[3], gate, up);
        if constexpr (kIters == 5) { load_weights<4 * kNext>(w[4], gate, up); }
    };
    if constexpr (Staged) {
        constexpr int kTile    = kUpRows * kVectors; // the vectors of a matrix's rows
        constexpr int kThreads = kUpWarps * 32;
        constexpr int kCopies  = (2 * kTile + kThreads - 1) / kThreads;
        const std::int64_t first_row  = std::int64_t(blockIdx.x) * kUpRows * p.row_bytes;
        const std::uint8_t* gate_rows = p.gate[expert] + first_row;
        const std::uint8_t* up_rows   = p.up[expert] + first_row;
        uint4 held[kCopies];
#    pragma unroll
        for (int j = 0; j < kCopies; ++j) {
            const int v = int(threadIdx.x) + kThreads * j;
            if (v < 2 * kTile) {
                held[j] = stage_load(v >= kTile ? up_rows + 16 * (v - kTile) : gate_rows + 16 * v);
            }
        }
        load_inputs(next, x, live);
#    pragma unroll
        for (int j = 0; j < kCopies; ++j) {
            const int v = int(threadIdx.x) + kThreads * j;
            if (v < 2 * kTile) { stage[v + v / kVectors] = held[j]; }
        }
        __syncthreads();
        const auto* staged = reinterpret_cast<const std::uint8_t*>(stage);
        take(StagedHalf(staged + 16 * kStride * g + kBlockBytes * block, h),
             StagedHalf(staged + 16 * kStride * (kUpRows + g) + kBlockBytes * block, h));
    } else {
        const std::int64_t at = std::int64_t(row) * p.row_bytes + kBlockBytes * block;
        take(StoredHalf(p.gate[expert] + at, h), StoredHalf(p.up[expert] + at, h));
        load_inputs(next, x, live);
    }
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        std::uint32_t current[16];
#    pragma unroll
        for (int v = 0; v < 16; ++v) { current[v] = next[v]; }
        if (it + 1 < kIters) { load_inputs(next, x + (it + 1) * kNextInput, live); }
        mma_frag(w[it], current, d);
    }
    // A staged block keeps a thread's sums where the codes of its first half lay in the gate row:
    // only that thread read them.
    const auto kept = [&](int of_warp) {
        return reinterpret_cast<float*>(reinterpret_cast<std::uint8_t*>(stage) + 16 * kStride * g +
                                        kBlockBytes * (t + 4 * (of_warp >> 1)) + 4 +
                                        16 * (of_warp & 1));
    };
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        if constexpr (Staged) {
            kept(warp)[v] = d[v];
        } else {
            sums[warp][lane][v] = d[v];
        }
    }
    __syncthreads();
    if (warp != 0) { return; }
    // Lane (g, t): d[0], d[1] the gate row's sums of tokens 2 t and 2 t + 1, d[2], d[3] the up row's.
    float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int w = 0; w < kUpWarps; ++w) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            if constexpr (Staged) {
                s[v] += kept(w)[v];
            } else {
                s[v] += sums[w][lane][v];
            }
        }
    }
    const bool scaled      = p.scales != nullptr;
    const float gate_scale = scaled ? p.scales[3 * expert] : 1.0f;
    const float up_scale   = scaled ? p.scales[3 * expert + 1] : 1.0f;
#pragma unroll
    for (int v = 0; v < 4; ++v) { s[v] *= kSumFold; }
    const int at           = permuted_row(row);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int token = 2 * t + c;
        const int pair  = token < tokens ? set.pair(token, p.per_token) : -1;
        if (pair < 0) { continue; }
        // The multipliers and SiLU as swiglu_kernel applies them (moe_experts_gguf).
        const float middle = scaled ? portable_silu(s[c] * gate_scale) * (s[2 + c] * up_scale)
                                    : portable_silu(s[c]) * s[2 + c];
        p.middle[std::int64_t(pair) * p.rows + at] = __float2bfloat16(middle);
    }
#endif
}

template <int K, bool Staged>
__launch_bounds__(kDownWarps * 32) __global__ void nvfp4_tc_down_kernel(Nvfp4TcDownArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int Q        = kHalves<K>;
    constexpr int kWarps   = kDownWarps;
    constexpr bool kStaged = Staged;
    // A staged row takes one vector more than its own, which puts the eight rows of a warp's
    // lanes in eight banks.
    constexpr int kRowVectors = K / 64 * kBlockBytes / 16;
    constexpr int kStride     = kRowVectors + 1;
    static_assert(!kStaged || ((K / 64 * kBlockBytes) % 16 == 0 && (4 * kStride) % 8 == 4),
                  "staged rows are whole vectors, an odd number of them apart");
    __shared__ uint4 stage[kStaged ? kWarps : 1][kStaged ? kDownRows * kStride : 1];
    __shared__ unsigned long long totals[kStaged ? 1 : kWarps][32][4];
    using Id   = std::conditional_t<kStaged, short, int>;
    using Pair = std::conditional_t<kStaged, signed char, int>;
    __shared__ Id routed[kSlots], experts[kSlots];
    __shared__ Pair pair_of[kSlots][kTokens];
    __shared__ unsigned serving[(kSlots + 31) / 32];
    const int thread = int(threadIdx.x), lane = thread & 31, warp = thread >> 5;
    const int g = lane >> 2, t = lane & 3;
    static_assert(kSlots <= kWarps * 32, "a slot is a thread's");
    // The slots that serve an expert, in order, each with its tokens' pairs, as the up kernel
    // takes them. The ids are the router's: the up kernel released this grid behind its own wait
    // for them, so they are whole before this grid's wait.
    int own = -1;
    if (thread < p.slots) {
        asm volatile("ld.global.s32 %0, [%1];" : "=r"(own) : "l"(p.ids + thread));
        routed[thread] = static_cast<Id>(own);
    }
    __syncthreads();
    int pairs[kTokens];
    bool serves = own >= 0;
#    pragma unroll
    for (int token = 0; token < kTokens; ++token) {
        pairs[token] = -1;
        if (own >= 0 && token < p.tokens) {
            const int at = token * p.per_token;
            for (int j = 0; j < p.per_token; ++j) {
                if (routed[at + j] == own) { pairs[token] = at + j; }
            }
            if (pairs[token] >= 0 && pairs[token] < thread) { serves = false; }
        }
    }
    const unsigned set = __ballot_sync(0xFFFFFFFFu, serves);
    if (lane == 0 && warp < (kSlots + 31) / 32) { serving[warp] = set; }
    __syncthreads();
    int count = 0, before = __popc(set & ((1u << lane) - 1u));
#    pragma unroll
    for (int w = 0; w < (kSlots + 31) / 32; ++w) {
        const int n = __popc(serving[w]);
        count += n;
        if (w < warp) { before += n; }
    }
    if (serves) {
        experts[before] = static_cast<Id>(own);
#    pragma unroll
        for (int token = 0; token < kTokens; ++token) {
            pair_of[before][token] = static_cast<Pair>(pairs[token]);
        }
    }
    __syncthreads();
    const int row0 = blockIdx.x * kDownRows;
    // Warp w takes experts w, w + kDownWarps, ... one after another: every half of an expert's
    // rows in flight together, the next expert's behind the current one's products.
    const int mine = count > warp ? (count - warp + kWarps - 1) / kWarps : 0;
    const auto load = [&](int n, FragW(&w)[Q]) {
        const std::uint8_t* rows = p.table[experts[warp + kWarps * n]] +
                                   std::int64_t(row0 + g) * p.row_bytes + kBlockBytes * t;
        load_halves<K, StoredHalf>(w, rows, rows + 8 * p.row_bytes, t);
    };
    // Staged: the warp's expert's sixteen rows, 16 bytes a lane; the lanes then read their halves.
    constexpr int kCopies = kDownRows * kRowVectors / 32;
    uint4 held[kCopies];
    const auto copy = [&](int n) {
        const std::uint8_t* rows =
            p.table[experts[warp + kWarps * n]] + std::int64_t(row0) * p.row_bytes;
#    pragma unroll
        for (int j = 0; j < kCopies; ++j) {
            held[j] = stage_load(rows + 16 * (lane + 32 * j));
        }
    };
    const auto take = [&](FragW(&w)[Q]) {
#    pragma unroll
        for (int j = 0; j < kCopies; ++j) {
            const int v                      = lane + 32 * j;
            stage[warp][v + v / kRowVectors] = held[j];
        }
        __syncwarp();
        const auto* rows = reinterpret_cast<const std::uint8_t*>(stage[warp]) +
                           g * (16 * kStride) + kBlockBytes * t;
        load_halves<K, StagedHalf>(w, rows, rows + 8 * (16 * kStride), t);
        __syncwarp();
    };
    FragW next[Q];
    if (mine > 0) {
        if constexpr (kStaged) {
            copy(0);
        } else {
            load(0, next);
        }
    }
    // The first expert's weights are stored data; the middles are the up grid's.
    ninfer::pdl::arch_wait_release();
    const auto* const middle =
        reinterpret_cast<const std::uint32_t*>(ninfer::pdl::arch_coherent(p.middle));
    const float* const weights  = ninfer::pdl::arch_coherent(p.weights);
    unsigned long long total[4] = {0, 0, 0, 0};
#    pragma unroll 1
    for (int n = 0; n < mine; ++n) {
        const int u = warp + kWarps * n;
        // The first halves' inputs travel beside the weights, each later one two halves ahead.
        const int pair         = g < p.tokens ? int(pair_of[u][g]) : -1;
        const std::uint32_t* x = middle + std::int64_t(pair) * (K / 2) + 32 * t;
        std::uint32_t inputs[Q][16];
        const auto fetch = [&](int q) {
            load_inputs(inputs[q], x + 128 * (q >> 1) + 16 * (q & 1),
                        pair >= 0 && t + 4 * (q >> 1) < K / 64);
        };
        fetch(0);
        fetch(1);
        FragW current[Q];
        if constexpr (kStaged) {
            take(current);
            if (n + 1 < mine) { copy(n + 1); }
        } else {
#    pragma unroll
            for (int q = 0; q < Q; ++q) { current[q] = next[q]; }
            if (n + 1 < mine) { load(n + 1, next); }
        }
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#    pragma unroll
        for (int q = 0; q < Q; ++q) {
            if (q + 2 < Q) { fetch(q + 2); }
            mma_frag(current[q], inputs[q], d);
        }
        // The expert's rows are whole: lane (g, t) holds rows g and g + 8 of tokens 2 t, 2 t + 1.
        const bool scaled = p.scales != nullptr;
        const float scale = scaled ? p.scales[3 * experts[u] + 2] : 1.0f;
#    pragma unroll
        for (int v = 0; v < 4; ++v) {
            d[v] *= kSumFold;
            const int token = 2 * t + (v & 1);
            const int pv    = token < p.tokens ? int(pair_of[u][token]) : -1;
            if (pv >= 0) {
                total[v] += static_cast<unsigned long long>(
                    fixed_product(scaled ? d[v] * scale : d[v], weights[pv]));
            }
        }
    }
    // A staged block keeps a thread's totals where the codes of its first block lay in its warp's
    // rows: eight words that only it read.
    const auto kept = [&](int of_warp) {
        return reinterpret_cast<std::uint32_t*>(stage[of_warp]) + g * (4 * kStride) + 9 * t + 1;
    };
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        if constexpr (kStaged) {
            kept(warp)[2 * v]     = static_cast<std::uint32_t>(total[v]);
            kept(warp)[2 * v + 1] = static_cast<std::uint32_t>(total[v] >> 32);
        } else {
            totals[warp][lane][v] = total[v];
        }
    }
    __syncthreads();
    if (warp != 0) { return; }
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int token = 2 * t + (v & 1);
        const int row   = row0 + g + 8 * (v >> 1);
        if (token >= p.tokens || row >= p.rows) { continue; }
        unsigned long long sum = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if constexpr (kStaged) {
                sum += static_cast<unsigned long long>(kept(w)[2 * v]) |
                       (static_cast<unsigned long long>(kept(w)[2 * v + 1]) << 32);
            } else {
                sum += totals[w][lane][v];
            }
        }
        atomicAdd(p.fixed + std::int64_t(token) * p.rows + row, sum);
    }
#endif
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("nvfp4 tensor-core experts: ") + message); }
}

bool whole(int k, int rows, std::int64_t row_bytes) {
    return ((k == 2048 && rows == 512) || (k == 2560 && rows == 640)) &&
           row_bytes == std::int64_t(k / 64) * kBlockBytes;
}

} // namespace

bool nvfp4_tc_device() {
    // Per device: 0 unknown, 1 before sm_80, 2 sm_80 or newer.
    static std::array<std::atomic<int>, 64> tier{};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= int(tier.size())) {
        (void)cudaGetLastError();
        return false;
    }
    int known = tier[std::size_t(device)].load(std::memory_order_relaxed);
    if (known == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        known = major >= 8 ? 2 : 1;
        tier[std::size_t(device)].store(known, std::memory_order_relaxed);
    }
    return known == 2;
}

void nvfp4_tc_prep(const Nvfp4TcPrepArgs& args, cudaStream_t stream) {
    require(args.m != nullptr && args.permuted != nullptr && args.tokens > 0 &&
                args.tokens <= kTokens && args.k % 64 == 0,
            "the inputs are BF16 [tokens][k] of up to eight tokens, k whole blocks");
    const int work   = std::max(args.tokens * (args.k / 2), args.zero_count);
    const int blocks = std::min((work + 255) / 256, 64);
    ninfer::pdl::launch_arch(dim3(unsigned(blocks)), dim3(256), 0, stream, nvfp4_tc_prep_kernel,
                             args);
    CUDA_CHECK(cudaGetLastError());
}

void nvfp4_tc_up(const Nvfp4TcUpArgs& args, bool staged, cudaStream_t stream) {
    require(whole(args.k, args.rows, args.row_bytes), "gate and up rows are NVFP4 [width][hidden]");
    require(args.slots > 0 && args.slots <= kSlots && args.per_token > 0 && args.per_token <= 16 &&
                args.slots % args.per_token == 0 && args.slots / args.per_token <= kTokens,
            "a decode call has up to eight tokens");
    const dim3 grid(unsigned(args.rows / kUpRows), unsigned(args.slots));
    const auto launch = [&](auto kernel) {
        ninfer::pdl::launch_arch(grid, dim3(kUpWarps * 32), 0, stream, kernel, args);
    };
    // A hidden-2560 row is not whole shared-memory bank cycles: it is read as stored.
    if (args.k != 2048) {
        launch(nvfp4_tc_up_kernel<2560, false>);
    } else if (staged) {
        launch(nvfp4_tc_up_kernel<2048, true>);
    } else {
        launch(nvfp4_tc_up_kernel<2048, false>);
    }
    CUDA_CHECK(cudaGetLastError());
}

void nvfp4_tc_down(const Nvfp4TcDownArgs& args, bool staged, cudaStream_t stream) {
    require(whole(args.rows, args.k, std::int64_t(args.rows / 64) * kBlockBytes) &&
                args.row_bytes == std::int64_t(args.k / 64) * kBlockBytes,
            "down rows are NVFP4 [hidden][width]");
    require(args.slots > 0 && args.slots <= kSlots && args.tokens > 0 && args.tokens <= kTokens,
            "a decode call has up to eight tokens");
    const dim3 grid(unsigned(args.rows / kDownRows));
    const auto launch = [&](auto kernel) {
        ninfer::pdl::launch_arch(grid, dim3(kDownWarps * 32), 0, stream, kernel, args);
    };
    // A row of 640 values is not whole 16-byte vectors: it is read as stored.
    if (args.k != 512) {
        launch(nvfp4_tc_down_kernel<640, false>);
    } else if (staged) {
        launch(nvfp4_tc_down_kernel<512, true>);
    } else {
        launch(nvfp4_tc_down_kernel<512, false>);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
