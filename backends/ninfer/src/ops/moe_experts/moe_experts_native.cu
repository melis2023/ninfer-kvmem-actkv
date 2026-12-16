#include "ninfer/ops/moe_experts.h"

#include "core/device_launch.h"
#include "core/layout.h"
#include "core/qtype.h"
#include "ops/common/blackwell_routes.h"
#include "ops/common/mma.cuh"
#include "ops/linear/fp8/fp8_a16_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kWarps = 8;
constexpr int kMmaTokens = 16, kMmaColumns = 32, kMaxExperts = 512;

struct RouteGroups {
    int* counts = nullptr;
    int* offsets = nullptr;
    int* cursors = nullptr;
    int* total_tiles = nullptr;
    int* pairs = nullptr;
    int2* tiles = nullptr;
    int capacity = 0;
    int top      = 0; // routed experts a token (the shared expert is the extra slot)
};

__global__ void count_routes(const int* ids, int count, int* counts) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count && ids[i] >= 0) { atomicAdd(counts + ids[i], 1); }
}

__global__ void select_parts(const int* ids, const unsigned char* parts, int count, int* selected) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) { selected[i] = parts[i] ? ids[i] : -1; }
}

__global__ void plan_groups(RouteGroups groups, int experts) {
    __shared__ int rows[kMaxExperts], tiles[kMaxExperts];
    const int e = threadIdx.x;
    const int count = e < experts ? groups.counts[e] : 0;
    const int tile_count = (count + kMmaColumns - 1) / kMmaColumns;
    rows[e] = count;
    tiles[e] = tile_count;
    __syncthreads();
    for (int stride = 1; stride < kMaxExperts; stride *= 2) {
        const int add_rows = e >= stride ? rows[e - stride] : 0;
        const int add_tiles = e >= stride ? tiles[e - stride] : 0;
        __syncthreads();
        rows[e] += add_rows;
        tiles[e] += add_tiles;
        __syncthreads();
    }
    groups.offsets[e] = rows[e] - count;
    groups.cursors[e] = 0;
    for (int tile = 0; tile < tile_count; ++tile) {
        groups.tiles[tiles[e] - tile_count + tile] = make_int2(e, rows[e] - count + tile * kMmaColumns);
    }
    if (e == kMaxExperts - 1) { *groups.total_tiles = tiles[e]; }
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("moe_experts_native: ") + message); }
}

bool supported(QType format) {
    return format == QType::BF16 || format == QType::Q2_G64_FP16 ||
           format == QType::Q4_G64_FP16 || format == QType::Q5_G64_FP16 ||
           format == QType::Q6_G64_FP16 || format == QType::Q8_G32_FP16 ||
           format == QType::FP8_E4M3FN_ROW_BF16;
}

bool shaped(const Tensor& tensor, DType dtype, int rows, int columns) {
    return tensor.data && tensor.dtype == dtype && tensor.is_contiguous() &&
           tensor.ne[0] == rows && tensor.ne[1] == columns && tensor.ne[2] == 1 &&
           tensor.ne[3] == 1;
}

__device__ float warp_sum(float value) {
#pragma unroll
    for (int shift = 16; shift; shift >>= 1) { value += __shfl_xor_sync(0xffffffffu, value, shift); }
    return value;
}

// A weight's scale plane stays row-major even when its code/high planes are panel-major.
template <QType Format, int K>
__device__ int packed_four(const Weight& w, int row, int column, float& scale) {
    constexpr int group_size = Format == QType::Q8_G32_FP16 ? 32 : 64;
    constexpr int groups = K / group_size;
    const int group = column / group_size, lane = column % group_size;
    const std::int64_t record = w.layout == QuantLayout::RowSplitPanel
        ? (std::int64_t(row / 64) * groups + group) * 64 + row % 64
        : std::int64_t(row) * groups + group;
    scale = __half2float(static_cast<const __half*>(w.scales)[std::int64_t(row) * groups + group]);
    const auto* codes = static_cast<const unsigned char*>(w.qdata);
    if constexpr (Format == QType::Q8_G32_FP16) {
        return *reinterpret_cast<const int*>(codes + record * 32 + lane);
    } else {
        unsigned low, high = 0;
        if constexpr (Format == QType::Q2_G64_FP16) {
            low = codes[record * 16 + lane / 4];
        } else {
            low = *reinterpret_cast<const unsigned short*>(codes + record * 32 + lane / 2);
            if constexpr (Format == QType::Q5_G64_FP16) {
                high = static_cast<const unsigned char*>(w.qhigh)[record * 8 + lane / 8] >> (lane % 8);
            } else if constexpr (Format == QType::Q6_G64_FP16) {
                high = static_cast<const unsigned char*>(w.qhigh)[record * 16 + lane / 4];
            }
        }
        unsigned packed = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int q;
            if constexpr (Format == QType::Q2_G64_FP16) {
                q = int((low >> (2 * i)) & 3) - 1;
            } else {
                unsigned u = (low >> (4 * i)) & 15;
                constexpr int bits = Format == QType::Q4_G64_FP16 ? 4 :
                                     Format == QType::Q5_G64_FP16 ? 5 : 6;
                if constexpr (bits == 5) { u |= ((high >> i) & 1) << 4; }
                if constexpr (bits == 6) { u |= ((high >> (2 * i)) & 3) << 4; }
                q = int(u) - ((u & (1u << (bits - 1))) ? (1 << bits) : 0);
            }
            packed |= unsigned(static_cast<unsigned char>(q)) << (8 * i);
        }
        return static_cast<int>(packed);
    }
}

template <typename Source>
__device__ float value(const Source* x, int index) { return float(x[index]); }

// Every MMA sums one private 32-value activation group exactly in int32. Rescaling and the
// FP32 sum over groups follow in a fixed order, independent of route scatter/column order.
template <QType Format, int K>
__device__ unsigned weight_pair(const Weight& w, int row, int column, float& scale) {
    if constexpr (Format == QType::BF16) {
        scale = 1.0f;
        const auto* words = static_cast<const __nv_bfloat16*>(w.qdata);
        return *reinterpret_cast<const unsigned*>(words + std::int64_t(row) * K + column);
    } else if constexpr (Format == QType::FP8_E4M3FN_ROW_BF16) {
        // Row-scaled E4M3: one code per weight, one BF16 scale per row. Widen the pair at
        // (column, column+1) exactly to BF16 -- the codec the scalar small-T and dense A16 routes
        // use -- and hand the row's scale back for grouped_a16's FP32 fold. The scale is constant
        // over K, so folding it per group is exact; column is even, so the pair is one uint16.
        scale = __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[row]);
        const auto* codes = static_cast<const std::uint16_t*>(w.qdata);
        detail::Fp8A16PairBits widened;
        widened.bits = detail::fp8_e4m3x2_to_bf16x2_bits(
            codes[std::int64_t(row) * (K / 2) + column / 2]);
        return widened.bits;
    } else {
        const unsigned packed = unsigned(packed_four<Format, K>(w, row, column & ~3, scale));
        const int shift = (column & 2) * 8;
        const float a = float(static_cast<signed char>((packed >> shift) & 255));
        const float b = float(static_cast<signed char>((packed >> (shift + 8)) & 255));
        return unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(a))) |
               (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
    }
}

__device__ unsigned bf16_pair(float a, float b) {
    return unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(a))) |
           (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
}

template <bool Middle>
__device__ void activation_pair(const void* input, std::int64_t at, unsigned& high, unsigned& low) {
    if constexpr (Middle) {
        high = *reinterpret_cast<const unsigned*>(static_cast<const __nv_bfloat16*>(input) + at);
        low = 0;
    } else {
        const auto* x = static_cast<const float*>(input);
        const float a = x[at], b = x[at + 1];
        high = bf16_pair(a, b);
        const float ah = __bfloat162float(__ushort_as_bfloat16(high & 65535));
        const float bh = __bfloat162float(__ushort_as_bfloat16(high >> 16));
        // The FP32 SwiGLU product is private arithmetic. Two BF16 components retain its
        // low part instead of introducing a new single-BF16 materialization boundary.
        low = bf16_pair(a - ah, b - bh);
    }
}

template <>
__device__ float value(const __nv_bfloat16* x, int index) { return __bfloat162float(x[index]); }

template <typename Source, int K>
__global__ void quantize_groups(const Source* x, int columns, signed char* codes, float* scales) {
    const int lane = threadIdx.x & 31;
    const int group = int(blockIdx.x) * kWarps + int(threadIdx.x) / 32;
    if (group >= columns * (K / 32)) { return; }
    const float v = value(x, group * 32 + lane);
    float maximum = fabsf(v);
#pragma unroll
    for (int shift = 16; shift; shift >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, shift));
    }
    const float scale = maximum / 127.0f;
    codes[group * 32 + lane] = static_cast<signed char>(
        scale == 0.0f ? 0 : max(-127, min(127, __float2int_rn(v / scale))));
    if (lane == 0) { scales[group] = scale; }
}

// The E4M3 activation counterpart of quantize_groups: one E4M3 code per value with one FP32 scale
// per 32-value group (the group's amax over E4M3's largest finite value, 448). The scales feed the
// grouped_e4m3 MMA's FP32 epilogue scaling exactly as the integer path's scales feed grouped_mma.
// sm_89 and 120a images run it: the E4M3 MMA traps on every other one, and the host dispatch keeps
// the FP8 bank off those cards.
template <typename Source, int K>
__global__ void quantize_groups_e4m3(const Source* x, int columns, unsigned char* codes,
                                     float* scales) {
    const int lane = threadIdx.x & 31;
    const int group = int(blockIdx.x) * kWarps + int(threadIdx.x) / 32;
    if (group >= columns * (K / 32)) { return; }
    const float v = value(x, group * 32 + lane);
    float maximum = fabsf(v);
#pragma unroll
    for (int shift = 16; shift; shift >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, shift));
    }
    const float scale = maximum / 448.0f;
    const float inverse = scale == 0.0f ? 0.0f : 1.0f / scale;
    codes[group * 32 + lane] = __nv_cvt_float_to_fp8(v * inverse, __NV_SATFINITE, __NV_E4M3);
    if (lane == 0) { scales[group] = scale; }
}

template <QType Format, int K, bool A8, typename Source>
__device__ float dot(const Weight& w, int row, const Source* x, const signed char* q,
                     const float* x_scales, int lane) {
    float sum = 0;
    for (int column = lane * 4; column < K; column += 128) {
        if constexpr (Format == QType::BF16) {
            const auto* weights = static_cast<const __nv_bfloat16*>(w.qdata) + std::int64_t(row) * K;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sum = fmaf(__bfloat162float(weights[column + i]), value(x, column + i), sum);
            }
        } else if constexpr (Format == QType::FP8_E4M3FN_ROW_BF16) {
            // Row-scaled E4M3: one code per weight, one BF16 scale per row. The scalar route -- a
            // call narrower than the tensor-core threshold -- dequantizes the codes against the
            // stored row scales and multiplies the unquantized activation, exactly as the BF16 case
            // above multiplies BF16 weights. packed_four reads the row-split integer layouts and
            // never runs for this format. An FP8 bank's integer_a8 is false on both routes (the A8
            // route quantizes the activation to E4M3 for the tensor-core kernel; the a16 fallback
            // keeps the BF16/FP32 activations), so q and x_scales stay unread here.
            const auto* codes = static_cast<const unsigned char*>(w.qdata) + std::int64_t(row) * K;
            const float weight_scale =
                __bfloat162float(static_cast<const __nv_bfloat16*>(w.scales)[row]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                __nv_fp8_e4m3 code;
                code.__x = codes[column + i];
                sum = fmaf(float(code) * weight_scale, value(x, column + i), sum);
            }
        } else {
            float weight_scale;
            const int words = packed_four<Format, K>(w, row, column, weight_scale);
            if constexpr (A8) {
                const int input = *reinterpret_cast<const int*>(q + column);
                sum = fmaf(float(__dp4a(words, input, 0)),
                           weight_scale * x_scales[column / 32], sum);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int code = static_cast<signed char>((unsigned(words) >> (i * 8)) & 255);
                    sum = fmaf(float(code) * weight_scale, value(x, column + i), sum);
                }
            }
        }
    }
    return warp_sum(sum);
}

void validate(const NativeExpertTable& bank) {
    require(bank.experts && supported(bank.format), "unsupported or empty native expert bank");
    require(!bank.integer_a8 || bank.format != QType::BF16, "BF16 experts require A16 compute");
    require(!bank.e4m3_a16 || bank.format == QType::FP8_E4M3FN_ROW_BF16,
            "e4m3_a16 applies only to row-scaled E4M3 experts");
}


// Qwen3.8-Flash-Next: hidden 2560, experts 640 wide, ten a token.
namespace flash_next {
constexpr int kHidden = 2560, kWidth = 640, kTop = 10, kSlots = kTop + 1;
#include "ops/moe_experts/moe_experts_native_geometry.cuh"
} // namespace flash_next

// Qwen4-35B-A3B: hidden 2048, experts 512 wide, eight a token.
namespace moe_a3b {
constexpr int kHidden = 2048, kWidth = 512, kTop = 8, kSlots = kTop + 1;
#include "ops/moe_experts/moe_experts_native_geometry.cuh"
} // namespace moe_a3b

} // namespace

namespace {
std::size_t q8_scale_offset(std::int32_t rows, std::int32_t cols) {
    const std::size_t base = std::size_t(rows) * std::size_t(cols);
    return (base + 255) / 256 * 256;
}

// The int8 fallback's re-quantization: one thread per (row, group) widens the group's 32 E4M3 codes
// (exactly, through the A16 codec's pair converter), scales them by the row's BF16 scale, and
// re-quantizes symmetrically around zero with one FP16 scale for the group -- the RowSplit Q8
// layout the native kernel's Q8 route reads (record = row*groups+group, lane within the record).
__global__ void dequant_e4m3_row_to_q8_kernel(std::int32_t rows, std::int32_t groups,
                                              const std::uint8_t* codes,
                                              const __nv_bfloat16* row_scales,
                                              std::uint8_t* out_codes, __half* out_scales) {
    const int idx = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * groups) { return; }
    const int row = idx / groups, group = idx % groups;
    const float row_scale = __bfloat162float(row_scales[row]);
    const std::uint8_t* src = codes + std::int64_t(row) * (groups * 32) + group * 32;
    float values[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        detail::Fp8A16PairBits w;
        // Widen the E4M3 code exactly (pair converter, low half) and apply the row scale.
        w.bits = detail::fp8_e4m3x2_to_bf16x2_bits(static_cast<unsigned>(src[i]) |
                                                   (static_cast<unsigned>(src[i]) << 8));
        const float v = __bfloat162float(w.pair.x) * row_scale;
        values[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const __half scale = __float2half(amax > 0.0f ? amax / 127.0f : 1.0f);
    const float sf = __half2float(scale);
    out_scales[std::int64_t(row) * groups + group] = scale;
    std::uint8_t* dst = out_codes + (std::int64_t(row) * groups + group) * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        int q = __float2int_rn(values[i] / sf);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        dst[i] = static_cast<std::uint8_t>(static_cast<signed char>(q));
    }
}
} // namespace

void dequant_e4m3_row_to_q8(const void* codes, const void* scales, std::int32_t rows,
                            std::int32_t cols, void* out, cudaStream_t stream) {
    require(rows > 0 && cols > 0 && cols % 32 == 0,
            "dequant_e4m3_row_to_q8: rows and cols must be positive and cols a multiple of 32");
    const int groups = cols / 32;
    const std::size_t scale_off = q8_scale_offset(rows, cols);
    auto* out_codes = static_cast<std::uint8_t*>(out);
    auto* out_scales = reinterpret_cast<__half*>(static_cast<std::uint8_t*>(out) + scale_off);
    const int total = rows * groups;
    dequant_e4m3_row_to_q8_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        rows, groups, static_cast<const std::uint8_t*>(codes),
        static_cast<const __nv_bfloat16*>(scales), out_codes, out_scales);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t q8_row_split_parent_bytes(std::int32_t rows, std::int32_t cols) {
    const int groups = cols / 32;
    return q8_scale_offset(rows, cols) + std::size_t(rows) * std::size_t(groups) * 2;
}

Weight prepare_native_expert(const WeightInput& input, int rows, int columns, bool integer_a8) {
    const auto role = [&](int width, int hidden) {
        return (rows == width && columns == hidden) || (rows == hidden && columns == width);
    };
    require(role(640, 2560) || role(512, 2048),
            "expert role must be [640,2560], [2560,640], [512,2048] or [2048,512]");
    require(valid_linear_policy(input.policy) && !input.hadamard_signs.data &&
                !input.input_columns.data, "native expert requires a valid, unrotated input use");
    require(input.weight.shape == std::vector<std::uint64_t>{std::uint64_t(rows), std::uint64_t(columns)},
            "expert projection shape differs from its registered role");
    const Weight w = native_weight(input.weight, 0.0F, /*expert_bank=*/true);
    require(supported(w.qtype), "native experts require BF16, Q2/Q4/Q5/Q6/Q8 or FP8 E4M3 row");
    if (w.qtype == QType::BF16) {
        require(w.layout == QuantLayout::Contiguous && !integer_a8,
                "BF16 expert requires contiguous A16 operands");
    } else if (w.qtype == QType::FP8_E4M3FN_ROW_BF16) {
        // Row-scaled E4M3: one BF16 scale per output row; the binding may be a row-range slice of
        // the fused expert parent (an expert bank), whose codes and per-row scales address that
        // range exactly. The E4M3 activation policy (AllowA8) is what admits the tensor-core route;
        // the operand carries no A8 flag of its own (run() reads the format).
        require(w.layout == QuantLayout::RowScale && w.padded_shape[1] == columns && w.scales,
                "FP8 expert requires row-scaled E4M3 planes");
    } else {
        require(is_row_split(w.layout) && w.padded_shape[1] == columns && w.scales &&
                    ((w.qtype != QType::Q5_G64_FP16 && w.qtype != QType::Q6_G64_FP16) || w.qhigh),
                "native expert requires complete row-split planes");
    }
    require(!integer_a8 || input.policy != LinearPolicy::A16Only,
            "integer A8 expert arithmetic exceeds the source activation permission");
    require(w.qtype != QType::FP8_E4M3FN_ROW_BF16 || input.policy == LinearPolicy::AllowA8,
            "FP8 E4M3 expert requires the AllowA8 activation policy");
    return w;
}

// Flash-Next's geometry bounds the other's in every allocation.
std::size_t moe_experts_native_workspace_bytes(int tokens) {
    return flash_next::workspace_bytes(tokens);
}

void moe_experts_native(const Tensor& m, const Tensor& ids, const Tensor& weights,
                        const Tensor* shared, const NativeMoeWeights& banks,
                        const Tensor* parts, WorkspaceArena& workspace, Tensor& y, cudaStream_t stream) {
    if (m.ne[0] == flash_next::kHidden) {
        return flash_next::run(m, ids, weights, shared, banks, parts, workspace, y, stream);
    }
    if (m.ne[0] == moe_a3b::kHidden) {
        return moe_a3b::run(m, ids, weights, shared, banks, parts, workspace, y, stream);
    }
    require(false, "m must be BF16 [2560 or 2048, tokens]");
}

} // namespace ninfer::ops
