#pragma once

// Host-resident GGUF routed experts computed on the CPU, from the same stored blocks the GPU reads:
// Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ1_S, IQ1_M,
// IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, NVFP4, Agention's trellis types and TernaryNet's
// T3_2 and P5_1 (each expert in its own of the two). The Program splits a layer's missing experts
// between copies to the GPU and these products; it owns the threads, the activations and the
// weighted merge.
//
// Arithmetic: the GPU's decode products (ggml_bridge_vec.cuh), bit for bit. The activation is
// quantized as ggml's q8_1, the GPU's way: per 32 values d = amax / 127, codes round(v / d) (halves
// away from zero) and the scale used is d rounded to binary16. A row's 32-value slice s gives the
// exact integer dot of its stored codes with the activation's, and its product is
// (factor * scale) * dot, each step rounded, where the factor is the block's binary16 multiplier
// times the slice's integer scale and an i-quant's constant (exact); IQ2_S's, IQ2_XS's and IQ1_M's
// are scale * fma(factor0, dot0, factor1 * dot1) over their two halves (IQ1_M's weights eight times
// its values, whose eighth its factors carry), Q3_K's, Q6_K's and NVFP4's
// scale * (factor0 * dot0 + factor1 * dot1) (NVFP4's factors its UE4M3 scales, halved), Q2_K's
// scale * v with v = fma(factor0, dot0, factor1 * dot1) less factor2 times the first half's
// activation codes' sum, then less factor3 times the second's, each a fused step (factors 2 and 3
// the halves' minimums),
// Q4_K's and Q5_K's (factor * scale) * dot less minimum * sum, and IQ1_S's
// factor0 * fma(scale, dot, factor1 * sum) over its codes 0..2 (factor1 its delta less one), the
// sum being the slice's activation values added as a warp adds them and rounded to binary16
// (q8_1's s). The products of slices s, s + 32,
// ... are added in turn to the partial sum of lane s mod 32, and the 32 partial sums meet as in a
// warp's butterfly (lane l with l + 16, then + 8, + 4, + 2, + 1). The middle
// silu(gate . x) * (up . x) (or gelu_tanh) uses ops/common/silu.h and is rounded to BF16 before it
// is quantized for the down product, as the GPU stores it. These translation units build without
// floating-point contraction, so no step fuses unless written as a fused multiply-add.

#include "core/qtype.h"
#include "core/weight.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::ops {

// AVX2 (with FMA and F16C) takes its integer dots by vpmaddubsw and vpmaddwd; AvxVnni runs the same
// code with one vpdpbusd per dot instead. Avx512Vnni has rows of its own on 512-bit vectors for the
// K-quants, the i-quants, Q4_0, Q4_1 and IQ4_NL (AVX512BW, AVX512DQ, AVX512VL and AVX512-VNNI) and
// AvxVnni's code for the other formats. Both take the middles of AVX2, and AVX2's rows for the
// formats whose own rows measured no faster (gguf_cpu_rows_backend). Automatic takes the first of
// Avx512Vnni, AvxVnni, Avx2, Avx and Scalar that the CPU (and this build) has; all give the same
// bits.
enum class GgufCpuBackend { Automatic, Scalar, Avx, Avx2, AvxVnni, Avx512Vnni };
[[nodiscard]] bool gguf_cpu_backend_available(GgufCpuBackend backend) noexcept;
[[nodiscard]] const char* gguf_cpu_backend_name(GgufCpuBackend backend) noexcept;
[[nodiscard]] GgufCpuBackend gguf_cpu_backend_selected(GgufCpuBackend requested) noexcept;
// Whether `backend`, once selected, runs the AVX2 code (AVX2 or one of its VNNI dots).
[[nodiscard]] bool gguf_cpu_backend_avx2(GgufCpuBackend backend) noexcept;
// The rows gguf_cpu_rows runs for `format` with `backend` selected: AVX2's in place of a VNNI
// backend's for the formats whose VNNI rows measured no faster (gguf_expert_cpu.cpp).
[[nodiscard]] GgufCpuBackend gguf_cpu_rows_backend(QType format, GgufCpuBackend backend) noexcept;
// Whether `format` has a CPU product here.
[[nodiscard]] bool gguf_cpu_supported(QType format) noexcept;

// One stored projection: `rows` rows of `k` values, each row `row_bytes` of GGUF blocks.
struct GgufCpuMatrix {
    QType format             = QType::GGUF_Q2_0;
    const std::uint8_t* data = nullptr;
    std::int64_t row_bytes   = 0;
    int rows                 = 0;
    int k                    = 0;
};

// Activations of up to `tokens` columns of `k` values (a multiple of 32), quantized as q8_1 and
// laid out for one block format.
class GgufCpuActivation {
public:
    GgufCpuActivation() = default;
    GgufCpuActivation(int token_capacity, int k);
    // Keeps this activation where it holds `tokens` columns of k values, else replaces it with one
    // of the next power of two of them, at least 8: the jobs of a wide call hold their own columns.
    void fit(int tokens, int k);
    // Quantizes `tokens` BF16 columns of k values (column-major, `stride` apart) for `format`.
    void prepare_bf16(QType format, const std::uint16_t* values, std::size_t stride, int tokens);
    // The same in pieces, which threads may fill at once: reset() sets the format and the token
    // count, then quantize_bf16() fills the 32-value groups [group_begin, group_end) of one
    // token from its BF16 column.
    void reset(QType format, int tokens);
    void quantize_bf16(int token, const std::uint16_t* column, int group_begin, int group_end);
    // Token `token` (after reset()) as token `from_token` of `from`, an activation of the same
    // format and k.
    void copy_token(int token, const GgufCpuActivation& from, int from_token);
    // The GPU's quantized columns `columns` of a planar vector activation (gguf vector_activation:
    // int8 codes [column][k], then a binary16 (d, s) pair [column][k / 32] at `ds`) for `format`.
    void load_q8_1(QType format, const std::int8_t* codes, const std::uint16_t* ds,
                   std::span<const int> columns);
    [[nodiscard]] int tokens() const noexcept { return tokens_; }
    [[nodiscard]] int capacity() const noexcept { return capacity_; }
    [[nodiscard]] int k() const noexcept { return k_; }
    [[nodiscard]] QType format() const noexcept { return format_; }
    [[nodiscard]] const std::int8_t* codes(int token) const noexcept {
        return codes_.data() + std::size_t(token) * stride_;
    }
    // One scale per 32 values: q8_1's d, rounded to binary16.
    [[nodiscard]] const float* scales(int token) const noexcept {
        return scales_.data() + std::size_t(token) * groups_;
    }
    // Per 32 values, the sum of their codes (Q2_0's offset term, Q2_K's minimum terms).
    [[nodiscard]] const std::int32_t* sums(int token) const noexcept {
        return sums_.data() + std::size_t(token) * groups_;
    }
    // Per 32 values, the sum of the first 16 values' codes (Q2_K's first half).
    [[nodiscard]] const std::int32_t* first_sums(int token) const noexcept {
        return first_sums_.data() + std::size_t(token) * groups_;
    }
    // Per 32 values, q8_1's s: their sum as a warp adds them, rounded to binary16 (the K-quants'
    // minimum term).
    [[nodiscard]] const float* value_sums(int token) const noexcept {
        return value_sums_.data() + std::size_t(token) * groups_;
    }

    [[nodiscard]] int groups() const noexcept { return groups_; }

private:
    void quantize_group(int token, int group, const float* values);
    int capacity_ = 0, k_ = 0, groups_ = 0, tokens_ = 0;
    int stride_   = 0; // the codes of a token: k in whole repeats of any order
    QType format_ = QType::GGUF_Q2_0;
    std::vector<std::int8_t> codes_;
    std::vector<float> scales_, value_sums_;
    std::vector<std::int32_t> sums_, first_sums_;
};

// y[t * y_stride + r] = row r . x[t] for rows [row_begin, row_end) and every prepared token.
void gguf_cpu_rows(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
                   float* y, std::size_t y_stride, GgufCpuBackend backend);
// out[i] = BF16(silu(gate[i]) * up[i]) for i < count, as the GPU's up kernels store the middle.
void gguf_cpu_swiglu_bf16(const float* gate, const float* up, std::size_t count, std::uint16_t* out,
                          GgufCpuBackend backend);
// values = the rotation of k BF16 values, whole blocks of 128 or 512, as the GPU computes it
// (ops/moe_experts/expert_rotation.h): the middle of GgufMoeWeights::middle_signs' experts.
void gguf_cpu_rotate_bf16(std::uint16_t* values, const float* signs, int k, int block = 128);
// out[i] = BF16(gelu_tanh(gate[i]) * up[i]), Gemma 4's middle.
void gguf_cpu_geglu_bf16(const float* gate, const float* up, std::size_t count, std::uint16_t* out,
                         GgufCpuBackend backend);
// out[i] = BF16(silu(min(g, limit)) * min(max(u, -limit), limit)) with g = gate[i] * scale and
// u = up[i] * scale, the input's guard factor `scale` taken back. With `bf16_inputs` g and u are
// rounded to BF16 first (DeepSeek-V4.1's middle); without, they stay FP32 (Hy4-Flash's).
void gguf_cpu_clamped_swiglu_bf16(const float* gate, const float* up, std::size_t count, float scale,
                                  float limit, bool bf16_inputs, std::uint16_t* out,
                                  GgufCpuBackend backend);

namespace gguf_cpu_detail {
using Rows = void (*)(const GgufCpuMatrix&, const GgufCpuActivation&, int, int, float*,
                      std::size_t);
void rows_scalar(const GgufCpuMatrix&, const GgufCpuActivation&, int, int, float*, std::size_t);
void swiglu_scalar(const float*, const float*, std::size_t, std::uint16_t*);
void geglu_scalar(const float*, const float*, std::size_t, std::uint16_t*);
void clamped_swiglu_scalar(const float*, const float*, std::size_t, float, float, bool, std::uint16_t*);
#if defined(NINFER_CPU_EXPERT_X86)
void rows_avx(const GgufCpuMatrix&, const GgufCpuActivation&, int, int, float*, std::size_t);
void rows_avx2(const GgufCpuMatrix&, const GgufCpuActivation&, int, int, float*, std::size_t);
#    if defined(NINFER_GGUF_CPU_AVX_VNNI_BUILT)
void rows_avx_vnni(const GgufCpuMatrix&, const GgufCpuActivation&, int, int, float*, std::size_t);
#    endif
void rows_avx512_vnni(const GgufCpuMatrix&, const GgufCpuActivation&, int, int, float*, std::size_t);
void swiglu_avx2(const float*, const float*, std::size_t, std::uint16_t*);
void geglu_avx2(const float*, const float*, std::size_t, std::uint16_t*);
void clamped_swiglu_avx2(const float*, const float*, std::size_t, float, float, bool, std::uint16_t*);
#endif
// Q2_0 activations are stored in the lane order of the vector decoders: within each 64-value
// block, position L * 16 + i holds value 4 * i + L, so a lane's first 8 positions belong to the
// block's first 32-value slice and its last 8 to the second.
inline int q2_lane_position(int j) noexcept { return (j % 4) * 16 + j / 4; }
// The order of an activation's codes: that of its values; Q2_0's lanes; or, for T3_2 and P5_1, the
// dwords of eight 32-value slices side by side: value 4 i + n of slice s stands at 32 i + 4 s + n of
// its 256 values.
enum class CodeOrder { Values, Q2Lanes, SliceDwords };
inline CodeOrder code_order(QType format) noexcept {
    return format == QType::GGUF_Q2_0 ? CodeOrder::Q2Lanes
           : format == QType::GGUF_T3_2 || format == QType::GGUF_P5_1 ? CodeOrder::SliceDwords
                                                                      : CodeOrder::Values;
}
// The values that one repeat of an order covers. k holds whole ones of Q2_0's; the slices past k in
// the last repeat of SliceDwords have zero codes.
inline int code_order_values(CodeOrder order) noexcept {
    return order == CodeOrder::Q2Lanes ? 64 : order == CodeOrder::SliceDwords ? 256 : 32;
}
// Where the code of value j stands.
inline int code_position(CodeOrder order, int j) noexcept {
    switch (order) {
    case CodeOrder::Q2Lanes: return j / 64 * 64 + q2_lane_position(j % 64);
    case CodeOrder::SliceDwords: return j / 256 * 256 + 32 * (j % 32 / 4) + 4 * (j / 32 % 8) + j % 4;
    default: return j;
    }
}
float half_to_float(std::uint16_t bits) noexcept;
// Half the value of an NVFP4 scale byte (UE4M3, bit 7 ignored, 0x7F zero), as ggml-quants.c
// decodes it.
float ue4m3_half(std::uint8_t x) noexcept;
// The binary16 value nearest `value` (ties to even), as a float.
float round_to_half(float value) noexcept;
// The BF16 value nearest `value` (ties to even), as its word.
std::uint16_t float_to_bf16(float value) noexcept;

// One 32-value slice of a stored row as the GPU's decoder forms it: signed weights and the slice
// factors, each exact. factor[1] is IQ2_S's, IQ2_XS's, IQ1_M's, Q2_K's, Q3_K's, Q6_K's and NVFP4's
// for the second 16 values (the others use factor[0] for all 32), Q4_K's and Q5_K's minimum, or
// IQ1_S's delta less one; factor[2] and factor[3] are Q2_K's minimums of its two halves.
struct GgufCpuSlice {
    std::int8_t weights[32];
    float factor[4];
};
// Slice `slice` of the row at `row` (Q2_0 weights are its codes less one).
void decode_slice(QType format, const std::uint8_t* row, int slice, GgufCpuSlice& out) noexcept;
// The 32 lanes' partial sums of a row's slice products, as a warp's butterfly adds them.
float butterfly(float* lanes) noexcept;
} // namespace gguf_cpu_detail

} // namespace ninfer::ops
