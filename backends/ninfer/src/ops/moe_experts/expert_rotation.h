#pragma once

// The input rotation of routed experts (GgufMoeWeights::input_signs, middle_signs): each block of B
// consecutive values v of a column, 128 (Agention's trellis experts) or 512 (TernaryNet's ternary
// ones), becomes H (signs * v) / sqrt(B), H the B-point Walsh-Hadamard matrix in Sylvester's order.
// In FP32: the stages of sums and differences at distances 1, 2, 4, ... B / 2, then one
// multiplication by the FP32 factor and the rounding to BF16; the CPU's gguf_cpu_rotate_bf16
// computes the same bits.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// 1 / sqrt(Block).
template <int Block>
inline constexpr float kRotationFactor = 0.0F;
template <>
inline constexpr float kRotationFactor<128> = 0.08838834764831845F;
template <>
inline constexpr float kRotationFactor<512> = 0.044194173824159224F;

// out[c] = the rotation of column in[c], BF16 [columns][k], k whole blocks; `out` may be `in`.
void rotate_columns(const __nv_bfloat16* in, const float* signs, int block, int k,
                    std::int64_t columns, __nv_bfloat16* out, cudaStream_t stream);

// The same into `out`, whose q8_1 the decode form's down kernels read (MoeDecodeUpArgs::middle_qs,
// not transposed): codes [columns][k], then (d, sum) and the codes' sum per 32 values.
struct RotatedQ8 {
    std::int8_t* qs = nullptr;
    half2* ds       = nullptr;
    int* qsum       = nullptr;
};

void rotate_quantize_columns(const __nv_bfloat16* in, const float* signs, int block, int k,
                             std::int64_t columns, __nv_bfloat16* out, const RotatedQ8& q8,
                             cudaStream_t stream);

} // namespace ninfer::ops::detail
