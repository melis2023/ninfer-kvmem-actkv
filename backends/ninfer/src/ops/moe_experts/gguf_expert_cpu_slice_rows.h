#pragma once

#include "ops/moe_experts/gguf_expert_cpu.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace ninfer::ops::gguf_cpu_detail {

// Both paths split the integer dot at 16 values. Share every floating-point operation,
// including explicit fused steps on machines without hardware FMA.
template<class Dots>
void slice_rows(const GgufCpuMatrix& w, const GgufCpuActivation& x, int row_begin, int row_end,
                float* y, std::size_t y_stride, Dots dots) {
    const int tokens = x.tokens();
    const int slices = w.k / 32;
    const CodeOrder order = code_order(w.format);
    const int repeat      = code_order_values(order);
    const bool two   = w.format == QType::GGUF_IQ2_S || w.format == QType::GGUF_IQ2_XS ||
                     w.format == QType::GGUF_IQ1_M;
    const bool delta = w.format == QType::GGUF_IQ1_S;
    const bool six   = w.format == QType::GGUF_Q6_K || w.format == QType::GGUF_Q3_K ||
                     w.format == QType::GGUF_NVFP4;
    const bool min   = w.format == QType::GGUF_Q4_K || w.format == QType::GGUF_Q5_K ||
                     w.format == QType::GGUF_Q4_1 || w.format == QType::GGUF_Q5_1;
    const bool mins  = w.format == QType::GGUF_Q2_K;
    std::vector<float> lanes(std::size_t(tokens) * 32);
    GgufCpuSlice slice;
    for (int row = row_begin; row < row_end; ++row) {
        const std::uint8_t* r = w.data + std::size_t(row) * w.row_bytes;
        std::fill(lanes.begin(), lanes.end(), 0.0F);
        for (int s = 0; s < slices; ++s) {
            decode_slice(w.format, r, s, slice);
            for (int t = 0; t < tokens; ++t) {
                // The codes of the format's order (code_position), from its repeat that holds the slice.
                const std::int8_t* a = x.codes(t) + 32 * s / repeat * repeat;
                const auto dot = dots(slice.weights, a, order, s);
                const float scale = x.scales(t)[s];
                float product     = 0;
                if (two) {
                    product = scale * std::fma(slice.factor[0], float(dot[0]), slice.factor[1] * float(dot[1]));
                } else if (delta) {
                    product = slice.factor[0] * std::fma(scale, float(dot[0] + dot[1]),
                                                         slice.factor[1] * x.value_sums(t)[s]);
                } else if (six) {
                    const float low  = slice.factor[0] * float(dot[0]);
                    const float high = slice.factor[1] * float(dot[1]);
                    product          = scale * (low + high);
                } else if (mins) {
                    const std::int32_t first = x.first_sums(t)[s], second = x.sums(t)[s] - first;
                    float v = slice.factor[1] * float(dot[1]);
                    v       = std::fma(slice.factor[0], float(dot[0]), v);
                    v       = std::fma(-slice.factor[2], float(first), v);
                    v       = std::fma(-slice.factor[3], float(second), v);
                    product = scale * v;
                } else {
                    product = slice.factor[0] * scale * float(dot[0] + dot[1]);
                    if (min) {
                        const float offset = slice.factor[1] * x.value_sums(t)[s];
                        product            = product - offset;
                    }
                }
                lanes[std::size_t(t) * 32 + s % 32] += product;
            }
        }
        for (int t = 0; t < tokens; ++t) {
            y[std::size_t(t) * y_stride + row] = butterfly(lanes.data() + std::size_t(t) * 32);
        }
    }
}

} // namespace ninfer::ops::gguf_cpu_detail
