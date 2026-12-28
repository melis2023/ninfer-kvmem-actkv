#include "artifact/formats.h"

#include "artifact/schema.h"
#include "core/qtype.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>

namespace ninfer::artifact {
namespace {

constexpr std::array kFormats = {
    std::pair{QType::BF16, std::string_view{"bf16"}},
    std::pair{QType::FP32, std::string_view{"fp32"}},
    std::pair{QType::INT32, std::string_view{"int32"}},
    std::pair{QType::Q2_G64_FP16, std::string_view{"q2_g64_fp16"}},
    std::pair{QType::Q4_G64_FP16, std::string_view{"q4_g64_fp16"}},
    std::pair{QType::Q5_G64_FP16, std::string_view{"q5_g64_fp16"}},
    std::pair{QType::Q6_G64_FP16, std::string_view{"q6_g64_fp16"}},
    std::pair{QType::Q8_G32_FP16, std::string_view{"q8_g32_fp16"}},
    std::pair{QType::T2_G128_FP16, std::string_view{"t2_g128_fp16"}},
    std::pair{QType::T5_G128_FP16, std::string_view{"t5_g128_fp16"}},
    std::pair{QType::NVFP4, std::string_view{"nvfp4"}},
    std::pair{QType::FP8_E4M3FN_ROW_BF16, std::string_view{"fp8_e4m3fn_row_bf16"}},
    std::pair{QType::FP8_E4M3FN_ROW_FP16, std::string_view{"fp8_e4m3fn_row_fp16"}},
    std::pair{QType::GGUF_Q8_0, std::string_view{"gguf_q8_0"}},
    std::pair{QType::GGUF_Q2_K, std::string_view{"gguf_q2_k"}},
    std::pair{QType::GGUF_Q3_K, std::string_view{"gguf_q3_k"}},
    std::pair{QType::GGUF_Q4_K, std::string_view{"gguf_q4_k"}},
    std::pair{QType::GGUF_Q5_K, std::string_view{"gguf_q5_k"}},
    std::pair{QType::GGUF_Q6_K, std::string_view{"gguf_q6_k"}},
    std::pair{QType::GGUF_IQ2_XXS, std::string_view{"gguf_iq2_xxs"}},
    std::pair{QType::GGUF_IQ2_XS, std::string_view{"gguf_iq2_xs"}},
    std::pair{QType::GGUF_IQ2_S, std::string_view{"gguf_iq2_s"}},
    std::pair{QType::GGUF_IQ3_XXS, std::string_view{"gguf_iq3_xxs"}},
    std::pair{QType::GGUF_IQ3_S, std::string_view{"gguf_iq3_s"}},
    std::pair{QType::GGUF_IQ1_S, std::string_view{"gguf_iq1_s"}},
    std::pair{QType::GGUF_IQ1_M, std::string_view{"gguf_iq1_m"}},
    std::pair{QType::GGUF_IQ4_NL, std::string_view{"gguf_iq4_nl"}},
    std::pair{QType::GGUF_IQ4_XS, std::string_view{"gguf_iq4_xs"}},
    std::pair{QType::GGUF_Q4_0, std::string_view{"gguf_q4_0"}},
    std::pair{QType::GGUF_Q5_0, std::string_view{"gguf_q5_0"}},
    std::pair{QType::GGUF_Q2_0, std::string_view{"gguf_q2_0"}},
    std::pair{QType::GGUF_MXFP4, std::string_view{"gguf_mxfp4"}},
    std::pair{QType::GGUF_NVFP4, std::string_view{"gguf_nvfp4"}},
    std::pair{QType::GGUF_PTQ1_0, std::string_view{"gguf_ptq1_0"}},
    std::pair{QType::GGUF_Q1_0, std::string_view{"gguf_q1_0"}},
    std::pair{QType::GGUF_Q4_1, std::string_view{"gguf_q4_1"}},
    std::pair{QType::GGUF_Q5_1, std::string_view{"gguf_q5_1"}},
    std::pair{QType::FP16, std::string_view{"fp16"}},
    std::pair{QType::UINT16, std::string_view{"uint16"}},
    std::pair{QType::MXFP8, std::string_view{"mxfp8"}},
    std::pair{QType::BF16_C12_G256, std::string_view{"bf16_c12_g256"}},
    std::pair{QType::FRACTIONAL_Q4_G256_MMA, std::string_view{"fractional_q4_g256_mma"}},
    std::pair{QType::FRACTIONAL_Q4_G256, std::string_view{"fractional_q4_g256"}},
    std::pair{QType::BF16_C12_G320, std::string_view{"bf16_c12_g320"}},
    std::pair{QType::INT8, std::string_view{"int8"}},
};
constexpr std::array kLayouts = {
    std::pair{QuantLayout::Contiguous, std::string_view{"contiguous_le_v1"}},
    std::pair{QuantLayout::RowSplit, std::string_view{"row_split_k128_v1"}},
    std::pair{QuantLayout::RowScale, std::string_view{"row_scale_v1"}},
    std::pair{QuantLayout::RowInterleaved, std::string_view{"row_interleaved_v1"}},
    std::pair{QuantLayout::BlockScaleK16M128x4, std::string_view{"block_scale_k16_m128x4_v1"}},
    std::pair{QuantLayout::GgufBlocks, std::string_view{"gguf_blocks_v1"}},
    std::pair{QuantLayout::RowBlocks, std::string_view{"row_blocks_v1"}},
    std::pair{QuantLayout::TrellisTiles, std::string_view{"trellis_tiles_m16_v1"}},
};

// Layouts a device may hold but an artifact may never declare. They are produced by a load-time
// permute, so `parse_layout` deliberately does not see them: a `.ninfer` claiming one would be
// describing bytes the writer could not have produced.
constexpr std::array kDeviceLayouts = {
    std::pair{QuantLayout::RowSplitPanel, std::string_view{"row_split_panel4_v1"}},
};

// The STQ formats by rate: the width in bits, "_" for the point, between "stq" and "_row_bf16".
const auto& stq_names() {
    static const auto names = [] {
        std::array<std::string, (kStqMaxRate - kStqMinRate) / 2 + 1> out;
        for (std::size_t i = 0; i < out.size(); ++i) {
            const int rate       = kStqMinRate + 2 * int(i);
            std::string fraction = std::to_string(rate % 16 * 10000 / 16);
            fraction.insert(0, 4 - fraction.size(), '0');
            fraction.erase(fraction.find_last_not_of('0') + 1);
            out[i] = "stq" + std::to_string(rate / 16) + (fraction.empty() ? "" : "_" + fraction) +
                     "_row_bf16";
        }
        return out;
    }();
    return names;
}

} // namespace

QType parse_format(std::string_view name) {
    for (const auto& [format, spelling] : kFormats) {
        if (spelling == name) { return format; }
    }
    const auto& stq = stq_names();
    if (const auto found = std::ranges::find(stq, name); found != stq.end()) {
        return stq_format(kStqMinRate + 2 * int(found - stq.begin()));
    }
    throw ArtifactError("unknown tensor format: " + std::string(name));
}

QuantLayout parse_layout(std::string_view name) {
    for (const auto& [layout, spelling] : kLayouts) {
        if (spelling == name) { return layout; }
    }
    throw ArtifactError("unknown tensor layout: " + std::string(name));
}

std::string_view format_name(QType format) noexcept {
    for (const auto& [value, spelling] : kFormats) {
        if (value == format) { return spelling; }
    }
    if (const int rate = stq_rate(format)) {
        return stq_names()[std::size_t(rate - kStqMinRate) / 2];
    }
    return {};
}

std::string_view layout_name(QuantLayout layout) noexcept {
    for (const auto& [value, spelling] : kLayouts) {
        if (value == layout) { return spelling; }
    }
    for (const auto& [value, spelling] : kDeviceLayouts) {
        if (value == layout) { return spelling; }
    }
    return {};
}

} // namespace ninfer::artifact
