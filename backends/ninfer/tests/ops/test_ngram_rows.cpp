// ngram_embed_rows against independently decoded rows of Qwen3.8-Flash-Next's 160 values and
// Qwen4-35B-A3B's 128: every FP8 E4M3 code (NaN excluded) under FP16 scales across the exponent
// range, every IQ4_NL code under random FP16 scales, Q8_0 rows exactly and BF16 rows bit-exactly
// (FP8 and BF16 also of 256 and 96 values and into FP32);
// Q4_0, Q4_1, Q5_1 and Q1_0 rows, also of the Engram tables' 256 values and into FP32; and the
// refusal of a row width off whole blocks or past 256.
#include "core/device_launch.h"
#include "ninfer/ops/ngram_rows.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

int kWidth = 160; // the row width of the suite running

double decode_e4m3(std::uint8_t code) {
    const int sign     = code >> 7;
    const int exponent = (code >> 3) & 0xf;
    const int mantissa = code & 0x7;
    const double magnitude = exponent == 0 ? std::ldexp(mantissa / 8.0, -6)
                                           : std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
    return sign ? -magnitude : magnitude;
}

double decode_fp16(std::uint16_t bits) {
    const int sign     = bits >> 15;
    const int exponent = (bits >> 10) & 0x1f;
    const int mantissa = bits & 0x3ff;
    const double magnitude = exponent == 0 ? std::ldexp(mantissa / 1024.0, -14)
                                           : std::ldexp(1.0 + mantissa / 1024.0, exponent - 15);
    return sign ? -magnitude : magnitude;
}

int run_fp8(int heads, int tokens, bool fp32, std::uint32_t seed) {
    const int rows = heads * tokens;
    const int row_bytes = static_cast<int>(ops::ngram_row_bytes(QType::FP8_E4M3FN_ROW_FP16, kWidth));
    std::vector<std::uint8_t> staged(static_cast<std::size_t>(rows) * row_bytes);
    std::vector<double> expected(static_cast<std::size_t>(rows) * kWidth);
    std::mt19937 random(seed);
    for (int r = 0; r < rows; ++r) {
        // Zero, subnormals, the normal boundary and largest finite FP16, plus normal scales.
        constexpr std::uint16_t boundaries[] = {0, 1, 0x3ff, 0x400, 0x7bff};
        const std::uint16_t scale = r % 37 < 5 ? boundaries[r % 37] :
            static_cast<std::uint16_t>(((3 + random() % 17) << 10) | (random() & 0x3ff));
        for (int j = 0; j < kWidth; ++j) {
            std::uint8_t code = static_cast<std::uint8_t>((r * kWidth + j) & 0xff);
            if ((code & 0x7f) == 0x7f) code ^= 0x01; // E4M3FN NaN
            if (scale == 0) code = 0;
            staged[static_cast<std::size_t>(r) * row_bytes + j] = code;
            expected[static_cast<std::size_t>(r) * kWidth + j] = decode_e4m3(code) * decode_fp16(scale);
        }
        staged[static_cast<std::size_t>(r) * row_bytes + kWidth]     = static_cast<std::uint8_t>(scale & 0xff);
        staged[static_cast<std::size_t>(r) * row_bytes + kWidth + 1] = static_cast<std::uint8_t>(scale >> 8);
    }
    GuardedDeviceBuffer d_rows(staged.size()), d_out(expected.size() * (fp32 ? 4 : 2));
    d_rows.copy_from_host(staged.data(), staged.size());
    Tensor t_rows(d_rows.data(), DType::U8, {row_bytes, rows});
    Tensor t_out(d_out.data(), fp32 ? DType::FP32 : DType::BF16, {heads * kWidth, tokens});
    ops::ngram_embed_rows(t_rows, QType::FP8_E4M3FN_ROW_FP16, heads, t_out, nullptr);
    cuda_synchronize();
    std::vector<double> got;
    if (fp32) {
        const auto values = from_device<float>(d_out.data(), expected.size());
        got.assign(values.begin(), values.end());
    } else {
        got = from_device_bf16(d_out.data(), expected.size());
    }
    // An E4M3 value times an FP16 scale is exact in FP32.
    int failures = verify_pointwise(fp32 ? "ngram fp8 rows as FP32" : "ngram fp8 rows", got, expected,
                                    {fp32 ? 0.0 : 1.0e-30, fp32 ? 0.0 : 4.0e-3});
    failures += d_rows.verify_guards("ngram fp8 rows input");
    failures += d_out.verify_guards("ngram fp8 rows output");
    return failures;
}

// ggml's IQ4_NL codebook, restated for the oracle.
constexpr int kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                            1,    13,   25,  38,  53,  69,  89,  113};

int run_iq4nl(int heads, int tokens, std::uint32_t seed) {
    const int rows      = heads * tokens;
    const int row_bytes = static_cast<int>(ops::ngram_row_bytes(QType::GGUF_IQ4_NL, kWidth));
    std::vector<std::uint8_t> staged(static_cast<std::size_t>(rows) * row_bytes);
    std::vector<double> expected(static_cast<std::size_t>(rows) * kWidth);
    std::mt19937 random(seed);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < kWidth / 32; ++b) {
            std::uint8_t* block = staged.data() + static_cast<std::size_t>(r) * row_bytes + b * 18;
            // Positive and negative normal FP16 scales from 2^-14 to 2^0.
            const std::uint16_t scale = static_cast<std::uint16_t>(
                ((random() & 1) << 15) | ((1 + random() % 15) << 10) | (random() & 0x3ff));
            block[0] = static_cast<std::uint8_t>(scale & 0xff);
            block[1] = static_cast<std::uint8_t>(scale >> 8);
            for (int i = 0; i < 16; ++i) { block[2 + i] = static_cast<std::uint8_t>(random()); }
            for (int i = 0; i < 32; ++i) {
                const int code = i < 16 ? (block[2 + i] & 0xf) : (block[2 + i - 16] >> 4);
                expected[static_cast<std::size_t>(r) * kWidth + b * 32 + i] =
                    decode_fp16(scale) * kIq4Nl[code];
            }
        }
    }
    GuardedDeviceBuffer d_rows(staged.size()), d_out(expected.size() * 2);
    d_rows.copy_from_host(staged.data(), staged.size());
    Tensor t_rows(d_rows.data(), DType::U8, {row_bytes, rows});
    Tensor t_out(d_out.data(), DType::BF16, {heads * kWidth, tokens});
    ops::ngram_embed_rows(t_rows, QType::GGUF_IQ4_NL, heads, t_out, nullptr);
    cuda_synchronize();
    int failures =
        verify_pointwise("ngram iq4_nl rows", from_device_bf16(d_out.data(), expected.size()),
                         expected, {1.0e-30, 4.0e-3});
    failures += d_rows.verify_guards("ngram iq4_nl rows input");
    failures += d_out.verify_guards("ngram iq4_nl rows output");
    return failures;
}

int run_q8_0(int heads, int tokens) {
    const int rows = heads * tokens;
    const int row_bytes = static_cast<int>(ops::ngram_row_bytes(QType::GGUF_Q8_0, kWidth));
    if (row_bytes != kWidth / 32 * 34) return 1;
    std::vector<std::uint8_t> staged(static_cast<std::size_t>(rows) * row_bytes);
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(rows) * kWidth);
    constexpr std::uint16_t scales[] = {0, 0x8000, 1, 0x8001, 0x3ff, 0x400,
                                      0x3555, 0xbc01, 0x7bff, 0xfbff, 0x3c80};
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < kWidth / 32; ++b) {
            auto* block = staged.data() + static_cast<std::size_t>(r) * row_bytes + b * 34;
            const auto scale = scales[(r * 5 + b) % 11];
            block[0] = static_cast<std::uint8_t>(scale);
            block[1] = static_cast<std::uint8_t>(scale >> 8);
            for (int j = 0; j < 32; ++j) {
                const int code = (r * kWidth + b * 32 + j) % 256 - 128;
                block[2 + j] = static_cast<std::uint8_t>(code);
                // An FP16 scale times an int8 is exact in FP32. Round that value once to
                // BF16 using integer ties-to-even, independently of CUDA's conversion.
                const float value = static_cast<float>(decode_fp16(scale) * code);
                std::uint32_t bits;
                std::memcpy(&bits, &value, sizeof(bits));
                expected[static_cast<std::size_t>(r) * kWidth + b * 32 + j] =
                    static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
            }
        }
    }
    GuardedDeviceBuffer d_rows(staged.size()), d_out(expected.size() * 2);
    d_rows.copy_from_host(staged.data(), staged.size());
    Tensor t_rows(d_rows.data(), DType::U8, {row_bytes, rows});
    Tensor t_out(d_out.data(), DType::BF16, {heads * kWidth, tokens});
    ops::ngram_embed_rows(t_rows, QType::GGUF_Q8_0, heads, t_out, nullptr);
    cuda_synchronize();
    int failures = verify_exact("ngram q8_0 rows",
                               from_device<std::uint16_t>(d_out.data(), expected.size()), expected);
    failures += d_rows.verify_guards("ngram q8_0 rows input");
    failures += d_out.verify_guards("ngram q8_0 rows output");
    return failures;
}

// Rows of ggml blocks this suite decodes itself: 32 values each of Q4_0 (d, nibbles - 8), Q4_1 (d, m,
// nibbles) and Q5_1 (d, m, a word of fifth bits, nibbles), 128 of Q1_0 (d, a sign bit a value).
int run_blocks(QType format, int heads, int tokens, bool fp32, std::uint32_t seed) {
    const int rows      = heads * tokens;
    const int row_bytes = static_cast<int>(ops::ngram_row_bytes(format, kWidth));
    const int elements  = format == QType::GGUF_Q1_0 ? 128 : 32;
    const int bytes     = row_bytes / (kWidth / elements);
    std::mt19937 random(seed);
    std::vector<std::uint8_t> staged(static_cast<std::size_t>(rows) * row_bytes);
    for (auto& b : staged) { b = static_cast<std::uint8_t>(random()); }
    std::vector<double> expected(static_cast<std::size_t>(rows) * kWidth);
    const auto half = [&](std::uint8_t* at) {
        const auto bits = static_cast<std::uint16_t>(((random() & 1) << 15) |
                                                     ((5 + random() % 10) << 10) | (random() & 0x3ff));
        at[0] = static_cast<std::uint8_t>(bits & 0xff);
        at[1] = static_cast<std::uint8_t>(bits >> 8);
        return decode_fp16(bits);
    };
    for (std::size_t b = 0; b < staged.size() / bytes; ++b) {
        std::uint8_t* block = staged.data() + b * bytes;
        const double d      = half(block);
        const bool offset   = format == QType::GGUF_Q4_1 || format == QType::GGUF_Q5_1;
        const double m      = offset ? half(block + 2) : 0.0;
        for (int i = 0; i < elements; ++i) {
            double value = 0;
            if (format == QType::GGUF_Q1_0) {
                value = ((block[2 + i / 8] >> (i % 8)) & 1) != 0 ? d : -d;
            } else {
                const int head = format == QType::GGUF_Q5_1 ? 8 : offset ? 4 : 2;
                const int byte = block[head + i % 16];
                int code       = i < 16 ? byte & 0xf : byte >> 4;
                if (format == QType::GGUF_Q5_1) { code |= ((block[4 + i / 8] >> (i % 8)) & 1) << 4; }
                value = offset ? code * d + m : (code - 8) * d;
            }
            expected[b * elements + i] = value;
        }
    }
    GuardedDeviceBuffer d_rows(staged.size()), d_out(expected.size() * (fp32 ? 4 : 2));
    d_rows.copy_from_host(staged.data(), staged.size());
    Tensor t_rows(d_rows.data(), DType::U8, {row_bytes, rows});
    Tensor t_out(d_out.data(), fp32 ? DType::FP32 : DType::BF16, {heads * kWidth, tokens});
    ops::ngram_embed_rows(t_rows, format, heads, t_out, nullptr);
    cuda_synchronize();
    const std::string label = "ngram block rows of format " + std::to_string(int(format)) +
                              (fp32 ? " as FP32" : " as BF16");
    // Q4_1's and Q5_1's sum can cancel, so FP32's error is bounded by the block's magnitudes too.
    std::vector<double> got;
    if (fp32) {
        const auto values = from_device<float>(d_out.data(), expected.size());
        got.assign(values.begin(), values.end());
    } else {
        got = from_device_bf16(d_out.data(), expected.size());
    }
    int failures = verify_pointwise(label, got, expected,
                                    {fp32 ? 1.0e-6 : 1.0e-30, fp32 ? 1.0e-6 : 4.0e-3});
    failures += d_rows.verify_guards("ngram block rows input");
    failures += d_out.verify_guards("ngram block rows output");
    return failures;
}

int run_bf16(int heads, int tokens, bool fp32, std::uint32_t seed) {
    const int rows = heads * tokens;
    std::vector<std::uint16_t> staged(static_cast<std::size_t>(rows) * kWidth);
    std::mt19937 random(seed);
    for (auto& v : staged) {
        v = static_cast<std::uint16_t>(random());
        if ((v & 0x7f80) == 0x7f80) v &= 0xbfff; // keep finite
    }
    GuardedDeviceBuffer d_rows(staged.size() * 2), d_out(staged.size() * (fp32 ? 4 : 2));
    d_rows.copy_from_host(staged.data(), d_rows.bytes());
    Tensor t_rows(d_rows.data(), DType::U8, {kWidth * 2, rows});
    Tensor t_out(d_out.data(), fp32 ? DType::FP32 : DType::BF16, {heads * kWidth, tokens});
    ops::ngram_embed_rows(t_rows, QType::BF16, heads, t_out, nullptr);
    cuda_synchronize();
    int failures = 0;
    if (fp32) {
        // A BF16 word is the upper half of its FP32 value.
        std::vector<std::uint32_t> wide(staged.begin(), staged.end());
        for (auto& v : wide) { v <<= 16; }
        failures += verify_exact("ngram bf16 rows as FP32",
                                 from_device<std::uint32_t>(d_out.data(), staged.size()), wide);
    } else {
        failures += verify_exact("ngram bf16 rows",
                                 from_device<std::uint16_t>(d_out.data(), staged.size()), staged);
    }
    failures += d_out.verify_guards("ngram bf16 rows output");
    return failures;
}

// A row width off whole 32-value blocks or past 256 is refused, in ngram_row_bytes and by the
// embedding's shape.
int run_refusals() {
    int failures = 0;
    for (const std::uint32_t width : {0U, 100U, 288U}) {
        bool refused = false;
        try {
            (void)ops::ngram_row_bytes(QType::GGUF_Q8_0, width);
        } catch (const std::invalid_argument&) { refused = true; }
        if (!refused) {
            std::cerr << "ngram_row_bytes accepted width " << width << "\n";
            ++failures;
        }
    }
    // Whole 256-value and 128-value blocks do not fill 160 values.
    if (ops::ngram_row_supported(QType::GGUF_Q4_K, 160) ||
        ops::ngram_row_supported(QType::GGUF_Q1_0, 160) ||
        !ops::ngram_row_supported(QType::GGUF_Q4_K, 256)) {
        std::cerr << "ngram_row_supported: wrong answer for blocks of 128 or 256 values\n";
        ++failures;
    }
    GuardedDeviceBuffer d_rows(16 * 102), d_out(16 * 100 * 2);
    Tensor t_rows(d_rows.data(), DType::U8, {102, 16});
    Tensor t_out(d_out.data(), DType::BF16, {16 * 100, 1});
    bool refused = false;
    try {
        ops::ngram_embed_rows(t_rows, QType::FP8_E4M3FN_ROW_FP16, 16, t_out, nullptr);
    } catch (const std::invalid_argument&) { refused = true; }
    if (!refused) {
        std::cerr << "ngram_embed_rows accepted rows of 100 values\n";
        ++failures;
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    for (const int width : {160, 128}) {
        kWidth = width;
        const auto seed = static_cast<std::uint32_t>(width) * 100U;
        failures += run_iq4nl(16, 1, 6300u + seed);
        failures += run_iq4nl(16, 29, 6301u + seed);
        failures += run_q8_0(16, 1);
        failures += run_q8_0(16, 29);
    }
    // Floating-point rows, also of the Engram tables' 256 (DeepSeek-V4.1) and 96 values (Hy4-Flash),
    // which are read into FP32.
    for (const int width : {256, 160, 128, 96}) {
        kWidth          = width;
        const auto seed = static_cast<std::uint32_t>(width) * 100U;
        for (const bool fp32 : {false, true}) {
            failures += run_fp8(16, 1, fp32, 6100u + seed);
            failures += run_fp8(16, 33, fp32, 6101u + seed);
            failures += run_bf16(16, 1, fp32, 6200u + seed);
            failures += run_bf16(16, 17, fp32, 6201u + seed);
        }
    }
    // The Engram tables' rows of 256 values, and the two widths above, in ggml's other blocks.
    for (const int width : {256, 160, 128}) {
        kWidth             = width;
        std::uint32_t seed = 7000u + static_cast<std::uint32_t>(width);
        for (const QType format :
             {QType::GGUF_Q4_0, QType::GGUF_Q4_1, QType::GGUF_Q5_1, QType::GGUF_Q1_0}) {
            if (format == QType::GGUF_Q1_0 && width % 128 != 0) { continue; }
            for (const bool fp32 : {false, true}) {
                failures += run_blocks(format, 8, 1, fp32, seed++);
                failures += run_blocks(format, 8, 23, fp32, seed++);
            }
        }
    }
    kWidth = 160;
    failures += run_refusals();
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " ngram_embed_rows\n";
    return failures == 0 ? 0 : 1;
}
