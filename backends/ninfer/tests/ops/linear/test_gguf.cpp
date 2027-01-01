// GGUF block matrices through the public linear, linear_add and linear_swiglu Ops and the embedding
// gather, against an FP64 product of the exactly dequantized weights. The products quantize the
// activation to q8_1 as llama.cpp does, so they are held to that arithmetic's error, not to A16's.
// Q4_K, Q6_K, PTQ1_0 and Q8_0 cover each vector schedule a device profile can name.

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device_buffer.h"
#include "core/graph_branch.h"
#include "core/host_pages.h"
#include "core/qtype.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "largest_error.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ops/common/device_route.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/projection_shapes.h"
#include "ops/linear/gguf/gguf_linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <iterator>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;

struct TypeCase {
    QType qtype;
    const char* name;
    // Byte offsets of the binary16 multipliers inside one block, set to finite values.
    std::vector<int> half_fields;
};

std::vector<TypeCase> cases() {
    return {
        {QType::GGUF_Q8_0, "q8_0", {0}},       {QType::GGUF_Q2_K, "q2_k", {80, 82}},
        {QType::GGUF_Q3_K, "q3_k", {108}},     {QType::GGUF_Q4_K, "q4_k", {0, 2}},
        {QType::GGUF_Q5_K, "q5_k", {0, 2}},    {QType::GGUF_Q6_K, "q6_k", {208}},
        {QType::GGUF_IQ2_XXS, "iq2_xxs", {0}}, {QType::GGUF_IQ2_XS, "iq2_xs", {0}},
        {QType::GGUF_IQ2_S, "iq2_s", {0}},     {QType::GGUF_IQ3_XXS, "iq3_xxs", {0}},
        {QType::GGUF_IQ3_S, "iq3_s", {0}},     {QType::GGUF_IQ1_S, "iq1_s", {0}},
        {QType::GGUF_IQ1_M, "iq1_m", {}},      {QType::GGUF_IQ4_NL, "iq4_nl", {0}},
        {QType::GGUF_IQ4_XS, "iq4_xs", {0}},   {QType::GGUF_Q4_0, "q4_0", {0}},
        {QType::GGUF_Q5_0, "q5_0", {0}},       {QType::GGUF_Q2_0, "q2_0", {0}},
        {QType::GGUF_MXFP4, "mxfp4", {}},      {QType::GGUF_NVFP4, "nvfp4", {}},
        {QType::GGUF_PTQ1_0, "ptq1_0", {26}},  {QType::GGUF_Q1_0, "q1_0", {0}},
        {QType::GGUF_Q4_1, "q4_1", {0, 2}},    {QType::GGUF_Q5_1, "q5_1", {0, 2}},
    };
}

float half_value(const std::uint8_t* p) {
    __half h;
    std::memcpy(&h, p, sizeof(h));
    return __half2float(h);
}

// An independent host decode of the formats simple enough to state here, each value d * (code -
// offset): Q8_0 (signed bytes), Q4_0 (low nibbles first, then high), Q5_0 (Q4_0 plus bit j of qh as
// bit 4 of value j) and Q2_0 (two bits per value, low bits first); Q4_1 and Q5_1, whose second
// binary16 word m follows d, as d code + m with Q4_0's and Q5_0's code bits; Q1_0, d where bit j is
// set and -d where it is clear; and MXFP4, the E2M1 value of
// each nibble (sign, two exponent bits, one mantissa bit; low nibbles first) times 2^(e - 127); and
// NVFP4, the E2M1 value of each nibble (value j of sub-block s the low nibble of code byte 8 s + j,
// j < 8, else the high nibble of code byte 8 s + j - 8) times its sub-block's UE4M3 scale; and
// PTQ1_0, d (bytes 26 and 27) times (digit - 1), value 16 t + i digit t of byte i (i < 16), 80 + 8
// t + i digit t of byte 16 + i, 120 + 2 t + h digit t of byte 24 + h, the digits of byte q in base
// 3 most significant first as q / 256 approximates their fraction of 243: digit t = floor(3^(t+1) q
// / 256) mod 3. Empty for every other type.
std::vector<float> host_decode(QType qtype, const std::vector<std::uint8_t>& bytes) {
    std::vector<float> out;
    const auto block = gguf_block_shape(qtype);
    if (qtype != QType::GGUF_Q8_0 && qtype != QType::GGUF_Q4_0 && qtype != QType::GGUF_Q5_0 &&
        qtype != QType::GGUF_Q2_0 && qtype != QType::GGUF_MXFP4 && qtype != QType::GGUF_NVFP4 &&
        qtype != QType::GGUF_PTQ1_0 && qtype != QType::GGUF_Q1_0 && qtype != QType::GGUF_Q4_1 &&
        qtype != QType::GGUF_Q5_1) {
        return out;
    }
    const auto e2m1 = [](int code) {
        const int exponent = (code >> 1) & 3, mantissa = code & 1;
        const double magnitude =
            exponent == 0 ? 0.5 * mantissa : std::ldexp(1.0 + 0.5 * mantissa, exponent - 1);
        return code & 8 ? -magnitude : magnitude;
    };
    const std::size_t blocks = bytes.size() / block.bytes;
    out.reserve(blocks * block.elements);
    for (std::size_t i = 0; i < blocks; ++i) {
        const std::uint8_t* b = bytes.data() + i * block.bytes;
        if (qtype == QType::GGUF_MXFP4) {
            const double scale = std::ldexp(1.0, int(b[0]) - 127);
            for (int j = 0; j < block.elements; ++j) {
                const int code = j < 16 ? (b[1 + j] & 0xF) : (b[1 + j - 16] >> 4);
                out.push_back(float(e2m1(code) * scale));
            }
            continue;
        }
        if (qtype == QType::GGUF_NVFP4) {
            for (int j = 0; j < block.elements; ++j) {
                const int s = j / 16, v = j % 16;
                const int exponent = (b[s] >> 3) & 15, mantissa = b[s] & 7;
                const double scale = exponent == 0 ? std::ldexp(double(mantissa), -9)
                                                   : std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
                const int byte = b[4 + 8 * s + v % 8];
                out.push_back(float(e2m1(v < 8 ? byte & 0xF : byte >> 4) * scale));
            }
            continue;
        }
        if (qtype == QType::GGUF_PTQ1_0) {
            const float d = half_value(b + 26);
            for (int j = 0; j < block.elements; ++j) {
                const int byte = j < 80 ? b[j % 16] : j < 120 ? b[16 + (j - 80) % 8] : b[24 + (j - 120) % 2];
                const int t    = j < 80 ? j / 16 : j < 120 ? (j - 80) / 8 : (j - 120) / 2;
                int power      = 3;
                for (int i = 0; i < t; ++i) { power *= 3; }
                out.push_back(d * float(byte * power / 256 % 3 - 1));
            }
            continue;
        }
        const float d         = half_value(b);
        if (qtype == QType::GGUF_Q1_0) {
            for (int j = 0; j < block.elements; ++j) {
                out.push_back((b[2 + j / 8] >> (j % 8)) & 1 ? d : -d);
            }
            continue;
        }
        if (qtype == QType::GGUF_Q4_1 || qtype == QType::GGUF_Q5_1) {
            const bool five        = qtype == QType::GGUF_Q5_1;
            const float m          = half_value(b + 2);
            const std::uint8_t* qs = b + (five ? 8 : 4);
            for (int j = 0; j < block.elements; ++j) {
                int code = j < 16 ? (qs[j] & 0xF) : (qs[j - 16] >> 4);
                if (five) { code |= ((b[4 + j / 8] >> (j % 8)) & 1) << 4; }
                out.push_back(d * float(code) + m);
            }
            continue;
        }
        for (int j = 0; j < block.elements; ++j) {
            int code = 0;
            if (qtype == QType::GGUF_Q8_0) {
                code = static_cast<std::int8_t>(b[2 + j]);
            } else if (qtype == QType::GGUF_Q2_0) {
                code = ((b[2 + j / 4] >> (2 * (j % 4))) & 3) - 1;
            } else {
                const std::uint8_t* qs = b + (qtype == QType::GGUF_Q5_0 ? 6 : 2);
                code                   = j < 16 ? (qs[j] & 0xF) : (qs[j - 16] >> 4);
                if (qtype == QType::GGUF_Q5_0) {
                    std::uint32_t qh;
                    std::memcpy(&qh, b + 2, sizeof(qh));
                    code = (code | int(((qh >> j) & 1U) << 4)) - 16;
                } else {
                    code -= 8;
                }
            }
            out.push_back(d * float(code));
        }
    }
    return out;
}

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

std::uint16_t half_bits(float value) {
    const __half h = __float2half(value);
    std::uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

// Random blocks with every binary16 multiplier finite; IQ1_M spreads its multiplier over the top
// nibbles of its four scale words, MXFP4's exponent byte takes scales 2^-12 .. 2^-7 and NVFP4's
// UE4M3 scale bytes 2^-9 .. 2^-4 (subnormals included).
std::vector<std::uint8_t> random_blocks(const TypeCase& c, std::int32_t rows, std::int32_t k,
                                        std::mt19937& rng) {
    const auto block = gguf_block_shape(c.qtype);
    const std::int64_t count = std::int64_t(rows) * (k / block.elements);
    std::vector<std::uint8_t> bytes(count * block.bytes);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(0.002f, 0.02f);
    for (auto& b : bytes) { b = static_cast<std::uint8_t>(byte(rng)); }
    for (std::int64_t i = 0; i < count; ++i) {
        std::uint8_t* base = bytes.data() + i * block.bytes;
        for (const int offset : c.half_fields) {
            const std::uint16_t bits = half_bits(scale(rng));
            std::memcpy(base + offset, &bits, sizeof(bits));
        }
        if (c.qtype == QType::GGUF_IQ1_M) {
            const std::uint16_t d = half_bits(scale(rng));
            auto* sc              = reinterpret_cast<std::uint16_t*>(base + 48);
            for (int j = 0; j < 4; ++j) {
                sc[j] = static_cast<std::uint16_t>((sc[j] & 0x0fff) | (((d >> (4 * j)) & 0xf) << 12));
            }
        }
        if (c.qtype == QType::GGUF_MXFP4) { base[0] = static_cast<std::uint8_t>(115 + byte(rng) % 6); }
        if (c.qtype == QType::GGUF_NVFP4) {
            for (int s = 0; s < 4; ++s) { base[s] = static_cast<std::uint8_t>(1 + byte(rng) % 31); }
        }
    }
    return bytes;
}

Weight gguf_weight(QType qtype, const void* data, std::int32_t rows, std::int32_t k) {
    Weight w;
    w.qtype   = qtype;
    w.layout  = QuantLayout::GgufBlocks;
    w.qdata   = data;
    w.payload = data;
    w.n = w.shape[0] = w.padded_shape[0] = rows;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.ndim       = 2;
    w.group_size = static_cast<std::uint32_t>(gguf_block_shape(qtype).elements);
    w.group      = gguf_block_shape(qtype).elements;
    return w;
}

std::vector<float> to_float(const std::vector<__nv_bfloat16>& values) {
    std::vector<float> out(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { out[i] = __bfloat162float(values[i]); }
    return out;
}

struct Error {
    double relative_rms = 0;
    double relative_max = 0;
};

Error compare(const std::vector<float>& got, const std::vector<double>& want) {
    double num = 0, den = 0, worst = 0, scale = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const double d = double(got[i]) - want[i];
        num += d * d;
        den += want[i] * want[i];
        ninfer::test::keep_largest(worst, std::abs(d));
        scale = std::max(scale, std::abs(want[i]));
    }
    // Outputs below the floor are zeros: a SwiGLU whose gates are all near -70 keeps about 1e-30, which
    // a 1 % error of the gate changes by a factor.
    return {std::sqrt(num / std::max(den, 1e-30)), worst / std::max(scale, 1e-20)};
}

constexpr std::int32_t kWidths[] = {1, 2, 3, 4, 5, 8, 9, 17, 32, 33, 40, 70, 130, 257};

// K = 1536 and K = 2560, Qwen3.8-Flash-Next's hidden width, whose 80 slices leave the vector
// products' last pass over a row with half of a warp's lanes idle; and Gemma 4's widths 2816, 2112
// and 704, which are no whole number of the matrix kernel's 512-value activation steps (2112 and
// 704 not even of its 256-value weight steps). `row_count` rows (and as many more up rows), at
// `widths`.
int run_type(const TypeCase& c, std::uint32_t seed, std::int32_t k, std::int32_t row_count = 256,
             std::span<const std::int32_t> widths = kWidths) {
    const std::int32_t kRows = row_count;
    const std::int32_t kK    = k;
    const std::int32_t max_t = *std::max_element(widths.begin(), widths.end());
    std::mt19937 rng(seed);
    int failures = 0;

    const auto host_blocks = random_blocks(c, 2 * kRows, kK, rng);
    // Zero bytes after the last row, as a bound device tail keeps them: a row whose K is no whole
    // number of the matrix kernel's 256-value steps reads its last step into the next row.
    DeviceBuffer blocks(host_blocks.size() + 4096);
    blocks.fill(0);
    blocks.copy_from_host(host_blocks.data(), host_blocks.size());
    const auto block        = gguf_block_shape(c.qtype);
    const std::int64_t row_bytes = std::int64_t(kK / block.elements) * block.bytes;
    const Weight gate = gguf_weight(c.qtype, blocks.p, kRows, kK);
    Weight up         = gate;
    up.qdata          = static_cast<const std::byte*>(blocks.p) + kRows * row_bytes;
    const Weight both = gguf_weight(c.qtype, blocks.p, 2 * kRows, kK);

    // Exact weights.
    DeviceBuffer exact_device(std::size_t(2) * kRows * kK * sizeof(float));
    ops::gguf::dequantize_rows(ops::detail::gguf_type(c.qtype), blocks.p, row_bytes, kK,
                               nullptr, 2 * kRows, static_cast<float*>(exact_device.p), kK,
                               nullptr);
    check(cudaDeviceSynchronize(), "dequantize");
    std::vector<float> exact(std::size_t(2) * kRows * kK);
    exact_device.copy_to_host(exact.data(), exact.size() * sizeof(float));
    for (const float v : exact) {
        if (!std::isfinite(v)) {
            std::cerr << c.name << ": non-finite dequantized weight\n";
            return 1;
        }
    }
    if (const auto host = host_decode(c.qtype, host_blocks); !host.empty() && host != exact) {
        std::cerr << "FAIL " << c.name << ": dequantization differs from the host decode\n";
        return 1;
    }

    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<__nv_bfloat16> x_host(std::size_t(kK) * max_t);
    for (auto& v : x_host) { v = __float2bfloat16(normal(rng)); }
    const auto x_float = to_float(x_host);
    DeviceBuffer x_device(x_host.size() * sizeof(__nv_bfloat16));
    x_device.copy_from_host(x_host.data(), x_host.size() * sizeof(__nv_bfloat16));

    std::vector<std::int32_t> columns(kK);
    for (std::int32_t i = 0; i < kK; ++i) { columns[i] = i; }
    std::shuffle(columns.begin(), columns.end(), rng);
    DeviceBuffer columns_device(columns.size() * sizeof(std::int32_t));
    columns_device.copy_from_host(columns.data(), columns.size() * sizeof(std::int32_t));
    Weight gathered        = gate;
    gathered.input_columns = static_cast<const std::int32_t*>(columns_device.p);

    // An output-row gather (Weight::output_rows): kRows of the 2 kRows stored rows in a scattered
    // order, and the same rows stored apart. A generator of its own keeps the other draws as they
    // were.
    std::mt19937 map_rng(seed ^ 0x5eedu);
    std::vector<std::int32_t> row_map(2 * kRows);
    std::iota(row_map.begin(), row_map.end(), 0);
    std::shuffle(row_map.begin(), row_map.end(), map_rng);
    row_map.resize(kRows);
    DeviceBuffer row_map_device(row_map.size() * sizeof(std::int32_t));
    row_map_device.copy_from_host(row_map.data(), row_map.size() * sizeof(std::int32_t));
    Weight indexed      = both;
    indexed.n           = kRows;
    indexed.output_rows = static_cast<const std::int32_t*>(row_map_device.p);
    std::vector<std::uint8_t> apart_host(std::size_t(kRows) * row_bytes);
    for (std::int32_t r = 0; r < kRows; ++r) {
        std::memcpy(apart_host.data() + std::size_t(r) * row_bytes,
                    host_blocks.data() + std::size_t(row_map[r]) * row_bytes, row_bytes);
    }
    DeviceBuffer apart_device(apart_host.size() + 4096);
    apart_device.fill(0);
    apart_device.copy_from_host(apart_host.data(), apart_host.size());
    const Weight apart = gguf_weight(c.qtype, apart_device.p, kRows, kK);

    const auto product = [&](std::int32_t row0, std::int32_t t, bool permuted,
                             const std::vector<std::int32_t>* rows = nullptr) {
        std::vector<double> out(std::size_t(kRows) * t);
        for (std::int32_t col = 0; col < t; ++col) {
            for (std::int32_t r = 0; r < kRows; ++r) {
                double acc = 0;
                const std::int32_t row = rows != nullptr ? (*rows)[r] : row0 + r;
                const float* w         = exact.data() + std::size_t(row) * kK;
                const float* x = x_float.data() + std::size_t(col) * kK;
                for (std::int32_t i = 0; i < kK; ++i) {
                    acc += double(w[i]) * x[permuted ? columns[i] : i];
                }
                out[std::size_t(col) * kRows + r] = acc;
            }
        }
        return out;
    };

    const std::size_t capacity = std::max(
        {ops::linear_workspace_capacity_bytes(c.qtype, kRows, kK, ops::LinearPolicy::A16Only, 1,
                                              max_t),
         ops::linear_swiglu_workspace_capacity_bytes(c.qtype, 2 * kRows, kK,
                                                     ops::LinearPolicy::A16Only, 1, max_t),
         ops::linear_swiglu_pair_workspace_capacity_bytes(c.qtype, c.qtype, kRows, kK,
                                                          ops::LinearPolicy::A16Only, 1, max_t)});
    WorkspaceArena workspace(capacity + (1U << 20));

    // q8_1 activations cost one product about 1 % RMS against the exact weights; a SwiGLU output
    // carries two such products, so it gets twice the budget.
    const auto run_check = [&](const std::string& label, const std::vector<float>& got,
                               const std::vector<double>& want) {
        const Error e     = compare(got, want);
        const double gain = label.starts_with("swiglu") ? 2.0 : 1.0;
        const bool ok     = e.relative_rms < 2e-2 * gain && e.relative_max < 8e-2 * gain;
        if (!ok) {
            std::cerr << "FAIL " << c.name << " " << label << " rms=" << e.relative_rms
                      << " max=" << e.relative_max << '\n';
        }
        return ok ? 0 : 1;
    };

    for (const std::int32_t t : widths) {
        Tensor x(x_device.p, DType::BF16, {kK, t});
        DeviceBuffer out_device(std::size_t(kRows) * t * sizeof(__nv_bfloat16));
        Tensor out(out_device.p, DType::BF16, {kRows, t});
        std::vector<__nv_bfloat16> host(std::size_t(kRows) * t);

        ops::linear(x, gate, out, ops::LinearPolicy::A16Only, workspace, nullptr);
        check(cudaDeviceSynchronize(), "linear");
        out_device.copy_to_host(host.data(), host.size() * sizeof(__nv_bfloat16));
        const auto plain = product(0, t, false);
        failures += run_check("linear T=" + std::to_string(t), to_float(host), plain);

        // Replay the public projection at the last one-warp width. Poison the output
        // after capture so an empty graph cannot pass on the warm-up result.
        if (c.qtype == QType::GGUF_Q8_0 && t == 8) {
            cudaStream_t stream = nullptr;
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
            DecodeGraphDefinition graph;
            graph.capture(stream, [&] {
                ops::linear(x, gate, out, ops::LinearPolicy::A16Only, workspace, stream);
            });
            DecodeGraphExecutable exec;
            exec.instantiate(graph);
            check(cudaMemsetAsync(out.data, 0xff, out_device.bytes, stream), "clear output");
            exec.launch(stream);
            check(cudaStreamSynchronize(stream), "graph replay");
            check(cudaStreamDestroy(stream), "destroy stream");
            out_device.copy_to_host(host.data(), host.size() * sizeof(__nv_bfloat16));
            failures += run_check("linear graph T=8", to_float(host), plain);
        }

        // An FP32 out is the same accumulation unrounded: rounding it gives the BF16 out exactly.
        DeviceBuffer wide_device(std::size_t(kRows) * t * sizeof(float));
        Tensor wide(wide_device.p, DType::FP32, {kRows, t});
        ops::linear(x, gate, wide, ops::LinearPolicy::A16Only, workspace, nullptr);
        check(cudaDeviceSynchronize(), "fp32 linear");
        std::vector<float> wide_host(std::size_t(kRows) * t);
        wide_device.copy_to_host(wide_host.data(), wide_host.size() * sizeof(float));
        failures += run_check("fp32 linear T=" + std::to_string(t), wide_host, plain);
        for (std::size_t i = 0; i < wide_host.size(); ++i) {
            if (__bfloat162float(__float2bfloat16(wide_host[i])) != __bfloat162float(host[i])) {
                std::cerr << "FAIL " << c.name << " fp32 linear T=" << t << " element " << i
                          << " rounds to " << __bfloat162float(__float2bfloat16(wide_host[i]))
                          << ", the BF16 out holds " << __bfloat162float(host[i]) << '\n';
                ++failures;
                break;
            }
        }

        ops::linear(x, gathered, out, ops::LinearPolicy::A16Only, workspace, nullptr);
        check(cudaDeviceSynchronize(), "gathered linear");
        out_device.copy_to_host(host.data(), host.size() * sizeof(__nv_bfloat16));
        failures += run_check("gathered T=" + std::to_string(t), to_float(host),
                              product(0, t, true));

        // The output-row gather reads its rows on the vector kernels at every width, in calls of
        // at most 64 columns: the products of those rows, and where the rows stored apart take
        // the same kernels (one call's columns each computed as alone) their bits. PTQ1_0 refuses.
        if (c.qtype == QType::GGUF_PTQ1_0) {
            bool refused = false;
            try {
                ops::linear(x, indexed, out, ops::LinearPolicy::A16Only, workspace, nullptr);
            } catch (const std::invalid_argument&) { refused = true; }
            if (!refused) {
                std::cerr << "FAIL " << c.name << " took an output-row gather T=" << t << '\n';
                ++failures;
            }
        } else {
            ops::linear(x, indexed, out, ops::LinearPolicy::A16Only, workspace, nullptr);
            check(cudaDeviceSynchronize(), "indexed linear");
            out_device.copy_to_host(host.data(), host.size() * sizeof(__nv_bfloat16));
            failures += run_check("indexed T=" + std::to_string(t), to_float(host),
                                  product(0, t, false, &row_map));
            if (t <= ops::gguf::kWideVectorColumns) {
                std::vector<__nv_bfloat16> stored(host.size());
                {
                    ops::detail::GgufColumnsAlone alone(true);
                    ops::linear(x, apart, out, ops::LinearPolicy::A16Only, workspace, nullptr);
                }
                check(cudaDeviceSynchronize(), "rows stored apart");
                out_device.copy_to_host(stored.data(), stored.size() * sizeof(__nv_bfloat16));
                if (std::memcmp(stored.data(), host.data(), host.size() * sizeof(host[0])) != 0) {
                    std::cerr << "FAIL " << c.name << " indexed T=" << t
                              << ": the gathered rows differ from the rows stored apart\n";
                    ++failures;
                }
            }
        }

        std::vector<__nv_bfloat16> residual(std::size_t(kRows) * t);
        for (auto& v : residual) { v = __float2bfloat16(normal(rng)); }
        out_device.copy_from_host(residual.data(), residual.size() * sizeof(__nv_bfloat16));
        ops::linear_add(x, gate, out, ops::LinearPolicy::A16Only, workspace, nullptr);
        check(cudaDeviceSynchronize(), "linear_add");
        out_device.copy_to_host(host.data(), host.size() * sizeof(__nv_bfloat16));
        std::vector<double> sum = plain;
        for (std::size_t i = 0; i < sum.size(); ++i) { sum[i] += __bfloat162float(residual[i]); }
        failures += run_check("linear_add T=" + std::to_string(t), to_float(host), sum);

        const auto upper = product(kRows, t, false);
        std::vector<double> swiglu(plain.size());
        for (std::size_t i = 0; i < swiglu.size(); ++i) {
            swiglu[i] = plain[i] / (1.0 + std::exp(-plain[i])) * upper[i];
        }
        ops::linear_swiglu(x, both, out, ops::LinearPolicy::A16Only, workspace, nullptr);
        check(cudaDeviceSynchronize(), "linear_swiglu");
        out_device.copy_to_host(host.data(), host.size() * sizeof(__nv_bfloat16));
        failures += run_check("swiglu T=" + std::to_string(t), to_float(host), swiglu);

        ops::linear_swiglu(x, gate, up, out, ops::LinearPolicy::A16Only, workspace, nullptr);
        check(cudaDeviceSynchronize(), "linear_swiglu pair");
        out_device.copy_to_host(host.data(), host.size() * sizeof(__nv_bfloat16));
        failures += run_check("swiglu pair T=" + std::to_string(t), to_float(host), swiglu);

        // A product handed x's vector activation (the q8 form a norm writes beside x, in the form
        // the product reads) computes the bits it computes from x.
        if (const auto form = ops::gguf_vector_input(gate, t); form != ops::GgufVectorInput::None) {
            DeviceBuffer q8(ops::gguf::vector_activation_bytes(kK, t));
            ops::gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(x.data), kK, t,
                                                  nullptr, q8.p, nullptr,
                                                  form == ops::GgufVectorInput::Transposed);
            const auto same = [&](const std::string& label, const auto& run) {
                std::vector<__nv_bfloat16> without(host.size()), with(host.size());
                for (const bool quantized : {false, true}) {
                    out_device.copy_from_host(residual.data(),
                                              residual.size() * sizeof(__nv_bfloat16));
                    run(quantized ? q8.p : nullptr);
                    check(cudaDeviceSynchronize(), label.c_str());
                    out_device.copy_to_host((quantized ? with : without).data(),
                                            host.size() * sizeof(__nv_bfloat16));
                }
                if (std::memcmp(with.data(), without.data(), with.size() * sizeof(with[0])) != 0) {
                    std::cerr << "FAIL " << c.name << " " << label << " T=" << t
                              << ": the vector input changes the product\n";
                    ++failures;
                }
            };
            same("linear vector input", [&](const void* q) {
                ops::linear(x, gate, out, ops::LinearPolicy::A16Only, workspace, nullptr, q);
            });
            same("linear_add vector input", [&](const void* q) {
                ops::linear_add(x, gate, out, ops::LinearPolicy::A16Only, workspace, nullptr, q);
            });
            same("swiglu vector input", [&](const void* q) {
                ops::linear_swiglu(x, both, out, ops::LinearPolicy::A16Only, workspace, nullptr, q);
            });
            same("swiglu pair vector input", [&](const void* q) {
                ops::linear_swiglu(x, gate, up, out, ops::LinearPolicy::A16Only, workspace, nullptr,
                                   q);
            });
        }
    }
    // The planned capacity covers every call; the slack above it only keeps a shortfall from
    // aborting the numerical checks before this one reports it.
    if (workspace.peak_used() > capacity) {
        std::cerr << "FAIL " << c.name << " workspace peak " << workspace.peak_used()
                  << " bytes over the planned " << capacity << '\n';
        ++failures;
    }

    // The token-table gather is the exact weights rounded to BF16.
    const std::vector<std::int32_t> ids{3 % kRows, 0, kRows - 1, 17 % kRows, 3 % kRows};
    DeviceBuffer ids_device(ids.size() * sizeof(std::int32_t));
    ids_device.copy_from_host(ids.data(), ids.size() * sizeof(std::int32_t));
    DeviceBuffer rows_device(ids.size() * kK * sizeof(__nv_bfloat16));
    Tensor ids_tensor(ids_device.p, DType::I32, {static_cast<std::int32_t>(ids.size())});
    Tensor rows(rows_device.p, DType::BF16, {kK, static_cast<std::int32_t>(ids.size())});
    ops::embedding(ids_tensor, gate, rows, nullptr);
    check(cudaDeviceSynchronize(), "embedding");
    std::vector<__nv_bfloat16> gathered_rows(ids.size() * kK);
    rows_device.copy_to_host(gathered_rows.data(), gathered_rows.size() * sizeof(__nv_bfloat16));
    for (std::size_t i = 0; i < ids.size(); ++i) {
        for (std::int32_t j = 0; j < kK; ++j) {
            const float want = __bfloat162float(__float2bfloat16(exact[std::size_t(ids[i]) * kK + j]));
            if (__bfloat162float(gathered_rows[i * kK + j]) != want) {
                std::cerr << "FAIL " << c.name << " embedding row " << ids[i] << " column " << j
                          << '\n';
                ++failures;
                i = ids.size();
                break;
            }
        }
    }
    return failures;
}

// One launch over several products (vector_products): three weights of `first`, 71 and 25 rows (no
// whole number of a warp's rows) times two activations, against the same products launched one by
// one, bit for bit. 9,000 rows ask for more blocks than the device holds at once, which the
// products then share; at three columns 9,000 rows (on 57 to 113 SMs) or 20,000 (on 126 to 250)
// leave the small products out of a launch of two rows a warp and let them into one of four.
// K = 5120 is a static K of the 27B text matrices for some types.
int run_jobs(const TypeCase& c, std::uint32_t seed, std::int32_t kK, std::int32_t first) {
    if (kK % gguf_block_shape(c.qtype).elements != 0) { return 0; }
    const std::int32_t rows[] = {first, 71, 25};
    const std::int32_t total  = rows[0] + rows[1] + rows[2];
    std::mt19937 rng(seed);
    const auto host_blocks = random_blocks(c, total, kK, rng);
    DeviceBuffer blocks(host_blocks.size());
    blocks.copy_from_host(host_blocks.data(), host_blocks.size());
    const auto block             = gguf_block_shape(c.qtype);
    const std::int64_t row_bytes = std::int64_t(kK / block.elements) * block.bytes;
    const auto type              = ops::detail::gguf_type(c.qtype);
    constexpr std::int32_t kMaxT = ops::gguf::kMaxTypeVectorColumns;
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<__nv_bfloat16> x_host(std::size_t(kK) * kMaxT * 2);
    for (auto& v : x_host) { v = __float2bfloat16(normal(rng)); }
    DeviceBuffer x_device(x_host.size() * sizeof(__nv_bfloat16));
    x_device.copy_from_host(x_host.data(), x_host.size() * sizeof(__nv_bfloat16));
    int failures = 0;
    for (const std::int32_t t : {1, 2, 3, 5, 8, 9, 17, 20}) {
        if (t > ops::gguf::vector_columns(type)) { continue; }
        const std::size_t bytes = ops::gguf::vector_activation_bytes(kK, t);
        DeviceBuffer acts(2 * bytes);
        for (int a = 0; a < 2; ++a) {
            ops::gguf::quantize_vector_activation(
                static_cast<const __nv_bfloat16*>(x_device.p) + std::size_t(a) * kK * kMaxT, kK, t,
                nullptr, static_cast<std::uint8_t*>(acts.p) + a * bytes, nullptr,
                ops::gguf::vector_activation_transposed(type, t));
        }
        DeviceBuffer one(std::size_t(total) * t * sizeof(float)), all(one.bytes);
        std::vector<ops::gguf::VectorJob> jobs;
        for (int j = 0, row = 0; j < 3; row += rows[j], ++j) {
            ops::gguf::VectorJob job;
            job.weight            = static_cast<const std::uint8_t*>(blocks.p) + row * row_bytes;
            job.rows              = rows[j];
            job.activation        = static_cast<const std::uint8_t*>(acts.p) + (j == 1) * bytes;
            job.out.f32           = static_cast<float*>(one.p) + std::size_t(row) * t;
            job.out.column_stride = rows[j];
            ops::gguf::vector_product(type, job.weight, row_bytes, job.rows, kK, job.activation, t,
                                      job.out, nullptr);
            job.out.f32 = static_cast<float*>(all.p) + std::size_t(row) * t;
            jobs.push_back(job);
        }
        ops::gguf::vector_products(type, row_bytes, kK, jobs, t, nullptr);
        check(cudaDeviceSynchronize(), "vector products");
        std::vector<float> want(std::size_t(total) * t), got(want.size());
        one.copy_to_host(want.data(), want.size() * sizeof(float));
        all.copy_to_host(got.data(), got.size() * sizeof(float));
        if (std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) != 0) {
            std::cerr << "FAIL " << c.name << " vector_products K=" << kK << " rows " << first
                      << " T=" << t << " differs from one launch per product\n";
            ++failures;
        }
    }
    return failures;
}

// gguf_vector_project over products of two block types in alternating order, with an Accumulate
// product between them: the stored products of one type share launches across the other type's,
// none across the Accumulate product, and every output matches its product launched alone, bit for
// bit, launched directly and (T = 3) from a captured graph, whose groups are parallel branches on
// an sm_90+ device.
// K = 5120 takes the static-K kernels of both types.
int run_grouped_project(std::uint32_t seed) {
    constexpr std::int32_t kK = 5120;
    const TypeCase* a = nullptr;
    const TypeCase* b = nullptr;
    const auto all    = cases();
    for (const auto& c : all) {
        if (c.qtype == QType::GGUF_IQ2_XXS) { a = &c; }
        if (c.qtype == QType::GGUF_IQ3_S) { b = &c; }
    }
    if (a == nullptr || b == nullptr) { throw std::logic_error("grouped project: missing cases"); }
    struct Part {
        const TypeCase* c;
        std::int32_t rows;
        ops::gguf::Epilogue epilogue;
    };
    const Part parts[] = {{a, 768, ops::gguf::Epilogue::Store},  {b, 128, ops::gguf::Epilogue::Store},
                          {a, 71, ops::gguf::Epilogue::Store},   {b, 25, ops::gguf::Epilogue::Store},
                          {a, 40, ops::gguf::Epilogue::Accumulate}, {b, 96, ops::gguf::Epilogue::Store},
                          {a, 33, ops::gguf::Epilogue::Store}};
    std::mt19937 rng(seed);
    std::vector<DeviceBuffer> blocks;
    std::vector<Weight> weights;
    std::int32_t total = 0;
    for (const Part& p : parts) {
        const auto host = random_blocks(*p.c, p.rows, kK, rng);
        blocks.emplace_back(host.size());
        blocks.back().copy_from_host(host.data(), host.size());
        total += p.rows;
    }
    for (std::size_t i = 0; i < std::size(parts); ++i) {
        weights.push_back(gguf_weight(parts[i].c->qtype, blocks[i].p, parts[i].rows, kK));
    }
    std::normal_distribution<float> normal(0.0f, 1.0f);
    int failures = 0;
    for (const std::int32_t t : {1, 3, 8}) {
        std::vector<__nv_bfloat16> x_host(std::size_t(kK) * t);
        for (auto& v : x_host) { v = __float2bfloat16(normal(rng)); }
        DeviceBuffer x(x_host.size() * sizeof(__nv_bfloat16));
        x.copy_from_host(x_host.data(), x_host.size() * sizeof(__nv_bfloat16));
        DeviceBuffer act(ops::gguf::vector_activation_bytes(kK, t));
        ops::gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(x.p), kK, t, nullptr,
                                              act.p, nullptr);
        std::vector<float> start(std::size_t(total) * t);
        for (auto& v : start) { v = normal(rng); }
        DeviceBuffer one(start.size() * sizeof(float)), grouped(one.bytes);
        one.copy_from_host(start.data(), one.bytes);
        grouped.copy_from_host(start.data(), grouped.bytes);
        std::vector<ops::detail::GgufVectorProduct> products;
        for (std::size_t i = 0, row = 0; i < std::size(parts); row += parts[i].rows, ++i) {
            ops::gguf::VectorOutput o;
            o.f32           = static_cast<float*>(one.p) + row * t;
            o.column_stride = parts[i].rows;
            o.epilogue      = parts[i].epilogue;
            const auto shape = gguf_block_shape(weights[i].qtype);
            ops::gguf::vector_product(ops::detail::gguf_type(weights[i].qtype), weights[i].qdata,
                                      std::int64_t(kK / shape.elements) * shape.bytes, weights[i].n,
                                      kK, act.p, t, o, nullptr);
            o.f32 = static_cast<float*>(grouped.p) + row * t;
            products.push_back({&weights[i], act.p, o});
        }
        if (t == 3) {
            // Captured, where the groups become parallel branches of the graph, after a direct run
            // (into a scratch copy) sets the launch facts the launchers keep.
            DeviceBuffer warm(one.bytes);
            warm.copy_from_host(start.data(), warm.bytes);
            std::vector<ops::detail::GgufVectorProduct> scratch = products;
            for (std::size_t i = 0; i < scratch.size(); ++i) {
                scratch[i].out.f32 = static_cast<float*>(warm.p) +
                                     (products[i].out.f32 - static_cast<float*>(grouped.p));
            }
            ops::detail::gguf_vector_project(scratch, t, nullptr);
            check(cudaDeviceSynchronize(), "warm-up");
            cudaStream_t stream = nullptr;
            cudaGraph_t graph   = nullptr;
            cudaGraphExec_t exec = nullptr;
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
            ops::detail::gguf_vector_project(products, t, stream);
            check(cudaStreamEndCapture(stream, &graph), "end capture");
            check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
            check(cudaGraphLaunch(exec, stream), "graph launch");
            check(cudaStreamSynchronize(stream), "graph");
            check(cudaGraphExecDestroy(exec), "exec destroy");
            check(cudaGraphDestroy(graph), "graph destroy");
            check(cudaStreamDestroy(stream), "stream destroy");
        } else {
            ops::detail::gguf_vector_project(products, t, nullptr);
        }
        check(cudaDeviceSynchronize(), "grouped vector project");
        std::vector<float> want(start.size()), got(start.size());
        one.copy_to_host(want.data(), one.bytes);
        grouped.copy_to_host(got.data(), grouped.bytes);
        if (std::memcmp(want.data(), got.data(), one.bytes) != 0) {
            std::cerr << "FAIL gguf_vector_project T=" << t
                      << " differs from one launch per product\n";
            ++failures;
        }
    }
    return failures;
}

// ops::linear_together over GGUF problems writes into every output the bytes of its own
// ops::linear call, in a workspace sized for the largest problem alone: Q8_0 (a DFlash2 drafter's
// projections) with 128-row tiles and without, BF16 and FP32 outputs, beside Q4_K and Q6_K
// problems that group by type, at widths of the vector kernels (1 to 8) and the matrix kernels.
int run_linear_together(std::uint32_t seed) {
    constexpr std::int32_t kK = 2048;
    const auto all = cases();
    const auto find = [&](QType qtype) -> const TypeCase& {
        for (const auto& c : all) {
            if (c.qtype == qtype) { return c; }
        }
        throw std::logic_error("linear_together: missing case");
    };
    struct Problem {
        QType qtype;
        std::int32_t rows;
        bool fp32;
    };
    const Problem problems[] = {
        {QType::GGUF_Q8_0, 512, false}, {QType::GGUF_Q8_0, 256, false},
        {QType::GGUF_Q8_0, 256, true},  {QType::GGUF_Q8_0, 96, false},
        {QType::GGUF_Q4_K, 384, true},  {QType::GGUF_Q8_0, 33, true},
        {QType::GGUF_Q6_K, 128, false}, {QType::GGUF_Q4_K, 70, false}};
    std::mt19937 rng(seed);
    std::vector<DeviceBuffer> blocks;
    std::vector<Weight> weights;
    for (const Problem& p : problems) {
        const auto host = random_blocks(find(p.qtype), p.rows, kK, rng);
        blocks.emplace_back(host.size());
        blocks.back().copy_from_host(host.data(), host.size());
        weights.push_back(gguf_weight(p.qtype, blocks.back().p, p.rows, kK));
    }
    std::normal_distribution<float> normal(0.0f, 1.0f);
    int failures = 0;
    for (const std::int32_t t : {1, 3, 5, 8, 9, 17, 40}) {
        std::vector<__nv_bfloat16> x_host(std::size_t(kK) * t);
        for (auto& v : x_host) { v = __float2bfloat16(normal(rng)); }
        DeviceBuffer x_buffer(x_host.size() * sizeof(__nv_bfloat16));
        x_buffer.copy_from_host(x_host.data(), x_buffer.bytes);
        const Tensor x(x_buffer.p, DType::BF16, {kK, t});
        std::size_t capacity = 0;
        for (const Problem& p : problems) {
            capacity = std::max(capacity,
                                ops::linear_workspace_capacity_bytes(
                                    p.qtype, p.rows, kK, ops::LinearPolicy::A16Only, t, t));
        }
        WorkspaceArena workspace(capacity);
        std::vector<DeviceBuffer> own, together;
        std::vector<Tensor> own_out, together_out;
        for (const Problem& p : problems) {
            const std::size_t bytes = std::size_t(p.rows) * t * (p.fp32 ? 4 : 2);
            own.emplace_back(bytes);
            together.emplace_back(bytes);
            check(cudaMemset(own.back().p, 0xff, bytes), "own fill");
            check(cudaMemset(together.back().p, 0xff, bytes), "together fill");
        }
        for (std::size_t i = 0; i < std::size(problems); ++i) {
            const DType dtype = problems[i].fp32 ? DType::FP32 : DType::BF16;
            own_out.push_back(Tensor(own[i].p, dtype, {problems[i].rows, t}));
            together_out.push_back(Tensor(together[i].p, dtype, {problems[i].rows, t}));
        }
        std::vector<ops::LinearInto> list;
        for (std::size_t i = 0; i < std::size(problems); ++i) {
            ops::linear(x, weights[i], own_out[i], ops::LinearPolicy::A16Only, workspace, nullptr);
            list.push_back({.weight = &weights[i], .out = &together_out[i]});
        }
        ops::linear_together(x, list, workspace, nullptr);
        check(cudaDeviceSynchronize(), "linear_together");
        if (workspace.used() != 0 || workspace.peak_used() > capacity) {
            std::cerr << "FAIL linear_together T=" << t << ": workspace " << workspace.peak_used()
                      << " of " << capacity << '\n';
            ++failures;
        }
        for (std::size_t i = 0; i < std::size(problems); ++i) {
            std::vector<std::uint8_t> want(own[i].bytes), got(together[i].bytes);
            own[i].copy_to_host(want.data(), want.size());
            together[i].copy_to_host(got.data(), got.size());
            if (want != got) {
                std::cerr << "FAIL linear_together T=" << t << " problem " << i
                          << " differs from its own linear call\n";
                ++failures;
            }
        }
        // The same bytes into the problems' rows of one output (LinearInto::row).
        for (const DType dtype : {DType::BF16, DType::FP32}) {
            const std::size_t element = dtype == DType::FP32 ? 4 : 2;
            std::int32_t rows         = 1;
            std::vector<ops::LinearInto> parts;
            std::vector<std::size_t> members;
            for (std::size_t i = 0; i < std::size(problems); ++i) {
                if (own_out[i].dtype != dtype) { continue; }
                parts.push_back({.weight = &weights[i], .row = rows});
                members.push_back(i);
                rows += problems[i].rows + 1;
            }
            DeviceBuffer joined(std::size_t(rows) * t * element);
            check(cudaMemset(joined.p, 0xff, joined.bytes), "joined fill");
            Tensor joined_out(joined.p, dtype, {rows, t});
            for (auto& part : parts) { part.out = &joined_out; }
            WorkspaceArena space(capacity + joined.bytes + 256);
            ops::linear_together(x, parts, space, nullptr);
            check(cudaDeviceSynchronize(), "linear_together parts");
            std::vector<std::uint8_t> want(joined.bytes, 0xff), got(joined.bytes);
            for (std::size_t i = 0; i < parts.size(); ++i) {
                std::vector<std::uint8_t> bytes(own[members[i]].bytes);
                own[members[i]].copy_to_host(bytes.data(), bytes.size());
                const std::size_t column = std::size_t(problems[members[i]].rows) * element;
                for (std::size_t j = 0; j < std::size_t(t); ++j) {
                    std::copy_n(bytes.data() + column * j, column,
                                want.data() + (j * rows + parts[i].row) * element);
                }
            }
            joined.copy_to_host(got.data(), got.size());
            if (want != got) {
                std::cerr << "FAIL linear_together parts T=" << t
                          << (dtype == DType::FP32 ? " fp32" : " bf16")
                          << " differ from the problems' own linear calls\n";
                ++failures;
            }
        }
    }
    return failures;
}

// A mixed-format GGUF's BF16 matrices beside its blocks, through the functions the families call:
// each BF16 row against an FP64 product of the exact values, each GGUF row with the bytes of its own
// gguf_linear call, in one FP32 or BF16 output, accumulated, and as either half of a SwiGLU; at
// widths of the vector and the matrix kernels, in a workspace of the size asked for. And token-table
// rows of both kinds, exact.
int run_bf16_mix(std::uint32_t seed, std::int32_t k) {
    using ops::detail::GgufEpilogue;
    constexpr std::int32_t kRows = 128;
    const TypeCase* q8 = nullptr;
    const auto all     = cases();
    for (const auto& c : all) {
        if (c.qtype == QType::GGUF_Q8_0) { q8 = &c; }
    }
    if (q8 == nullptr) { throw std::logic_error("bf16 mix: missing case"); }
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<__nv_bfloat16> dense(std::size_t(2 * kRows) * k);
    for (auto& v : dense) { v = __float2bfloat16(normal(rng) * 0.03f); }
    const auto blocks = random_blocks(*q8, kRows, k, rng);
    DeviceBuffer d_dense(dense.size() * 2), d_blocks(blocks.size());
    d_dense.copy_from_host(dense.data(), d_dense.bytes);
    d_blocks.copy_from_host(blocks.data(), blocks.size());
    const auto bf16 = [&](std::int32_t first, std::int32_t rows) {
        Weight w;
        w.qtype = QType::BF16;
        w.qdata = w.payload = static_cast<const __nv_bfloat16*>(d_dense.p) + std::int64_t(first) * k;
        w.n = w.shape[0] = w.padded_shape[0] = rows;
        w.k = w.shape[1] = w.padded_shape[1] = k;
        w.ndim = 2;
        return w;
    };
    const Weight upper = bf16(0, kRows), lower = bf16(kRows, kRows), both = bf16(0, 2 * kRows);
    const Weight block = gguf_weight(QType::GGUF_Q8_0, d_blocks.p, kRows, k);
    int failures       = 0;
    const auto fail    = [&](std::int32_t t, const std::string& what) {
        std::cerr << "FAIL bf16 mix K=" << k << " T=" << t << ": " << what << '\n';
        ++failures;
    };
    for (const std::int32_t t : {1, 3, 8, 9, 40, 130}) {
        std::vector<__nv_bfloat16> x_host(std::size_t(k) * t);
        for (auto& v : x_host) { v = __float2bfloat16(normal(rng)); }
        DeviceBuffer x_buffer(x_host.size() * 2);
        x_buffer.copy_from_host(x_host.data(), x_buffer.bytes);
        const Tensor x(x_buffer.p, DType::BF16, {k, t});
        std::vector<double> exact(std::size_t(2 * kRows) * t);
        for (std::int32_t c = 0; c < t; ++c) {
            for (std::int32_t row = 0; row < 2 * kRows; ++row) {
                double sum = 0;
                for (std::int32_t j = 0; j < k; ++j) {
                    sum += double(__bfloat162float(dense[std::size_t(row) * k + j])) *
                           double(__bfloat162float(x_host[std::size_t(c) * k + j]));
                }
                exact[std::size_t(c) * 2 * kRows + row] = sum;
            }
        }
        const ops::detail::GgufShape shapes[] = {{QType::BF16, kRows, k}, {QType::GGUF_Q8_0, kRows, k}};
        const ops::detail::GgufShape fused{QType::BF16, 2 * kRows, k};
        const std::size_t capacity =
            std::max({ops::detail::gguf_project_workspace_bytes(shapes, t, t),
                      ops::detail::gguf_swiglu_workspace_bytes(shapes[0], &shapes[1], t, t),
                      ops::detail::gguf_swiglu_workspace_bytes(shapes[1], &shapes[0], t, t),
                      ops::detail::gguf_swiglu_workspace_bytes(fused, nullptr, t, t)});
        WorkspaceArena workspace(capacity);
        // The GGUF rows alone.
        DeviceBuffer d_alone(std::size_t(kRows) * t * 4);
        Tensor alone_out(d_alone.p, DType::FP32, {kRows, t});
        ops::detail::gguf_linear(x, block, alone_out, workspace, nullptr);
        check(cudaDeviceSynchronize(), "bf16 mix alone");
        std::vector<float> alone(std::size_t(kRows) * t);
        d_alone.copy_to_host(alone.data(), d_alone.bytes);
        for (const bool fp32 : {true, false}) {
            for (const auto epilogue : {GgufEpilogue::Store, GgufEpilogue::Accumulate}) {
                // Rows [upper (BF16); block; lower (BF16)] of one output that starts at `start`.
                const std::size_t values = std::size_t(3 * kRows) * t;
                std::vector<float> start(values);
                std::vector<__nv_bfloat16> start16(values);
                for (std::size_t i = 0; i < values; ++i) {
                    start16[i] = __float2bfloat16(normal(rng));
                    start[i]   = __bfloat162float(start16[i]);
                }
                DeviceBuffer out(values * (fp32 ? 4 : 2));
                fp32 ? out.copy_from_host(start.data(), out.bytes)
                     : out.copy_from_host(start16.data(), out.bytes);
                Tensor tensor(out.p, fp32 ? DType::FP32 : DType::BF16, {3 * kRows, t});
                std::vector<ops::detail::GgufProduct> products;
                std::int32_t row = 0;
                for (const Weight* w : {&upper, &block, &lower}) {
                    ops::detail::GgufProduct p;
                    p.weight   = w;
                    p.row      = row;
                    p.epilogue = epilogue;
                    if (fp32) {
                        p.f32      = static_cast<float*>(out.p);
                        p.f32_rows = 3 * kRows;
                    } else {
                        p.out = &tensor;
                    }
                    products.push_back(p);
                    row += kRows;
                }
                ops::detail::gguf_project(x, products, workspace, nullptr);
                check(cudaDeviceSynchronize(), "bf16 mix");
                std::vector<float> got(values);
                if (fp32) {
                    out.copy_to_host(got.data(), out.bytes);
                } else {
                    std::vector<__nv_bfloat16> got16(values);
                    out.copy_to_host(got16.data(), out.bytes);
                    got = to_float(got16);
                }
                std::vector<float> dense_got;
                std::vector<double> dense_want;
                std::size_t wrong = 0;
                for (std::size_t c = 0; c < std::size_t(t); ++c) {
                    for (std::size_t i = 0; i < std::size_t(3 * kRows); ++i) {
                        const std::size_t at = c * 3 * kRows + i;
                        const float base     = epilogue == GgufEpilogue::Store ? 0.0f : start[at];
                        const std::size_t part = i / kRows, r = i % kRows;
                        if (part == 1) {
                            float want = base + alone[c * kRows + r];
                            if (!fp32) { want = __bfloat162float(__float2bfloat16(want)); }
                            wrong += got[at] != want;
                        } else {
                            dense_got.push_back(got[at]);
                            dense_want.push_back(
                                double(base) + exact[c * 2 * kRows + (part == 2 ? kRows : 0) + r]);
                        }
                    }
                }
                const Error e     = compare(dense_got, dense_want);
                const double most = fp32 ? 2e-6 : 4e-3;
                const std::string name = std::string(fp32 ? "fp32" : "bf16") +
                                         (epilogue == GgufEpilogue::Store ? " store" : " accumulate");
                if (wrong != 0) { fail(t, name + ": " + std::to_string(wrong) + " GGUF rows differ"); }
                if (!(e.relative_rms < most)) {
                    fail(t, name + ": BF16 rows rel " + std::to_string(e.relative_rms));
                }
            }
        }
        // SwiGLU: the fused BF16 parent, then BF16 as the gate or the up half beside blocks.
        const auto silu = [](double v) { return v / (1.0 + std::exp(-v)); };
        struct Form {
            const Weight* gate;
            const Weight* up;
        };
        for (const Form form : {Form{&both, nullptr}, Form{&upper, &block}, Form{&block, &lower}}) {
            DeviceBuffer out(std::size_t(kRows) * t * 2);
            Tensor tensor(out.p, DType::BF16, {kRows, t});
            ops::detail::gguf_swiglu(x, *form.gate, form.up, tensor, workspace, nullptr);
            check(cudaDeviceSynchronize(), "bf16 swiglu");
            std::vector<__nv_bfloat16> got(std::size_t(kRows) * t);
            out.copy_to_host(got.data(), out.bytes);
            std::vector<double> want(got.size());
            for (std::size_t c = 0; c < std::size_t(t); ++c) {
                for (std::size_t r = 0; r < std::size_t(kRows); ++r) {
                    const double hi = exact[c * 2 * kRows + r], lo = exact[c * 2 * kRows + kRows + r];
                    const double b = alone[c * kRows + r];
                    const double g = form.gate == &block ? b : hi;
                    const double u = form.up == &block ? b : lo;
                    want[c * kRows + r] = silu(g) * u;
                }
            }
            const Error e = compare(to_float(got), want);
            if (!(e.relative_rms < 4e-3)) {
                fail(t, "swiglu rel " + std::to_string(e.relative_rms));
            }
        }
        if (workspace.used() != 0 || workspace.peak_used() > capacity) {
            fail(t, "workspace " + std::to_string(workspace.peak_used()) + " of " +
                        std::to_string(capacity));
        }
    }
    // Token-table rows.
    const std::vector<std::int32_t> pick{0, 5, kRows - 1, 5};
    DeviceBuffer d_pick(pick.size() * 4), rows32(pick.size() * std::size_t(k + 16) * 4),
        rows16(pick.size() * std::size_t(k) * 2);
    d_pick.copy_from_host(pick.data(), d_pick.bytes);
    const auto decoded = host_decode(QType::GGUF_Q8_0, blocks);
    for (const Weight* table : {&upper, &block}) {
        const auto* ids = static_cast<const std::int32_t*>(d_pick.p);
        ops::detail::table_rows(*table, ids, std::int32_t(pick.size()), static_cast<float*>(rows32.p),
                                k + 16, nullptr);
        Tensor embedded(rows16.p, DType::BF16, {k, std::int32_t(pick.size())});
        ops::detail::gguf_embedding(*table, Tensor(d_pick.p, DType::I32, {std::int32_t(pick.size())}),
                                    embedded, nullptr);
        check(cudaDeviceSynchronize(), "table rows");
        std::vector<float> got32(pick.size() * std::size_t(k + 16));
        std::vector<__nv_bfloat16> got16(pick.size() * std::size_t(k));
        rows32.copy_to_host(got32.data(), rows32.bytes);
        rows16.copy_to_host(got16.data(), rows16.bytes);
        std::size_t wrong = 0;
        for (std::size_t i = 0; i < pick.size(); ++i) {
            for (std::int32_t j = 0; j < k; ++j) {
                const std::size_t at = std::size_t(pick[i]) * k + j;
                const float want = table == &upper ? __bfloat162float(dense[at]) : decoded[at];
                wrong += got32[i * (k + 16) + j] != want;
                wrong += __bfloat162float(got16[i * k + j]) !=
                         __bfloat162float(__float2bfloat16(want));
            }
        }
        if (wrong != 0) { fail(0, "table rows: " + std::to_string(wrong) + " values differ"); }
    }
    return failures;
}

// The graph edges between kernel and memset nodes, as (from, to) pairs of node indices in
// cudaGraphGetNodes order.
std::vector<std::pair<std::size_t, std::size_t>> graph_edges(cudaGraph_t graph,
                                                             std::vector<cudaGraphNode_t>& nodes) {
    std::size_t count = 0;
    check(cudaGraphGetNodes(graph, nullptr, &count), "graph nodes");
    nodes.resize(count);
    check(cudaGraphGetNodes(graph, nodes.data(), &count), "graph nodes");
    std::size_t edges = 0;
#if CUDART_VERSION >= 13000
    check(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &edges), "graph edges");
#else
    check(cudaGraphGetEdges(graph, nullptr, nullptr, &edges), "graph edges");
#endif
    std::vector<cudaGraphNode_t> from(edges), to(edges);
#if CUDART_VERSION >= 13000
    check(cudaGraphGetEdges(graph, from.data(), to.data(), nullptr, &edges), "graph edges");
#else
    check(cudaGraphGetEdges(graph, from.data(), to.data(), &edges), "graph edges");
#endif
    const auto index = [&](cudaGraphNode_t n) {
        return std::size_t(std::find(nodes.begin(), nodes.end(), n) - nodes.begin());
    };
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    for (std::size_t i = 0; i < edges; ++i) { pairs.emplace_back(index(from[i]), index(to[i])); }
    return pairs;
}

// gguf_vector_project with a product on a GraphBranch: launched directly it runs in stream order;
// captured between two memset nodes, its kernel depends only on the first memset, as the other
// product's does, and after GraphBranch::join the second memset depends on both kernels. Every
// output matches its product launched alone, bit for bit. K = 5120, IQ3_S, T = 1 and 3.
int run_branched_project(std::uint32_t seed) {
    constexpr std::int32_t kK = 5120;
    const TypeCase* c = nullptr;
    const auto all    = cases();
    for (const auto& x : all) {
        if (x.qtype == QType::GGUF_IQ3_S) { c = &x; }
    }
    if (c == nullptr) { throw std::logic_error("branched project: missing IQ3_S"); }
    constexpr std::int32_t kRows[] = {96, 64};
    std::mt19937 rng(seed);
    std::vector<DeviceBuffer> blocks;
    std::vector<Weight> weights;
    for (const std::int32_t rows : kRows) {
        const auto host = random_blocks(*c, rows, kK, rng);
        blocks.emplace_back(host.size());
        blocks.back().copy_from_host(host.data(), host.size());
        weights.push_back(gguf_weight(c->qtype, blocks.back().p, rows, kK));
    }
    std::normal_distribution<float> normal(0.0f, 1.0f);
    int failures = 0;
    for (const std::int32_t t : {1, 3}) {
        std::vector<__nv_bfloat16> x_host(std::size_t(kK) * t);
        for (auto& v : x_host) { v = __float2bfloat16(normal(rng)); }
        DeviceBuffer x(x_host.size() * sizeof(__nv_bfloat16));
        x.copy_from_host(x_host.data(), x_host.size() * sizeof(__nv_bfloat16));
        DeviceBuffer act(ops::gguf::vector_activation_bytes(kK, t));
        ops::gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(x.p), kK, t, nullptr,
                                              act.p, nullptr);
        const std::size_t floats = std::size_t(kRows[0] + kRows[1]) * t;
        DeviceBuffer want(floats * sizeof(float)), direct(want.bytes), captured(want.bytes);
        DeviceBuffer marks(64);
        const auto products_into = [&](DeviceBuffer& out, GraphBranch* branch) {
            std::vector<ops::detail::GgufVectorProduct> products;
            for (std::size_t i = 0, row = 0; i < weights.size(); row += kRows[i], ++i) {
                ops::gguf::VectorOutput o;
                o.f32           = static_cast<float*>(out.p) + row * t;
                o.column_stride = kRows[i];
                products.push_back({&weights[i], act.p, o, i == 1 ? branch : nullptr});
            }
            return products;
        };
        for (const auto& p : products_into(want, nullptr)) {
            const auto shape = gguf_block_shape(p.weight->qtype);
            ops::gguf::vector_product(ops::detail::gguf_type(p.weight->qtype), p.weight->qdata,
                                      std::int64_t(kK / shape.elements) * shape.bytes, p.weight->n,
                                      kK, act.p, t, p.out, nullptr);
        }
        GraphBranch eager;
        ops::detail::gguf_vector_project(products_into(direct, &eager), t, nullptr);
        eager.join(nullptr);
        check(cudaDeviceSynchronize(), "branched vector project");

        cudaStream_t stream  = nullptr;
        cudaGraph_t graph    = nullptr;
        cudaGraphExec_t exec = nullptr;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        GraphBranch branch;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        check(cudaMemsetAsync(marks.p, 0, 32, stream), "first memset");
        ops::detail::gguf_vector_project(products_into(captured, &branch), t, stream);
        branch.join(stream);
        check(cudaMemsetAsync(static_cast<std::byte*>(marks.p) + 32, 0, 32, stream),
              "second memset");
        check(cudaStreamEndCapture(stream, &graph), "end capture");
        std::vector<cudaGraphNode_t> nodes;
        const auto edges = graph_edges(graph, nodes);
        std::vector<std::size_t> kernels, memsets;
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            cudaGraphNodeType type{};
            check(cudaGraphNodeGetType(nodes[i], &type), "node type");
            (type == cudaGraphNodeTypeKernel ? kernels : memsets).push_back(i);
        }
        const auto edge = [&](std::size_t a, std::size_t b) {
            return std::find(edges.begin(), edges.end(), std::pair{a, b}) != edges.end();
        };
        bool shape = kernels.size() == 2 && memsets.size() == 2 && edges.size() == 4;
        if (shape) {
            // The first memset is the one no edge enters.
            std::size_t first = memsets[0], second = memsets[1];
            if (edge(kernels[0], first) || edge(kernels[1], first)) { std::swap(first, second); }
            shape = edge(first, kernels[0]) && edge(first, kernels[1]) &&
                    edge(kernels[0], second) && edge(kernels[1], second);
        }
        if (!shape) {
            std::cerr << "FAIL branched project T=" << t << ": " << kernels.size() << " kernels, "
                      << memsets.size() << " memsets, " << edges.size()
                      << " edges; the branch is not beside the other product\n";
            ++failures;
        }
        check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        check(cudaGraphLaunch(exec, stream), "graph launch");
        check(cudaStreamSynchronize(stream), "graph");
        check(cudaGraphExecDestroy(exec), "exec destroy");
        check(cudaGraphDestroy(graph), "graph destroy");
        check(cudaStreamDestroy(stream), "stream destroy");
        std::vector<float> a(floats), b(floats), g(floats);
        want.copy_to_host(a.data(), want.bytes);
        direct.copy_to_host(b.data(), direct.bytes);
        captured.copy_to_host(g.data(), captured.bytes);
        if (std::memcmp(a.data(), b.data(), want.bytes) != 0 ||
            std::memcmp(a.data(), g.data(), want.bytes) != 0) {
            std::cerr << "FAIL branched project T=" << t
                      << " differs from one launch per product\n";
            ++failures;
        }
    }
    return failures;
}

// A single 127 in each column has unit q8 scale. The matrix product then exposes every
// decoded trit and its scale exactly, including both halves of a 256-value weight step.
int ptq1_matrix_digits() {
    constexpr int rows = 256, k = 512;
    constexpr auto type = QType::GGUF_PTQ1_0;
    std::vector<std::uint8_t> bytes(rows * (k / 128) * 28);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < k / 128; ++b) {
            auto* block = bytes.data() + (r * (k / 128) + b) * 28;
            for (int i = 0; i < 26; ++i) {
                block[i] = static_cast<std::uint8_t>(r + 37 * i + 71 * b);
            }
            const __half scale = __float2half(float(1 + b + 4 * (r % 31)) / 128.0f);
            std::memcpy(block + 26, &scale, sizeof(scale));
        }
    }
    const auto decoded = host_decode(type, bytes);
    std::vector<__nv_bfloat16> input(k * k, __float2bfloat16(0.0f));
    for (int i = 0; i < k; ++i) { input[i * k + i] = __float2bfloat16(127.0f); }
    DeviceBuffer weights(bytes.size()), x(input.size() * sizeof(input[0]));
    weights.copy_from_host(bytes.data(), bytes.size());
    x.copy_from_host(input.data(), x.bytes);
    std::vector<float> output(rows * k);
    DeviceBuffer y(output.size() * sizeof(float));
    const Weight w = gguf_weight(type, weights.p, rows, k);
    Tensor in(x.p, DType::BF16, {k, k});
    Tensor out(y.p, DType::FP32, {rows, k});
    WorkspaceArena workspace(ops::linear_workspace_capacity_bytes(
        type, rows, k, ops::LinearPolicy::A16Only, 1, k));
    ops::linear(in, w, out, ops::LinearPolicy::A16Only, workspace, nullptr);
    check(cudaDeviceSynchronize(), "PTQ1_0 matrix digits");
    y.copy_to_host(output.data(), y.bytes);
    for (int c = 0; c < k; ++c) {
        for (int r = 0; r < rows; ++r) {
            if (output[c * rows + r] != 127.0f * decoded[r * k + c]) {
                std::cerr << "FAIL PTQ1_0 matrix digit at row " << r << " column " << c << '\n';
                return 1;
            }
        }
    }
    return 0;
}

// Column j of a PTQ1_0 vector product is the same at every width one kernel takes: a column's
// arithmetic does not depend on the other columns. K = 5120 and 17408 at 96 rows, every width from
// the kernel's first (2 where the tensor cores take 2 to 20 columns and one column the lane kernel,
// else 1) to the type's vector width.
int first_column_width(int most) { return most > 8 ? 2 : 1; }

int run_column_widths(const TypeCase& c, std::uint32_t seed) {
    const auto type   = ops::detail::gguf_type(c.qtype);
    const int most    = ops::gguf::vector_columns(type);
    constexpr int kRows = 96;
    int failures      = 0;
    for (const std::int32_t kK : {5120, 17408}) {
        std::mt19937 rng(seed + kK);
        const auto host_blocks = random_blocks(c, kRows, kK, rng);
        DeviceBuffer blocks(host_blocks.size());
        blocks.copy_from_host(host_blocks.data(), host_blocks.size());
        const std::int64_t row_bytes = std::int64_t(kK / 128) * 28;
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::vector<__nv_bfloat16> x_host(std::size_t(kK) * most);
        for (auto& v : x_host) { v = __float2bfloat16(normal(rng)); }
        DeviceBuffer x_device(x_host.size() * sizeof(__nv_bfloat16));
        x_device.copy_from_host(x_host.data(), x_host.size() * sizeof(__nv_bfloat16));
        DeviceBuffer act(ops::gguf::vector_activation_bytes(kK, most));
        DeviceBuffer out(std::size_t(kRows) * most * sizeof(float));
        const auto run = [&](int t) {
            ops::gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(x_device.p), kK,
                                                  t, nullptr, act.p, nullptr,
                                                  ops::gguf::vector_activation_transposed(type, t));
            ops::gguf::VectorOutput o;
            o.f32           = static_cast<float*>(out.p);
            o.column_stride = kRows;
            ops::gguf::vector_product(type, blocks.p, row_bytes, kRows, kK, act.p, t, o, nullptr);
            check(cudaDeviceSynchronize(), "column widths");
            std::vector<float> host(std::size_t(kRows) * t);
            out.copy_to_host(host.data(), host.size() * sizeof(float));
            return host;
        };
        const auto widest = run(most);
        for (int t = first_column_width(most); t < most; ++t) {
            const auto got = run(t);
            if (std::memcmp(got.data(), widest.data(), got.size() * sizeof(float)) != 0) {
                std::cerr << "FAIL " << c.name << " K=" << kK << " T=" << t
                          << " columns differ from the same columns at T=" << most << '\n';
                ++failures;
            }
        }
        int device = 0;
        cudaDeviceProp properties{};
        check(cudaGetDevice(&device), "PTQ1_0 device");
        check(cudaGetDeviceProperties(&properties, device), "PTQ1_0 device properties");
        if (properties.major == 8 && properties.minor == 6) {
            for (int t = 1; t <= most; ++t) {
                const auto reference = run(t);
                const ops::DeviceRouteForce force("gguf_vector/ptq1_0", "staged");
                const auto staged = run(t);
                if (std::memcmp(reference.data(), staged.data(), staged.size() * sizeof(float))) {
                    std::cerr << "FAIL PTQ1_0 staged K=" << kK << " T=" << t << '\n';
                    ++failures;
                }
            }
        }
    }
    return failures;
}

// The token-table gather reading its table in place from page-locked host memory mapped into the
// device (`--embedding-residency host`), at the Qwen3.8-27B width: the rows must be bit for bit the
// ones the same gather reads from a device copy, which are the exact weights rounded to BF16, in a
// direct launch and in a replayed CUDA graph. `vocabulary` rows tile a random 4096-row block.
int run_mapped_table(const TypeCase& c, std::uint32_t seed, std::int32_t vocabulary) {
    constexpr std::int32_t kK       = 5120;
    constexpr std::int32_t kDistinct = 4096;
    std::mt19937 rng(seed);
    int failures = 0;

    const auto distinct           = random_blocks(c, kDistinct, kK, rng);
    const auto block              = gguf_block_shape(c.qtype);
    const std::int64_t row_bytes  = std::int64_t(kK / block.elements) * block.bytes;
    const std::size_t table_bytes = std::size_t(vocabulary) * row_bytes;
    HostPages host(table_bytes);
    for (std::size_t offset = 0; offset < table_bytes; offset += distinct.size()) {
        std::memcpy(host.data() + offset, distinct.data(),
                    std::min(distinct.size(), table_bytes - offset));
    }
    host.pin(true);
    void* alias = nullptr;
    check(cudaHostGetDevicePointer(&alias, host.data(), 0), "map the host table");
    DeviceBuffer device_table(table_bytes);
    device_table.copy_from_host(host.data(), table_bytes);
    const Weight mapped   = gguf_weight(c.qtype, alias, vocabulary, kK);
    const Weight resident = gguf_weight(c.qtype, device_table.p, vocabulary, kK);

    constexpr std::int32_t kMaxT = 2048;
    DeviceBuffer ids_device(kMaxT * sizeof(std::int32_t));
    DeviceBuffer from_host(std::size_t(kK) * kMaxT * sizeof(__nv_bfloat16));
    DeviceBuffer from_device(from_host.bytes);
    DeviceBuffer exact_device(std::size_t(kK) * kMaxT * sizeof(float));
    std::vector<__nv_bfloat16> got(std::size_t(kK) * kMaxT);
    std::vector<__nv_bfloat16> want(got.size());
    std::vector<float> exact(got.size());
    std::uniform_int_distribution<std::int32_t> row(0, vocabulary - 1);
    const auto draw_ids = [&](std::int32_t t) {
        std::vector<std::int32_t> ids(t);
        for (auto& id : ids) { id = row(rng); }
        // The table's first and last rows, and a repeat.
        ids[0] = vocabulary - 1;
        if (t > 1) { ids[1] = 0; }
        if (t > 2) { ids[2] = ids[0]; }
        ids_device.copy_from_host(ids.data(), ids.size() * sizeof(std::int32_t));
        return ids;
    };
    const auto compare_rows = [&](const std::string& label, std::int32_t t) {
        const std::size_t count = std::size_t(kK) * t;
        from_host.copy_to_host(got.data(), count * sizeof(__nv_bfloat16));
        from_device.copy_to_host(want.data(), count * sizeof(__nv_bfloat16));
        exact_device.copy_to_host(exact.data(), count * sizeof(float));
        if (std::memcmp(got.data(), want.data(), count * sizeof(__nv_bfloat16)) != 0) {
            std::cerr << "FAIL " << c.name << ' ' << label << ": host-table rows differ from the "
                      << "device table's\n";
            ++failures;
            return;
        }
        for (std::size_t i = 0; i < count; ++i) {
            if (__bfloat162float(got[i]) != __bfloat162float(__float2bfloat16(exact[i]))) {
                std::cerr << "FAIL " << c.name << ' ' << label << ": element " << i
                          << " is not the exact weight rounded to BF16\n";
                ++failures;
                return;
            }
        }
    };
    const auto launch = [&](const Weight& table, DeviceBuffer& out, std::int32_t t,
                            cudaStream_t stream) {
        Tensor ids(ids_device.p, DType::I32, {t});
        Tensor rows(out.p, DType::BF16, {kK, t});
        ops::embedding(ids, table, rows, stream);
    };
    const auto oracle = [&](std::int32_t t) {
        ops::gguf::dequantize_rows(ops::detail::gguf_type(c.qtype), device_table.p, row_bytes, kK,
                                   static_cast<const std::int32_t*>(ids_device.p), t,
                                   static_cast<float*>(exact_device.p), kK, nullptr);
    };

    for (const std::int32_t t : {1, 7, 128, kMaxT}) {
        (void)draw_ids(t);
        launch(mapped, from_host, t, nullptr);
        launch(resident, from_device, t, nullptr);
        oracle(t);
        check(cudaDeviceSynchronize(), "mapped embedding");
        compare_rows("T=" + std::to_string(t), t);
    }

    // A decode graph captures the gather once and replays it with new ids each round.
    constexpr std::int32_t kGraphT = 8;
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec  = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    launch(mapped, from_host, kGraphT, stream);
    check(cudaStreamEndCapture(stream, &graph), "end capture");
    check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    for (int round = 0; round < 3; ++round) {
        (void)draw_ids(kGraphT);
        check(cudaGraphLaunch(exec, stream), "replay");
        check(cudaStreamSynchronize(stream), "replay");
        launch(resident, from_device, kGraphT, nullptr);
        oracle(kGraphT);
        check(cudaDeviceSynchronize(), "graph reference");
        compare_rows("graph round " + std::to_string(round), kGraphT);
    }
    check(cudaGraphExecDestroy(exec), "destroy graph");
    check(cudaGraphDestroy(graph), "destroy graph");
    check(cudaStreamDestroy(stream), "destroy stream");
    return failures;
}

int q8_vector_warps() {
    namespace g        = ops::gguf;
    constexpr auto key       = "gguf_vector/q8_0";
    constexpr auto fused_key = "gguf_vector_fused/q8_0";
    for (const int k : {32, 96, 288, 1056, 2304}) {
        const int stride = (k / 32) * 34;
        std::vector<std::uint8_t> bytes(2 * 255 * stride + 2);
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = i % 34 == 3 ? 0x34 : static_cast<std::uint8_t>(i * 73 + i / 37);
        }
        DeviceBuffer weights(bytes.size());
        weights.copy_from_host(bytes.data(), bytes.size());
        std::vector<__nv_bfloat16> x(k * 8);
        for (int i = 0; i < k * 8; ++i) { x[i] = __float2bfloat16((i % 59 - 29) * 0.125f); }
        DeviceBuffer input(x.size() * 2), act(g::vector_activation_bytes(k, 8));
        input.copy_from_host(x.data(), x.size() * 2);
        for (int t = 1; t <= 8; ++t) {
            g::quantize_vector_activation(static_cast<const __nv_bfloat16*>(input.p), k, t, nullptr,
                                          act.p, nullptr);
            for (const int rows : {1, 3, 7, 17, 255}) {
                const std::size_t size = rows * t * sizeof(float);
                DeviceBuffer out(size);
                std::vector<float> reference(rows * t), values(rows * t);
                for (const char* name : {"", "w1", "aligned_w1"}) {
                    const ops::DeviceRouteForce force(key, name);
                    out.fill(*name ? 0xff : 0);
                    g::vector_product(
                        g::GgmlType::Q8_0, static_cast<const std::uint8_t*>(weights.p) + 2, stride,
                        rows, k, act.p, t,
                        {.f32 = static_cast<float*>(out.p), .column_stride = rows}, nullptr);
                    out.copy_to_host(values.data(), size);
                    if (!*name) { reference = values; }
                    if (std::memcmp(values.data(), reference.data(), size) != 0) {
                        std::cerr << "FAIL " << key << " " << name << " " << rows << "x" << k
                                  << " T=" << t << '\n';
                        return 1;
                    }
                }
                const std::size_t fused_size = rows * t * sizeof(std::uint16_t);
                DeviceBuffer fused_out(fused_size);
                std::vector<std::uint16_t> fused_ref(rows * t), fused_val(rows * t);
                for (const char* name : {"", "w1", "aligned_w1"}) {
                    const ops::DeviceRouteForce force(fused_key, name);
                    fused_out.fill(*name ? 0xff : 0);
                    g::vector_swiglu(g::GgmlType::Q8_0,
                                     static_cast<const std::uint8_t*>(weights.p) + 2, stride, rows,
                                     k, act.p, t, static_cast<__nv_bfloat16*>(fused_out.p), rows,
                                     nullptr);
                    fused_out.copy_to_host(fused_val.data(), fused_size);
                    if (!*name) { fused_ref = fused_val; }
                    if (std::memcmp(fused_val.data(), fused_ref.data(), fused_size) != 0) {
                        std::cerr << "FAIL " << fused_key << " " << name << " " << rows << "x" << k
                                  << " T=" << t << '\n';
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}

// Exercise the actual Q8_0 row strides and K loops of the target and the drafter. Vary the
// block scales and signed codes on both sides. Power-of-two scales keep these sums exact in
// FP32; compute the independent references in FP64 for the seven distinct weight rows.
int q8_projection_rows() {
    namespace g            = ops::gguf;
    constexpr int patterns = 7;
    int failures           = 0;
    std::vector<g::ProjectionShape> shapes(std::begin(g::kQ8Projections),
                                           std::end(g::kQ8Projections));
    // Include the remaining K loops of the format-wide calibration, outside the shape table.
    shapes.push_back({1792, 5120, {}});
    shapes.push_back({5120, 8192, {}});
    for (const auto& shape : shapes) {
        const int rows = shape.rows, k = shape.k, blocks = k / 32;
        const std::int64_t row_bytes = std::int64_t(blocks) * 34;
        std::vector<std::uint8_t> weights(row_bytes * rows);
        const auto wcode  = [](int row, int i) { return ((i * 3 + i / 13 + row * 7) % 31) - 15; };
        const auto wscale = [](int row, int block) {
            return std::ldexp(1.0F, (row + block) % 4 - 2);
        };
        const auto xcode  = [](int col, int i) { return ((i * 5 + i / 7 + col * 3) % 23) - 11; };
        const auto xscale = [](int col, int block) {
            return std::ldexp(1.0F, (col + block) % 3 - 1);
        };
        for (int row = 0; row < rows; ++row) {
            auto* dst = weights.data() + row_bytes * row;
            if (row >= patterns) {
                std::memcpy(dst, weights.data() + row_bytes * (row % patterns), row_bytes);
                continue;
            }
            for (int b = 0; b < blocks; ++b) {
                const __half scale = __float2half(wscale(row, b));
                std::memcpy(dst + 34 * b, &scale, 2);
                for (int i = 0; i < 32; ++i) {
                    dst[34 * b + 2 + i] = std::uint8_t(wcode(row, 32 * b + i));
                }
            }
        }
        DeviceBuffer weight(weights.size());
        weight.copy_from_host(weights.data(), weights.size());
        for (int width = 1; width <= 8; ++width) {
            std::vector<std::uint8_t> activation(g::vector_activation_bytes(k, width));
            const auto offset = g::vector_activation_scales_offset(k, width);
            std::vector<double> reference(width * patterns);
            for (int col = 0; col < width; ++col) {
                for (int b = 0; b < blocks; ++b) {
                    const float scale = xscale(col, b);
                    int sum           = 0;
                    for (int i = 0; i < 32; ++i) {
                        const int d = 32 * b + i, value = xcode(col, d);
                        activation[col * k + d] = std::uint8_t(value);
                        sum += value;
                        for (int row = 0; row < patterns; ++row) {
                            reference[col * patterns + row] +=
                                double(wscale(row, b)) * wcode(row, d) * scale * value;
                        }
                    }
                    const __half2 ds = __floats2half2_rn(scale, scale * sum);
                    std::memcpy(activation.data() + offset + 4 * (col * blocks + b), &ds, 4);
                }
            }
            DeviceBuffer input(activation.size()),
                output(std::size_t(rows) * width * sizeof(float));
            input.copy_from_host(activation.data(), activation.size());
            const auto verify = [&](std::string_view key, const char* route) {
                const ops::DeviceRouteForce force(std::string(key), route);
                output.fill(0xff);
                g::vector_product(g::GgmlType::Q8_0, weight.p, row_bytes, rows, k, input.p, width,
                                  {.f32 = static_cast<float*>(output.p), .column_stride = rows},
                                  nullptr);
                std::vector<float> actual(rows * width);
                output.copy_to_host(actual.data(), actual.size() * sizeof(float));
                for (int i = 0; i < rows * width; ++i) {
                    if (actual[i] != reference[(i / rows) * patterns + (i % rows) % patterns]) {
                        std::cerr << "FAIL " << key << " " << route << " " << rows << "x" << k
                                  << " T=" << width << " output " << i << '\n';
                        ++failures;
                        break;
                    }
                }
            };
            // Test the format and shape schedules separately. A shape override wins at dispatch.
            for (const char* route : {"w1", "aligned_w1"}) { verify("gguf_vector/q8_0", route); }
            if (!shape.key.empty() && (width == 3 || width == 8)) {
                for (const char* route : {"static_k", "aligned_r2", "aligned_r4"}) {
                    verify(shape.key, route);
                }
            }
        }
    }
    return failures;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        int failures      = 0;
        std::uint32_t seed = 9001;
        for (const auto& c : cases()) {
            const bool cooperative = c.qtype == QType::GGUF_Q4_K || c.qtype == QType::GGUF_Q5_K ||
                                     c.qtype == QType::GGUF_Q6_K;
            for (const std::string_view schedule :
                 cooperative ? std::vector<std::string_view>{"scalar", "cooperative"}
                             : std::vector<std::string_view>{""}) {
                std::optional<ops::DeviceRouteForce> force;
                if (!schedule.empty()) {
                    force.emplace("gguf_vector/" + std::string(c.name), std::string(schedule));
                }
                for (const std::int32_t k : {1536, 2560, 2816, 2112, 704}) {
                    if (k % gguf_block_shape(c.qtype).elements != 0) { continue; }
                    const int f = run_type(c, seed++, k);
                    std::cout << (f == 0 ? "OK   " : "FAIL ") << "gguf " << c.name << " K=" << k
                              << (schedule.empty() ? "" : " ") << schedule << '\n';
                    failures += f;
                }
            }
        }
        for (const auto& c : cases()) {
            for (const auto [k, first] :
                 {std::pair{2304, 201}, std::pair{2304, 9000}, std::pair{2304, 20000},
                  std::pair{5120, 201}, std::pair{5120, 9000}}) {
                if (k % gguf_block_shape(c.qtype).elements != 0) { continue; }
                const int f = run_jobs(c, seed++, k, first);
                std::cout << (f == 0 ? "OK   " : "FAIL ") << "gguf " << c.name << " vector_products K="
                          << k << " rows " << first << "\n";
                failures += f;
            }
        }
        {
            const int f = run_grouped_project(seed++);
            std::cout << (f == 0 ? "OK   " : "FAIL ") << "gguf_vector_project grouped by type\n";
            failures += f;
        }
        {
            const int f = run_branched_project(seed++);
            std::cout << (f == 0 ? "OK   " : "FAIL ") << "gguf_vector_project on a graph branch\n";
            failures += f;
        }
        {
            const int f = run_linear_together(seed++);
            std::cout << (f == 0 ? "OK   " : "FAIL ") << "linear_together over GGUF problems\n";
            failures += f;
        }
        for (const std::int32_t k : {2816, 2112, 704}) {
            const int f = run_bf16_mix(seed++, k);
            std::cout << (f == 0 ? "OK   " : "FAIL ") << "BF16 matrices beside blocks K=" << k << '\n';
            failures += f;
        }
        // The latent widths of Edge0's routed experts: gate and up K = 1792 (145B) or 1280 (120B) in
        // NVFP4 or Q3_K, down K = 640 in NVFP4 or IQ4_NL.
        for (const auto& c : cases()) {
            if (c.qtype != QType::GGUF_NVFP4 && c.qtype != QType::GGUF_Q3_K &&
                c.qtype != QType::GGUF_IQ4_NL) {
                continue;
            }
            for (const std::int32_t k : {1792, 1280, 640}) {
                const bool down = k == 640;
                if ((c.qtype == QType::GGUF_Q3_K && down) || (c.qtype == QType::GGUF_IQ4_NL && !down)) {
                    continue;
                }
                const int f = run_type(c, seed++, k);
                std::cout << (f == 0 ? "OK   " : "FAIL ") << "gguf " << c.name << " K=" << k << '\n';
                failures += f;
            }
        }
        for (const std::string_view schedule : {"", "async"}) {
            ops::DeviceRouteForce force("gguf_matrix/q4_k", std::string(schedule));
            for (const auto& c : cases()) {
                if (c.qtype != QType::GGUF_Q4_K) { continue; }
                for (const std::int32_t k : {2560, 5120}) {
                    const int f = run_type(c, seed++, k);
                    std::cout << (f == 0 ? "OK   " : "FAIL ") << "gguf " << c.name << " K=" << k
                              << " matrix " << (schedule.empty() ? "compiled" : schedule) << '\n';
                    failures += f;
                }
            }
        }
        // PTQ1_0 at Ternary Bonsai 2.5's widths and at 32 blocks a row: the vector kernel's lanes a
        // row set are 8, 16 and 32 there (ggml_bridge_ptq1.cuh), and the matrix kernel's compiled and
        // asynchronous tile loops.
        for (const std::string_view schedule : {"", "async"}) {
            ops::DeviceRouteForce force("gguf_matrix/ptq1_0", std::string(schedule));
            failures += ptq1_matrix_digits();
            for (const auto& c : cases()) {
                if (c.qtype != QType::GGUF_PTQ1_0) { continue; }
                for (const std::int32_t k : {5120, 6144, 4096}) {
                    if (!schedule.empty() && k != 5120) { continue; }
                    const int f = run_type(c, seed++, k);
                    std::cout << (f == 0 ? "OK   " : "FAIL ") << "gguf " << c.name << " K=" << k
                              << " matrix " << (schedule.empty() ? "compiled" : schedule) << '\n';
                    failures += f;
                }
            }
        }
        failures += q8_vector_warps();
        failures += q8_projection_rows();
        for (const auto& c : cases()) {
            if (c.qtype != QType::GGUF_Q8_0) { continue; }
            constexpr std::array<std::int32_t, 7> widths{1, 2, 3, 5, 7, 8, 9};
            for (const char* route : {"w1", "aligned_w1"}) {
                const ops::DeviceRouteForce force("gguf_vector/q8_0", route);
                const ops::DeviceRouteForce force_fused("gguf_vector_fused/q8_0", route);
                failures += run_type(c, seed, 2048, 256, widths);
            }
        }
        for (const auto& c : cases()) {
            if (c.qtype != QType::GGUF_Q4_0 && c.qtype != QType::GGUF_Q5_0) { continue; }
            constexpr std::array<std::int32_t, 7> widths{1, 2, 3, 5, 7, 8, 9};
            const ops::DeviceRouteForce force(
                c.qtype == QType::GGUF_Q4_0 ? "gguf_vector/q4_0" : "gguf_vector/q5_0", "w1");
            failures += run_type(c, seed, 2048, 256, widths);
        }
        for (const auto& c : cases()) {
            if (c.qtype != QType::GGUF_Q5_K) { continue; }
            ops::DeviceRouteForce force("gguf_projection/q5_k/12288x2048", "static_k");
            const std::array<std::int32_t, 2> widths{3, 8};
            failures += run_type(c, seed++, 2048, 12288, widths);
        }
        // PTQ1_0's vector kernels at rows that are no whole number of their row groups (32 rows, 16
        // of a fused product, two of the lane kernel's row sets) at K = 384, fewer blocks than the
        // tensor-core form has warps, and K = 17408, the 27B's down product, at the widths they take.
        for (const auto& c : cases()) {
            if (c.qtype != QType::GGUF_PTQ1_0) { continue; }
            const int most = ops::gguf::vector_columns(ops::detail::gguf_type(c.qtype));
            std::vector<std::int32_t> widths;
            for (const std::int32_t t : {1, 2, 4, 8, 9, 16, 17, 20}) {
                if (t <= most) { widths.push_back(t); }
            }
            for (const auto [k, rows] : {std::pair{384, 23}, std::pair{17408, 201}}) {
                const int f = run_type(c, seed++, k, rows, widths);
                std::cout << (f == 0 ? "OK   " : "FAIL ") << "gguf " << c.name << " K=" << k
                          << " rows " << rows << " T<=" << widths.back() << '\n';
                failures += f;
            }
            const int f = run_column_widths(c, seed++);
            std::cout << (f == 0 ? "OK   " : "FAIL ") << "gguf " << c.name << " columns equal at T="
                      << first_column_width(most) << ".." << most << '\n';
            failures += f;
        }
        // --gguf-shared-scales: one activation scale per 128 values, against the same oracle.
        ops::gguf::set_matrix_shared_scales(true);
        for (const auto& c : cases()) {
            const std::int32_t widths[] = {9, 17, 40, 70, 257};
            const std::int32_t k        = 2816;
            if (k % gguf_block_shape(c.qtype).elements != 0) { continue; }
            const int f = run_type(c, seed++, k, 256, widths);
            std::cout << (f == 0 ? "OK   " : "FAIL ") << "gguf " << c.name << " shared scales"
                      << (ops::gguf::matrix_shares_scales(ops::detail::gguf_type(c.qtype), 70) ? ""
                                                                                          : " (no form)")
                      << '\n';
            failures += f;
        }
        ops::gguf::set_matrix_shared_scales(false);
        // Rows that are no whole number of the matrix kernel's 128-row tiles: Qwen4-35B-A3B's Gated
        // DeltaNet a and b projections (32 rows over K = 2048) and 200 rows. Up to 64 columns they
        // loop the vector kernel, above that they take the dequantized BF16 GEMM, in every format.
        for (const auto& c : cases()) {
            if (2048 % gguf_block_shape(c.qtype).elements != 0) { continue; }
            for (const std::int32_t rows : {32, 200}) {
                const int f = run_type(c, seed++, 2048, rows);
                std::cout << (f == 0 ? "OK   " : "FAIL ") << "gguf " << c.name << " K=2048 rows "
                          << rows << '\n';
                failures += f;
            }
        }
        // A matrix large enough that an sm_86 device computes the 8 columns past the first 128 in a
        // launch of their own.
        for (const auto& c : cases()) {
            if (c.qtype != QType::GGUF_IQ3_XXS) { continue; }
            const std::int32_t widths[] = {136};
            const int f = run_type(c, seed++, 6144, 4096, widths);
            std::cout << (f == 0 ? "OK   " : "FAIL ") << "gguf " << c.name << " 4096x6144 T=136\n";
            failures += f;
        }
        // The local Qwen3.8-27B artifact's IQ2_S table at its full vocabulary; the other formats
        // a 27B GGUF conversion may store its table in, over a smaller one.
        for (const auto& c : cases()) {
            const bool iq2_s = c.qtype == QType::GGUF_IQ2_S;
            if (!iq2_s && c.qtype != QType::GGUF_Q8_0 && c.qtype != QType::GGUF_Q4_K &&
                c.qtype != QType::GGUF_Q6_K && c.qtype != QType::GGUF_IQ3_S) {
                continue;
            }
            const int f = run_mapped_table(c, seed++, iq2_s ? 248320 : 8192);
            std::cout << (f == 0 ? "OK   " : "FAIL ") << "gguf " << c.name
                      << " embedding from mapped host memory\n";
            failures += f;
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " GGUF Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "GGUF Linear: " << error.what() << '\n';
        return 1;
    }
}
