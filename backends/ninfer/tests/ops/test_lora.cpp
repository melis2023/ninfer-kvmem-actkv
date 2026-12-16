// The draft pass's LoRA product against its host oracle: z = A x, then
// y += scale * B z, for a few sizes on the GPU and in double precision on the
// host.

#include "ninfer/ops/lora.h"

#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// The kernel reads BF16 operands, so the oracle rounds its inputs the same way.
float round_bf16(float value) {
    const __nv_bfloat16 rounded = __float2bfloat16_rn(value);
    return __bfloat162float(rounded);
}

struct Case {
    int in, rank, out, tokens;
    float scale;
    bool bf16_out = false;
};

int run(const Case& c) {
    std::mt19937 rng(20261217U + static_cast<unsigned>(c.in));
    std::normal_distribution<float> normal(0.0f, 0.5f);

    std::vector<float> x(static_cast<std::size_t>(c.in) * c.tokens);
    std::vector<float> a(static_cast<std::size_t>(c.rank) * c.in);
    std::vector<float> b(static_cast<std::size_t>(c.out) * c.rank);
    std::vector<float> y0(static_cast<std::size_t>(c.out) * c.tokens);
    for (auto& v : x) { v = normal(rng); }
    for (auto& v : a) { v = normal(rng); }
    for (auto& v : b) { v = normal(rng); }
    for (auto& v : y0) { v = normal(rng); }

    // Host oracle in double: z = A x, y = y0 + scale * B z.
    std::vector<double> z(static_cast<std::size_t>(c.rank) * c.tokens, 0.0);
    std::vector<double> y(y0.begin(), y0.end());
    for (int r = 0; r < c.rank; ++r) {
        for (int t = 0; t < c.tokens; ++t) {
            double sum = 0.0;
            for (int i = 0; i < c.in; ++i) {
                sum += static_cast<double>(round_bf16(a[r * c.in + i])) *
                       static_cast<double>(round_bf16(x[i * c.tokens + t]));
            }
            z[r * c.tokens + t] = sum;
        }
    }
    for (int o = 0; o < c.out; ++o) {
        for (int t = 0; t < c.tokens; ++t) {
            double sum = 0.0;
            for (int r = 0; r < c.rank; ++r) {
                sum += static_cast<double>(round_bf16(b[o * c.rank + r])) * z[r * c.tokens + t];
            }
            y[o * c.tokens + t] += static_cast<double>(c.scale) * sum;
        }
    }

    // The kernels read BF16 operands: upload the rounded values, not the FP32 ones.
    const auto to_bf16 = [](const std::vector<float>& values) {
        std::vector<__nv_bfloat16> out(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
            out[i] = __float2bfloat16_rn(values[i]);
        }
        return out;
    };
    const std::vector<__nv_bfloat16> xb = to_bf16(x), ab = to_bf16(a), bb = to_bf16(b);
    GuardedDeviceBuffer xd(xb.size() * 2), ad(ab.size() * 2), bd(bb.size() * 2),
        yd(y0.size() * (c.bf16_out ? 2 : 4)), zd(z.size() * 4);
    xd.copy_from_host(xb.data(), xd.bytes());
    ad.copy_from_host(ab.data(), ad.bytes());
    bd.copy_from_host(bb.data(), bd.bytes());
    if (c.bf16_out) {
        std::vector<__nv_bfloat16> yb(y0.size());
        for (std::size_t i = 0; i < y0.size(); ++i) { yb[i] = __float2bfloat16_rn(y0[i]); }
        yd.copy_from_host(yb.data(), yd.bytes());
        yd.copy_to_host(yb.data(), yd.bytes());
        for (std::size_t i = 0; i < y0.size(); ++i) { y0[i] = __bfloat162float(yb[i]); }
    } else {
        yd.copy_from_host(y0.data(), yd.bytes());
    }

    Tensor xv(xd.data(), DType::BF16, {c.in, c.tokens});
    Tensor av(ad.data(), DType::BF16, {c.rank, c.in});
    Tensor bv(bd.data(), DType::BF16, {c.out, c.rank});
    Tensor yv(yd.data(), c.bf16_out ? DType::BF16 : DType::FP32, {c.out, c.tokens});
    Tensor zv(zd.data(), DType::FP32, {c.rank, c.tokens});
    ops::lora_apply(xv, av, bv, yv, zv, c.scale, nullptr);
    cuda_check(cudaDeviceSynchronize(), "lora sync");

    std::vector<float> got(y0.size());
    if (c.bf16_out) {
        std::vector<__nv_bfloat16> rounded(y0.size());
        yd.copy_to_host(rounded.data(), yd.bytes());
        for (std::size_t i = 0; i < rounded.size(); ++i) { got[i] = __bfloat162float(rounded[i]); }
    } else {
        yd.copy_to_host(got.data(), yd.bytes());
    }
    double error = 0.0, signal = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - y[i];
        error += d * d;
        signal += y[i] * y[i];
    }
    const double sqnr = 10.0 * std::log10(signal / (error + 1e-30));
    std::cout << "  in " << c.in << " rank " << c.rank << " out " << c.out << " tokens "
              << c.tokens << ": sqnr " << sqnr << " dB\n";
    return sqnr >= (c.bf16_out ? 35.0 : 60.0) ? 0 : 1;
}

int run_plan() {
    const std::vector<std::string> modules = {
        "model.layers.11.self_attn.o_proj",
        "model.layers.0.linear_attn.out_proj",
        "model.layers.1.linear_attn.out_proj",
    };
    const auto layers = ops::parse_lora_layers(modules);
    int failures      = 0;
    const std::vector<ops::LoraLayer> expected = {
        {0, ops::LoraModule::LinearAttentionOutput},
        {1, ops::LoraModule::LinearAttentionOutput},
        {11, ops::LoraModule::AttentionOutput},
    };
    if (layers != expected) {
        std::cout << "  FAIL: module plan differs from the expected layers\n";
        ++failures;
    }
    for (const std::string& bad : {std::string("model.embed_tokens"),
                                   std::string("model.layers.2.mlp.down_proj")}) {
        const std::string names[] = {bad};
        try {
            (void)ops::parse_lora_layers(std::span<const std::string>(names, 1));
            std::cout << "  FAIL: accepted " << bad << '\n';
            ++failures;
        } catch (const std::invalid_argument&) {}
    }
    std::cout << "  plan: " << layers.size() << " adapted projections\n";
    return failures;
}

// Writes the runtime file by hand and reads it back: one module of rank 2.
int run_file() {
    const auto path = std::filesystem::temp_directory_path() / "ninfer-test-lora.bin";
    {
        std::ofstream out(path, std::ios::binary);
        const auto u32 = [&](std::uint32_t v) {
            out.write(reinterpret_cast<const char*>(&v), sizeof(v));
        };
        const auto f32 = [&](float v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        out.write("SLSP", 4);
        u32(1);
        u32(1);
        u32(3);  // layer
        u32(1);  // LinearAttentionOutput
        u32(2);  // rank
        u32(4);  // in
        u32(5);  // out
        f32(0.5f);
        for (int i = 0; i < 8; ++i) { f32(static_cast<float>(i)); }   // A [2, 4]
        for (int i = 0; i < 10; ++i) { f32(static_cast<float>(i)); }  // B [5, 2]
    }
    int failures = 0;
    const auto entries = ops::read_lora_file(path);
    if (entries.size() != 1 || entries[0].layer != 3 ||
        entries[0].module != ops::LoraModule::LinearAttentionOutput ||
        entries[0].rank != 2 || entries[0].input_size != 4 || entries[0].output_size != 5 ||
        entries[0].scale != 0.5f || entries[0].a[7] != 7.0f || entries[0].b[9] != 9.0f) {
        std::cout << "  FAIL: the LoRA file did not read back\n";
        ++failures;
    }
    std::filesystem::remove(path);
    try {
        (void)ops::read_lora_file(path);
        std::cout << "  FAIL: a missing file was accepted\n";
        ++failures;
    } catch (const std::runtime_error&) {}
    std::cout << "  file: " << entries.size() << " entries\n";
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    failures += run({256, 16, 64, 5, 2.0f});
    failures += run({2048, 32, 512, 3, 1.5f});
    failures += run({128, 4, 32, 1, 0.5f});
    failures += run({256, 16, 64, 5, 2.0f, true});
    failures += run_plan();
    failures += run_file();
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " lora failures=" << failures << '\n';
    return failures == 0 ? 0 : 1;
}
