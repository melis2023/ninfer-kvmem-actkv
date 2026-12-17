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
#include <string>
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

// The carry: the verifier's uncommitted rows become the next draft block's rows.
int run_carry() {
    constexpr int width = 6, vocab = 8, topk = 3, count = 2, mask_id = 6;
    std::vector<float> logits(static_cast<std::size_t>(width) * vocab, 0.0f);
    // The first carried row: 5, 1, 7 in that order; the mask token scores highest but is out.
    logits[2 * vocab + 5] = 3.0f;
    logits[2 * vocab + 1] = 2.0f;
    logits[2 * vocab + 7] = 1.0f;
    logits[2 * vocab + 6] = 100.0f;
    // The second carried row: every value equal, so the lowest ids win.
    for (int v = 0; v < vocab; ++v) { logits[3 * vocab + v] = 0.5f; }
    const ops::CarryRows carry = ops::carry_rows(logits.data(), width, vocab, count, topk, mask_id,
                                                 42);
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::cout << "  FAIL: " << what << '\n';
            ++failures;
        }
    };
    check(carry.width == width && carry.topk == topk, "geometry");
    check(carry.ids[0] == 42 && carry.weights[0] == 1.0f, "row 0 is the pending token");
    check(carry.ids[topk + 0] == 5 && carry.ids[topk + 1] == 1 && carry.ids[topk + 2] == 7,
          "the first carried row's top-k");
    const float e3 = std::exp(3.0f), e2 = std::exp(2.0f), e1 = std::exp(1.0f);
    check(std::abs(carry.weights[topk + 0] - e3 / (e3 + e2 + e1)) < 1e-6f, "softmax weight 0");
    check(carry.ids[2 * topk + 0] == 0 && carry.ids[2 * topk + 1] == 1 &&
              carry.ids[2 * topk + 2] == 2,
          "ties take the lower id");
    for (int row = 4; row < width; ++row) {
        check(carry.ids[row * topk] == -1 && carry.weights[row * topk] == 0.0f, "empty tail row");
    }
    std::cout << "  carry: " << carry.width << " rows, " << (width - count - 1) << " carried\n";
    return failures;
}

// The draft input blend against a host oracle over the same BF16 table.
int run_blend() {
    constexpr int vocab = 6, hidden = 40, width = 3, topk = 2;
    std::mt19937 rng(99U);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> table(static_cast<std::size_t>(vocab) * hidden);
    for (auto& v : table) { v = normal(rng); }
    std::vector<std::int32_t> ids(static_cast<std::size_t>(width) * topk);
    std::vector<float> weights(static_cast<std::size_t>(width) * topk);
    for (int row = 0; row < width; ++row) {
        float total = 0.0f;
        for (int i = 0; i < topk; ++i) {
            ids[row * topk + i]     = (row * topk + i) % vocab;
            weights[row * topk + i] = std::exp(static_cast<float>(i));
            total += weights[row * topk + i];
        }
        for (int i = 0; i < topk; ++i) { weights[row * topk + i] /= total; }
    }
    ids[1] = -1; // a negative id contributes nothing

    std::vector<__nv_bfloat16> table_b(table.size());
    for (std::size_t i = 0; i < table.size(); ++i) { table_b[i] = __float2bfloat16_rn(table[i]); }
    GuardedDeviceBuffer td(table_b.size() * 2), idd(ids.size() * 4), wd(weights.size() * 4),
        od(static_cast<std::size_t>(hidden) * width * 2);
    td.copy_from_host(table_b.data(), td.bytes());
    idd.copy_from_host(ids.data(), idd.bytes());
    wd.copy_from_host(weights.data(), wd.bytes());

    Tensor tv(td.data(), DType::BF16, {vocab, hidden});
    Tensor idv(idd.data(), DType::I32, {width * topk});
    Tensor wv(wd.data(), DType::FP32, {width * topk});
    Tensor ov(od.data(), DType::BF16, {hidden, width});
    ops::blend_embedding(tv, idv, wv, ov, width, topk, nullptr);
    cuda_check(cudaDeviceSynchronize(), "blend sync");

    std::vector<__nv_bfloat16> got(static_cast<std::size_t>(hidden) * width);
    od.copy_to_host(got.data(), od.bytes());
    int failures = 0;
    for (int d = 0; d < hidden; ++d) {
        for (int row = 0; row < width; ++row) {
            double expected = 0.0;
            for (int i = 0; i < topk; ++i) {
                const int id = ids[row * topk + i];
                if (id < 0) { continue; }
                expected += static_cast<double>(__bfloat162float(table_b[id * hidden + d])) *
                            weights[row * topk + i];
            }
            const double diff = std::abs(static_cast<double>(__bfloat162float(got[d * width + row])) -
                                         expected);
            if (diff > 0.02) { ++failures; }
        }
    }
    std::cout << "  blend: " << width << " rows, mismatches " << failures << '\n';
    return failures;
}

// The LiteTree file: one named tensor of two dimensions.
int run_tree_file() {
    const auto path = std::filesystem::temp_directory_path() / "ninfer-test-tree.bin";
    {
        std::ofstream out(path, std::ios::binary);
        const auto u32 = [&](std::uint32_t v) {
            out.write(reinterpret_cast<const char*>(&v), sizeof(v));
        };
        out.write("SLTR", 4);
        u32(1);
        u32(1);
        const std::string name = "M.weight";
        u32(static_cast<std::uint32_t>(name.size()));
        out.write(name.data(), static_cast<std::streamsize>(name.size()));
        u32(2);
        u32(2);
        u32(3);
        for (int i = 0; i < 6; ++i) {
            const float v = static_cast<float>(i) * 0.5f;
            out.write(reinterpret_cast<const char*>(&v), sizeof(v));
        }
    }
    int failures = 0;
    const auto tensors = ops::read_tree_file(path);
    if (tensors.size() != 1 || tensors[0].name != "M.weight" ||
        tensors[0].shape != std::vector<std::int32_t>{2, 3} || tensors[0].values.size() != 6 ||
        tensors[0].values[5] != 2.5f) {
        std::cout << "  FAIL: the LiteTree file did not read back\n";
        ++failures;
    }
    std::filesystem::remove(path);
    std::cout << "  tree: " << tensors.size() << " tensors\n";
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
    failures += run_carry();
    failures += run_blend();
    failures += run_tree_file();
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " lora failures=" << failures << '\n';
    return failures == 0 ? 0 : 1;
}
