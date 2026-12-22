// Mistral 5 LoRA adapters that remove directions (lora.h) against a small layer list of Nano's
// geometry. The GGUF files are written here byte for byte in llama.cpp's layouts.
#include "models/mistral5/lora.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

namespace m = ninfer::models::mistral5;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

constexpr int kHidden = m::Nano::hidden;
constexpr std::uint64_t kGdpOut = 1536, kAttention = 4096;

// Decoder layer 0: a GDP mixer and a dense FFN; decoder layer 1: an attention mixer with a MoE
// FFN (its shared expert); decoder layer 2: a GDP mixer without an FFN.
m::Model model() {
    m::Model out;
    m::Layer gdp;
    gdp.kind       = 'M';
    gdp.out.values = std::int64_t(kHidden) * kGdpOut;
    m::Layer dense;
    dense.kind        = '-';
    dense.down.values = std::int64_t(kHidden) * m::Nano::mlp;
    m::Layer moe;
    moe.kind        = '*';
    moe.bank        = 0;
    moe.out.values  = std::int64_t(kHidden) * kAttention;
    moe.down.values = std::int64_t(kHidden) * m::Nano::width;
    m::Layer last   = gdp;
    out.layers      = {gdp, dense, moe, last};
    return out;
}

struct GgufTensor {
    std::string name;
    std::vector<std::uint64_t> ne;
    std::vector<float> values;
};

using GgufValue = std::variant<std::string, float>;

struct Gguf {
    std::vector<std::pair<std::string, GgufValue>> values;
    std::vector<GgufTensor> tensors;
};

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) { out.push_back(std::uint8_t(value >> shift)); }
}

void put_u64(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8) { out.push_back(std::uint8_t(value >> shift)); }
}

void put_string(std::vector<std::uint8_t>& out, const std::string& text) {
    put_u64(out, text.size());
    out.insert(out.end(), text.begin(), text.end());
}

std::filesystem::path write(const std::filesystem::path& dir, const std::string& name,
                            const Gguf& gguf) {
    std::vector<std::uint8_t> out;
    put_u32(out, 0x46554747U);
    put_u32(out, 3);
    put_u64(out, gguf.tensors.size());
    put_u64(out, gguf.values.size());
    for (const auto& [key, value] : gguf.values) {
        put_string(out, key);
        if (const auto* text = std::get_if<std::string>(&value)) {
            put_u32(out, 8);
            put_string(out, *text);
        } else {
            put_u32(out, 6);
            put_u32(out, std::bit_cast<std::uint32_t>(std::get<float>(value)));
        }
    }
    std::uint64_t offset = 0;
    for (const GgufTensor& tensor : gguf.tensors) {
        put_string(out, tensor.name);
        put_u32(out, std::uint32_t(tensor.ne.size()));
        for (const std::uint64_t extent : tensor.ne) { put_u64(out, extent); }
        put_u32(out, 0); // F32
        put_u64(out, offset);
        offset += (tensor.values.size() * 4 + 31) / 32 * 32;
    }
    for (const GgufTensor& tensor : gguf.tensors) {
        out.resize((out.size() + 31) / 32 * 32);
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(tensor.values.data());
        out.insert(out.end(), bytes, bytes + tensor.values.size() * 4);
    }
    const std::filesystem::path path = dir / (name + ".gguf");
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
    return path;
}

// `rank` orthogonal rows: row e has `length` at the indices congruent to e modulo the rank, in
// llama.cpp's lora_b layout (the rank values of each hidden index together).
std::vector<float> orthogonal_rows(std::uint64_t rank, float length) {
    std::vector<float> b(rank * kHidden, 0.0F);
    for (int i = 0; i < kHidden; ++i) { b[std::size_t(i) * rank + std::size_t(i) % rank] = length; }
    return b;
}

void add_site(Gguf& gguf, const std::string& base, std::uint64_t input, std::uint64_t rank,
              std::vector<float> b) {
    gguf.tensors.push_back({base + ".lora_a", {input, rank}, std::vector<float>(input * rank)});
    gguf.tensors.push_back({base + ".lora_b", {rank, std::uint64_t(kHidden)}, std::move(b)});
}

Gguf adapter(float alpha = 3.0F) {
    Gguf gguf;
    gguf.values = {{"general.architecture", std::string("nemochonk")},
                   {"general.type", std::string("adapter")},
                   {"adapter.type", std::string("lora")},
                   {"adapter.lora.alpha", alpha}};
    add_site(gguf, "blk.0.attn_output.weight", kGdpOut, 3, orthogonal_rows(3, 0.5F));
    add_site(gguf, "blk.0.ffn_down.weight", m::Nano::mlp, 3, orthogonal_rows(3, 0.5F));
    add_site(gguf, "blk.1.ffn_down_shexp.weight", m::Nano::width, 2, orthogonal_rows(2, 0.25F));
    return gguf;
}

int expect_refused(const std::filesystem::path& dir, const std::string& name, const Gguf& gguf,
                   const std::string& phrase) {
    try {
        (void)m::load_lora({{.path = write(dir, name, gguf)}}, model());
    } catch (const std::invalid_argument& error) {
        const std::string text = error.what();
        return check(text.find(phrase) != std::string::npos,
                     name + ": the refusal names '" + phrase + "', not: " + text);
    }
    return check(false, name + " is refused");
}

} // namespace

int main() {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "ninfer_mistral5_lora_loader_test";
    std::filesystem::create_directories(dir);
    int failures = 0;

    // Each lora_b row of `length` 0.5 over 1024 indices: |b|^2 = 256, f = alpha / rank * 256.
    const m::LoadedLora one = m::load_lora({{.path = write(dir, "one", adapter()), .scale = 0.75F}},
                                           model());
    const m::Lora& edits = one.edits;
    failures += check(edits.adapters == 1 && edits.sites.size() == 4, "one adapter, four entries");
    failures += check(edits.sites[0][0].count == 3 && edits.sites[0][1].count == 0 &&
                          edits.sites[1][1].count == 3 && edits.sites[1][0].count == 0 &&
                          edits.sites[2][1].count == 2 && edits.sites[2][0].count == 0 &&
                          edits.sites[3][0].count == 0,
                      "attn_output on the mixer, ffn_down on the dense FFN after it, "
                      "ffn_down_shexp on the MoE block's write");
    failures += check(edits.factors.size() == 8 && std::abs(edits.factors[0] - 256.0F) < 1e-3F &&
                          std::abs(edits.factors[6] - 1.5F * 96.0F) < 1e-3F,
                      "factors are alpha / rank * |b|^2");
    bool unit = edits.directions.size() == 8U * kHidden;
    for (std::size_t e = 0; unit && e < 8; ++e) {
        double norm2 = 0.0;
        for (int i = 0; i < kHidden; ++i) {
            const double x = edits.directions[e * kHidden + std::size_t(i)];
            norm2 += x * x;
        }
        unit = std::abs(norm2 - 1.0) < 1e-6;
    }
    failures += check(unit && edits.directions[0] == 1.0F / 32.0F &&
                          edits.directions[std::size_t(kHidden) + 1] == 1.0F / 32.0F,
                      "directions are lora_b's rows, unit length, read across the rank");
    failures += check(one.steering.adapters.size() == 1 &&
                          one.steering.adapters[0].default_scale == 0.75F &&
                          one.steering.adapters[0].digest != std::array<std::uint8_t, 32>{},
                      "the frontend's record keeps the scale and the file's digest");

    // Without alpha each row's factor is |b|^2; two adapters' directions share a site.
    Gguf plain = adapter();
    plain.values.pop_back();
    const m::LoadedLora two =
        m::load_lora({{.path = write(dir, "a", adapter())}, {.path = write(dir, "b", plain)}},
                     model());
    failures += check(two.edits.adapters == 2 && two.edits.sites[0][0].count == 6 &&
                          two.edits.owners[two.edits.sites[0][0].first] == 0 &&
                          two.edits.owners[two.edits.sites[0][0].first + 3] == 1 &&
                          std::abs(two.edits.factors[two.edits.sites[0][0].first + 3] - 256.0F) <
                              1e-3F,
                      "two adapters: both adapters' directions at a site, owned by each");

    Gguf routed = adapter();
    add_site(routed, "blk.1.ffn_down_exps.weight", 512, 1, orthogonal_rows(1, 1.0F));
    failures += expect_refused(dir, "routed", routed, "routed experts");
    Gguf latent = adapter();
    add_site(latent, "blk.1.ffn_latent_up.weight", 768, 1, orthogonal_rows(1, 1.0F));
    failures += expect_refused(dir, "latent", latent, "routed experts");
    Gguf embedding = adapter();
    add_site(embedding, "token_embd.weight", 1000, 1, orthogonal_rows(1, 1.0F));
    failures += expect_refused(dir, "embedding", embedding, "not a site this engine applies");
    Gguf past = adapter();
    add_site(past, "blk.3.attn_output.weight", kGdpOut, 1, orthogonal_rows(1, 1.0F));
    failures += expect_refused(dir, "past", past, "3 decoder layers");
    Gguf dense_on_moe = adapter();
    add_site(dense_on_moe, "blk.1.ffn_down.weight", m::Nano::width, 1, orthogonal_rows(1, 1.0F));
    failures += expect_refused(dir, "dense_on_moe", dense_on_moe, "a dense FFN, which decoder");
    Gguf no_ffn = adapter();
    add_site(no_ffn, "blk.2.ffn_down.weight", m::Nano::mlp, 1, orthogonal_rows(1, 1.0F));
    failures += expect_refused(dir, "no_ffn", no_ffn, "decoder layer 2 lacks");
    Gguf wide = adapter();
    add_site(wide, "blk.2.attn_output.weight", kGdpOut, 5, orthogonal_rows(5, 1.0F));
    failures += expect_refused(dir, "wide", wide, "has rank 5");
    Gguf shape = adapter();
    add_site(shape, "blk.2.attn_output.weight", kAttention, 1, orthogonal_rows(1, 1.0F));
    failures += expect_refused(dir, "shape", shape, "do not fit the model's [1536, rank]");
    Gguf skew = adapter();
    std::vector<float> rows = orthogonal_rows(2, 1.0F);
    rows[1]                 = 1.0F; // index 0 of row 1
    add_site(skew, "blk.2.attn_output.weight", kGdpOut, 2, rows);
    failures += expect_refused(dir, "skew", skew, "not orthogonal");
    Gguf zero = adapter();
    add_site(zero, "blk.2.attn_output.weight", kGdpOut, 1, std::vector<float>(kHidden, 0.0F));
    failures += expect_refused(dir, "zero", zero, "row that is zero");
    Gguf other = adapter();
    other.values[0].second = std::string("qwen35");
    failures += expect_refused(dir, "other", other, "an adapter for 'qwen35'");

    std::filesystem::remove_all(dir);
    if (failures == 0) { std::cout << "mistral5 LoRA loader passed\n"; }
    return failures == 0 ? 0 : 1;
}
