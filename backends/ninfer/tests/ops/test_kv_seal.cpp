// SealKV seal3/seal4 codec (--kv-dtype seal3 / seal4 in a later change). The GPU encoder and
// decoder against an independent host decoder (kv_seal_host.h), and the decoded block against its
// source: AR(1)-correlated rows with channel scales, rounded to BF16 as the cache reads them.
// Degenerate blocks (all zeros, a constant) must decode finite and close. The thresholds are the
// codec's measured floor, not a round-trip equality: 3 bits a value loses about 6 dB a bit.
// seal2's measured floor is 0.9794 cosine at 13.89 dB SQNR, within 0.05 dB of the 13.8 dB
// uniform 2-bit bound, so its threshold sits just below that floor.

#include "ops/kv_cache/seal_codec.h"
#include "ops/kv_cache/seal_layout.h"
#include "ops/kv_seal_host.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kDim  = ops::kSealDim;
constexpr int kRows = ops::kSealBlockTokens;

std::vector<float> make_ar_block(std::mt19937& rng, const std::vector<float>& channel) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> source(static_cast<std::size_t>(kRows) * kDim, 0.0f);
    for (int c = 0; c < kDim; ++c) {
        float value = 0.0f;
        for (int t = 0; t < kRows; ++t) {
            value = 0.9f * value + std::sqrt(1.0f - 0.81f) * normal(rng);
            source[static_cast<std::size_t>(t) * kDim + c] =
                seal_host::round_bf16(value * channel[c]);
        }
    }
    return source;
}

struct Metrics {
    float max_host_diff = 0.0f;
    float max_abs       = 0.0f;
    double min_cos      = 1.0;
    double global_cos   = 1.0;
    double sqnr_db      = 0.0;
    bool finite         = true;
};

template <int Bits>
Metrics run_block(const std::vector<float>& source) {
    using L = ops::SealBlockLayout<Bits>;
    Metrics m;
    constexpr int kValues = kRows * kDim;

    std::vector<__nv_bfloat16> input(kValues);
    for (int i = 0; i < kValues; ++i) { input[i] = __float2bfloat16(source[i]); }

    __nv_bfloat16* device_in = nullptr;
    std::uint8_t* device_code = nullptr;
    float* device_out = nullptr;
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&device_in), kValues * sizeof(__nv_bfloat16)),
               "cudaMalloc(seal in)");
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&device_code), L::kBlockBytes),
               "cudaMalloc(seal codes)");
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&device_out), kValues * sizeof(float)),
               "cudaMalloc(seal out)");
    cuda_check(cudaMemcpy(device_in, input.data(), kValues * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy(seal in)");

    if constexpr (Bits == 2) {
        ops::seal_encode_blocks2(device_in, device_code, 1, nullptr);
        ops::seal_decode_blocks2(device_code, device_out, 1, nullptr);
    } else if constexpr (Bits == 3) {
        ops::seal_encode_blocks3(device_in, device_code, 1, nullptr);
        ops::seal_decode_blocks3(device_code, device_out, 1, nullptr);
    } else {
        ops::seal_encode_blocks4(device_in, device_code, 1, nullptr);
        ops::seal_decode_blocks4(device_code, device_out, 1, nullptr);
    }
    cuda_check(cudaGetLastError(), "seal codec launch");
    cuda_check(cudaDeviceSynchronize(), "seal codec sync");

    std::vector<std::uint8_t> codes(L::kBlockBytes);
    std::vector<float> decoded(kValues);
    cuda_check(cudaMemcpy(codes.data(), device_code, L::kBlockBytes, cudaMemcpyDeviceToHost),
               "cudaMemcpy(seal codes)");
    cuda_check(cudaMemcpy(decoded.data(), device_out, kValues * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy(seal out)");
    cuda_check(cudaFree(device_in), "cudaFree");
    cuda_check(cudaFree(device_code), "cudaFree");
    cuda_check(cudaFree(device_out), "cudaFree");

    std::vector<float> reference(kValues);
    seal_host::decode<Bits>(codes.data(), reference.data());

    for (int i = 0; i < kValues; ++i) {
        if (!std::isfinite(decoded[i])) { m.finite = false; }
        m.max_host_diff = std::max(m.max_host_diff, std::fabs(decoded[i] - reference[i]));
        m.max_abs       = std::max(m.max_abs, std::fabs(decoded[i]));
    }

    double signal = 0.0;
    double error  = 0.0;
    double norm_all = 0.0;
    double dot_all  = 0.0;
    for (int row = 0; row < kRows; ++row) {
        std::vector<float> back(decoded.begin() + static_cast<std::ptrdiff_t>(row) * kDim,
                                decoded.begin() + static_cast<std::ptrdiff_t>(row + 1) * kDim);
        seal_host::rotate(back.data());
        double dot = 0.0, norm = 0.0, norm_back = 0.0;
        for (int d = 0; d < kDim; ++d) {
            const double x = source[static_cast<std::size_t>(row) * kDim + d];
            const double y = back[d];
            dot += x * y;
            norm += x * x;
            norm_back += y * y;
            signal += x * x;
            norm_all += y * y;
            dot_all += x * y;
            error += (x - y) * (x - y);
        }
        const double cos = dot / (std::sqrt(norm * norm_back) + 1e-30);
        m.min_cos        = std::min(m.min_cos, cos);
    }
    m.global_cos = dot_all / (std::sqrt(signal * norm_all) + 1e-30);
    m.sqnr_db    = 10.0 * std::log10(signal / (error + 1e-30));
    return m;
}

struct Case {
    std::string label;
    std::vector<float> source;
    bool quality;
};

template <int Bits>
int run_suite(const char* name) {
    using L = ops::SealBlockLayout<Bits>;
    int failures = 0;
    std::cout << "seal" << Bits << " block " << L::kBlockBytes << " B, codes "
              << L::kCodesBytes << " B\n";

    std::mt19937 rng(20261212U + static_cast<unsigned>(Bits));
    std::normal_distribution<float> log_channel(0.0f, 0.8f);
    std::vector<float> channel(kDim);
    for (auto& c : channel) { c = std::exp(log_channel(rng)); }

    std::vector<Case> cases;
    cases.push_back({"ar", make_ar_block(rng, channel), true});
    cases.push_back({"zeros", std::vector<float>(static_cast<std::size_t>(kRows) * kDim, 0.0f),
                     false});
    cases.push_back({"constant",
                     std::vector<float>(static_cast<std::size_t>(kRows) * kDim, 0.5f), false});

    for (const Case& c : cases) {
        const Metrics m = run_block<Bits>(c.source);
        std::cout << "  " << name << "/" << c.label << ": host_diff " << m.max_host_diff
                  << " cos(global) " << m.global_cos << " cos(min row) " << m.min_cos
                  << " sqnr " << m.sqnr_db << " dB\n";
        int case_failures = 0;
        if (!m.finite) {
            std::cout << "    FAIL: non-finite decoded value\n";
            ++case_failures;
        }
        if (m.max_host_diff > 2.0e-5f) {
            std::cout << "    FAIL: GPU and host decoders disagree\n";
            ++case_failures;
        }
        if (c.quality) {
            const double min_global = Bits == 2 ? 0.979 : Bits == 3 ? 0.994 : 0.997;
            const double min_sqnr   = Bits == 2 ? 10.0 : Bits == 3 ? 18.0 : 24.0;
            if (m.global_cos < min_global) {
                std::cout << "    FAIL: global cosine below " << min_global << "\n";
                ++case_failures;
            }
            if (m.sqnr_db < min_sqnr) {
                std::cout << "    FAIL: SQNR below " << min_sqnr << " dB\n";
                ++case_failures;
            }
        } else if (c.label == "zeros") {
            if (m.max_abs > 1.0e-4f) {
                std::cout << "    FAIL: a zero block did not decode to zero\n";
                ++case_failures;
            }
        } else if (c.label == "constant") {
            if (m.global_cos < 0.9999) {
                std::cout << "    FAIL: a constant block lost its mean\n";
                ++case_failures;
            }
        }
        failures += case_failures;
    }
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    failures += run_suite<2>("seal2");
    failures += run_suite<3>("seal3");
    failures += run_suite<4>("seal4");
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " kv_seal failures=" << failures << '\n';
    return failures == 0 ? 0 : 1;
}
