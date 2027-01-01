// GGUF NVFP4 routed experts on 4-bit activations (gguf::moe_matrix_fp4: the engine's default on a
// device that runs the 120a code) at Inkling 2 Mini's expert shapes (a [gate; up] parent of
// 2 x 1152 rows over 2304 inputs, a down projection of 2304 rows over 1152) and Edge0-145B's latent
// ones (gate and up of 640 rows over the group's 1792 latent values, FP32 inputs taken by source
// with a column scale, and a down projection of 1792 rows over 640):
//  - the activation's bytes and column factors from quantize_moe_matrix_activation (BF16 columns,
//    a token's column shared by its kTopK pairs, or one column a pair) and
//    quantize_moe_matrix_activation_f32 equal a host quantization by the checkpoint's rule (vLLM's
//    "fouroversix_mae"), written here from its definition: the column's factor amax / 1536, and for
//    every 16 values the E4M3 scale that maps their largest magnitude to 6 or the one that maps it
//    to 4, whichever reconstructs them with the smaller sum of absolute errors (6 on a tie), each
//    code found by searching the format's values for the nearest (ties to the even code);
//  - moe_matrix_product over them against FP64 sums of the weights (the E2M1 value of each nibble
//    times its 16 values' UE4M3 scale) and of the activation's values (the E2M1 value of each code
//    times its scale times the column factor): only the kernel's FP32 sums separate the two. They
//    are also held, loosely, against the FP64 product of the unquantized activation, the 4-bit
//    activation's own error. Skipped where moe_matrix_fp4 does not hold.

#include "core/device_buffer.h"
#include "largest_error.h"
#include "ops/common/device_route.h"
#include "ops/linear/gguf/ggml_bridge.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace gguf = ops::gguf;

constexpr int kExperts = 16, kTopK = 6;
constexpr int kBanks      = 3;  // expert e's matrices are bank e % kBanks's
constexpr int kSample     = 16; // one row in kSample is held against the FP64 product
constexpr int kBlockBytes = 36, kBlockValues = 64;
constexpr std::size_t kTail = 4096;
constexpr int kStep         = 512; // the FP4 activation covers whole 512-value steps

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

// a * b, a / b, a + b and a - b rounded once each: the host compiler may not fuse them.
float mul(float a, float b) {
    volatile float r = a * b;
    return r;
}

float div(float a, float b) {
    volatile float r = a / b;
    return r;
}

float add(float a, float b) {
    volatile float r = a + b;
    return r;
}

float sub(float a, float b) {
    volatile float r = a - b;
    return r;
}

double e2m1_value(int code) {
    static constexpr double kValues[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return code & 8 ? -kValues[code & 7] : kValues[code & 7];
}

double e4m3_value(int code) {
    const int exponent = (code >> 3) & 15, mantissa = code & 7;
    return exponent == 0 ? std::ldexp(double(mantissa), -9)
                         : std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
}

// The code of x's nearest E2M1 value (ties to the even code, from 6 on, infinity included, the code
// of 6); the sign of x in bit 3.
int e2m1_code(float x) {
    const double a = std::fabs(double(x));
    if (a >= 6.0) { return 7 | (std::signbit(x) ? 8 : 0); }
    int best = 0;
    for (int c = 1; c < 8; ++c) {
        const double d = std::fabs(e2m1_value(c) - a), b = std::fabs(e2m1_value(best) - a);
        if (d < b || (d == b && (c & 1) == 0)) { best = c; }
    }
    return best | (std::signbit(x) ? 8 : 0);
}

// The code of non-negative x's nearest E4M3 value (ties to the even code, beyond 448 the code of
// 448).
int e4m3_code(float x) {
    int best = 0;
    for (int c = 1; c < 0x7F; ++c) {
        const double d = std::fabs(e4m3_value(c) - double(x)),
                     b = std::fabs(e4m3_value(best) - double(x));
        if (d < b || (d == b && (c & 1) == 0)) { best = c; }
    }
    return best;
}

// One column's activation by the rule: codes[i] for its k_padded values, scales[g] for each 16, its
// factor.
struct Column {
    std::vector<std::uint8_t> codes, scales;
    float factor = 0.0f;
};

Column quantize_column(const std::vector<float>& v) {
    Column out;
    out.codes.resize(v.size());
    out.scales.resize(v.size() / 16);
    float amax = 0.0f;
    for (const float x : v) { amax = std::max(amax, std::fabs(x)); }
    const float encoder = std::min(div(1536.0f, amax), FLT_MAX);
    const float decoder = div(1.0f, encoder);
    out.factor          = mul(amax, 1.0f / 1536.0f);
    for (std::size_t g = 0; g < out.scales.size(); ++g) {
        const float* x = v.data() + 16 * g;
        float largest  = 0.0f;
        for (int j = 0; j < 16; ++j) { largest = std::max(largest, std::fabs(x[j])); }
        int scale_code[2];
        int codes[2][16];
        float error[2];
        const float targets[2] = {1.0f / 6.0f, 0.25f};
        for (int which = 0; which < 2; ++which) {
            scale_code[which] =
                e4m3_code(std::min(mul(largest, mul(encoder, targets[which])), 448.0f));
            const float scale   = float(e4m3_value(scale_code[which]));
            const float inverse = std::min(div(1.0f, mul(scale, decoder)), FLT_MAX);
            float e[16];
            for (int j = 0; j < 16; ++j) {
                codes[which][j] = e2m1_code(mul(x[j], inverse));
                e[j]            = std::fabs(
                    sub(mul(mul(float(e2m1_value(codes[which][j])), scale), out.factor), x[j]));
            }
            for (int width = 8; width > 0; width >>= 1) {
                for (int j = 0; j < width; ++j) { e[j] = add(e[2 * j], e[2 * j + 1]); }
            }
            error[which] = e[0];
        }
        const int pick = error[1] < error[0] ? 1 : 0;
        out.scales[g]  = std::uint8_t(scale_code[pick]);
        for (int j = 0; j < 16; ++j) { out.codes[16 * g + j] = std::uint8_t(codes[pick][j]); }
    }
    return out;
}

// The column's values as the product multiplies them.
std::vector<double> column_values(const Column& c, int k) {
    std::vector<double> out(static_cast<std::size_t>(k));
    for (int i = 0; i < k; ++i) {
        out[std::size_t(i)] = e2m1_value(c.codes[std::size_t(i)]) *
                              e4m3_value(c.scales[std::size_t(i / 16)]) * double(c.factor);
    }
    return out;
}

// The activation's bytes for these columns (sorted position c's column at columns[c]): 144-byte
// blocks [k_padded / 256][pairs] (16 scale codes, then for each 16 values j < 8 in the low and
// j + 8 in the high nibble of byte j), then one FP32 factor per column.
std::vector<std::uint8_t> activation_bytes(const std::vector<Column>& columns, int k_padded) {
    const std::size_t pairs = columns.size(), steps = std::size_t(k_padded / 256);
    std::vector<std::uint8_t> out(pairs * steps * 144 + pairs * 4, 0);
    for (std::size_t c = 0; c < pairs; ++c) {
        for (std::size_t s = 0; s < steps; ++s) {
            std::uint8_t* b = out.data() + (s * pairs + c) * 144;
            for (int g = 0; g < 16; ++g) {
                const std::size_t at = s * 256 + std::size_t(g) * 16;
                b[g]                 = columns[c].scales[at / 16];
                for (int j = 0; j < 8; ++j) {
                    b[16 + 8 * g + j] = std::uint8_t(columns[c].codes[at + j] |
                                                     (columns[c].codes[at + j + 8] << 4));
                }
            }
        }
        std::memcpy(out.data() + pairs * steps * 144 + c * 4, &columns[c].factor, 4);
    }
    return out;
}

// Random NVFP4 rows: random codes, each 16 values' UE4M3 scale between 2^-3 and 1.
std::vector<std::uint8_t> nvfp4_rows(int rows, int k, std::mt19937& rng) {
    std::vector<std::uint8_t> bytes(std::size_t(rows) * (k / kBlockValues) * kBlockBytes);
    std::uniform_int_distribution<int> byte(0, 255), scale(0x20, 0x38);
    for (std::size_t at = 0; at < bytes.size(); at += kBlockBytes) {
        for (int j = 0; j < 4; ++j) { bytes[at + std::size_t(j)] = std::uint8_t(scale(rng)); }
        for (int j = 4; j < kBlockBytes; ++j) {
            bytes[at + std::size_t(j)] = std::uint8_t(byte(rng));
        }
    }
    return bytes;
}

std::vector<double> decode_rows(const std::vector<std::uint8_t>& bytes) {
    std::vector<double> out(bytes.size() / kBlockBytes * kBlockValues);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const std::uint8_t* b = bytes.data() + i / kBlockValues * kBlockBytes;
        const int v = int(i % kBlockValues), s = v / 16, j = v % 16;
        const int code = j < 8 ? b[4 + 8 * s + j] & 0xF : b[4 + 8 * s + j - 8] >> 4;
        out[i]         = e2m1_value(code) * e4m3_value(b[s]);
    }
    return out;
}

struct Error {
    double rms = 0.0, max = 0.0; // relative to the oracle's root mean square
};

Error compare(const std::vector<double>& got, const std::vector<double>& want) {
    double num = 0.0, den = 0.0, worst = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double e = got[i] - want[i];
        num += e * e;
        den += want[i] * want[i];
        ninfer::test::keep_largest(worst, std::fabs(e));
    }
    const double rms = std::sqrt(den / double(want.size()));
    return {std::sqrt(num / den), worst / rms};
}

int report(const std::string& what, const Error& e, double rms_bound, double max_bound) {
    const bool ok =
        std::isfinite(e.rms) && std::isfinite(e.max) && e.rms < rms_bound && e.max < max_bound;
    std::cout << (ok ? "OK   " : "FAIL ") << what << ": rms " << e.rms << ", max " << e.max
              << " (bounds " << rms_bound << ", " << max_bound << ")\n";
    return ok ? 0 : 1;
}

// How a call's activation columns come from its inputs.
enum class Input { Bf16, F32 };

// One projection of every expert (rows x k) over `tokens` tokens' kTopK pairs each: BF16 inputs
// with column_group pairs a column, or FP32 inputs of `tokens * kTopK` rows taken by source (one in
// seven pairs without one) and multiplied by a column scale.
int run(const char* name, int rows, int k, int tokens, int column_group, Input input,
        std::mt19937& rng) {
    const int pairs              = tokens * kTopK;
    const int columns            = input == Input::Bf16 ? pairs / column_group : pairs;
    const int k_padded           = (k + kStep - 1) / kStep * kStep;
    const std::int64_t row_bytes = std::int64_t(k / kBlockValues) * kBlockBytes;
    std::vector<std::vector<double>> weights;
    std::vector<DeviceBuffer> banks;
    for (int b = 0; b < kBanks; ++b) {
        const auto bytes = nvfp4_rows(rows, k, rng);
        weights.push_back(decode_rows(bytes));
        banks.emplace_back(bytes.size() + kTail);
        banks.back().fill(0);
        banks.back().copy_from_host(bytes.data(), bytes.size());
    }
    std::vector<const void*> table(kExperts);
    for (int e = 0; e < kExperts; ++e) { table[std::size_t(e)] = banks[std::size_t(e % kBanks)].p; }
    DeviceBuffer d_table(table.size() * sizeof(void*));
    d_table.copy_from_host(table.data(), table.size() * sizeof(void*));
    const gguf::MoeTable moe{
        static_cast<const void* const*>(d_table.p), row_bytes, rows, k, true, true};

    // Each token's kTopK distinct experts.
    std::vector<std::int32_t> ids(static_cast<std::size_t>(pairs));
    std::vector<int> order(kExperts);
    for (int t = 0; t < tokens; ++t) {
        for (int e = 0; e < kExperts; ++e) { order[std::size_t(e)] = e; }
        std::shuffle(order.begin(), order.end(), rng);
        for (int j = 0; j < kTopK; ++j) {
            ids[std::size_t(t) * kTopK + std::size_t(j)] = order[std::size_t(j)];
        }
    }
    // Columns of mixed magnitude: most N(0, 1), some scaled by 2^-12 or 2^12, one with a single
    // large value, one all zeros.
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> x(std::size_t(columns) * k);
    for (int c = 0; c < columns; ++c) {
        const float scale = c % 5 == 1   ? std::ldexp(1.0f, -12)
                            : c % 5 == 3 ? std::ldexp(1.0f, 12)
                                         : 1.0f;
        for (int i = 0; i < k; ++i) {
            float v = c == 2 ? 0.0f : normal(rng) * scale;
            if (c == 4 && i == 7) { v *= 300.0f; }
            if (input == Input::Bf16) { v = __bfloat162float(__float2bfloat16(v)); }
            x[std::size_t(c) * k + std::size_t(i)] = v;
        }
    }
    std::vector<std::int32_t> source(static_cast<std::size_t>(pairs));
    std::vector<float> column_scale(static_cast<std::size_t>(k));
    std::uniform_real_distribution<float> uniform(0.25f, 4.0f);
    for (int p = 0; p < pairs; ++p) {
        source[std::size_t(p)] = p % 7 == 5 ? -1 : (p * 5 + 3) % columns;
    }
    for (auto& s : column_scale) { s = uniform(rng); }

    DeviceBuffer d_ids(ids.size() * 4), routing_space(gguf::moe_routing_bytes(kExperts, pairs)),
        d_source(source.size() * 4), d_scale(column_scale.size() * 4),
        d_act(gguf::moe_matrix_activation_bytes(k, pairs)), d_out(std::size_t(pairs) * rows * 4);
    d_ids.copy_from_host(ids.data(), ids.size() * 4);
    d_source.copy_from_host(source.data(), source.size() * 4);
    d_scale.copy_from_host(column_scale.data(), column_scale.size() * 4);
    d_act.fill(0xA5);
    const auto routing = gguf::moe_sort_routes(static_cast<const std::int32_t*>(d_ids.p), pairs,
                                               kExperts, routing_space.p, nullptr);
    const gguf::MoeMatrixActivation plan =
        gguf::moe_matrix_activation(gguf::GgmlType::NVFP4, k, true);
    if (!plan.fp4 || plan.k_padded != k_padded) {
        std::cout << "FAIL " << name << ": the plan is not NVFP4 over " << k_padded << " values\n";
        return 1;
    }
    DeviceBuffer d_x;
    if (input == Input::Bf16) {
        std::vector<__nv_bfloat16> xb(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) { xb[i] = __float2bfloat16(x[i]); }
        d_x = DeviceBuffer(xb.size() * 2);
        d_x.copy_from_host(xb.data(), xb.size() * 2);
        gguf::quantize_moe_matrix_activation(plan, static_cast<const __nv_bfloat16*>(d_x.p),
                                             routing, pairs, column_group, d_act.p, nullptr);
    } else {
        d_x = DeviceBuffer(x.size() * 4);
        d_x.copy_from_host(x.data(), x.size() * 4);
        gguf::quantize_moe_matrix_activation_f32(
            plan, static_cast<const float*>(d_x.p), routing, pairs,
            static_cast<const std::int32_t*>(d_source.p), static_cast<const float*>(d_scale.p),
            d_act.p, nullptr);
    }
    gguf::moe_matrix_product(gguf::GgmlType::NVFP4, moe, routing, std::min(pairs, kExperts), pairs,
                             true, d_act.p, static_cast<float*>(d_out.p), nullptr);
    check(cudaDeviceSynchronize(), "activation and product");

    // The host's activation, column by column in the routing's order.
    std::vector<std::int32_t> sorted(static_cast<std::size_t>(pairs));
    check(cudaMemcpy(sorted.data(), routing.sorted, sorted.size() * 4, cudaMemcpyDeviceToHost),
          "copy the routing");
    std::vector<Column> want_columns(static_cast<std::size_t>(pairs));
    std::vector<std::vector<double>> unquantized(static_cast<std::size_t>(pairs));
    std::vector<int> position(static_cast<std::size_t>(pairs));
    for (int c = 0; c < pairs; ++c) {
        const int pair              = sorted[std::size_t(c)];
        position[std::size_t(pair)] = c;
        std::vector<float> v(std::size_t(k_padded), 0.0f);
        const int from = input == Input::Bf16 ? pair / column_group : source[std::size_t(pair)];
        if (from >= 0) {
            for (int i = 0; i < k; ++i) {
                const float value = x[std::size_t(from) * k + std::size_t(i)];
                v[std::size_t(i)] =
                    input == Input::Bf16 ? value : mul(value, column_scale[std::size_t(i)]);
            }
        }
        want_columns[std::size_t(c)] = quantize_column(v);
        unquantized[std::size_t(c)].assign(v.begin(), v.begin() + k);
    }
    const std::vector<std::uint8_t> want_bytes = activation_bytes(want_columns, k_padded);
    std::vector<std::uint8_t> got_bytes(want_bytes.size());
    d_act.copy_to_host(got_bytes.data(), got_bytes.size());
    std::size_t differ = 0, first = want_bytes.size();
    for (std::size_t i = 0; i < want_bytes.size(); ++i) {
        if (got_bytes[i] != want_bytes[i]) {
            if (differ++ == 0) { first = i; }
        }
    }
    const std::string what = std::string(name) + " (" + std::to_string(rows) + " x " +
                             std::to_string(k) + "), " + std::to_string(tokens) + " tokens";
    int failures = differ == 0 ? 0 : 1;
    std::cout << (differ == 0 ? "OK   " : "FAIL ") << what << ": " << differ << " of "
              << want_bytes.size() << " activation bytes differ from the rule"
              << (differ == 0 ? std::string() : " (first at " + std::to_string(first) + ")")
              << '\n';

    // The products at one row in kSample.
    std::vector<float> out(std::size_t(pairs) * rows);
    d_out.copy_to_host(out.data(), out.size() * 4);
    std::vector<double> got, want, want_exact;
    for (int p = 0; p < pairs; ++p) {
        const Column& column        = want_columns[std::size_t(position[std::size_t(p)])];
        const std::vector<double> a = column_values(column, k);
        const auto& u               = unquantized[std::size_t(position[std::size_t(p)])];
        const auto& w               = weights[std::size_t(ids[std::size_t(p)] % kBanks)];
        for (int r = p % kSample; r < rows; r += kSample) {
            double sum = 0.0, exact = 0.0;
            for (int i = 0; i < k; ++i) {
                const double wi = w[std::size_t(r) * k + std::size_t(i)];
                sum += wi * a[std::size_t(i)];
                exact += wi * u[std::size_t(i)];
            }
            got.push_back(out[std::size_t(p) * rows + std::size_t(r)]);
            want.push_back(sum);
            want_exact.push_back(exact);
        }
    }
    // Columns of 2^-12 and 2^12 share the call, so each is held against the oracle relative to its
    // own magnitude: scale every product by its column's factor first.
    std::vector<double> got_n, want_n, exact_n;
    std::size_t at = 0;
    for (int p = 0; p < pairs; ++p) {
        const double f = double(want_columns[std::size_t(position[std::size_t(p)])].factor);
        for (int r = p % kSample; r < rows; r += kSample, ++at) {
            if (f == 0.0) {
                failures += got[at] == 0.0 ? 0 : 1;
                continue;
            }
            got_n.push_back(got[at] / f);
            want_n.push_back(want[at] / f);
            exact_n.push_back(want_exact[at] / f);
        }
    }
    failures += report(what + ", product vs its activation", compare(got_n, want_n), 1e-5, 2e-4);
    failures += report(what + ", product vs the unquantized activation", compare(got_n, exact_n),
                       2e-1, 1.5);
    return failures;
}

} // namespace

int main() {
    try {
        if (!gguf::moe_matrix_fp4(gguf::GgmlType::NVFP4, true)) {
            std::cout << "SKIP: NVFP4 activations need a device that runs the 120a code\n";
            return 77;
        }
        std::mt19937 rng(20261201);
        int failures = 0;
        for (const int tokens : {12, 128}) {
            // Inkling 2 Mini.
            failures += run("gate_up", 2 * 1152, 2304, tokens, kTopK, Input::Bf16, rng);
            failures += run("down", 2304, 1152, tokens, 1, Input::Bf16, rng);
            // Edge0-145B's latent experts.
            failures += run("latent gate", 640, 1792, tokens, 1, Input::F32, rng);
            failures += run("latent down", 1792, 640, tokens, 1, Input::Bf16, rng);
        }
        {
            // At 12 tokens the Edge0 gate's average of five pairs per expert fits a 16-column
            // tile. A wider tile must still reproduce the independently decoded FP4 product.
            const auto type = std::to_string(int(gguf::GgmlType::NVFP4));
            const ops::DeviceRouteForce force("gguf_moe_tile_fp4/" + type + "/640x1792/" +
                                                   std::to_string(kExperts),
                                               "32");
            failures += run("latent gate, profiled tile", 640, 1792, 12, 1, Input::F32, rng);
        }
        std::cout << (failures == 0 ? "PASS" : "FAIL") << '\n';
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
