// qsa_indexer_append/select against an FP64 oracle of Qwen3.8-Flash-Next's block indexer: a
// sequence long enough for the selection to bind (650 blocks), fed as a prefill chunk that starts
// mid-block, decode steps across block boundaries and a verify-width chunk; the pooled keys
// pointwise and every selection as a set, up to near-ties of the 512th score. The decode steps
// replay one captured CUDA graph, the position advancing only in the device word the ops read.
#include "core/arena.h"
#include "core/device_launch.h"
#include "ninfer/ops/qsa_indexer.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kDim = 128, kHeads = 4, kProjection = 640, kTop = 512;
constexpr float kEps = 1e-6f;

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

// Pooled-key formats (qsa_indexer.h): FP32, BF16, INT8 with its scale and E4M3.
constexpr int kFp32 = 0, kBf16 = 1, kInt8 = 2, kFp8 = 3;

std::size_t row_bytes(int format) {
    return format == kInt8 ? ops::kQsaPooledInt8Row
           : format == kBf16 ? kDim * 2
           : format == kFp8  ? kDim
                             : kDim * 4;
}

DType key_dtype(int format) {
    return format == kInt8   ? DType::I8
           : format == kBf16 ? DType::BF16
           : format == kFp8  ? DType::FP8_E4M3FN
                             : DType::FP32;
}

const char* format_name(int format) {
    return format == kBf16 ? " bf16" : format == kInt8 ? " int8" : format == kFp8 ? " fp8" : "";
}

// An E4M3FN code's value: 2^(e - 7) (1 + m / 8), or m 2^-9 at exponent 0 (code 0x7f, NaN, is never
// stored).
double e4m3_value(unsigned code) {
    const int e = (code >> 3) & 15, m = code & 7;
    const double magnitude = e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
    return code & 0x80 ? -magnitude : magnitude;
}

// The E4M3FN code nearest `value`, ties to the even code, saturated at +-448.
unsigned e4m3_code(float value) {
    const unsigned sign = std::signbit(value) ? 0x80u : 0u;
    const double magnitude = std::abs(static_cast<double>(value));
    unsigned best = 0;
    for (unsigned code = 1; code <= 0x7e; ++code) {
        const double here = std::abs(e4m3_value(code) - magnitude);
        const double kept = std::abs(e4m3_value(best) - magnitude);
        if (here < kept || (here == kept && (code & 1) == 0)) { best = code; }
    }
    return sign | best;
}

Tensor key_tensor(void* data, int format, int rows) {
    return Tensor(data, key_dtype(format),
                  {format == kInt8 ? ops::kQsaPooledInt8Row : kDim, rows});
}

// A key's row as the pool kernel stores it in `format`.
void encode_key(const float* key, int format, std::byte* row) {
    if (format == kFp32) {
        std::memcpy(row, key, kDim * 4);
        return;
    }
    if (format == kBf16) {
        for (int d = 0; d < kDim; ++d) {
            const std::uint16_t half = f32_to_bf16(key[d]);
            std::memcpy(row + 2 * d, &half, 2);
        }
        return;
    }
    if (format == kFp8) {
        for (int d = 0; d < kDim; ++d) row[d] = static_cast<std::byte>(e4m3_code(key[d]));
        return;
    }
    float largest = 0;
    for (int d = 0; d < kDim; ++d) largest = std::max(largest, std::abs(key[d]));
    const float inverse = largest > 0 ? 127.0f / largest : 0.0f;
    for (int d = 0; d < kDim; ++d) {
        const int q = std::clamp(static_cast<int>(std::nearbyint(key[d] * inverse)), -127, 127);
        row[d]      = static_cast<std::byte>(static_cast<signed char>(q));
    }
    const float scale = largest / 127.0f;
    std::memcpy(row + kDim, &scale, 4);
}

// A stored row's key as the ops read it: FP32, BF16 or E4M3 widened, or q * scale.
void decode_key(const std::byte* row, int format, float* out) {
    if (format == kFp32) {
        std::memcpy(out, row, kDim * 4);
        return;
    }
    if (format == kBf16) {
        for (int d = 0; d < kDim; ++d) {
            std::uint16_t half = 0;
            std::memcpy(&half, row + 2 * d, 2);
            const std::uint32_t bits = std::uint32_t(half) << 16;
            std::memcpy(out + d, &bits, 4);
        }
        return;
    }
    if (format == kFp8) {
        for (int d = 0; d < kDim; ++d) {
            out[d] = static_cast<float>(e4m3_value(std::to_integer<unsigned>(row[d])));
        }
        return;
    }
    float scale = 0;
    std::memcpy(&scale, row + kDim, 4);
    for (int d = 0; d < kDim; ++d) {
        out[d] = static_cast<float>(static_cast<signed char>(row[d])) * scale;
    }
}

// YaRN over a native window (factor above one), as Hugging Face's `yarn` rope type gives it with
// beta_fast 32 and beta_slow 1; factor one leaves the rotation unscaled.
struct Yarn {
    double factor = 1.0;
    double native = 0.0;
    [[nodiscard]] ops::RopeYarn op() const {
        return {static_cast<float>(factor), static_cast<std::uint32_t>(native)};
    }
};

// Pair i's frequency of 64 rotated dims at theta 1e7, rounded to FP32 as the contract states.
float pair_frequency(int i, const Yarn& yarn) {
    if (!(yarn.factor > 1.0)) return static_cast<float>(std::exp(-(2.0 * i / 64.0) * std::log(1e7)));
    constexpr double kPi = 3.14159265358979323846;
    const auto correction = [&](double rotations) {
        return 64.0 * std::log(yarn.native / (rotations * 2.0 * kPi)) / (2.0 * std::log(1e7));
    };
    const double lo = std::max(std::floor(correction(32.0)), 0.0);
    double hi       = std::min(std::ceil(correction(1.0)), 63.0);
    if (hi == lo) hi += 0.001;
    const double ramp = std::clamp((i - lo) / (hi - lo), 0.0, 1.0);
    return static_cast<float>(std::pow(1e7, -2.0 * i / 64.0) * ((1.0 - ramp) + ramp / yarn.factor));
}

std::vector<double> norm_rope(std::vector<double> x, const std::vector<float>& w, int position,
                              const Yarn& yarn, bool unit_offset) {
    double sum = 0;
    for (double v : x) sum += v * v;
    const double scale = 1.0 / std::sqrt(sum / kDim + double(kEps));
    for (int d = 0; d < kDim; ++d) x[d] = x[d] * scale * ((unit_offset ? 1.0 : 0.0) + w[d]);
    const double attention = yarn.factor > 1.0 ? 0.1 * std::log(yarn.factor) + 1.0 : 1.0;
    for (int i = 0; i < 32; ++i) {
        const float frequency = pair_frequency(i, yarn);
        const double angle    = double(position) * double(frequency);
        const double c = std::cos(angle) * attention, s = std::sin(angle) * attention;
        const double x1 = x[i], x2 = x[i + 32];
        x[i]      = x1 * c - x2 * s;
        x[i + 32] = x2 * c + x1 * s;
    }
    return x;
}

struct Sequence {
    int length;
    std::vector<float> projection; // [length][640]
    std::vector<float> query_norm, key_norm;
    bool unit_offset = true;
};

std::vector<double> pooled_oracle(const Sequence& seq, int block, const Yarn& yarn) {
    std::vector<double> mean(kDim, 0.0);
    for (int i = 0; i < 4; ++i) {
        for (int d = 0; d < kDim; ++d) {
            mean[d] += seq.projection[static_cast<std::size_t>(block * 4 + i) * kProjection + kHeads * kDim + d];
        }
    }
    for (double& v : mean) v /= 4.0;
    return norm_rope(mean, seq.key_norm, block * 4, yarn, seq.unit_offset);
}

int check_selection(const std::string& label, const Sequence& seq, const std::vector<std::vector<double>>& pooled,
                    int position, const int* got, int got_count, const Yarn& yarn, int column = -1) {
    const int blocks = std::min((position + 1) / 4, static_cast<int>(pooled.size()));
    std::vector<int> expected;
    std::vector<double> score(blocks);
    if (blocks <= kTop) {
        expected.resize(blocks);
        std::iota(expected.begin(), expected.end(), 0);
    } else {
        std::vector<std::vector<double>> q(kHeads);
        for (int h = 0; h < kHeads; ++h) {
            std::vector<double> raw(kDim);
            for (int d = 0; d < kDim; ++d) raw[d] = seq.projection[
                static_cast<std::size_t>(column < 0 ? position : column) * kProjection + h * kDim + d];
            q[h] = norm_rope(raw, seq.query_norm, position, yarn, seq.unit_offset);
        }
        for (int b = 0; b < blocks; ++b) {
            double s = 0;
            for (int h = 0; h < kHeads; ++h) {
                double dot = 0;
                for (int d = 0; d < kDim; ++d) dot += q[h][d] * pooled[b][d];
                s += std::max(dot, 0.0);
            }
            score[b] = s;
        }
        std::vector<int> order(blocks);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
        expected.assign(order.begin(), order.begin() + kTop);
        std::sort(expected.begin(), expected.end());
    }
    if (got_count != static_cast<int>(expected.size())) {
        std::cerr << label << ": selected " << got_count << " blocks, expected " << expected.size() << '\n';
        return 1;
    }
    std::vector<int> actual(got, got + got_count);
    if (!std::is_sorted(actual.begin(), actual.end()) ||
        std::adjacent_find(actual.begin(), actual.end()) != actual.end() ||
        (!actual.empty() && (actual.front() < 0 || actual.back() >= blocks))) {
        std::cerr << label << ": selection not in increasing block order\n";
        return 1;
    }
    if (actual == expected) return 0;
    // Only blocks tied with the 512th score within 1e-5 relative (or 1e-5 of the peak when the
    // 512th score is zero) may differ.
    std::vector<double> sorted(score);
    std::sort(sorted.begin(), sorted.end(), std::greater<>());
    const double edge  = sorted[kTop - 1];
    const double limit = 1e-5 * (edge > 0.0 ? edge : sorted.front());
    std::set<int> a(actual.begin(), actual.end()), e(expected.begin(), expected.end());
    for (int b = 0; b < blocks; ++b) {
        if (a.count(b) != e.count(b) && std::abs(score[b] - edge) > limit) {
            std::cerr << label << ": block " << b << " (score " << score[b] << ", 512th " << edge
                      << ") selected=" << a.count(b) << " expected=" << e.count(b) << '\n';
            return 1;
        }
    }
    return 0;
}

int run(std::uint32_t seed, const Yarn& yarn = {}, bool fp32_norm = false, bool paged = false,
        int format = kFp32) {
    Sequence seq{2600, std::vector<float>(static_cast<std::size_t>(2600) * kProjection), std::vector<float>(kDim), std::vector<float>(kDim)};
    fill_uniform(seq.projection, seed, -2.0f, 2.0f);
    fill_uniform(seq.query_norm, seed + 1, -0.5f, 0.5f);
    fill_uniform(seq.key_norm, seed + 2, -0.5f, 0.5f);
    round_to_bf16(seq.projection);
    seq.unit_offset = !fp32_norm;
    if (fp32_norm) {
        for (auto* v : {&seq.query_norm, &seq.key_norm})
            for (auto& value : *v) value += 1.0f;
    } else {
        round_to_bf16(seq.query_norm);
        round_to_bf16(seq.key_norm);
    }
    std::vector<std::vector<double>> pooled(seq.length / 4);
    for (int b = 0; b < seq.length / 4; ++b) pooled[b] = pooled_oracle(seq, b, yarn);

    const int capacity = 700;
    const int groups = (capacity + 15) / 16;
    std::vector<int> pages(groups);
    for (int i = 0; i < groups; ++i) { pages[i] = groups - i - 1; }
    GuardedDeviceBuffer table(groups * sizeof(int));
    table.copy_from_host(pages.data(), table.bytes());
    const int* page_map = paged ? static_cast<const int*>(table.data()) : nullptr;
    GuardedDeviceBuffer d_projection(seq.projection.size() * 2), d_qn(kDim * (fp32_norm ? 4 : 2)),
        d_kn(kDim * (fp32_norm ? 4 : 2)),
        d_pooled(static_cast<std::size_t>(groups * 16) * row_bytes(format)),
        d_tail(3 * kDim * 4), d_selected(kProjection * 2 + static_cast<std::size_t>(kTop) * 64 * 4),
        d_counts(64 * 4);
    const auto bits = encode_bf16(seq.projection);
    d_projection.copy_from_host(bits.data(), d_projection.bytes());
    const auto qn = encode_bf16(seq.query_norm), kn = encode_bf16(seq.key_norm);
    d_qn.copy_from_host(fp32_norm ? static_cast<const void*>(seq.query_norm.data()) : qn.data(),
                        d_qn.bytes());
    d_kn.copy_from_host(fp32_norm ? static_cast<const void*>(seq.key_norm.data()) : kn.data(),
                        d_kn.bytes());
    CUDA_CHECK(cudaMemset(d_pooled.data(), 0, d_pooled.bytes()));
    CUDA_CHECK(cudaMemset(d_tail.data(), 0, d_tail.bytes()));
    const auto dtype = fp32_norm ? DType::FP32 : DType::BF16;
    Tensor t_qn(d_qn.data(), dtype, {kDim}), t_kn(d_kn.data(), dtype, {kDim});
    Tensor t_pooled = key_tensor(d_pooled.data(), format, capacity);
    Tensor t_tail(d_tail.data(), DType::FP32, {kDim, 3});
    GuardedDeviceBuffer d_first(4);
    // Logical blocks [0, blocks) as the ops read them back.
    const auto stored = [&](int blocks) {
        const auto raw = from_device<std::byte>(
            d_pooled.data(), static_cast<std::size_t>(groups * 16) * row_bytes(format));
        std::vector<std::vector<double>> out;
        float key[kDim];
        for (int b = 0; b < blocks; ++b) {
            const int row = paged ? pages[b / 16] * 16 + b % 16 : b;
            decode_key(raw.data() + std::size_t(row) * row_bytes(format), format, key);
            out.emplace_back(key, key + kDim);
        }
        return out;
    };
    const Tensor t_first(d_first.data(), DType::I32, {1});
    const ops::QsaIndexerWeights weights{&t_qn, &t_kn, seq.unit_offset};
    WorkspaceArena workspace(ops::qsa_indexer_select_workspace_bytes(64, capacity));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraphExec_t decode = nullptr;

    int failures = 0;
    // Chunks: a prefill that ends mid-block, decode steps across block edges, a verify width, the
    // rest as chunks that start and end mid-block.
    std::vector<int> chunks{2050, 1, 1, 1, 1, 1, 9, 37, 64, 64, 64, 64, 64, 64, 64, 64, 2};
    int begin = 0;
    for (const int count : chunks) {
        if (begin + count > seq.length) break;
        // Decode steps read their projection column from one fixed place, as a graph replay does.
        auto* column = static_cast<std::uint16_t*>(d_projection.data()) + static_cast<std::size_t>(begin) * kProjection;
        if (count == 1) {
            CUDA_CHECK(cudaMemcpyAsync(d_selected.data(), column, kProjection * 2, cudaMemcpyDeviceToDevice, stream));
            column = static_cast<std::uint16_t*>(d_selected.data());
        }
        CUDA_CHECK(cudaMemcpyAsync(d_first.data(), &begin, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        Tensor t_projection(column, DType::BF16, {kProjection, count});
        Tensor t_selected(static_cast<std::byte*>(d_selected.data()) + (count == 1 ? kProjection * 2 : 0), DType::I32, {kTop, count});
        Tensor t_counts(d_counts.data(), DType::I32, {count});
        const auto step = [&] {
            ops::qsa_indexer_append(t_projection, t_first, weights, kEps, yarn.op(),
                                    t_pooled, t_tail, stream, page_map);
            if (count <= 64) {
                ops::qsa_indexer_select(t_projection, t_first, weights, kEps, yarn.op(),
                                        t_pooled, workspace, t_selected, t_counts, stream, 0,
                                        page_map);
            }
        };
        if (count == 1) {
            if (decode == nullptr) {
                cudaGraph_t graph = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                step();
                CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&decode, graph, 0));
                CUDA_CHECK(cudaGraphDestroy(graph));
            }
            CUDA_CHECK(cudaGraphLaunch(decode, stream));
        } else {
            step();
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (count <= 64) {
            const std::byte* selected_base = static_cast<const std::byte*>(t_selected.data);
            const auto selected = from_device<int>(selected_base, static_cast<std::size_t>(kTop) * count);
            const auto counts   = from_device<int>(d_counts.data(), count);
            // Keys in a narrower format select by their stored values.
            const auto keys = format == kFp32 ? pooled
                                              : stored(std::min((begin + count) / 4, capacity));
            for (int t = 0; t < count; ++t) {
                failures += check_selection("qsa select p=" + std::to_string(begin + t) +
                                                (format == kFp32 ? "" : " stored keys"),
                                            seq, keys, begin + t,
                                            selected.data() + static_cast<std::size_t>(t) * kTop, counts[t], yarn);
            }
        }
        begin += count;
    }
    if (decode != nullptr) CUDA_CHECK(cudaGraphExecDestroy(decode));
    CUDA_CHECK(cudaStreamDestroy(stream));
    const int complete = begin / 4;
    const auto keys = stored(complete);
    failures += table.verify_guards("pooled page table");
    if (format == kFp32) {
        std::vector<double> got, expected;
        for (int b = 0; b < complete; ++b) {
            got.insert(got.end(), keys[b].begin(), keys[b].end());
            expected.insert(expected.end(), pooled[b].begin(), pooled[b].end());
        }
        failures += verify_pointwise(yarn.factor > 1.0 ? "qsa pooled keys yarn" : "qsa pooled keys",
                                     got, expected, {2e-5, 2e-5});
    } else {
        // INT8: each value within half a step of its key's scale (largest magnitude / 127) of the
        // oracle; BF16: within 2^-8 relative (half a BF16 unit), plus FP32 rounding; E4M3: within
        // 2^-4 relative (half a unit of three mantissa bits) or 2^-10 (half a subnormal step).
        for (int b = 0; b < complete; ++b) {
            double largest = 0;
            for (int d = 0; d < kDim; ++d) largest = std::max(largest, std::abs(pooled[b][d]));
            for (int d = 0; d < kDim; ++d) {
                const double bound =
                    format == kInt8   ? largest / 254.0 * 1.001 + 2e-5
                    : format == kFp8  ? std::abs(pooled[b][d]) / 16.0 + 1.0 / 1024 + 2e-5
                                      : std::abs(pooled[b][d]) / 256.0 + 2e-5;
                const double error = std::abs(keys[b][d] - pooled[b][d]);
                if (!(error <= bound)) {
                    std::cout << "FAIL: qsa stored pooled key " << b << " dim " << d << ": error "
                              << error << " over " << bound << '\n';
                    ++failures;
                    break;
                }
            }
        }
    }
    for (auto* buffer : {&d_projection, &d_qn, &d_kn, &d_pooled, &d_tail, &d_selected, &d_counts, &d_first}) {
        failures += buffer->verify_guards("qsa_indexer");
    }
    return failures;
}

// Where a case puts the pooled keys of the blocks that a split selection samples for a row's bound.
enum class Sample { Any, Largest, Smallest };

int selection_case(int tokens, int capacity, int first, bool ties = false, const Yarn& yarn = {},
                   int workspace_tokens = 0, std::size_t span_bytes = 0, bool paged = false,
                   Sample sample = Sample::Any, int format = kFp32) {
    Sequence seq{tokens, std::vector<float>(std::size_t(tokens) * kProjection),
                 std::vector<float>(kDim), std::vector<float>(kDim)};
    fill_uniform(seq.projection, 9100 + tokens, -2.0f, 2.0f);
    fill_uniform(seq.query_norm, 9110, -0.5f, 0.5f);
    round_to_bf16(seq.projection);
    round_to_bf16(seq.query_norm);
    if (ties) { std::fill(seq.projection.begin(), seq.projection.end(), 0.0f); }
    std::vector<float> keys(std::size_t(capacity) * kDim);
    fill_uniform(keys, 9111, -2.0f, 2.0f);
    if (sample != Sample::Any) {
        // The sample of the rows of up to 96 x 1,024 blocks: one block of each `stride`, at the
        // selection's phases.
        const int blocks = (first + tokens) / 4, stride = std::max((blocks + 1023) / 1024, 2);
        for (int i = 0; i < blocks / stride; ++i) {
            const int b =
                i * stride + static_cast<int>((static_cast<unsigned>(i) * 2654435761u >> 16) %
                                              static_cast<unsigned>(stride));
            for (int d = 0; d < kDim; ++d) {
                keys[std::size_t(b) * kDim + d] *= sample == Sample::Largest ? 8.0f : 0.125f;
            }
        }
    }
    // Public pooled keys are inputs to select in their stored format; the oracle uses the values
    // the ops read (FP32, BF16 widened, INT8 as q * scale).
    const std::size_t width = row_bytes(format);
    std::vector<std::byte> rows(std::size_t(capacity) * width);
    std::vector<std::vector<double>> pooled(capacity, std::vector<double>(kDim));
    for (int b = 0; b < capacity; ++b) {
        float key[kDim];
        encode_key(keys.data() + std::size_t(b) * kDim, format, rows.data() + std::size_t(b) * width);
        decode_key(rows.data() + std::size_t(b) * width, format, key);
        std::copy_n(key, kDim, pooled[b].begin());
    }
    const int groups = (capacity + 15) / 16;
    std::vector<int> pages(groups);
    for (int i = 0; i < groups; ++i) { pages[i] = (i + 1) % groups; }
    GuardedDeviceBuffer table(groups * sizeof(int));
    table.copy_from_host(pages.data(), table.bytes());
    if (paged) {
        auto logical = rows;
        rows.assign(std::size_t(groups) * 16 * width, std::byte{0});
        for (int i = 0; i < capacity; ++i) {
            std::copy_n(logical.data() + std::size_t(i) * width, width,
                        rows.data() + std::size_t(pages[i / 16] * 16 + i % 16) * width);
        }
    }
    GuardedDeviceBuffer d_projection(seq.projection.size() * 2), d_qn(kDim * 2),
        d_pooled(rows.size()), d_first(4), d_selected(std::size_t(tokens) * kTop * 4),
        d_counts(tokens * 4);
    const auto bits = encode_bf16(seq.projection), norms = encode_bf16(seq.query_norm);
    d_projection.copy_from_host(bits.data(), d_projection.bytes());
    d_qn.copy_from_host(norms.data(), d_qn.bytes());
    d_pooled.copy_from_host(rows.data(), d_pooled.bytes());
    Tensor projection(d_projection.data(), DType::BF16, {kProjection, tokens});
    Tensor norm(d_qn.data(), DType::BF16, {kDim});
    Tensor positions(d_first.data(), DType::I32, {1});
    Tensor pool = key_tensor(d_pooled.data(), format, capacity);
    Tensor selected(d_selected.data(), DType::I32, {kTop, tokens});
    Tensor counts(d_counts.data(), DType::I32, {tokens});
    const ops::QsaIndexerWeights weights{&norm, nullptr};
    WorkspaceArena workspace(ops::qsa_indexer_select_workspace_bytes(
        workspace_tokens > 0 ? workspace_tokens : tokens, capacity, span_bytes));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    int failures = 0;
    {
        const auto step = [&] {
            ops::qsa_indexer_select(projection, positions, weights, kEps, yarn.op(), pool,
                                    workspace, selected, counts, stream, span_bytes,
                                    paged ? static_cast<const int*>(table.data()) : nullptr);
        };
        cudaGraphExec_t graph = nullptr;
        for (int replay = 0; replay < 2; ++replay) {
            const int position = first + replay * 3;
            d_first.copy_from_host(&position, 4);
            if (replay == 0) {
                step();
            } else {
                cudaGraph_t captured = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                step();
                CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
                CUDA_CHECK(cudaGraphInstantiate(&graph, captured, 0));
                CUDA_CHECK(cudaGraphDestroy(captured));
                CUDA_CHECK(cudaGraphLaunch(graph, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto got = from_device<int>(d_selected.data(), std::size_t(tokens) * kTop);
            const auto sizes = from_device<int>(d_counts.data(), tokens);
            for (int t = 0; t < tokens; ++t) {
                failures += check_selection("qsa T=" + std::to_string(tokens) +
                    " p=" + std::to_string(position + t) + (yarn.factor > 1.0 ? " yarn" : "") +
                    format_name(format),
                    seq, pooled, position + t, got.data() + std::size_t(t) * kTop, sizes[t], yarn, t);
                if (ties) {
                    for (int i = 0; i < sizes[t]; ++i) {
                        if (got[std::size_t(t) * kTop + i] != i) { ++failures; break; }
                    }
                }
            }
            if (replay == 0) {
                // Launches over the blocks in use score and select as those over every block.
                ops::qsa_indexer_select(
                    projection, positions, weights, kEps, yarn.op(), pool, workspace, selected,
                    counts, stream,
                    ops::qsa_indexer_select_workspace_bytes(tokens, capacity, span_bytes),
                    paged ? static_cast<const int*>(table.data()) : nullptr,
                    std::min(capacity, (position + tokens) / 4 + 1));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto same = from_device<int>(d_selected.data(), std::size_t(tokens) * kTop);
                const auto same_sizes = from_device<int>(d_counts.data(), tokens);
                for (int t = 0; t < tokens; ++t) {
                    if (same_sizes[t] != sizes[t] ||
                        !std::equal(got.begin() + std::size_t(t) * kTop,
                                    got.begin() + std::size_t(t) * kTop +
                                        std::clamp(sizes[t], 0, kTop),
                                    same.begin() + std::size_t(t) * kTop)) {
                        std::cerr << "qsa blocks in use: T=" << tokens << " p=" << position + t
                                  << " differs\n";
                        ++failures;
                        break;
                    }
                }
            }
            if (replay == 1) {
                CUDA_CHECK(cudaGraphLaunch(graph, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto same = from_device<int>(d_selected.data(), std::size_t(tokens) * kTop);
                const auto same_sizes = from_device<int>(d_counts.data(), tokens);
                if (same_sizes != sizes) { ++failures; }
                for (int t = 0; t < tokens; ++t) {
                    if (sizes[t] >= 0 && sizes[t] <= kTop &&
                        !std::equal(got.begin() + std::size_t(t) * kTop,
                                    got.begin() + std::size_t(t) * kTop + sizes[t],
                                    same.begin() + std::size_t(t) * kTop)) { ++failures; }
                }
                // Changed device position after capture must change causal visibility and RoPE.
                const int next = position + 2;
                d_first.copy_from_host(&next, 4);
                CUDA_CHECK(cudaGraphLaunch(graph, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const auto repeated = from_device<int>(d_selected.data(), std::size_t(tokens) * kTop);
                const auto repeated_sizes = from_device<int>(d_counts.data(), tokens);
                for (int t = 0; t < tokens; ++t) {
                    failures += check_selection("qsa changed-position graph", seq, pooled, next + t,
                        repeated.data() + std::size_t(t) * kTop, repeated_sizes[t], yarn, t);
                }
            }
        }
        CUDA_CHECK(cudaGraphExecDestroy(graph));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    for (auto* buffer : {&d_projection, &d_qn, &d_pooled, &d_first, &d_selected, &d_counts}) {
        failures += buffer->verify_guards("qsa selection routes");
    }
    return failures;
}

int spanned_selection_case() {
    // Qwen4-35B-A3B: four 128-wide query heads, one key and four positions per block.
    constexpr int tokens = 257, first = 4097, capacity = (first + tokens) / 4 + 1;
    const std::size_t span_bytes = ops::qsa_indexer_select_workspace_bytes(256, capacity);
    std::vector<float> queries(std::size_t(tokens) * kProjection);
    std::vector<float> keys(std::size_t(capacity) * kDim);
    fill_uniform(queries, 9120, -2.0f, 2.0f);
    fill_uniform(keys, 9121, -2.0f, 2.0f);
    // A near tie at the last query's cutoff makes it sensitive to falling back to scalar
    // scoring. It uses only unrotated dimensions. Tiled scoring can lose the small term
    // before the 1 and -1 cancel; the scalar warp reduction cancels them first.
    float* last = queries.data() + std::size_t(tokens - 1) * kProjection;
    std::fill_n(last, kProjection, 0.0f);
    last[64] = last[68] = last[80] = last[100] = 1.0f;
    for (int b = 0; b < capacity; ++b) {
        float* key = keys.data() + std::size_t(b) * kDim;
        key[64] = key[68] = key[80] = 0.0f;
        key[100] = 0x1p-12f;
    }
    keys[kTop * kDim + 64] = 1.0f;
    keys[kTop * kDim + 68] = 0x1p-30f;
    keys[kTop * kDim + 80] = -1.0f;

    const auto bits = encode_bf16(queries);
    GuardedDeviceBuffer d_projection(bits.size() * 2), d_norm(kDim * 2),
        d_pooled(keys.size() * 4), d_first(4), d_selected(std::size_t(tokens) * kTop * 4),
        d_counts(tokens * 4);
    d_projection.copy_from_host(bits.data(), d_projection.bytes());
    CUDA_CHECK(cudaMemset(d_norm.data(), 0, d_norm.bytes()));
    d_pooled.copy_from_host(keys.data(), d_pooled.bytes());
    d_first.copy_from_host(&first, sizeof(first));
    Tensor projection(d_projection.data(), DType::BF16, {kProjection, tokens});
    Tensor norm(d_norm.data(), DType::BF16, {kDim});
    Tensor position(d_first.data(), DType::I32, {1});
    Tensor pooled(d_pooled.data(), DType::FP32, {kDim, capacity});
    Tensor selected(d_selected.data(), DType::I32, {kTop, tokens});
    Tensor counts(d_counts.data(), DType::I32, {tokens});
    const ops::QsaIndexerWeights weights{&norm, nullptr};
    const auto select = [&](std::size_t budget) {
        WorkspaceArena workspace(ops::qsa_indexer_select_workspace_bytes(tokens, capacity, budget));
        CUDA_CHECK(cudaMemset(d_selected.data(), 0xff, d_selected.bytes()));
        CUDA_CHECK(cudaMemset(d_counts.data(), 0xff, d_counts.bytes()));
        ops::qsa_indexer_select(projection, position, weights, kEps, {}, pooled, workspace,
                               selected, counts, nullptr, budget);
        std::vector<int> ids = from_device<int>(d_selected.data(), std::size_t(tokens) * kTop);
        std::vector<int> sizes = from_device<int>(d_counts.data(), tokens);
        return std::pair{std::move(ids), std::move(sizes)};
    };
    const auto whole = select(0);
    const auto spanned = select(span_bytes);
    if (whole != spanned || !std::all_of(spanned.second.begin(), spanned.second.end(),
                                         [](int count) { return count == kTop; })) {
        std::cerr << "qsa selection: spanned and unspanned results differ or lack a full top-k\n";
        return 1;
    }
    return d_selected.verify_guards("qsa spanned block ids") +
           d_counts.verify_guards("qsa spanned block counts");
}

// Rounds of a verification: qsa_indexer_pool over a round's columns leaves the tail, and
// qsa_indexer_advance moves the tails of 35 indexers (two launches) over the columns the round
// keeps, as a host count or a device word. The pooled keys of the blocks kept columns complete
// against the oracle; the tails exactly, the raw keys of the incomplete block.
int verification_case() {
    Sequence seq{120, std::vector<float>(std::size_t(120) * kProjection), std::vector<float>(kDim),
                 std::vector<float>(kDim)};
    fill_uniform(seq.projection, 9301, -2.0f, 2.0f);
    fill_uniform(seq.query_norm, 9302, -0.5f, 0.5f);
    fill_uniform(seq.key_norm, 9303, -0.5f, 0.5f);
    for (auto* v : {&seq.projection, &seq.query_norm, &seq.key_norm}) round_to_bf16(*v);
    constexpr int kIndexers = 35, kTail = 3 * kDim;
    const int capacity = seq.length / 4;
    GuardedDeviceBuffer d_projection(seq.projection.size() * 2), d_kn(kDim * 2),
        d_pooled(std::size_t(capacity) * kDim * 4), d_tails(std::size_t(kIndexers) * kTail * 4),
        d_next(std::size_t(kTail) * 4), d_first(4), d_after(4), d_kept(4);
    const auto bits = encode_bf16(seq.projection), kn = encode_bf16(seq.key_norm);
    d_projection.copy_from_host(bits.data(), d_projection.bytes());
    d_kn.copy_from_host(kn.data(), d_kn.bytes());
    CUDA_CHECK(cudaMemset(d_pooled.data(), 0, d_pooled.bytes()));
    CUDA_CHECK(cudaMemset(d_tails.data(), 0, d_tails.bytes()));
    CUDA_CHECK(cudaMemset(d_next.data(), 0, d_next.bytes()));
    Tensor key_norm(d_kn.data(), DType::BF16, {kDim});
    Tensor pooled(d_pooled.data(), DType::FP32, {kDim, capacity});
    const Tensor tail(d_tails.data(), DType::FP32, {kDim, 3});
    const Tensor first(d_first.data(), DType::I32, {1}), kept(d_kept.data(), DType::I32, {1});
    const Tensor after(d_after.data(), DType::I32, {1}); // one past the first position
    const ops::QsaIndexerWeights weights{nullptr, &key_norm, true};
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    int failures = 0, begin = 0, round = 0;
    for (const auto& [width, keep] : std::vector<std::pair<int, int>>{{3, 2},
                                                                      {2, 2},
                                                                      {8, 5},
                                                                      {4, 1},
                                                                      {1, 1},
                                                                      {9, 9},
                                                                      {3, 3},
                                                                      {3, 1},
                                                                      {3, 2},
                                                                      {17, 11},
                                                                      {2, 1}}) {
        auto* columns =
            static_cast<std::uint16_t*>(d_projection.data()) + std::size_t(begin) * kProjection;
        const Tensor projection(columns, DType::BF16, {kProjection, width});
        const int past = begin + 1;
        d_first.copy_from_host(&begin, 4);
        d_after.copy_from_host(&past, 4);
        d_kept.copy_from_host(&keep, 4);
        ops::qsa_indexer_pool(projection, first, weights, kEps, {}, tail, pooled, stream);
        // Every indexer advances in place; the last one's tail goes to a buffer of its own too.
        std::vector<ops::QsaTailAdvance> list;
        for (int i = 0; i < kIndexers; ++i) {
            float* at = static_cast<float*>(d_tails.data()) + std::size_t(i) * kTail;
            list.push_back({columns, at,
                            i + 1 < kIndexers ? at : static_cast<float*>(d_next.data()),
                            round % 3 == 2 ? -1 : 0});
        }
        const bool word = round % 2 == 1;
        ops::qsa_indexer_advance(list, round % 3 == 2 ? after : first, word ? width : keep,
                                 word ? &kept : nullptr, stream);
        ++round;
        CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(list.back().from), d_next.data(),
                                   d_next.bytes(), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        begin += keep;
        const auto tails = from_device<float>(d_tails.data(), std::size_t(kIndexers) * kTail);
        for (int i = 0; i < kIndexers; ++i) {
            for (int p = begin / 4 * 4; p < begin; ++p) {
                const float* got = tails.data() + std::size_t(i) * kTail + (p % 4) * kDim;
                const float* raw =
                    seq.projection.data() + std::size_t(p) * kProjection + kHeads * kDim;
                if (!std::equal(raw, raw + kDim, got)) {
                    std::cerr << "qsa advance: indexer " << i << " position " << p << '\n';
                    ++failures;
                }
            }
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    const int complete = begin / 4;
    const auto got     = from_device<float>(d_pooled.data(), std::size_t(complete) * kDim);
    std::vector<double> expected;
    for (int b = 0; b < complete; ++b) {
        const auto row = pooled_oracle(seq, b, {});
        expected.insert(expected.end(), row.begin(), row.end());
    }
    failures +=
        verify_pointwise("qsa pooled keys of verifications",
                         std::vector<double>(got.begin(), got.end()), expected, {2e-5, 2e-5});
    for (auto* buffer :
         {&d_projection, &d_kn, &d_pooled, &d_tails, &d_next, &d_first, &d_after, &d_kept}) {
        failures += buffer->verify_guards("qsa verification");
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = run(8100u);
    failures += run(8101u, {}, true);
    failures += verification_case();
    failures += run(8102u, {}, false, true);
    for (int n : {1, 8, 64, 128}) {
        failures += selection_case(n, 700, 2050, false, {}, 0, 0, true);
    }
    failures += selection_case(3, 4200, 16387, false, {}, 0, 0, true);
    // Scalar below 64 tokens (80 on an A100), narrow and wide SIMT tiles or the A100's tensor tile
    // above, by the device's SM count: each card meets the routes it selects.
    for (int tokens : {1, 3, 4, 5, 8, 9, 15, 16, 17, 37, 63, 64, 79, 80, 127, 128, 129, 512}) {
        failures += selection_case(tokens, 700, 2050);
    }
    // Nine 64-block columns: narrow tiles on a card of 19 or more SMs (on an A100 at 80 tokens).
    failures += selection_case(64, 576, 2200);
    failures += selection_case(80, 576, 2200);
    failures += selection_case(5, 512, 2047);
    // A scalar CTA's queries on both sides of 512 visible blocks, and calls whose last CTA takes
    // fewer queries than the others, over spans of several passes.
    failures += selection_case(9, 700, 2045);
    failures += selection_case(13, 6000, 23900);
    failures += selection_case(27, 20000, 79000);
    // Positions far below the capacity, whose plan gives a CTA fewer queries and passes than the
    // capacity's plan would.
    failures += selection_case(3, 40000, 8000);
    failures += selection_case(16, 32768, 2400);
    failures += selection_case(5, 700, 2400, true);
    failures += selection_case(128, 700, 2400, true);
    // Ties kept across the selection's per-warp segments, and a row that ends mid-warp.
    failures += selection_case(5, 2048, 9000, true);
    failures += selection_case(1, 8191, 40000);
    // Split selections past 6,144 blocks, in one launch (a few queries over a few parts) and in
    // three: rows on both sides of 6,144 visible blocks, a last part of one block, then of 100,
    // ties across three parts (every key at the bound, more than the entries hold: rows selected
    // whole), and queries of both kinds in one call.
    failures += selection_case(12, 6200, 24570);
    failures += selection_case(100, 6400, 24500);
    failures += selection_case(1, 4200, 16387);
    failures += selection_case(2, 8300, 32769);
    failures += selection_case(3, 8300, 33165);
    failures += selection_case(3, 12000, 47990, true);
    failures += selection_case(63, 12000, 47900, true);
    failures += selection_case(9, 16384, 32760);
    failures += selection_case(100, 16384, 32700);
    failures += selection_case(8, 262144, 1048560);
    failures += selection_case(63, 8300, 32700, false, {}, 64);
    // Rows whose sample misleads the bound: its blocks hold the largest keys (fewer than 512 of the
    // row reach the bound) or the smallest (most do).
    for (const Sample sample : {Sample::Largest, Sample::Smallest}) {
        failures += selection_case(2, 12000, 47900, false, {}, 0, 0, false, sample);
        failures += selection_case(70, 20000, 79900, false, {}, 0, 0, true, sample);
    }
    failures += selection_case(128, 8192, 32700);
    failures += selection_case(129, 32768, 130970);
    failures += selection_case(512, 32768, 0);
    failures += selection_case(512, 32768, 1800);
    failures += spanned_selection_case();
    // Within a workspace budget (the executor's: the scores of 1,024 queries over 65,537 blocks) a
    // call selects at once if it fits, else span by span: 768 + 256 queries over 65,538 blocks;
    // 256 + 256 + 88 and 256 + 1 over a 1,048,576-token context's blocks.
    const std::size_t budget = std::size_t(1024) * 65537 * 4;
    failures += selection_case(1024, 16385, 61000, true, {}, 0, budget);
    failures += selection_case(1024, 65538, 0, false, {}, 0, budget);
    failures += selection_case(600, 262145, 2050, false, {}, 0, budget);
    failures += selection_case(257, 262145, 32700, false, {}, 0, budget);
    if (ops::qsa_indexer_select_workspace_bytes(1024, 50000, budget) !=
            ops::qsa_indexer_select_workspace_bytes(1024, 50000) ||
        ops::qsa_indexer_select_workspace_bytes(1024, 262145) < std::size_t(1024) * 262145 * 4) {
        std::cout << "FAIL: a call within its budget, or without one, selects span by span\n";
        ++failures;
    }
    // The workspace of a long context holds the calls of its shorter positions, in wider spans.
    const std::size_t longest = ops::qsa_indexer_select_workspace_bytes(1024, 262145, budget);
    for (const int capacity : {1000, 8192, 8193, 20000, 65536, 100000, 131072, 200000, 262144}) {
        for (const int tokens : {1, 63, 64, 255, 256, 257, 1023, 1024}) {
            if (ops::qsa_indexer_select_workspace_bytes(tokens, capacity, longest) > longest) {
                std::cout << "FAIL: " << tokens << " queries over " << capacity
                          << " blocks leave the workspace of 262,145\n";
                ++failures;
            }
        }
    }
    failures += selection_case(257, 65538, 260000, false, {}, 0, longest);
    if (ops::qsa_indexer_select_workspace_bytes(1024, 262145, budget) >
        ops::qsa_indexer_select_workspace_bytes(256, 262145) + 4096) {
        std::cout << "FAIL: a 1,024-query call takes more workspace than its spans\n";
        ++failures;
    }
    // BF16, INT8 and E4M3 keys (--qsa-indexer-dtype): the pool kernel's stored values and the
    // selections they give, through a page table or not, on the scalar and SIMT tile routes (the
    // A100's tensor tile reads FP32 keys only), in spans within a key budget.
    for (const int format : {kBf16, kInt8, kFp8}) {
        failures += run(8300u + format, {}, false, true, format);
        failures += run(8310u + format, {}, true, false, format);
        for (int tokens : {1, 5, 37, 64, 80, 128, 512}) {
            failures += selection_case(tokens, 700, 2050, false, {}, 0, 0, tokens % 2 == 0,
                                       Sample::Any, format);
        }
        failures += selection_case(3, 4200, 16387, false, {}, 0, 0, true, Sample::Any,
                                   format);
        failures += selection_case(129, 32768, 130970, false, {}, 0, 0, true, Sample::Any,
                                   format);
        failures += selection_case(600, 262145, 2050, false, {}, 0, budget, true, Sample::Any,
                                   format);
        // A split selection's sampled bound over the stored keys.
        failures += selection_case(70, 20000, 79900, false, {}, 0, 0, true, Sample::Largest,
                                   format);
        failures += selection_case(5, 700, 2400, true, {}, 0, 0, false, Sample::Any,
                                   format);
    }
    // YaRN at the factor of Flash-Next's 589,824-token window: the whole prefill / decode / verify
    // flow, the scalar and tiled scoring routes, and queries near that window's end.
    const Yarn yarn{2.25, 262144.0};
    failures += run(8200u, yarn);
    failures += selection_case(5, 700, 2050, false, yarn);
    failures += selection_case(129, 32768, 130970, false, yarn);
    failures += selection_case(5, 147500, 589000, false, yarn);
    failures += selection_case(128, 147500, 589000, false, yarn);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " qsa_indexer\n";
    return failures == 0 ? 0 : 1;
}
