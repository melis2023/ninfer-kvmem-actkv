// The routed experts of an artifact converted from a GGUF (kernels::gguf_experts, CpuExperts), over
// random ggml blocks at both releases' expert sizes: against FP64 products of independently decoded
// blocks with inputs quantized to q8_1, in one call and in the two stages of a narrow one, and the
// CPU's rows against the GPU's bit for bit.
#include "core/cpu_spin_pool.h"
#include "core/device_buffer.h"
#include "cuda_availability.h"
#include "models/mistral5/cpu_experts.h"
#include "models/mistral5/kernels.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::models::mistral5;
namespace k = kernels;
using k::B;

constexpr int kExperts = 512, kDistinct = 3, kRoutes = 10;

void expect(bool ok, const std::string& message) {
    if (!ok) { throw std::runtime_error(message); }
}

double half_value(const std::uint8_t* p) {
    __half h;
    std::memcpy(static_cast<void*>(&h), p, sizeof(h));
    return double(__half2float(h));
}

void put_half(std::uint8_t* p, float value) {
    const __half h = __float2half(value);
    std::memcpy(p, &h, sizeof(h));
}

// The formats decode() reads; the bits of the others are compared between calls and with the CPU's.
bool decoded(QType format) {
    return format == QType::GGUF_Q8_0 || format == QType::GGUF_Q4_0 ||
           format == QType::GGUF_MXFP4 || format == QType::GGUF_IQ4_XS;
}

// ggml's dequantizers of one block (ggml-quants.c) in FP64.
void decode(QType format, const std::uint8_t* x, double* y) {
    switch (format) {
    case QType::GGUF_Q8_0:
        for (int j = 0; j < 32; ++j) { y[j] = half_value(x) * static_cast<std::int8_t>(x[2 + j]); }
        return;
    case QType::GGUF_Q4_0:
        for (int j = 0; j < 32; ++j) {
            const int code = j < 16 ? x[2 + j] & 15 : x[2 + j - 16] >> 4;
            y[j]           = half_value(x) * (code - 8);
        }
        return;
    case QType::GGUF_MXFP4: {
        static constexpr double kValues[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
        for (int j = 0; j < 32; ++j) {
            const int code = j < 16 ? x[1 + j] & 15 : x[1 + j - 16] >> 4;
            const double v = std::ldexp(kValues[code & 7], int(x[0]) - 127);
            y[j]           = code & 8 ? -v : v;
        }
        return;
    }
    case QType::GGUF_IQ4_XS: {
        static constexpr int kValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                            1,    13,   25,  38,  53,  69,  89,  113};
        for (int i = 0; i < 8; ++i) {
            const int high  = (x[2] | x[3] << 8) >> 2 * i & 3;
            const int scale = (x[4 + i / 2] >> 4 * (i % 2) & 15) | high << 4;
            for (int j = 0; j < 32; ++j) {
                const std::uint8_t byte = x[8 + 16 * i + j % 16];
                y[32 * i + j] =
                    half_value(x) * (scale - 32) * kValues[j < 16 ? byte & 15 : byte >> 4];
            }
        }
        return;
    }
    default:
        return;
    }
}

// One projection of `kDistinct` random experts: the stored blocks, their values, and the device's.
struct Bank {
    QType format;
    int rows, cols;
    std::int64_t row_bytes;
    std::vector<std::vector<std::uint8_t>> bytes;
    std::vector<std::vector<double>> values;
    std::vector<DeviceBuffer> device;

    Bank(QType f, int rows_, int cols_, std::mt19937& rng) : format(f), rows(rows_), cols(cols_) {
        const auto shape = gguf_block_shape(f);
        row_bytes        = std::int64_t(cols / shape.elements) * shape.bytes;
        std::uniform_real_distribution<float> scales(.5F, 2.F);
        for (int e = 0; e < kDistinct; ++e) {
            auto& stored = bytes.emplace_back(std::size_t(rows * row_bytes));
            for (auto& b : stored) { b = std::uint8_t(rng()); }
            auto& decoded = values.emplace_back(std::size_t(rows) * cols);
            for (std::size_t b = 0; b * shape.bytes < stored.size(); ++b) {
                auto* block = stored.data() + b * shape.bytes;
                // Values of about 1 / sqrt(cols).
                const float unit = scales(rng) / std::sqrt(float(cols));
                switch (f) {
                case QType::GGUF_Q8_0:
                    put_half(block, unit / 73);
                    break;
                case QType::GGUF_Q4_0:
                    put_half(block, unit / 4.6F);
                    break;
                case QType::GGUF_IQ4_XS:
                    put_half(block, unit / 1200);
                    break;
                case QType::GGUF_Q4_K:
                    put_half(block, unit / 300);
                    put_half(block + 2, unit / 40);
                    break;
                case QType::GGUF_IQ3_S:
                case QType::GGUF_IQ2_S:
                case QType::GGUF_IQ2_XXS:
                    put_half(block, unit / 160);
                    break;
                default:
                    block[0] = std::uint8_t(119 + rng() % 4);
                    break; // MXFP4: 2^-8 to 2^-5
                }
                decode(f, block, decoded.data() + b * shape.elements);
            }
            device.emplace_back(stored.size());
            device.back().copy_from_host(stored.data(), stored.size());
        }
    }
};

// A row as ggml quantizes an activation: 32 values share their largest magnitude over 127.
std::vector<double> quantized(const B* x, int count) {
    std::vector<double> out(count);
    for (int g = 0; g < count; g += 32) {
        float most = 0;
        for (int i = g; i < g + 32; ++i) { most = std::max(most, std::abs(float(x[i]))); }
        const float d = most / 127.F, id = d != 0 ? 1.F / d : 0.F;
        for (int i = g; i < g + 32; ++i) { out[i] = double(d) * std::round(float(x[i]) * id); }
    }
    return out;
}

double rounded(double x) { return float(B(float(x))); }

// The pair's product rows, `bound` the sums of the magnitudes they add.
void product(const Bank& bank, int expert, const std::vector<double>& x, std::vector<double>& y,
             std::vector<double>& bound) {
    const auto& w = bank.values[std::size_t(expert % kDistinct)];
    y.assign(std::size_t(bank.rows), 0);
    bound.assign(std::size_t(bank.rows), 0);
    for (int r = 0; r < bank.rows; ++r) {
        const double* row = w.data() + std::size_t(r) * bank.cols;
        for (int c = 0; c < bank.cols; ++c) {
            y[r] += row[c] * x[c];
            bound[r] += std::abs(row[c] * x[c]);
        }
    }
}

// The activation (16 tanh(max(x, 0) / 16))^2 with the release's roundings to BF16.
double activated(double sum) {
    const double x = rounded(sum);
    const double a = x > 0 ? rounded(16 * std::tanh(x / 16)) : 0;
    return rounded(a * a);
}

template <class G>
void run(QType up_format, QType down_format, int n, std::uint32_t seed) {
    constexpr int latent = G::latent, width = G::width;
    std::mt19937 rng(seed);
    const Bank up(up_format, width, latent, rng), down(down_format, latent, width, rng);
    std::vector<const void*> addresses(4 * kExperts, nullptr);
    for (int e = 0; e < kExperts; ++e) {
        addresses[std::size_t(e)]                = up.device[std::size_t(e % kDistinct)].p;
        addresses[std::size_t(3 * kExperts + e)] = down.device[std::size_t(e % kDistinct)].p;
    }
    DeviceBuffer table_buffer(addresses.size() * sizeof(void*));
    table_buffer.copy_from_host(addresses.data(), table_buffer.bytes);
    const auto* table = static_cast<const void* const*>(table_buffer.p);

    const int pairs = n * kRoutes;
    std::vector<B> x(std::size_t(n) * latent);
    std::normal_distribution<float> normal(0, 2);
    for (B& v : x) { v = B(normal(rng)); }
    std::vector<int> ids, all(kExperts);
    std::iota(all.begin(), all.end(), 0);
    for (int t = 0; t < n; ++t) {
        std::shuffle(all.begin(), all.begin() + (n > 100 ? kExperts : 24), rng);
        ids.insert(ids.end(), all.begin(), all.begin() + kRoutes);
    }
    Layer layer;
    layer.up_format = up_format, layer.down_format = down_format;
    expect(layer.gguf(), "a layer of ggml blocks");
    DeviceBuffer inputs(x.size() * sizeof(B)), middles(std::size_t(pairs) * width * sizeof(B)),
        outputs(std::size_t(pairs) * latent * sizeof(B)),
        workspace(k::gguf_workspace_bytes<G>(n, kRoutes)), routes(ids.size() * sizeof(int));
    inputs.copy_from_host(x.data(), inputs.bytes);
    std::vector<B> rows(std::size_t(pairs) * latent), staged(rows.size());
    const auto call = [&](const std::vector<int>& which, const void* const* experts, int count) {
        routes.copy_from_host(which.data(), routes.bytes);
        k::gguf_experts<G>(layer, experts, count, static_cast<const int*>(routes.p),
                           static_cast<const B*>(inputs.p), static_cast<B*>(middles.p),
                           static_cast<B*>(outputs.p), workspace.p, n, kRoutes, nullptr);
    };
    call(ids, table, kExperts);
    outputs.copy_to_host(rows.data(), outputs.bytes);
    const std::string name = std::string(G::name) + " format " + std::to_string(int(up_format)) +
                             "/" + std::to_string(int(down_format)) + ", " + std::to_string(n) +
                             " tokens: ";

    // Every pair of a small call, and of a large one some, the last among them.
    std::vector<int> checked;
    if (decoded(up_format) && decoded(down_format)) {
        checked.resize(std::size_t(std::min(pairs, 24)));
        for (int& p : checked) { p = int(rng() % std::uint32_t(pairs)); }
        checked.back() = pairs - 1;
    }
    std::vector<double> sum, bound;
    for (int p : checked) {
        const int expert = ids[std::size_t(p)];
        product(up, expert, quantized(&x[std::size_t(p / kRoutes) * latent], latent), sum, bound);
        std::vector<B> middle(width);
        double largest = 0;
        for (int r = 0; r < width; ++r) {
            middle[std::size_t(r)] = B(float(activated(sum[std::size_t(r)])));
            largest                = std::max(largest, double(float(middle[std::size_t(r)])));
        }
        product(down, expert, quantized(middle.data(), width), sum, bound);
        for (int r = 0; r < latent; ++r) {
            const double got = float(rows[std::size_t(p) * latent + std::size_t(r)]);
            // An up sum next to a boundary of BF16 rounds to either neighbor, a relative 2^-7 of
            // its middle at most, and few of a row's do.
            if (!(std::abs(got - sum[std::size_t(r)]) <= 2e-3 * bound[std::size_t(r)] + 1e-6)) {
                throw std::runtime_error(name + "pair " + std::to_string(p) + " row " +
                                         std::to_string(r) + " is " + std::to_string(got) +
                                         ", expected " + std::to_string(sum[std::size_t(r)]));
            }
        }
        expect(largest > 0, name + "no middle passed the activation");
    }

    // Two devices that hold a part of the experts each, numbered from their own first one, compute
    // the bits of one that holds them all: with fewer experts they choose no other kernels.
    constexpr int kFirst = 12;
    for (const auto& [from, to] : {std::pair{0, kFirst}, std::pair{kFirst, kExperts}}) {
        const int held = to - from;
        std::vector<const void*> part(4 * std::size_t(held), nullptr);
        for (int e = 0; e < held; ++e) {
            part[std::size_t(e)]            = addresses[std::size_t(from + e)];
            part[std::size_t(3 * held + e)] = addresses[std::size_t(3 * kExperts + from + e)];
        }
        DeviceBuffer part_table(part.size() * sizeof(void*));
        part_table.copy_from_host(part.data(), part_table.bytes);
        std::vector<int> own(ids);
        for (int& id : own) { id = id >= from && id < to ? id - from : -1; }
        call(own, static_cast<const void* const*>(part_table.p), held);
        outputs.copy_to_host(staged.data(), outputs.bytes);
        for (int p = 0; p < pairs; ++p) {
            if (own[std::size_t(p)] < 0) { continue; }
            expect(std::memcmp(&staged[std::size_t(p) * latent], &rows[std::size_t(p) * latent],
                               latent * sizeof(B)) == 0,
                   name + "a device with a part of the experts differs from one with all");
        }
    }
    if (pairs >= k::grouped_pairs) { return; }

    // Two stages, as around the transfer of missing experts, over rows of another call.
    std::vector<int> first(ids), second(ids);
    for (int p = 0; p < pairs; ++p) {
        (ids[std::size_t(p)] % 2 ? first : second)[std::size_t(p)] = -1;
    }
    outputs.fill(0x7F);
    middles.fill(0x7F);
    call(first, table, kExperts);
    call(second, table, kExperts);
    outputs.copy_to_host(staged.data(), outputs.bytes);
    expect(std::memcmp(staged.data(), rows.data(), outputs.bytes) == 0,
           name + "two stages differ from one call");

    // The shared CPU rows read every type but MXFP4: the bus carries all misses of such a layer.
    const bool on_cpu = up_format != QType::GGUF_MXFP4 && down_format != QType::GGUF_MXFP4;
    expect(CpuExperts(latent, width, kRoutes, false, {{up_format, down_format}}).supports(0) ==
               on_cpu,
           name + "whether the CPU computes the layer");
    if (!on_cpu) { return; }
    std::vector<int> used(ids);
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    std::vector<std::vector<const std::byte*>> blobs;
    for (int e : used) {
        const auto held = std::size_t(e % kDistinct);
        blobs.push_back({reinterpret_cast<const std::byte*>(up.bytes[held].data()),
                         reinterpret_cast<const std::byte*>(down.bytes[held].data())});
    }
    using Backend = ops::GgufCpuBackend;
    for (auto backend :
         {Backend::Scalar, Backend::Avx, Backend::Avx2, Backend::AvxVnni, Backend::Avx512Vnni}) {
        if (!ops::gguf_cpu_backend_available(backend)) { continue; }
        for (unsigned threads : {1U, 5U, 16U}) {
            CpuSpinPool pool(threads, false);
            CpuExperts cpu(latent, width, kRoutes, false, {{up_format, down_format}}, backend);
            std::fill(staged.begin(), staged.end(), B(0.F));
            const auto done =
                cpu.compute({0, used, blobs, ids, reinterpret_cast<const std::byte*>(x.data()),
                             reinterpret_cast<std::byte*>(staged.data()), &pool});
            expect(done.bytes == staged.size() * sizeof(B), name + "CPU expert product bytes");
            expect(std::memcmp(staged.data(), rows.data(), done.bytes) == 0,
                   name + "CPU rows differ from the GPU's, " + ops::gguf_cpu_backend_name(backend));
        }
    }
}

template <class G>
void sizes(QType up, QType down) {
    for (int n : {1, 3, 15, 16, 24, 40, 64, 300}) { run<G>(up, down, n, std::uint32_t(n)); }
}

} // namespace

int main() {
    int devices    = 0;
    const auto err = cudaGetDeviceCount(&devices);
    if (ninfer::test::cuda_unavailable(err) || (err == cudaSuccess && !devices)) { return 77; }
    try {
        sizes<Nano>(QType::GGUF_IQ4_XS, QType::GGUF_IQ4_XS);
        sizes<Nano>(QType::GGUF_Q8_0, QType::GGUF_MXFP4);
        sizes<Nano>(QType::GGUF_MXFP4, QType::GGUF_Q4_0);
        run<Nano>(QType::GGUF_IQ4_XS, QType::GGUF_Q8_0, 1100, 7);
        sizes<Flash>(QType::GGUF_Q4_0, QType::GGUF_IQ4_XS);
        run<Nano>(QType::GGUF_IQ3_S, QType::GGUF_Q4_K, 15, 8);
        run<Nano>(QType::GGUF_IQ2_XXS, QType::GGUF_IQ3_S, 15, 9);
        run<Nano>(QType::GGUF_IQ3_S, QType::GGUF_IQ3_S, 20, 10);
        run<Nano>(QType::GGUF_IQ2_S, QType::GGUF_IQ2_S, 24, 11);
        std::cout << "Mistral 5 experts in ggml blocks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
