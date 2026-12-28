#include "ops/moe_experts/stq_expert_cpu.h"

#include <orbitquant/rpbh.h>
#include <orbitquant/stq.h>
#include <orbitquant/stq_format.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::ops {
namespace {

namespace orbit = orbitquant::stq;

constexpr int kTile = orbit::kTile;

float bf16_to_float(std::uint16_t word) {
    const std::uint32_t bits = std::uint32_t(word) << 16;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// The INT8 codes of every window of a width: [window * values_per_window + index].
const std::vector<std::int8_t>& window_codes(int width) {
    static std::array<std::once_flag, (kStqMaxRate - kStqMinRate) / 2 + 1> made;
    static std::array<std::vector<std::int8_t>, made.size()> tables;
    const auto at = std::size_t(orbit::format(width).rate() - kStqMinRate) / 2;
    std::call_once(made[at], [&] {
        const std::vector<float>& weights = orbit::codebook(width);
        std::vector<std::int8_t> out(weights.size());
        std::transform(weights.begin(), weights.end(), out.begin(), [&](float weight) {
            return static_cast<std::int8_t>(std::nearbyint(weight * orbit::int8_factor(width)));
        });
        tables[at] = std::move(out);
    });
    return tables[at];
}

// kBits: the width where the compiler knows it, or 0.
template <int kBits>
void sums_scalar(int width, const std::uint8_t* tiles, const StqCpuActivation& x,
                 std::int32_t* sums) {
    const orbit::Format format = orbit::format(kBits != 0 ? kBits : width);
    const auto& codes          = window_codes(width);
    std::array<std::uint32_t, orbit::format(kBits != 0 ? kBits : 8).tile_words()> words;
    std::fill_n(sums, std::size_t(x.tokens()) * kTile, 0);
    for (int tile = 0; tile < x.k() / kTile; ++tile) {
        std::memcpy(words.data(), tiles + std::size_t(tile) * format.tile_bytes(),
                    format.tile_bytes());
        for (int step = 0; step < format.steps(); ++step) {
            const std::uint32_t window = orbit::read_window(words.data(), format, step);
            for (int index = 0; index < format.values_per_window; ++index) {
                const int slot = step * format.values_per_window + index;
                const int code = codes[std::size_t(window) * format.values_per_window + index];
                for (int t = 0; t < x.tokens(); ++t) {
                    sums[t * kTile + orbit::slot_output(slot)] +=
                        code * x.codes(t)[tile * 2 * kTile + slot % (2 * kTile)];
                }
            }
        }
    }
}

stq_cpu_detail::Sums sums_of(int width, [[maybe_unused]] GgufCpuBackend backend) {
#if defined(NINFER_CPU_EXPERT_X86)
    if (gguf_cpu_backend_avx2(backend)) { return stq_cpu_detail::sums_avx2(width); }
#endif
    switch (width) {
    case 24: return sums_scalar<24>;
    case 28: return sums_scalar<28>;
    case 2: return sums_scalar<2>;
    case 40: return sums_scalar<40>;
    case 3: return sums_scalar<3>;
    case 4:
        return sums_scalar<4>;
    case 5:
        return sums_scalar<5>;
    default:
        return sums_scalar<0>;
    }
}

template <class T>
std::vector<T> read_table(const T* device, std::size_t count) {
    std::vector<T> out(count);
    if (const cudaError_t error =
            cudaMemcpy(out.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost);
        error != cudaSuccess) {
        throw std::runtime_error(std::string("STQ CPU basis: ") + cudaGetErrorString(error));
    }
    return out;
}

} // namespace

bool stq_cpu_supported(QType format, int k, const RpbhInput& basis) noexcept {
    return is_stq(format) && k > 0 && k % kTile == 0 && basis.permutation != nullptr &&
           basis.signs != nullptr && basis.rounds > 0 && basis.block > 0 && k % basis.block == 0 &&
           basis.levels == 0;
}

StqCpuBasis::StqCpuBasis(const RpbhInput& basis, int k) {
    const auto columns     = std::size_t(k);
    const auto permutation = read_table(basis.permutation, columns * std::size_t(basis.rounds));
    const auto signs       = read_table(basis.signs, columns * std::size_t(basis.rounds));
    std::vector<orbit::Rpbh> rounds;
    for (std::size_t round = 0; round < std::size_t(basis.rounds); ++round) {
        const auto first = std::ptrdiff_t(round * columns), last = first + k;
        rounds.push_back({{permutation.begin() + first, permutation.begin() + last},
                          {signs.begin() + first, signs.begin() + last},
                          basis.block});
    }
    rounds_ = std::make_shared<const std::vector<orbit::Rpbh>>(std::move(rounds));
}

float StqCpuBasis::quantize(const std::uint16_t* column, std::int8_t* codes,
                            std::vector<float>& space) const {
    static const orbit::ParallelFor here = [](std::int64_t count, const auto& body) {
        for (std::int64_t i = 0; i < count; ++i) { body(i); }
    };
    const std::vector<orbit::Rpbh>& rounds = *rounds_;
    const auto k                           = std::size_t(rounds.front().dim());
    space.resize(k);
    std::transform(column, column + k, space.begin(), bf16_to_float);
    for (std::size_t round = 0; round < rounds.size(); ++round) {
        // A column lies in BF16 between two rounds.
        if (round != 0) {
            for (float& value : space) {
                value = bf16_to_float(gguf_cpu_detail::float_to_bf16(value));
            }
        }
        orbit::rotate(space.data(), 1, rounds[round], space.data(), here);
    }
    float peak = 0;
    for (const float value : space) { peak = std::max(peak, std::fabs(value)); }
    const float scale = std::max(peak, 1e-12F) / 127.0F;
    for (std::size_t j = 0; j < k; ++j) {
        codes[j] = static_cast<std::int8_t>(
            std::clamp(std::nearbyint(space[j] / scale), -127.0F, 127.0F));
    }
    return scale;
}

void StqCpuActivation::fit(int tokens, int k) {
    tokens_ = tokens;
    k_      = k;
    codes_.resize(std::size_t(tokens) * 2 * std::size_t(k));
    scales_.resize(std::size_t(tokens));
}

void StqCpuActivation::set(int token, const std::int8_t* codes, float scale) {
    std::int16_t* out = codes_.data() + std::size_t(token) * 2 * std::size_t(k_);
    for (int first = 0; first < k_; first += kTile) {
        for (int slot = 0; slot < 2 * kTile; ++slot) {
            *out++ = codes[first + orbit::slot_input(slot)];
        }
    }
    scales_[std::size_t(token)] = scale;
}

void stq_cpu_rows(const StqCpuMatrix& w, const StqCpuActivation& x, int row_begin, int row_end,
                  float* y, std::size_t y_stride, GgufCpuBackend backend) {
    if (!is_stq(w.format) || w.k != x.k() || w.k % kTile != 0 || row_begin % kTile != 0 ||
        row_end % kTile != 0 || w.tiles == nullptr || w.norms == nullptr) {
        throw std::invalid_argument("STQ CPU rows: whole tiles over the activation's columns");
    }
    const int width             = stq_width(w.format);
    const auto sums_of_tiles    = sums_of(width, backend);
    const std::size_t row_bytes = std::size_t(stq_row_bytes(w.format, w.k));
    std::vector<std::int32_t> sums(std::size_t(x.tokens()) * kTile);
    for (int first = row_begin; first < row_end; first += kTile) {
        sums_of_tiles(width, w.tiles + std::size_t(first) * row_bytes, x, sums.data());
        for (int t = 0; t < x.tokens(); ++t) {
            float* out = y + std::size_t(t) * y_stride + first;
            for (int r = 0; r < kTile; ++r) {
                const float scaled = float(sums[std::size_t(t * kTile + r)]) * x.scale(t);
                out[r]             = scaled * bf16_to_float(w.norms[first + r]) * w.factor;
            }
        }
    }
}

} // namespace ninfer::ops
