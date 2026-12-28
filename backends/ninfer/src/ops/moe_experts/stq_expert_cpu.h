#pragma once

// Host-resident STQ routed experts computed on the CPU from the tiles and norms the GPU reads, bit
// for bit as ops::stq_expert_rows computes them: a row's product is
//
//   ((sum_j code(W)[r][j] * codes[j]) * scale * norm[r]) * factor
//
// in FP32 over an integer sum. The input of a down product is rotated by OrbitQuant's own host code,
// whose transform has the bits of its CUDA kernels, and quantized as they quantize it. Inputs with a
// codebook (RpbhInput::levels) have no CPU form.

#include "core/qtype.h"
#include "core/weight.h"
#include "ops/moe_experts/gguf_expert_cpu.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace orbitquant::stq {
struct Rpbh; // orbitquant/rpbh.h
}

namespace ninfer::ops {

// Whether the CPU multiplies rows of `format` over k values whose input has `basis`.
[[nodiscard]] bool stq_cpu_supported(QType format, int k, const RpbhInput& basis) noexcept;

// An RpbhInput without a codebook in host memory: its rotations, one after the other.
class StqCpuBasis {
public:
    // Reads the basis's tables of k columns from the device.
    StqCpuBasis(const RpbhInput& basis, int k);

    // The BF16 column's INT8 codes in the basis, [k], and its scale. `space` is scratch.
    [[nodiscard]] float quantize(const std::uint16_t* column, std::int8_t* codes,
                                 std::vector<float>& space) const;

private:
    std::shared_ptr<const std::vector<orbitquant::stq::Rpbh>> rounds_;
};

// Quantized columns of k values in the order in which the rows read them.
class StqCpuActivation {
public:
    // Room for `tokens` columns of k values, a multiple of 16; set() then fills each.
    void fit(int tokens, int k);
    void set(int token, const std::int8_t* codes, float scale);
    [[nodiscard]] int tokens() const noexcept { return tokens_; }
    [[nodiscard]] int k() const noexcept { return k_; }
    [[nodiscard]] float scale(int token) const noexcept { return scales_[std::size_t(token)]; }
    // A tile's 16 inputs as 32 codes: slots 0 to 31 of a tile's stream take them in turn.
    [[nodiscard]] const std::int16_t* codes(int token) const noexcept {
        return codes_.data() + std::size_t(token) * 2 * std::size_t(k_);
    }

private:
    int tokens_ = 0, k_ = 0;
    std::vector<std::int16_t> codes_;
    std::vector<float> scales_;
};

// One expert's matrix: 16 x 16 tiles, sixteen rows' together, and a BF16 norm a row.
struct StqCpuMatrix {
    QType format              = QType::STQ2_ROW_BF16;
    const std::uint8_t* tiles = nullptr; // 4-byte aligned
    const std::uint16_t* norms = nullptr;
    int k                     = 0;
    float factor              = 0; // detail::orbit_factor
};

// y[t * y_stride + r] = row r . x[t] for the rows [row_begin, row_end) in whole tiles.
void stq_cpu_rows(const StqCpuMatrix& w, const StqCpuActivation& x, int row_begin, int row_end,
                  float* y, std::size_t y_stride, GgufCpuBackend backend);

namespace stq_cpu_detail {
// sums[t * 16 + r] = the integer sums of the sixteen rows whose tiles, of the width `width`
// (stq_width), start at `tiles`.
using Sums = void (*)(int width, const std::uint8_t* tiles, const StqCpuActivation& x,
                      std::int32_t* sums);
#if defined(NINFER_CPU_EXPERT_X86)
[[nodiscard]] Sums sums_avx2(int width);
#endif
} // namespace stq_cpu_detail

} // namespace ninfer::ops
