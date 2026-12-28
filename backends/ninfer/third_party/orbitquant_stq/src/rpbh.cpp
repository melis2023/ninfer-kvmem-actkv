#include "orbitquant/rpbh.h"

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

#include "parallel.h"

namespace orbitquant::stq {

std::int64_t default_rpbh_block(std::int64_t dim) { return dim & -dim; }

Rpbh make_rpbh(std::int64_t dim, std::uint64_t seed, std::int64_t block) {
  if (dim <= 0 || dim > std::numeric_limits<std::int32_t>::max()) {
    throw std::invalid_argument("the dimension of an RPBH rotation is a positive 32-bit number");
  }
  if (block == 0) block = default_rpbh_block(dim);
  if (block < 0 || (block & (block - 1)) != 0 || dim % block != 0) {
    throw std::invalid_argument("an RPBH block is a power of two that divides the dimension");
  }
  Rpbh rotation;
  rotation.block = block;
  rotation.permutation.resize(std::size_t(dim));
  rotation.signs.resize(std::size_t(dim));
  for (std::int64_t i = 0; i < dim; ++i) rotation.permutation[i] = std::int32_t(i);
  // PyTorch seeds its generator with the low half of the seed.
  std::mt19937 random(static_cast<std::uint32_t>(seed));
  for (std::int64_t i = 0; i + 1 < dim; ++i) {
    std::swap(rotation.permutation[i], rotation.permutation[i + random() % (dim - i)]);
  }
  for (auto& sign : rotation.signs) sign = random() % 2 == 0 ? -1 : 1;
  return rotation;
}

void rotate(const float* x, std::int64_t rows, const Rpbh& rotation, float* out,
            const ParallelFor& parallel) {
  const std::int64_t dim = rotation.dim(), block = rotation.block;
  const float normalization = float(1.0 / std::sqrt(double(block)));
  run(parallel, rows, [&](std::int64_t row) {
    std::vector<float> values(static_cast<std::size_t>(dim));
    for (std::int64_t i = 0; i < dim; ++i) {
      values[i] = x[row * dim + rotation.permutation[i]] * float(rotation.signs[i]);
    }
    for (std::int64_t width = 1; width < block; width *= 2) {
      for (std::int64_t first = 0; first < dim; first += 2 * width) {
        for (std::int64_t i = first; i < first + width; ++i) {
          const float left = values[i], right = values[i + width];
          values[i] = left + right;
          values[i + width] = left - right;
        }
      }
    }
    for (std::int64_t i = 0; i < dim; ++i) out[row * dim + i] = values[i] * normalization;
  });
}

}  // namespace orbitquant::stq
