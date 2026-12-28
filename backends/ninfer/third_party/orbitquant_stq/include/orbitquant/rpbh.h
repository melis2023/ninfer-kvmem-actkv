// The RPBH rotation of OrbitQuant (random permutation, random signs, block Hadamard transform) on
// the CPU. C++17, no dependencies beyond the standard library.
//
// R is orthogonal: value i of a block of the row x R is
//
//   sum_j H[i][j] * signs[j] * x[permutation[j]] / sqrt(block),
//
// where j runs over the block and H is the Hadamard matrix in Sylvester order.
#pragma once

#include <cstdint>
#include <vector>

#include "orbitquant/stq.h"

namespace orbitquant::stq {

struct Rpbh {
  std::vector<std::int32_t> permutation;  // [dim]
  std::vector<std::int8_t> signs;         // [dim], 1 or -1
  std::int64_t block = 0;                 // a power of two that divides dim

  std::int64_t dim() const { return std::int64_t(permutation.size()); }
};

// A package with two rounds rotates by make_rpbh(dim, seed + kPreRotationSeedOffset) first.
inline constexpr std::uint64_t kPreRotationSeedOffset = 0x9E3779B9;

// The largest power of two that divides `dim`: the block that OrbitQuant takes by default.
std::int64_t default_rpbh_block(std::int64_t dim);

// The rotation that OrbitQuant derives from the seed of a package. The tables are those of
// torch.randperm and torch.randint with a CPU generator. `block` 0 stands for the default.
Rpbh make_rpbh(std::int64_t dim, std::uint64_t seed, std::int64_t block = 0);

// out = x R, both [rows][dim]. They may be the same matrix. An empty `parallel` uses all hardware
// threads.
void rotate(const float* x, std::int64_t rows, const Rpbh& rotation, float* out,
            const ParallelFor& parallel = {});

}  // namespace orbitquant::stq
