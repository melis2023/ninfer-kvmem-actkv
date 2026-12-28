// The RPBH rotation of OrbitQuant on CUDA, and the activations it quantizes in the rotated basis.
// Device pointers throughout; the calls enqueue work on `stream` of the current device and throw
// std::runtime_error when CUDA reports an error.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "orbitquant/stq_format.h"

namespace orbitquant::stq::cuda {

// Device copies of the tables of one rotation.
struct RotationTables {
  const std::int32_t* permutation;  // [dim]
  const std::int8_t* signs;         // [dim], 1 or -1
  std::int64_t dim;                 // a multiple of 8
  std::int64_t block;               // a power of two that divides dim
};

// Lloyd-Max codebook of the activations. The codes are INT8 values that stand for its centroids.
struct ActivationTables {
  const float* boundaries;    // [levels - 1], ascending
  const std::int8_t* codes;   // [levels]
  int levels;                 // 4, 8, 16, 32 or 64
  float eps;                  // added to the norm of a row
};

// Whether the current device rotates rows of `dim` values with this Hadamard block; 0 stands for the
// largest power of two that divides `dim`. One Hadamard block has to fit into the shared memory of a
// CUDA block, 4 * block + 1344 bytes: up to 16384 values on GeForce cards since Ampere, 8192 on
// older ones. A row that does not fit as a whole is rotated in parts, which is slower. So is a row
// where x, the permutation or the result of `rotate` is not aligned to 16 bytes, or the signs are
// not aligned to 8.
bool rotation_supported(std::int64_t dim, std::int64_t block = 0);

// out = x R, both [rows][dim] of `type`. They must not overlap.
void rotate(const void* x, ValueType type, std::int64_t rows, const RotationTables& rotation,
            void* out, cudaStream_t stream);

// INT8 codes [rows][dim] of x R, 4-byte aligned. With `codebook` a row is divided by its norm,
// which goes to `scales`; without it the codes are round(x R / scale) with scale = max|x R| / 127.
void quantize_activations(const void* x, ValueType type, std::int64_t rows,
                          const RotationTables& rotation, const ActivationTables* codebook,
                          std::int8_t* codes, float* scales, cudaStream_t stream);

}  // namespace orbitquant::stq::cuda
