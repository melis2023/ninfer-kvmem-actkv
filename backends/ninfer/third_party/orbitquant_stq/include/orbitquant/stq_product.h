// Product of INT8 activations and STQ weight tiles on CUDA. The tiles are decoded in the registers
// of the GPU, so no dense weight is stored. Device pointers throughout; the calls enqueue work on
// `stream` of the current device and throw std::runtime_error when CUDA reports an error.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "orbitquant/stq_format.h"

namespace orbitquant::stq::cuda {

// More rows than this need a workspace, where `multiply` may reorder their activations.
inline constexpr std::int64_t kRowsWithoutWorkspace = 1;

// out[r][o] = sum_i(x[r][i] * code[o][i]) * x_scales[r] * output_scales[o] * scale + bias[o],
// where code * int8_scale(bits) approximates the unit-variance weight (see decode_int8).
//
// `multiply` picks the kernel and the shape of its blocks from the rows, the outputs, the bits and
// the GPU. One row is multiplied with integer dot products. More rows are multiplied on tensor
// cores where the GPU and the code in the library have compute capability 7.5 (Turing) or newer.
// With 7.0 (Volta) more than 32 rows take its FP16 tensor cores if that is faster. Integer dot
// products take the rest. nvcc 13 takes 7.5 by default. The kernel for many rows needs 8.0 (Ampere)
// in both. Only 2, 3, 4 and 5 bits have the kernels for many rows and for Volta. Whatever the
// kernel, the results are the same bits.
struct Product {
  const std::int8_t* x;     // [rows][inputs], 4-byte aligned; 16 is faster for 2 to 8 rows
  const float* x_scales;    // [rows]
  const std::uint8_t* packed;  // tiles of [outputs][inputs] weights, 16-byte aligned
  int bits;
  TileOrder order;
  const void* output_scales;  // [outputs]
  ValueType output_scales_type;
  float scale;
  const void* bias;  // [outputs] of the type of `out`, or null
  void* out;         // [rows][outputs]
  ValueType type;
  std::int64_t rows, outputs, inputs;
};

// Scratch memory of `multiply`, 16-byte aligned; none for kRowsWithoutWorkspace rows. It is in use
// until the stream has run past the call. `multiply` throws std::invalid_argument without it.
std::size_t product_workspace_bytes(std::int64_t rows, std::int64_t inputs);

void multiply(const Product& product, void* workspace, cudaStream_t stream);

}  // namespace orbitquant::stq::cuda
