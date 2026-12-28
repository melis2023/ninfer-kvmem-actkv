// CUDA codec of STQ weight matrices. Device pointers throughout; the calls enqueue work on
// `stream` and throw std::runtime_error when CUDA reports an error. Packed tiles and INT8 codes
// need 4-byte alignment, the FP32 output of decode 16-byte alignment.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "orbitquant/stq_format.h"

namespace orbitquant::stq::cuda {

// Workspace that lets `tiles` tiles be searched at once. A few tiles per multiprocessor of the
// device keep it busy; more only cost memory (32 KiB to 4.2 MiB a tile). 4-byte aligned.
std::size_t encode_workspace_bytes(int bits, std::int64_t tiles);

// orbitquant::stq::encode on the GPU, with the same result up to floating-point ties. The
// workspace is in use until the stream has run past the call.
void encode(const float* weight, std::int64_t stride, std::int64_t outputs, std::int64_t inputs,
            int bits, TileOrder order, std::uint8_t* packed, void* workspace,
            std::size_t workspace_bytes, cudaStream_t stream);

// Decodes to INT8 codes [outputs][inputs]: code * int8_scale(bits) approximates the unit-variance
// weight.
void decode_int8(const std::uint8_t* packed, std::int64_t outputs, std::int64_t inputs, int bits,
                 TileOrder order, std::int8_t* codes, cudaStream_t stream);

// Decodes to unit-variance weights.
void decode(const std::uint8_t* packed, std::int64_t outputs, std::int64_t inputs, int bits,
            TileOrder order, float* weight, cudaStream_t stream);

}  // namespace orbitquant::stq::cuda
