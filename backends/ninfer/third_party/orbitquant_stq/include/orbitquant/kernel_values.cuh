// Floating point values of the CUDA kernels. PyTorch's own types are not available to NVRTC, and
// one kernel for all types keeps the libraries small.
#pragma once

#include "orbitquant/stq_format.h"

namespace orbitquant::stq::cuda {

__device__ __forceinline__ float load(const void* values, ValueType type, std::size_t at) {
  if (type == ValueType::kFloat32) return static_cast<const float*>(values)[at];
  const unsigned short bits = static_cast<const unsigned short*>(values)[at];
  if (type == ValueType::kBfloat16) return __uint_as_float(std::uint32_t(bits) << 16);
  float value;
  asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
  return value;
}

// The bits of a BF16 or FP16 value. Rounds to nearest, ties to even, as PyTorch does.
__device__ __forceinline__ unsigned short half_bits(ValueType type, float value) {
  unsigned short bits;
  if (type == ValueType::kBfloat16) {
    const std::uint32_t wide = __float_as_uint(value);
    bits = value != value ? 0x7FC0u : (wide + 0x7FFFu + ((wide >> 16) & 1u)) >> 16;
  } else {
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
  }
  return bits;
}

__device__ __forceinline__ void store(void* values, ValueType type, std::size_t at, float value) {
  if (type == ValueType::kFloat32) {
    static_cast<float*>(values)[at] = value;
  } else {
    static_cast<unsigned short*>(values)[at] = half_bits(type, value);
  }
}

}  // namespace orbitquant::stq::cuda
