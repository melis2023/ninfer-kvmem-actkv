#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer {

// One stored group. The fractional offset precedes multiplication, not a post-scale bias.
struct alignas(4) FractionalQ4Block {
    std::uint8_t codes[128];
    __half scale;
    __half offset;

    __device__ __forceinline__ __nv_bfloat16 value(unsigned code) const {
        return __float2bfloat16_rn((float(code) + __half2float(offset)) * __half2float(scale));
    }
};

static_assert(sizeof(FractionalQ4Block) == 132);

} // namespace ninfer
