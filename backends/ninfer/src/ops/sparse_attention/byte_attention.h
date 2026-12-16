#pragma once

// The sparse attention's prompt calls over a cache of int8 keys and values (Int8Group64: 256 codes
// and four FP16 scales a row, the keys in the rotated basis) on the s8 tensor-core products
// (byte_attention.cu).

#include "ops/common/device_tier.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

struct ByteAttention {
    const __nv_bfloat16* q          = nullptr; // [256, group * kv_heads, tokens]
    const int* first                = nullptr;
    const int* selected             = nullptr; // [512, tokens]
    const int* counts               = nullptr;
    const void* k_pages             = nullptr;
    const void* v_pages             = nullptr;
    const void* k_scales            = nullptr;
    const void* v_scales            = nullptr;
    const std::int32_t* block_table = nullptr;
    __nv_bfloat16* out              = nullptr;
    float scale                     = 0.0F;
    int tokens                      = 0;
    int kv_heads                    = 0;
    int group                       = 0;     // query heads per KV head: 12, 8, 6 or 4
    bool streamed                   = false; // pages of 4 positions instead of 64
};

// Whether a device of `tier` runs the prompt calls on these products. Turing and older have no
// m16n8k32 s8 product.
[[nodiscard]] bool byte_attention_faster(DeviceTier tier);

void launch_byte_attention(const ByteAttention& call, cudaStream_t stream);

} // namespace ninfer::ops::detail
