#pragma once

// The tensor-core form of a decode call's NVFP4 expert banks (moe_experts_gguf's decode form):
// every weight a BF16 operand, exactly, of the BF16 tensor-core product, the inputs BF16 as they
// are (W4A16). Contract in include/ninfer/ops/moe_experts.h.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Whether the current device runs the form: BF16 tensor cores (sm_80 or newer).
[[nodiscard]] bool nvfp4_tc_device();

// Pair 32*b + 8*s + j of a token holds values j and j + 8 of 16-value sub-block 4*b + s.
// These are the two values of one stored weight byte.
struct Nvfp4TcPrepArgs {
    const __nv_bfloat16* m = nullptr; // BF16 [tokens][k]
    int k = 0, tokens = 0;
    std::uint32_t* permuted  = nullptr; // [tokens][k / 2] pairs
    unsigned long long* zero = nullptr; // zeroed when given
    int zero_count           = 0;
};

// The gate and up rows of every slot's expert over the tokens that route to it: block (x, y) takes
// rows [8 x, 8 x + 8) of slot y's expert when no earlier slot holds it, and stores the middles
// silu(gate) * up of its pairs as BF16 in the permuted order above, so the down kernel reads them
// as its inputs.
struct Nvfp4TcUpArgs {
    const std::uint32_t* permuted = nullptr; // [tokens][k / 2]
    int k = 0, rows = 0;                     // hidden and the experts' width
    const std::int32_t* ids = nullptr;       // [slots]: negative entries skipped
    int slots = 0, per_token = 0;
    const std::uint8_t* const* gate = nullptr;
    const std::uint8_t* const* up   = nullptr;
    std::int64_t row_bytes          = 0;
    const float* scales             = nullptr; // [experts][3] by expert id, or null
    __nv_bfloat16* middle           = nullptr; // [slots][rows], permuted
};

// The down rows of every expert the up kernel served (the same reading of `ids`): block x takes
// rows [16 x, 16 x + 16) of all of them and adds each token's weighted pairs into the 2^-32
// fixed-point sum once. It reads `ids` and its first weights before the up grid is done.
struct Nvfp4TcDownArgs {
    int rows = 0, k = 0; // hidden and the experts' width
    const std::int32_t* ids = nullptr; // [slots], the up kernel's
    int slots = 0, per_token = 0, tokens = 0;
    const std::uint8_t* const* table = nullptr;
    std::int64_t row_bytes           = 0;
    const float* scales              = nullptr; // [experts][3] by expert id, or null
    const __nv_bfloat16* middle      = nullptr; // [slots][k], permuted
    const float* weights             = nullptr; // [slots]
    unsigned long long* fixed        = nullptr; // [tokens][rows]
};

void nvfp4_tc_prep(const Nvfp4TcPrepArgs& args, cudaStream_t stream);
// `staged`: the blocks copy their rows to shared memory whole cache lines at a time and read them
// there (hidden 2048 only), which is the faster read beside a weight read-ahead
// (ops::weight_read_ahead) and the slower one without (Qwen4-35B-A3B on an RTX 5090: 404.1 against
// 393.3 tok/s beside it, 346.9 against 350.4 without). The sums are the same.
void nvfp4_tc_up(const Nvfp4TcUpArgs& args, bool staged, cudaStream_t stream);
void nvfp4_tc_down(const Nvfp4TcDownArgs& args, bool staged, cudaStream_t stream);

} // namespace ninfer::ops::detail
