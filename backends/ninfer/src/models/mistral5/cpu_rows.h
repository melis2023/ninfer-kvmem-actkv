#pragma once

// Stored GGUF_MXFP4 rows against up to four FP32 inputs on the CPU, bit for bit as the GPU's
// narrow_kernel (experts.cu): column i of every 32-column block adds its exact weight times the
// input to lane i of 32 fused FP32 sums, which end in one fixed tree: t[j] = lane[j] + lane[j +
// 16], then the sums of t's neighbours, of their pairs and so on.

#include <cstdint>

namespace ninfer::models::mistral5 {

inline constexpr int kCpuColumns = 4, kMxfp4Block = 17;

struct CpuRowsCall {
    const std::uint8_t* weights = nullptr; // row 0: k / 32 blocks of 17 bytes
    int k                       = 0;
    int begin = 0, end = 0;
    int columns                 = 0;
    const float* x[kCpuColumns] = {};    // k values each
    float* out[kCpuColumns]     = {};    // out[c][r]
    bool activate               = false; // expert_relu2 of each sum
};

// Every sum rounds to BF16 last, ties to even.
void cpu_rows_scalar(const CpuRowsCall& call);
void cpu_rows_avx2(const CpuRowsCall& call);
void cpu_rows_avx512(const CpuRowsCall& call);

} // namespace ninfer::models::mistral5
