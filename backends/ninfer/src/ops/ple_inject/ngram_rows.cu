// ninfer::ops - decode of staged Qwen3.8-Flash-Next family n-gram rows (contract in
// include/ninfer/ops/ngram_rows.h).
#include "ninfer/ops/ngram_rows.h"

#include "core/device_launch.h"
#include "ops/common/fp8_device.cuh"
#include "ops/common/math.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

// The widest row: one thread per value of a row.
constexpr std::int32_t kMaxRowWidth = 256;

// Each kernel runs one block of `width` threads per row.
__global__ void __launch_bounds__(kMaxRowWidth)
    ngram_fp8_rows_kernel(const std::uint8_t* __restrict__ rows, std::int64_t row_count,
                          __nv_bfloat16* __restrict__ embedding) {
    const std::int64_t row = blockIdx.x;
    const int width        = blockDim.x;
    const int j            = threadIdx.x;
    if (row >= row_count) return;
    const std::uint8_t* source = rows + row * (width + 2);
    __half_raw scale_raw;
    scale_raw.x       = static_cast<unsigned short>(source[width] | (source[width + 1] << 8));
    const float scale = __half2float(__half(scale_raw));
    __nv_fp8_e4m3 code;
    code.__x = source[j];
    embedding[row * width + j] = __float2bfloat16_rn(static_cast<float>(code) * scale);
}

// ggml's IQ4_NL codebook.
__constant__ std::int8_t kIq4NlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                             1,    13,   25,  38,  53,  69,  89,  113};
constexpr std::int32_t kIq4NlBlockBytes   = 18;

__global__ void __launch_bounds__(kMaxRowWidth)
    ngram_iq4nl_rows_kernel(const std::uint8_t* __restrict__ rows, std::int64_t row_count,
                            __nv_bfloat16* __restrict__ embedding) {
    const std::int64_t row = blockIdx.x;
    const int width        = blockDim.x;
    const int j            = threadIdx.x;
    if (row >= row_count) return;
    const std::uint8_t* block =
        rows + row * (width / 32 * kIq4NlBlockBytes) + (j / 32) * kIq4NlBlockBytes;
    __half_raw scale_raw;
    scale_raw.x                = static_cast<unsigned short>(block[0] | (block[1] << 8));
    const float scale          = __half2float(__half(scale_raw));
    const int i                = j % 32;
    const int code             = i < 16 ? (block[2 + i] & 0xF) : (block[2 + i - 16] >> 4);
    embedding[row * width + j] = __float2bfloat16_rn(scale * float(kIq4NlValues[code]));
}

constexpr std::int32_t kQ8_0BlockBytes = 34;

__global__ void __launch_bounds__(kMaxRowWidth)
    ngram_q8_0_rows_kernel(const std::uint8_t* __restrict__ rows, std::int64_t row_count,
                           __nv_bfloat16* __restrict__ embedding) {
    const std::int64_t row = blockIdx.x;
    const int width        = blockDim.x;
    const int j            = threadIdx.x;
    if (row >= row_count) return;
    const std::uint8_t* block =
        rows + row * (width / 32 * kQ8_0BlockBytes) + (j / 32) * kQ8_0BlockBytes;
    __half_raw scale_raw;
    scale_raw.x                = static_cast<unsigned short>(block[0] | (block[1] << 8));
    const float scale          = __half2float(__half(scale_raw));
    const int byte             = block[2 + j % 32];
    const int code             = byte < 128 ? byte : byte - 256;
    embedding[row * width + j] = __float2bfloat16_rn(scale * float(code));
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("ngram_embed_rows: ") + message); }
}

bool valid_width(std::int64_t width) {
    return width > 0 && width % 32 == 0 && width <= kMaxRowWidth;
}

} // namespace

std::uint32_t ngram_row_bytes(NgramRowFormat format, std::uint32_t width) {
    if (!valid_width(width)) {
        throw std::invalid_argument("ngram_row_bytes: a row is a multiple of 32 values up to 256, "
                                    "not " + std::to_string(width));
    }
    switch (format) {
    case NgramRowFormat::Bf16:
        return width * 2;
    case NgramRowFormat::Fp8E4M3RowScale:
        return width + 2;
    case NgramRowFormat::Iq4Nl:
        return width / 32 * kIq4NlBlockBytes;
    case NgramRowFormat::Q8_0:
        return width / 32 * kQ8_0BlockBytes;
    }
    throw std::invalid_argument("ngram_row_bytes: unknown format");
}

void ngram_embed_rows(const Tensor& rows, NgramRowFormat format, std::int32_t heads,
                      Tensor& embedding, cudaStream_t stream) {
    require(heads > 0, "heads must be positive");
    const std::int32_t tokens = embedding.ne[1];
    require(tokens > 0, "tokens must be positive");
    require(embedding.dtype == DType::BF16 && embedding.is_contiguous() &&
                embedding.data != nullptr && embedding.ne[0] % heads == 0 &&
                valid_width(embedding.ne[0] / heads) && embedding.ne[2] == 1 &&
                embedding.ne[3] == 1,
            "embedding must be contiguous BF16 [heads * width, tokens], a width a multiple of 32 "
            "up to 256");
    const std::int32_t width = embedding.ne[0] / heads;
    require(rows.dtype == DType::U8 && rows.is_contiguous() && rows.data != nullptr &&
                rows.ne[0] == static_cast<std::int32_t>(
                                  ngram_row_bytes(format, static_cast<std::uint32_t>(width))) &&
                rows.ne[1] == heads * tokens && rows.ne[2] == 1 && rows.ne[3] == 1,
            "rows must be contiguous U8 [row_bytes, heads * tokens]");
    const std::int64_t row_count = static_cast<std::int64_t>(heads) * tokens;
    if (format == NgramRowFormat::Bf16) {
        // The rows already are the embedding's bytes, in its order.
        CUDA_CHECK(cudaMemcpyAsync(embedding.data, rows.data,
                                   static_cast<std::size_t>(row_count) * width * 2,
                                   cudaMemcpyDeviceToDevice, stream));
        return;
    }
    const auto grid  = static_cast<unsigned>(row_count);
    const auto block = static_cast<unsigned>(width);
    const auto* in   = static_cast<const std::uint8_t*>(rows.data);
    auto* out        = static_cast<__nv_bfloat16*>(embedding.data);
    if (format == NgramRowFormat::Iq4Nl) {
        ngram_iq4nl_rows_kernel<<<grid, block, 0, stream>>>(in, row_count, out);
    } else if (format == NgramRowFormat::Q8_0) {
        ngram_q8_0_rows_kernel<<<grid, block, 0, stream>>>(in, row_count, out);
    } else {
        ngram_fp8_rows_kernel<<<grid, block, 0, stream>>>(in, row_count, out);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
