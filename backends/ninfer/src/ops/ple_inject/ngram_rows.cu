// ninfer::ops - decode of staged n-gram table rows (contract in include/ninfer/ops/ngram_rows.h).
#include "ninfer/ops/ngram_rows.h"

#include "core/device_launch.h"
#include "ops/common/fp8_device.cuh"
#include "ops/common/math.h"
#include "ops/linear/gguf/gguf_linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::ops {
namespace {

// The widest row: one thread per value of a row.
constexpr std::int32_t kMaxRowWidth = 256;

// One block of `width` threads per row.
template <typename T>
__global__ void __launch_bounds__(kMaxRowWidth)
    ngram_fp8_rows_kernel(const std::uint8_t* __restrict__ rows, std::int64_t row_count,
                          T* __restrict__ embedding) {
    const std::int64_t row = blockIdx.x;
    const int width        = blockDim.x;
    const int j            = threadIdx.x;
    if (row >= row_count) return;
    const std::uint8_t* source = rows + row * (width + 2);
    __half_raw scale_raw;
    scale_raw.x       = static_cast<unsigned short>(source[width] | (source[width + 1] << 8));
    const float scale = __half2float(__half(scale_raw));
    __nv_fp8_e4m3 code;
    code.__x          = source[j];
    const float value = static_cast<float>(code) * scale;
    if constexpr (std::is_same_v<T, float>) {
        embedding[row * width + j] = value;
    } else {
        embedding[row * width + j] = __float2bfloat16_rn(value);
    }
}

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("ngram_embed_rows: ") + message); }
}

template <typename T>
void decode(const Tensor& rows, QType format, std::int32_t width, std::int32_t count, T* out,
            cudaStream_t stream) {
    if (format == QType::FP8_E4M3FN_ROW_FP16) {
        ngram_fp8_rows_kernel<T>
            <<<static_cast<unsigned>(count), static_cast<unsigned>(width), 0, stream>>>(
                static_cast<const std::uint8_t*>(rows.data), count, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    Weight table;
    table.qtype   = format;
    table.layout  = is_gguf(format) ? QuantLayout::GgufBlocks : QuantLayout::Contiguous;
    table.qdata   = rows.data;
    table.payload = rows.data;
    table.n = table.shape[0] = table.padded_shape[0] = count;
    table.k = table.shape[1] = table.padded_shape[1] = width;
    table.ndim                                       = 2;
    detail::table_rows(table, nullptr, count, out, width, stream);
}

} // namespace

bool ngram_row_supported(QType format, std::uint64_t width) noexcept {
    if (width == 0 || width % 32 != 0 || width > kMaxRowWidth) { return false; }
    if (format == QType::BF16 || format == QType::FP8_E4M3FN_ROW_FP16) { return true; }
    return is_gguf(format) && width % gguf_block_shape(format).elements == 0;
}

std::uint32_t ngram_row_bytes(QType format, std::uint32_t width) {
    if (!ngram_row_supported(format, width)) {
        throw std::invalid_argument("ngram_row_bytes: a row is a multiple of 32 values up to 256 in "
                                    "BF16, row-scaled FP8 or whole GGUF blocks, not " +
                                    std::to_string(width) + " values of format " +
                                    std::to_string(static_cast<int>(format)));
    }
    if (format == QType::BF16) { return width * 2; }
    if (format == QType::FP8_E4M3FN_ROW_FP16) { return width + 2; }
    const auto block = gguf_block_shape(format);
    return static_cast<std::uint32_t>(width / block.elements * block.bytes);
}

void ngram_embed_rows(const Tensor& rows, QType format, std::int32_t heads, Tensor& embedding,
                      cudaStream_t stream) {
    require(heads > 0, "heads must be positive");
    const std::int32_t tokens = embedding.ne[1];
    require(tokens > 0, "tokens must be positive");
    require((embedding.dtype == DType::BF16 || embedding.dtype == DType::FP32) &&
                embedding.is_contiguous() && embedding.data != nullptr &&
                embedding.ne[0] % heads == 0 &&
                ngram_row_supported(format, static_cast<std::uint64_t>(embedding.ne[0] / heads)) &&
                embedding.ne[2] == 1 && embedding.ne[3] == 1,
            "embedding must be contiguous BF16 or FP32 [heads * width, tokens], a width a multiple "
            "of 32 up to 256 that whole blocks of the format fill");
    const std::int32_t width = embedding.ne[0] / heads;
    require(rows.dtype == DType::U8 && rows.is_contiguous() && rows.data != nullptr &&
                rows.ne[0] == static_cast<std::int32_t>(
                                  ngram_row_bytes(format, static_cast<std::uint32_t>(width))) &&
                rows.ne[1] == heads * tokens && rows.ne[2] == 1 && rows.ne[3] == 1,
            "rows must be contiguous U8 [row_bytes, heads * tokens]");
    const std::int32_t count = heads * tokens;
    if (embedding.dtype == DType::FP32) {
        decode(rows, format, width, count, static_cast<float*>(embedding.data), stream);
    } else if (format == QType::BF16) {
        // The rows already are the embedding's bytes, in its order.
        CUDA_CHECK(cudaMemcpyAsync(embedding.data, rows.data,
                                   static_cast<std::size_t>(count) * width * 2,
                                   cudaMemcpyDeviceToDevice, stream));
    } else {
        decode(rows, format, width, count, static_cast<__nv_bfloat16*>(embedding.data), stream);
    }
}

} // namespace ninfer::ops
