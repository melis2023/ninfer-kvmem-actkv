#pragma once

#include "core/qtype.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstdint>

namespace ninfer::ops {

// Stored rows of the n-gram tables of Qwen3.8-Flash-Next's family, DeepSeek-V4.1-Flash and
// Hy4-Flash. One row is one hash head's `width`-wide slice of the embedding: 160 values for
// Qwen3.8-Flash-Next (an embedding of 2560 over 16 heads), 128 for Qwen4-35B-A3B, 256 for the
// Engram tables. A width is a multiple of 32 up to 256. A row's format is
//   BF16: `width` values, 2 * width bytes, the checkpoint's own encoding;
//   FP8_E4M3FN_ROW_FP16: `width` E4M3 codes followed by one FP16 scale, width + 2 bytes,
//     value = e4m3(code) * scale;
//   a GGUF block type whose blocks fill the width (32 values, or up to 256 where the row is as
//     wide): the ggml blocks as stored, width / elements * bytes.

// Whether the engine decodes rows of `width` values stored in `format`.
[[nodiscard]] bool ngram_row_supported(QType format, std::uint64_t width) noexcept;

// The bytes of one such row; throws std::invalid_argument for one ngram_row_supported() refuses.
[[nodiscard]] std::uint32_t ngram_row_bytes(QType format, std::uint32_t width);

/**
 * Decodes staged n-gram rows into the embedding. `embedding` is BF16 or FP32 [heads * width,
 * tokens], head h of token t at [h * width, h * width + width), which sets the row width; `rows` is
 * U8 [ngram_row_bytes(format, width), heads * tokens], the rows of token t in head order at columns
 * t * heads .. t * heads + heads - 1, as the hash addressed them. The oracle decodes each stored
 * row exactly (an FP8 code times its FP16 scale in FP64) and the output is compared after its
 * store: BF16 rows are copied bit-exactly, other rows round once to nearest even, FP32 holds every
 * value exactly but those of blocks whose product of scales needs more bits.
 * No workspace or state.
 */
void ngram_embed_rows(const Tensor& rows, QType format, std::int32_t heads, Tensor& embedding,
                      cudaStream_t stream);

} // namespace ninfer::ops
