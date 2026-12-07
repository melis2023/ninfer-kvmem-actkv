#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstdint>

namespace ninfer::ops {

// Stored row encodings of the Qwen3.8-Flash-Next family's n-gram table. One row is one hash head's
// `width`-wide slice of the embedding: 160 values for Qwen3.8-Flash-Next (an embedding of 2560 over
// 16 heads), 128 for Qwen4-35B-A3B (2048 over 16). A width is a multiple of 32 up to 256.
enum class NgramRowFormat : std::uint8_t {
    // `width` BF16 values, 2 * width bytes: the checkpoint's own encoding (reference and oracle).
    Bf16,
    // `width` FP8 E4M3 codes followed by one FP16 scale, width + 2 bytes:
    // value = e4m3(code) * scale.
    Fp8E4M3RowScale,
    // width / 32 ggml IQ4_NL blocks of 32 values, 18 bytes each: an FP16 scale d and 16 bytes of
    // nibbles, value i = d * kvalues_iq4nl[nibble i] with the low nibbles of the 16 bytes for
    // values 0..15 and their high nibbles for 16..31 (a GGUF `per_layer_token_embd` row, byte for
    // byte).
    Iq4Nl,
    // width / 32 ggml Q8_0 blocks of 32 values, 34 bytes each: an FP16 scale d followed by
    // 32 signed int8 codes, value i = d * code i. The stored GGUF bytes are unchanged.
    Q8_0,
};

// The bytes of one `width`-wide row in `format`; refuses a width that is not a multiple of 32 up to
// 256.
[[nodiscard]] std::uint32_t ngram_row_bytes(NgramRowFormat format, std::uint32_t width);

/**
 * Decodes staged n-gram rows into the PLE embedding. `embedding` is BF16 [heads * width, tokens],
 * head h of token t at [h * width, h * width + width), which sets the row width; `rows` is
 * U8 [ngram_row_bytes(format, width), heads * tokens], the rows of token t in head order at columns
 * t * heads .. t * heads + heads - 1, as the hash addressed them. The oracle decodes each stored
 * row exactly (an FP8 code times its FP16 scale in FP64) and the output is compared after its BF16
 * store: BF16 rows are copied bit-exactly, FP8, IQ4_NL and Q8_0 rows round once to nearest even.
 * No workspace or state.
 */
void ngram_embed_rows(const Tensor& rows, NgramRowFormat format, std::int32_t heads,
                      Tensor& embedding, cudaStream_t stream);

} // namespace ninfer::ops
