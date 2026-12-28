#pragma once

#include "core/dtype.h"

#include <cstdint>

namespace ninfer {

// The planes' stored format. Its formats and their ggml block shapes are in core/qtype.h, which a
// kernel that only reads the planes does not need.
enum class QType : std::uint16_t;

enum class QuantLayout : std::uint16_t {
    RowSplit            = 0,
    Contiguous          = 1,
    BlockScaleK16M128x4 = 2,
    RowScale            = 3,
    // RowSplit's bytes, permuted so that the code records of kRowSplitPanelRows consecutive rows
    // for one k-group are contiguous. Same size, same bytes, same scales: a block streaming a row
    // tile reads whole cache lines instead of one 32-byte record per row per group. Device-only --
    // it is produced by a load-time permute, never stored in a `.ninfer`.
    RowSplitPanel = 4,
    // Rows of whole ggml blocks, as a GGUF stores them.
    GgufBlocks     = 5,
    RowInterleaved = 6,
    // Rows of whole blocks of this project's own formats.
    RowBlocks = 7,
    // An STQ matrix: its 16 x 16 tiles, the tiles of 16 consecutive rows together from the first
    // column to the last, then one BF16 norm per row.
    TrellisTiles = 9,
};

inline constexpr int kTrellisTileRows = 16;

// Rows per stored panel. Four 32-byte records is exactly one 128-byte line, which is all the
// prefill kernels need (measured flat from 2 to 64 in tools/w4a8_marlin_probe.cu), and it is the
// least disruptive value for the GEMV decode kernels, whose blocks own four consecutive rows.
inline constexpr int kRowSplitPanelRows  = 4;
inline constexpr int kRowSplitPanelShift = 2;
static_assert((1 << kRowSplitPanelShift) == kRowSplitPanelRows,
              "the panel row count is addressed by shifting, so it must be a power of two");

// Kernels address both layouts with one expression, where a shift of zero collapses the panel form
// to the row-major one. Nothing but this decides which a kernel reads.
[[nodiscard]] constexpr int row_split_panel_shift(QuantLayout layout) {
    return layout == QuantLayout::RowSplitPanel ? kRowSplitPanelShift : 0;
}

// The basis and the quantization of an STQ matrix's input, on the device that holds the matrix:
// `rounds` RPBH rotations (OrbitQuant's permutation, signs and block Hadamard transform) one after
// the other, then INT8 codes: with a codebook, a row over its norm in `levels` cells whose codes
// stand for code * code_scale; without one, the row over its largest magnitude / 127.
struct RpbhInput {
    const std::int32_t* permutation = nullptr; // [rounds, K]
    const std::int8_t* signs        = nullptr; // [rounds, K], 1 or -1
    std::int32_t rounds             = 0;
    std::int32_t block              = 0;       // a power of two that divides K
    const float* boundaries         = nullptr; // [levels - 1], ascending
    const std::int8_t* codes        = nullptr; // [levels]
    std::int32_t levels             = 0;       // 0 without a codebook
    float code_scale                = 1.0F;
    float eps                       = 0.0F; // added to a row's norm

    friend bool operator==(const RpbhInput&, const RpbhInput&) = default;
};

struct Weight {
    const void* payload            = nullptr;
    std::uint64_t payload_bytes    = 0;
    std::uint64_t high_plane_bytes = 0;
    QType qtype                    = {}; // Q4_G64_FP16
    std::uint32_t group_size       = 0;
    std::int32_t shape[4]          = {1, 1, 1, 1};
    std::int32_t padded_shape[4]   = {1, 1, 1, 1};
    std::uint32_t ndim             = 0;

    const void* qdata          = nullptr;
    const void* qhigh          = nullptr;
    const void* scales         = nullptr;
    std::int32_t n             = 0;
    std::int32_t k             = 0;
    std::int32_t group         = 0;
    QuantLayout layout         = QuantLayout::RowSplit;
    DType scale_dtype          = DType::FP32;
    std::int32_t scale_ne[4]   = {1, 1, 1, 1};
    std::int64_t scale_nb[4]   = {0, 0, 0, 0};
    float weight_scale_divisor = 0.0F;
    float input_scale_divisor  = 0.0F;

    // An NVFP4 plane assembled from several source matrices carries one divisor per source, in the
    // payload after the scales. `weight_divisors` addresses them and `weight_divisor_rows` says how
    // many consecutive rows each covers, so the divisor of row r is element r /
    // weight_divisor_rows. A plane with one source sets the rows to its own row count, which makes
    // that index zero for every row, and `weight_scale_divisor` is then the whole story. On a stack
    // `weight_scale_divisor` holds only the first source's word, so a route that reads it for any
    // other row is silently wrong by a scale factor.
    const void* weight_divisors      = nullptr;
    std::int32_t weight_divisor_rows = 0;

    // INT32 [K] input gather of a GGUF matrix whose stored columns are a permutation of its
    // input's: column c multiplies input element input_columns[c]. Null for every other matrix.
    const std::int32_t* input_columns = nullptr;

    // INT32 [n] output-row gather of a GGUF matrix: output row r is stored row output_rows[r] of
    // a matrix that may hold more rows than n (a draft head's rows read from the whole head). Only
    // the GGUF vector kernels of the block types other than PTQ1_0 read it, in calls of at most
    // gguf::kWideVectorColumns columns; every other route refuses it. Null for every other matrix.
    const std::int32_t* output_rows = nullptr;

    // The input basis of an STQ matrix; empty for every other matrix.
    RpbhInput rpbh{};
};

} // namespace ninfer
