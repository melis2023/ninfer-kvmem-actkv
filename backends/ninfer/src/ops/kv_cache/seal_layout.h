#pragma once

// SealKV "seal3"/"seal4" block layout for ninfer's D256 sparse-attention KV rows.
//
// One block holds 16 consecutive tokens of one K or V plane, one row a token. A row is rotated by
// the same normalized D256 Hadamard the rest of the KV cache and the QSA query use
// (ops/kv_cache/hadamard_d256.cuh), the 16-row block mean is subtracted, and the residual is coded
// by the CPTC L=10 trellis at 3 or 4 bits a value. The decoder rebuilds the row in the rotated
// domain, which is what the attention kernel consumes.
//
// Per block, B bits a value, 16 rows of 256 values:
//
//   [0, 16*B*32)       16 rows x B*32 code bytes, little-endian bitstream
//   [+0, +32)          16 BF16 row scales (rho / sigma_c)
//   [+0, +16)          16 initial trellis states, one byte a row
//   [+0, +128)         256 INT4 block-mean nibbles (value 2d low, 2d+1 high)
//   [+128, +130)       the block mean's BF16 scale
//   ...                zero padding to a multiple of 16 bytes
//
// Codes are packed in row order at B bits a code, least significant bit first. The first code of a
// row is decoded from the row's stored initial state, so a row decodes without its neighbours.
//
// The codebook is the CPTC L=10 table: a 10-bit sliding window hashed through a symmetric 64-entry
// E2M5 magnitude table (127 distinct values, zero mean, standard deviation 2.0008, +-6.75).

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// The layout helpers are constexpr on both sides; nvcc needs the qualifiers to call them from a
// kernel, and the host-only tests (a plain C++ translation unit) must not see them.
#if defined(__CUDACC__)
#    define NINFER_SEAL_HD __host__ __device__
#else
#    define NINFER_SEAL_HD
#endif

inline constexpr int kSealDim         = 256;
// The CPTC codec's own row: this ninfer port codes one 256-value row per 16-token block. Upstream
// seppia codes two independent 128-value subblocks per Qwen4 row; the codebook, trellis and block
// geometry differ only in that row width, not in what the decoder consumes.
inline constexpr int kSealCodecDim    = 256;
inline constexpr int kSealBlockTokens = 16;
inline constexpr float kSealSigmaC    = 2.0f;

// The 64 E2M5 magnitudes of the CPTC L=10 table, descending from 6.75 to 0. Binary16 bit patterns.
inline constexpr std::array<std::uint16_t, 64> kSealTab64 = {
    0x46C0, 0x4600, 0x45A0, 0x4560, 0x4520, 0x44E0, 0x44C0, 0x44A0, //
    0x4480, 0x4460, 0x4440, 0x4420, 0x43E0, 0x43A0, 0x4380, 0x4340, //
    0x4300, 0x42E0, 0x42A0, 0x4280, 0x4260, 0x4220, 0x4200, 0x41C0, //
    0x41A0, 0x4180, 0x4160, 0x4140, 0x4100, 0x40E0, 0x40C0, 0x40A0, //
    0x4080, 0x4040, 0x4020, 0x4000, 0x3FA0, 0x3F60, 0x3F20, 0x3EC0, //
    0x3E80, 0x3E40, 0x3DE0, 0x3DA0, 0x3D60, 0x3D20, 0x3CE0, 0x3C80, //
    0x3C40, 0x3C00, 0x3B80, 0x3B00, 0x3A40, 0x39C0, 0x3940, 0x38C0, //
    0x3800, 0x3700, 0x3600, 0x3500, 0x3300, 0x3100, 0x2C00, 0x0000, //
};

// A table entry as a float. Every entry is a normal binary16 value or zero.
inline float seal_table_value(int index) noexcept {
    const std::uint32_t bits = kSealTab64[static_cast<std::size_t>(index)];
    if (bits == 0) { return 0.0f; }
    const std::uint32_t sign     = (bits & 0x8000U) != 0 ? 0x80000000U : 0U;
    const std::uint32_t exponent = (bits >> 10) & 0x1FU;
    const std::uint32_t mantissa = bits & 0x3FFU;
    return std::bit_cast<float>(sign | ((exponent + 112U) << 23) | (mantissa << 13));
}

// The reconstruction level of the 10-bit window w.
inline float seal_level(std::uint32_t w) noexcept {
    const std::uint32_t x0 = ((0x39C0U * w) & 0xFFFFU) >> 10;
    const std::uint32_t x1 = ((0x4E00U * w) & 0xFFFFU) >> 10;
    const std::uint32_t h  = x0 + x1;
    return h < 64U ? seal_table_value(static_cast<int>(h))
                   : -seal_table_value(static_cast<int>(126U - h));
}

template <int Bits>
struct SealBlockLayout {
    static_assert(Bits >= 2 && Bits <= 4, "seal2, seal3 and seal4 are the coded formats");

    static constexpr int kBits      = Bits;
    static constexpr int kStates    = 1 << (10 - Bits);
    static constexpr int kSymbols   = 1 << Bits;
    static constexpr int kRows      = kSealBlockTokens;
    static constexpr int kRowValues = kSealCodecDim;

    static constexpr int kCodeBytesPerRow = Bits * kSealCodecDim / 8; // 32 / 48 / 64
    static constexpr int kCodesBytes      = kRows * kCodeBytesPerRow;
    static constexpr int kScaleOffset     = kCodesBytes;
    static constexpr int kInitOffset      = kScaleOffset + 2 * kRows;
    static constexpr int kMeanOffset      = kInitOffset + kRows;
    static constexpr int kMeanScaleOffset = kMeanOffset + kSealCodecDim / 2;
    static constexpr int kPayloadBytes    = kMeanScaleOffset + 2;
    static constexpr int kBlockBytes      = (kPayloadBytes + 15) & ~15;

    NINFER_SEAL_HD static constexpr int code_offset(int row) noexcept {
        return row * kCodeBytesPerRow;
    }
    NINFER_SEAL_HD static constexpr int scale_offset(int row) noexcept {
        return kScaleOffset + 2 * row;
    }
    NINFER_SEAL_HD static constexpr int init_offset(int row) noexcept {
        return kInitOffset + row;
    }
};

using Seal3Layout = SealBlockLayout<3>;
using Seal4Layout = SealBlockLayout<4>;

// The per-position form the paged cache uses: one row holds one position, so the block mean and its
// 16-token grouping are absent. Codes, a BF16 row scale, then the initial trellis state; rows are
// four-byte aligned.
template <int Bits>
struct SealRowLayout {
    static_assert(Bits >= 2 && Bits <= 4, "seal2, seal3 and seal4 are the coded formats");

    static constexpr int kBits        = Bits;
    static constexpr int kStates      = 1 << (10 - Bits);
    static constexpr int kSymbols     = 1 << Bits;
    static constexpr int kCodeBytes   = Bits * kSealDim / 8; // 96 / 128
    static constexpr int kScaleOffset = kCodeBytes;
    static constexpr int kInitOffset  = kCodeBytes + 2;
    static constexpr int kRowBytes    = (kCodeBytes + 3 + 3) & ~3; // 100 / 132
};

using Seal3Row = SealRowLayout<3>;
using Seal4Row = SealRowLayout<4>;

// Paged block form: a 64-token page holds four 16-token sealed blocks. One page of one head is
// four block records; a selected 4-token QSA page decodes only the four rows it needs from the
// block that holds them.
inline constexpr int kSealPageTokens    = 64;
inline constexpr int kSealBlocksPerPage = kSealPageTokens / kSealBlockTokens;

template <int Bits>
NINFER_SEAL_HD constexpr std::size_t seal_block_page_bytes(int heads) noexcept {
    return std::size_t(kSealBlocksPerPage) * std::size_t(heads) *
           SealBlockLayout<Bits>::kBlockBytes;
}

// Byte offset of the sealed block holding `token` in paged page `page`, head `head`.
template <int Bits>
NINFER_SEAL_HD constexpr std::size_t seal_block_offset(int page, int heads, int head,
                                                       int token) noexcept {
    const int block = (token & (kSealPageTokens - 1)) / kSealBlockTokens;
    return (std::size_t(page) * kSealBlocksPerPage + block) * std::size_t(heads) *
               SealBlockLayout<Bits>::kBlockBytes +
           std::size_t(head) * SealBlockLayout<Bits>::kBlockBytes;
}

} // namespace ninfer::ops
