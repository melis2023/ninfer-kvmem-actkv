#pragma once

// The sealed KV formats sk4v4, sk4v2 and sk2v2 (docs/maintainer/sealed-kv.md): the codes, the bytes
// of a sealed page and of an edge page, and which of them a query reads. Host and device code share
// it; it holds constants and index arithmetic only.
//
// K and V rows are rotated by the normalized Sylvester transform of their head dimension D. A page
// is 64 rows in four blocks of 16. A sealed page stores, per block and dimension, the block's mean
// in four bits over one scale a block, and the residual rows trellis-coded in four or two bits a
// value over one scale a row. An edge page stores the rotated rows as INT8 over one scale a row.

#include "core/paged_kv_page.h"
#include "core/sealed_kv.h"
#include "ninfer/kv_cache_storage.h"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#    define NINFER_SEALED_HD __host__ __device__
#else
#    define NINFER_SEALED_HD
#endif

namespace ninfer::ops::sealed {

inline constexpr int kPageRows  = kPagedKVPageSize;
inline constexpr int kBlockRows = 16;
inline constexpr int kBlocks    = kPageRows / kBlockRows;
inline constexpr int kLanes     = 32;
static_assert(kPageRows == 64);

// Every stored byte of a decoded row is a code plus this bias (INT8 edge codes and residual codes
// alike); a block mean's nibble u stands for u - 8, so 16 * u carries the same bias.
inline constexpr int kByteBias = 128;

// ---- The trellis codes -------------------------------------------------------------------------
//
// A chain is 64 values. Its code words hold eight symbols of four bits each; symbol t of the chain
// is nibble t / Words of word t % Words, so the symbol before the first one of nibble c in word 0
// is nibble c - 1 of the last word, and nibble 7 of it precedes the chain's first symbol: the chain
// is tail-biting. A value is the sum of two table entries, each selected by three bits of the
// symbol x and the one before it p:
//
//   4-bit code (one value a symbol):
//     T0[((x >> 1) & 7) ^ ((p >> 2) & 3)] + T1[((x << 1) & 6) ^ (p & 3)]
//   2-bit code (two values a symbol):
//     T0[((x >> 1) & 5) ^ ((p >> 1) & 1)] + T1[((x >> 2) & 7) ^ (p & 5)]
//     T2[(x & 3) ^ ((p >> 2) & 3)]        + T3[((x >> 1) & 4) ^ ((p << 1) & 6)]
//
// A row's residual scale is BF16(rms * step): a code value v stands for v times that scale.
inline constexpr int kChainValues   = 64;
inline constexpr int kTrellisStates = 16;

struct Code4 {
    static constexpr int Bits         = 4;
    static constexpr int Symbol       = 1; // values a symbol
    static constexpr int Words        = 8; // 32-bit words a chain
    static constexpr float Step       = 0.04978549F;
    static constexpr int Tables[2][8] = {{-38, 16, 8, -1, 3, 39, -15, -6},
                                         {-9, 4, 17, -23, -3, 24, 10, -16}};
};

struct Code2 {
    static constexpr int Bits         = 2;
    static constexpr int Symbol       = 2;
    static constexpr int Words        = 4;
    static constexpr float Step       = 0.03357681F;
    static constexpr int Tables[4][8] = {{30, -7, -3, -8, -20, 34, -6, -19},
                                         {-35, -2, -13, 30, 14, -19, 1, -41},
                                         {4, -29, 49, 16, -1, 26, 41, -17},
                                         {-13, -32, -7, 15, -32, 19, 13, -24}};
};

// The value `e` of symbol x after symbol p, in units of the row's residual scale.
template <class Code>
NINFER_SEALED_HD constexpr int code_value(int x, int p, int e) {
    if constexpr (Code::Symbol == 1) {
        return Code::Tables[0][((x >> 1) & 7) ^ ((p >> 2) & 3)] +
               Code::Tables[1][((x << 1) & 6) ^ (p & 3)];
    } else {
        return e == 0 ? Code::Tables[0][((x >> 1) & 5) ^ ((p >> 1) & 1)] +
                            Code::Tables[1][((x >> 2) & 7) ^ (p & 5)]
                      : Code::Tables[2][(x & 3) ^ ((p >> 2) & 3)] +
                            Code::Tables[3][((x >> 1) & 4) ^ ((p << 1) & 6)];
    }
}

// ---- The order of a page's value bytes ---------------------------------------------------------
//
// Attention over every page of a sequence reads a page whole, and a lane one word of each of its
// four blocks at once: the Fragments order below. Attention over selected blocks of four positions
// reads runs of four rows from anywhere, so there a run's bytes lie together, as key bytes do in
// either order: the Runs order. A page's numbers do not depend on it.
enum class ValueOrder : std::uint8_t { Fragments, Runs };

// ---- The fragment coordinates of a page --------------------------------------------------------
//
// The bytes of a page lie in the order the INT8 tensor-core products take them, lane by lane, so a
// warp reads its operands as consecutive 16-byte loads and shuffles nothing. Row t of a page is
// column `row_column(t)` of the 64 key columns, in eight tiles of eight; four consecutive rows
// share one 32-bit word of a value fragment.
struct RowPlace {
    int tile;  // key tile of eight columns, 0..7
    int gid;   // column in the tile
    int block; // block of 16 rows
    int lid;   // lane of the value fragment's quad
    int byte;  // byte of the value fragment's word
};

NINFER_SEALED_HD constexpr RowPlace row_place(int t) {
    const int block = t >> 4, lid = (t >> 2) & 3, byte = t & 3;
    return {2 * block + (byte >> 1), 2 * lid + (byte & 1), block, lid, byte};
}

// The row of key tile `tile` and column `column` of it.
NINFER_SEALED_HD constexpr int column_row(int tile, int column) {
    return 16 * (tile >> 1) + 4 * (column >> 1) + 2 * (tile & 1) + (column & 1);
}

// The byte of dimension d of row t in a page of decoded (or edge) keys of head dimension D.
NINFER_SEALED_HD constexpr int decoded_key_byte(int head_dim, int t, int d) {
    const RowPlace at = row_place(t);
    const int step = d >> 5, half = (d >> 4) & 1, lane = 4 * at.gid + ((d >> 2) & 3);
    return at.tile * 8 * head_dim + (step >> 1) * 512 + lane * 16 + (step & 1) * 8 + half * 4 +
           (d & 3);
}

// The same for values.
NINFER_SEALED_HD constexpr int decoded_value_byte(ValueOrder order, int head_dim, int t, int d) {
    const RowPlace at = row_place(t);
    if (order == ValueOrder::Runs) {
        return (t >> 2) * 4 * head_dim + (d >> 5) * 128 + (d & 7) * 16 + ((d >> 3) & 3) * 4 +
               at.byte;
    }
    return (d >> 3) * 512 + (4 * (d & 7) + at.lid) * 16 + at.block * 4 + at.byte;
}

// The row and the dimension of one value of a chain: symbol `symbol` (word symbol % Words, nibble
// symbol / Words) of chain `chain`, value `e` of it. A page of one role and KV head has D chains.
struct ChainValue {
    int row;
    int dimension;
};

template <class Code>
NINFER_SEALED_HD constexpr ChainValue key_chain_value(int head_dim, int chain, int symbol, int e) {
    const int lane = chain & 31, w = (chain >> 5) * Code::Words + symbol % Code::Words;
    const int nibble = symbol / Code::Words;
    // k counts the 32-dimension steps of the key tiles in order.
    const int k     = Code::Symbol == 1 ? w : 2 * w + (nibble >> 2);
    const int half  = Code::Symbol == 1 ? nibble >> 2 : e;
    const int steps = head_dim >> 5;
    return {column_row(k / steps, lane >> 2),
            32 * (k % steps) + 16 * half + 4 * (lane & 3) + (nibble & 3)};
}

template <class Code>
NINFER_SEALED_HD constexpr ChainValue value_chain_value(int chain, int symbol, int e) {
    const int block = chain & 3, lane = (chain >> 2) & 31;
    const int w = (chain >> 7) * Code::Words + symbol % Code::Words, nibble = symbol / Code::Words;
    const int n = Code::Symbol == 1 ? 2 * w + (nibble >> 2) : 4 * w + 2 * (nibble >> 2) + e;
    return {16 * block + 4 * (lane & 3) + (nibble & 3), 8 * n + (lane >> 2)};
}

// The index of a chain's 32-bit word `step` in the page's code area.
template <class Code>
NINFER_SEALED_HD constexpr int key_chain_word(int chain, int step) {
    const int w = (chain >> 5) * Code::Words + step;
    return (w >> 2) * 128 + (chain & 31) * 4 + (w & 3);
}

template <class Code>
NINFER_SEALED_HD constexpr int value_chain_word(ValueOrder order, int head_dim, int chain,
                                                int step) {
    const int lane = (chain >> 2) & 31, block = chain & 3, first = (chain >> 7) * Code::Words;
    if (order == ValueOrder::Runs) {
        // The chain's last word comes first: it holds the symbols before those of the next one.
        const int w = first + (step + 1) % Code::Words;
        return (4 * block + (lane & 3)) * (head_dim * Code::Bits / 8) + (w >> 2) * 32 +
               (lane >> 2) * 4 + (w & 3);
    }
    return (first + step) * 128 + lane * 4 + block;
}

// ---- The bytes of a page, one role and one KV head ---------------------------------------------

inline constexpr int kRowScaleBytes  = kPageRows * 2; // BF16, in the order row_scale_index
inline constexpr int kMeanScaleBytes = kBlocks * 2;   // BF16, one a block

// The index of row t's scale: a lane of quad position lid reads the pairs of its columns in order.
NINFER_SEALED_HD constexpr int row_scale_index(int t) {
    const RowPlace at = row_place(t);
    return (at.lid * 8 + at.tile) * 2 + (t & 1);
}

// The nibble of block `block`, dimension d in the mean area, as byte * 2 + high nibble.
NINFER_SEALED_HD constexpr int key_mean_nibble(int head_dim, int block, int d) {
    const int word = (block * 4 + ((d >> 2) & 3)) * (head_dim / 32) + (d >> 5);
    return word * 8 + 2 * (d & 3) + ((d >> 4) & 1);
}

NINFER_SEALED_HD constexpr int value_mean_nibble(ValueOrder order, int head_dim, int block, int d) {
    if (order == ValueOrder::Runs) {
        return (block * (head_dim / 2) + (d & 7) * (head_dim / 16) + (d >> 4)) * 2 + ((d >> 3) & 1);
    }
    const int word = (d & 7) * (head_dim / 16) + (d >> 4);
    return word * 8 + 2 * block + ((d >> 3) & 1);
}

// A sealed page: codes, means, row scales, mean scales, padding to whole bytes a row.
template <int Bits>
struct SealedPage {
    static_assert(Bits == 4 || Bits == 2);

    NINFER_SEALED_HD static constexpr int codes(int head_dim) {
        return kPageRows * head_dim * Bits / 8;
    }

    NINFER_SEALED_HD static constexpr int means_at(int head_dim) { return codes(head_dim); }

    NINFER_SEALED_HD static constexpr int row_scales_at(int head_dim) {
        return means_at(head_dim) + kBlocks * head_dim / 2;
    }

    NINFER_SEALED_HD static constexpr int mean_scales_at(int head_dim) {
        return row_scales_at(head_dim) + kRowScaleBytes;
    }

    // Bytes a row of the page's plane: the page rounded up to 64-byte units.
    NINFER_SEALED_HD static constexpr int row_bytes(int head_dim) {
        return (mean_scales_at(head_dim) + kMeanScaleBytes + kPageRows - 1) / kPageRows;
    }

    NINFER_SEALED_HD static constexpr int bytes(int head_dim) {
        return row_bytes(head_dim) * kPageRows;
    }

    // The page past its codes: means, row scales, mean scales and padding, whole 16-byte units.
    NINFER_SEALED_HD static constexpr int meta_bytes(int head_dim) {
        return bytes(head_dim) - codes(head_dim);
    }
};

// An edge page holds the INT8 codes of decoded_*_byte, then one BF16 scale a row.
using ninfer::sealed_kv_edge_page_bytes;
static_assert(sealed_kv_edge_page_bytes(256) == kPageRows * 256 + kRowScaleBytes);

// ---- The formats -------------------------------------------------------------------------------

struct Format {
    int key_bits     = 4;
    int value_bits   = 4;
    ValueOrder order = ValueOrder::Fragments;
};

[[nodiscard]] constexpr Format format_of(KvCacheStorage storage,
                                         ValueOrder order = ValueOrder::Fragments) noexcept {
    return {storage == KvCacheStorage::SealedK2V2 ? 2 : 4,
            storage == KvCacheStorage::SealedK4V4 ? 4 : 2, order};
}

NINFER_SEALED_HD constexpr int sealed_page_bytes(int bits, int head_dim) {
    return bits == 4 ? SealedPage<4>::bytes(head_dim) : SealedPage<2>::bytes(head_dim);
}

static_assert(SealedPage<4>::row_bytes(256) == sealed_kv_row_bytes(4, 256) &&
              SealedPage<2>::row_bytes(256) == sealed_kv_row_bytes(2, 256) &&
              SealedPage<4>::row_bytes(128) == sealed_kv_row_bytes(4, 128) &&
              SealedPage<2>::row_bytes(128) == sealed_kv_row_bytes(2, 128));

} // namespace ninfer::ops::sealed

#undef NINFER_SEALED_HD
