#pragma once

// The attention of one 16-row query tile over pages of a sealed KV cache, one warp
// (docs/maintainer/sealed-kv.md). A page's keys meet the tile's INT8 queries in INT8 tensor-core
// products. Its probabilities, times the value rows' scales, become integer weights over the page's
// largest, whose bytes meet the values' bytes in the same products, the four block means through
// spare operand slots of the same sums. A weight has two bytes where the page holds more than
// 1/64 of the row's probability so far, and one elsewhere. Scores, probabilities and sums are FP32
// and each row's depend on that row alone, so no result depends on the rows that share its tile.
// Products of several tiles alternate, so none waits for the one before it.

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/kv_cache/sealed/decode.cuh"
#include "ops/softmax_attention/dense/sealed/relative_bias.cuh"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::sealed {

// m16n8k32 INT8 products in mma_s8's fragment order (ops/common/mma.cuh). Keys take signed A and
// values unsigned A; B holds the stored bytes, biased by kOperandBias.
__device__ __forceinline__ void mma_keys(int (&c)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
#if defined(NINFER_SM70_DEVICE)
    mma_s8(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
#elif defined(NINFER_SM75_DEVICE)
    const auto k16 = [](int& x, int& y, unsigned p, unsigned q) {
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.u8.s32 "
                     "{%0,%1}, {%2}, {%3}, {%0,%1};\n"
                     : "+r"(x), "+r"(y)
                     : "r"(p), "r"(q));
    };
    k16(c[0], c[1], a[0], b0);
    k16(c[0], c[1], a[2], b1);
    k16(c[2], c[3], a[1], b0);
    k16(c[2], c[3], a[3], b1);
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_values(int (&c)[4], const unsigned (&a)[4], unsigned b0,
                                           unsigned b1) {
#if defined(NINFER_SM70_DEVICE)
    mma_s8(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
#elif defined(NINFER_SM75_DEVICE)
    const auto k16 = [](int& x, int& y, unsigned p, unsigned q) {
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.u8.s32 "
                     "{%0,%1}, {%2}, {%3}, {%0,%1};\n"
                     : "+r"(x), "+r"(y)
                     : "r"(p), "r"(q));
    };
    k16(c[0], c[1], a[0], b0);
    k16(c[0], c[1], a[2], b1);
    k16(c[2], c[3], a[1], b0);
    k16(c[2], c[3], a[3], b1);
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// A byte of a weight holds kWeightBits bits, and a row's weights have two bytes on a page with more
// than this share of the row's probability.
inline constexpr int kWeightRadix = 1 << kWeightBits;
inline constexpr float kFineShare = 1.0F / 64.0F;

// The sum of a weight word's four bytes.
__device__ __forceinline__ int byte_sum(unsigned word) {
#if defined(NINFER_SM70_DEVICE)
    return pre_sm80::dp4a_s8(static_cast<int>(word), 0x01010101, 0);
#else
    return static_cast<int>(__dp4a(word, 0x01010101u, 0u));
#endif
}

__device__ __forceinline__ float bf16_low(unsigned pair) { return __uint_as_float(pair << 16); }

__device__ __forceinline__ float bf16_high(unsigned pair) {
    return __uint_as_float(pair & 0xffff0000u);
}

// Where a page's bytes are read from.
struct GlobalBytes {
    const std::uint8_t* data;

    template <class V>
    __device__ __forceinline__ V load(int offset) const {
        return *reinterpret_cast<const V*>(data + offset);
    }
};

struct SharedBytes {
    unsigned address; // in the shared window (smem_addr)

    // Volatile, so no load moves across the barrier that republishes its bytes.
    template <class V>
    __device__ __forceinline__ V load(int offset) const {
        V v;
        if constexpr (sizeof(V) == 16) {
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "r"(address + static_cast<unsigned>(offset)));
        } else {
            static_assert(sizeof(V) == 8);
            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];\n"
                         : "=r"(v.x), "=r"(v.y)
                         : "r"(address + static_cast<unsigned>(offset)));
        }
        return v;
    }
};

__device__ __forceinline__ void unpack(uint4 v, unsigned (&out)[4]) {
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
}

// A page's key fragments from decoded bytes: step(t, tile, k, b0, b1) for the 32-dimension steps k
// of the first `tiles` key tiles at least, Group tiles t side by side. load(tile, i) is the lane's
// 16 bytes of steps 2 * i and 2 * i + 1 of a tile, issued one ahead; `Flip` turns the bytes as
// stored into the operands' form (kByteFlip for an edge page).
template <int D, int Group, unsigned Flip, class Load, class Step>
__device__ __forceinline__ void decoded_key_steps(int tiles, Load&& load, Step&& step) {
    constexpr int Loads = D / 64;
#pragma unroll
    for (int first = 0; first < 8; first += Group) {
        if (first >= tiles) { break; }
        const auto fetch = [&](int i, uint4(&to)[Group]) {
#pragma unroll
            for (int t = 0; t < Group; ++t) { to[t] = load(first + t, i); }
        };
        uint4 next[Group];
        fetch(0, next);
#pragma unroll
        for (int i = 0; i < Loads; ++i) {
            uint4 word[Group];
#pragma unroll
            for (int t = 0; t < Group; ++t) { word[t] = next[t]; }
            if (i + 1 < Loads) { fetch(i + 1, next); }
#pragma unroll
            for (int t = 0; t < Group; ++t) {
                step(t, first + t, 2 * i, word[t].x ^ Flip, word[t].y ^ Flip);
            }
#pragma unroll
            for (int t = 0; t < Group; ++t) {
                step(t, first + t, 2 * i + 1, word[t].z ^ Flip, word[t].w ^ Flip);
            }
        }
    }
}

// The same from a sealed page's code words, a tile at a time: load(chain, i) is the lane's words
// 4 * i .. 4 * i + 3 of chain `chain` of its D / 32.
template <int D, int KeyBits, class Load, class Step>
__device__ __forceinline__ void coded_key_steps(Load&& load, Step&& step) {
    using Code          = code_of<KeyBits>;
    constexpr int Steps = D / 32, Chains = Steps, Loads = Code::Words / 4;
    unsigned next[Loads][4];
    const auto fetch = [&](int chain) {
#pragma unroll
        for (int i = 0; i < Loads; ++i) { unpack(load(chain, i), next[i]); }
    };
    fetch(0);
#pragma unroll
    for (int chain = 0; chain < Chains; ++chain) {
        unsigned word[Code::Words];
#pragma unroll
        for (int i = 0; i < Code::Words; ++i) { word[i] = next[i >> 2][i & 3]; }
        if (chain + 1 < Chains) { fetch(chain + 1); }
        unsigned previous = chain_wrap(word[Code::Words - 1]);
#pragma unroll
        for (int i = 0; i < Code::Words; ++i) {
            if constexpr (Code::Symbol == 1) {
                unsigned b[2];
                decode_word(Code{}, word[i], previous, b);
                step(0, chain * (8 / Steps) + i / Steps, i % Steps, b[0], b[1]);
            } else {
                unsigned b[2][2];
                decode_word(Code{}, word[i], previous, b);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int k = 2 * i + h;
                    step(0, chain * (8 / Steps) + k / Steps, k % Steps, b[0][h], b[1][h]);
                }
            }
            previous = word[i];
        }
    }
}

// The value fragments of one word row: b[j][h] holds block h's bytes of value tile j of the word's
// 8 / Bits, from the blocks' words `word` after `previous`, which moves on.
template <class Code>
__device__ __forceinline__ void decode_value_words(const unsigned (&word)[4],
                                                   unsigned (&previous)[4],
                                                   unsigned (&b)[8 / Code::Bits][4]) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        if constexpr (Code::Symbol == 1) {
            unsigned out[2];
            decode_word(Code{}, word[h], previous[h], out);
            b[0][h] = out[0];
            b[1][h] = out[1];
        } else {
            unsigned out[2][2];
            decode_word(Code{}, word[h], previous[h], out);
            b[0][h] = out[0][0];
            b[1][h] = out[1][0];
            b[2][h] = out[0][1];
            b[3][h] = out[1][1];
        }
        previous[h] = word[h];
    }
}

// A page's keys and values as decoded bytes, read in fragment order (decoded_key_steps).
template <int D, class Bytes, unsigned Flip>
struct DecodedPage {
    Bytes keys, values;

    static constexpr int KeyGroup = 4, ValueGroup = 4;

    template <class Step>
    __device__ __forceinline__ void key_steps(int tiles, int lane, Step&& step) const {
        decoded_key_steps<D, KeyGroup, Flip>(
            tiles,
            [&](int tile, int i) {
                return keys.template load<uint4>((tile * (D / 64) + i) * 512 + lane * 16);
            },
            step);
    }

    // step(n, b) for ValueGroup value tiles of eight dimensions from n on, b[j] the four blocks'
    // words of tile n + j.
    template <class Step>
    __device__ __forceinline__ void value_steps(int lane, Step&& step) const {
        const auto fetch = [&](int n, uint4(&to)[ValueGroup]) {
#pragma unroll
            for (int j = 0; j < ValueGroup; ++j) {
                to[j] = values.template load<uint4>((n + j) * 512 + lane * 16);
            }
        };
        uint4 next[ValueGroup];
        fetch(0, next);
#pragma unroll
        for (int n = 0; n < D / 8; n += ValueGroup) {
            unsigned b[ValueGroup][4];
#pragma unroll
            for (int j = 0; j < ValueGroup; ++j) {
                unpack(next[j], b[j]);
#pragma unroll
                for (int h = 0; h < 4; ++h) { b[j][h] ^= Flip; }
            }
            if (n + ValueGroup < D / 8) { fetch(n + ValueGroup, next); }
            step(n, b);
        }
    }
};

// The same of a sealed page's code words. The loops over a page unroll whole, so the scores and the
// sums stay in registers.
template <int D, int KeyBits, int ValueBits, class Bytes>
struct CodedPage {
    Bytes keys, values;

    static constexpr int KeyGroup = 1, ValueGroup = 8 / ValueBits;

    template <class Step>
    __device__ __forceinline__ void key_steps(int, int lane, Step&& step) const {
        constexpr int Loads = code_of<KeyBits>::Words / 4;
        coded_key_steps<D, KeyBits>(
            [&](int chain, int i) {
                return keys.template load<uint4>((chain * Loads + i) * 512 + lane * 16);
            },
            step);
    }

    template <class Step>
    __device__ __forceinline__ void value_steps(int lane, Step&& step) const {
        using Code          = code_of<ValueBits>;
        constexpr int Tiles = 8 / Code::Bits; // value tiles of eight dimensions a word row
        constexpr int Rows = D / 8 / Tiles, Chains = Rows / Code::Words;
        const auto row = [&](int r) { return values.template load<uint4>(r * 512 + lane * 16); };
        uint4 tail = row(Code::Words - 1), next = row(0);
#pragma unroll
        for (int chain = 0; chain < Chains; ++chain) {
            unsigned previous[4];
            unpack(tail, previous);
#pragma unroll
            for (int h = 0; h < 4; ++h) { previous[h] = chain_wrap(previous[h]); }
            if (chain + 1 < Chains) { tail = row((chain + 2) * Code::Words - 1); }
#pragma unroll
            for (int i = 0; i < Code::Words; ++i) {
                unsigned word[4];
                unpack(next, word);
                const int ahead = chain * Code::Words + i + 1;
                if (ahead < Rows) { next = row(ahead); }
                unsigned b[Tiles][4];
                decode_value_words<Code>(word, previous, b);
                step((chain * Code::Words + i) * Tiles, b);
            }
        }
    }
};

// The same for the `Warps` tiles of a block, which share the decoding: in each round every warp
// decodes one share of 2 KiB into shared memory, and every tile takes the round's shares from
// there. All warps of the block visit the same pages.
template <int D, int KeyBits, int ValueBits, int Warps>
struct RelayedPage {
    static constexpr int Shares     = D / 32; // of the keys, and of the values
    static constexpr int ShareBytes = 2048;
    static constexpr int RelayBytes = 2 * Warps * ShareBytes;
    static constexpr int KeyGroup = Warps, ValueGroup = 4;

    GlobalBytes keys, values;
    std::uint8_t* relay; // RelayBytes of shared memory: the round's shares and the round's before
    int* turn;           // which half the next round writes, kept from page to page
    int warp;

    // fetch(share) loads a share's words, decode(share, to) writes its bytes, and take(round, from)
    // consumes a round's shares.
    template <class Fetch, class Decode, class Take>
    __device__ __forceinline__ void rounds(Fetch&& fetch, Decode&& decode, Take&& take) const {
        constexpr int Rounds = (Shares + Warps - 1) / Warps;
        fetch(warp);
#pragma unroll
        for (int round = 0; round < Rounds; ++round) {
            std::uint8_t* const half = relay + *turn * Warps * ShareBytes;
            *turn ^= 1;
            const int own = round * Warps + warp;
            if (own < Shares) { decode(own, half + warp * ShareBytes); }
            __syncthreads();
            if (own + Warps < Shares) { fetch(own + Warps); }
            take(round, SharedBytes{smem_addr(half)});
        }
    }

    template <class Step>
    __device__ __forceinline__ void key_steps(int, int lane, Step&& step) const {
        using Code          = code_of<KeyBits>;
        constexpr int Steps = D / 32, Loads = Code::Words / 4;
        unsigned next[Loads][4];
        rounds(
            [&](int chain) {
#pragma unroll
                for (int i = 0; i < Loads; ++i) {
                    unpack(keys.template load<uint4>((chain * Loads + i) * 512 + lane * 16),
                           next[i]);
                }
            },
            [&](int, std::uint8_t* to) {
                unsigned previous = chain_wrap(next[Loads - 1][3]);
                const auto put    = [&](int i, unsigned a, unsigned b, unsigned c, unsigned d) {
                    *reinterpret_cast<uint4*>(to + i * 512 + lane * 16) = make_uint4(a, b, c, d);
                };
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if constexpr (Code::Symbol == 1) {
                        const unsigned x = next[i >> 1][2 * (i & 1)],
                                       y = next[i >> 1][2 * (i & 1) + 1];
                        unsigned a[2], b[2];
                        decode_word(Code{}, x, previous, a);
                        decode_word(Code{}, y, x, b);
                        put(i, a[0], a[1], b[0], b[1]);
                        previous = y;
                    } else {
                        const unsigned x = next[0][i];
                        unsigned b[2][2];
                        decode_word(Code{}, x, previous, b);
                        put(i, b[0][0], b[1][0], b[0][1], b[1][1]);
                        previous = x;
                    }
                }
            },
            [&](int round, const SharedBytes& from) {
                const auto load = [&](int i, uint4(&to)[Warps]) {
#pragma unroll
                    for (int t = 0; t < Warps; ++t) {
                        if (round * Warps + t < Shares) {
                            to[t] = from.template load<uint4>(t * ShareBytes + i * 512 + lane * 16);
                        }
                    }
                };
                uint4 ahead[Warps];
                load(0, ahead);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint4 word[Warps];
#pragma unroll
                    for (int t = 0; t < Warps; ++t) { word[t] = ahead[t]; }
                    if (i + 1 < 4) { load(i + 1, ahead); }
                    const int k = 2 * i % Steps;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
#pragma unroll
                        for (int t = 0; t < Warps; ++t) {
                            const int chain = round * Warps + t;
                            if (chain >= Shares) { continue; }
                            step(t, chain * (8 / Steps) + 2 * i / Steps, k + h,
                                 h == 0 ? word[t].x : word[t].z, h == 0 ? word[t].y : word[t].w);
                        }
                    }
                }
            });
    }

    template <class Step>
    __device__ __forceinline__ void value_steps(int lane, Step&& step) const {
        using Code        = code_of<ValueBits>;
        constexpr int Own = 4 * Code::Bits / 8; // word rows a share, of 8 / Bits value tiles each
        unsigned next[Own][4], before[4];
        const auto row = [&](int r, unsigned (&to)[4]) {
            unpack(values.template load<uint4>(r * 512 + lane * 16), to);
        };
        rounds(
            [&](int share) {
                const int first = share * Own;
                row(first % Code::Words == 0 ? first + Code::Words - 1 : first - 1, before);
#pragma unroll
                for (int i = 0; i < Own; ++i) { row(first + i, next[i]); }
            },
            [&](int share, std::uint8_t* to) {
                const bool wraps = share * Own % Code::Words == 0;
                unsigned b[4][4];
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    unsigned previous = wraps ? chain_wrap(before[h]) : before[h];
#pragma unroll
                    for (int i = 0; i < Own; ++i) {
                        if constexpr (Code::Symbol == 1) {
                            unsigned out[2];
                            decode_word(Code{}, next[i][h], previous, out);
                            b[2 * i][h]     = out[0];
                            b[2 * i + 1][h] = out[1];
                        } else {
                            unsigned out[2][2];
                            decode_word(Code{}, next[i][h], previous, out);
                            b[0][h] = out[0][0];
                            b[1][h] = out[1][0];
                            b[2][h] = out[0][1];
                            b[3][h] = out[1][1];
                        }
                        previous = next[i][h];
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    *reinterpret_cast<uint4*>(to + j * 512 + lane * 16) =
                        make_uint4(b[j][0], b[j][1], b[j][2], b[j][3]);
                }
            },
            [&](int round, const SharedBytes& from) {
#pragma unroll
                for (int t = 0; t < Warps; ++t) {
                    const int share = round * Warps + t;
                    if (share >= Shares) { break; }
                    unsigned b[4][4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        unpack(from.template load<uint4>(t * ShareBytes + j * 512 + lane * 16),
                               b[j]);
                    }
                    step(4 * share, b);
                }
            });
    }
};

// A page's scales and block means: the bytes past a sealed page's codes, or with `Means` false an
// edge page's row scales. Lane lid of a quad holds the scores and weights of the rows
// 16 * block + 4 * lid + (0..3) of every block.
template <int D, bool HasMeans, class Bytes>
struct PageMeta {
    Bytes keys, values;

    static constexpr bool Means      = HasMeans;
    static constexpr int MeanBytes   = Means ? kBlocks * D / 2 : 0;
    static constexpr int MeanScaleAt = MeanBytes + kRowScaleBytes;

    // Entry `tile` holds the BF16 scales of the lane's two rows in key tile `tile`.
    __device__ __forceinline__ void row_scales(int lane, unsigned (&key)[8],
                                               unsigned (&value)[8]) const {
        const int lid = lane & 3;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            unpack(keys.template load<uint4>(MeanBytes + lid * 32 + i * 16),
                   reinterpret_cast<unsigned (&)[4]>(key[4 * i]));
            unpack(values.template load<uint4>(MeanBytes + lid * 32 + i * 16),
                   reinterpret_cast<unsigned (&)[4]>(value[4 * i]));
        }
    }

    // The query's products with the means of the lane's rows' blocks.
    template <class Query, int Sets>
    __device__ __forceinline__ void block_scores(const Query& query, int lane,
                                                 const int (&query_sum)[Sets],
                                                 float (&score)[kBlocks][Sets]) const {
        // Columns 0..3 hold the four blocks, and 4..7 again.
        int c[4] = {};
#pragma unroll
        for (int i = 0; i < D / 128; ++i) {
            unsigned word[4];
            unpack(keys.template load<uint4>((lane & 15) * (D / 8) + i * 16), word);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned a[4];
                query.step(4 * i + j, lane, a);
                mma_keys(c, a, word[j] & 0x0f0f0f0fu, (word[j] >> 4) & 0x0f0f0f0fu);
            }
        }
        unsigned pair[2];
        const uint2 bits = keys.template load<uint2>(MeanScaleAt);
        pair[0]          = bits.x;
        pair[1]          = bits.y;
        // Quad positions 0 and 2 hold blocks 0 and 1, positions 1 and 3 blocks 2 and 3.
        const int own   = lane & 1;
        const float low = bf16_low(pair[own]), high = bf16_high(pair[own]);
#pragma unroll
        for (int r = 0; r < Sets; ++r) {
            const float x0 = low * static_cast<float>(c[2 * r] - 8 * query_sum[r]);
            const float x1 = high * static_cast<float>(c[2 * r + 1] - 8 * query_sum[r]);
            const float y0 = __shfl_xor_sync(0xffffffffu, x0, 1);
            const float y1 = __shfl_xor_sync(0xffffffffu, x1, 1);
            score[0][r]    = own == 0 ? x0 : y0;
            score[1][r]    = own == 0 ? x1 : y1;
            score[2][r]    = own == 0 ? y0 : x0;
            score[3][r]    = own == 0 ? y1 : x1;
        }
    }

    __device__ __forceinline__ void value_mean_scales(int, float (&scale)[kBlocks]) const {
        const uint2 bits = values.template load<uint2>(MeanScaleAt);
        scale[0]         = bf16_low(bits.x);
        scale[1]         = bf16_high(bits.x);
        scale[2]         = bf16_low(bits.y);
        scale[3]         = bf16_high(bits.y);
    }

    // The value means of the eight value tiles from n on, as stored, and in the order the products
    // take them: byte h of word j holds block h's nibbles of tiles n + 2 * j and n + 2 * j + 1, for
    // the lane's dimension of a tile.
    __device__ __forceinline__ void fetch_means(int n, int lane, unsigned (&stored)[4]) const {
        unpack(values.template load<uint4>((lane >> 2) * (D / 4) + (n >> 3) * 16), stored);
    }

    __device__ __forceinline__ void order_means(const unsigned (&stored)[4],
                                                unsigned (&word)[4]) const {
#pragma unroll
        for (int j = 0; j < 4; ++j) { word[j] = stored[j]; }
    }
};

// The rows' INT8 queries as A fragments: 16 bytes a lane and 32-dimension step, resident in
// registers, or read from shared memory at each product.
template <int D, bool Resident>
struct QueryTile;

template <int D>
struct QueryTile<D, true> {
    unsigned word[D / 32][4];

    template <class Bytes>
    __device__ __forceinline__ void load(const Bytes& source, int lane) {
#pragma unroll
        for (int k = 0; k < D / 32; ++k) {
            unpack(source.template load<uint4>(k * 512 + lane * 16), word[k]);
        }
    }

    __device__ __forceinline__ void step(int k, int, unsigned (&a)[4]) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) { a[i] = word[k][i]; }
    }
};

template <int D>
struct QueryTile<D, false> {
    SharedBytes source;

    __device__ __forceinline__ void step(int k, int lane, unsigned (&a)[4]) const {
        unpack(source.template load<uint4>(k * 512 + lane * 16), a);
    }
};

// The page-independent facts of the tile's rows: `Sets` is 1 for a tile of at most eight rows. Row
// set r of a lane is row (lane >> 2) + 8 * r.
template <int D, int Sets>
struct RowTile {
    static constexpr int ValueTiles = D / 8;

    float sum[ValueTiles][2][Sets]; // dimension 8 * n + 2 * (lane & 3) + e of the row
    float maximum[Sets];            // the largest score so far, in units of log2
    float mass[Sets];               // this lane's share of the probabilities' sum
    float offset[Sets];             // this lane's share of the weights' sum, times the byte bias
    float query_scale[Sets];        // a score's unit: the query row's scale x the attention's, log2
    int query_sum[Sets];            // the sum of the row's codes

    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int r = 0; r < Sets; ++r) {
            maximum[r] = -CUDART_INF_F;
            mass[r]    = 0.0F;
            offset[r]  = 0.0F;
#pragma unroll
            for (int n = 0; n < ValueTiles; ++n) {
                sum[n][0][r] = 0.0F;
                sum[n][1][r] = 0.0F;
            }
        }
    }

    __device__ __forceinline__ static float quad_max(float x) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
        return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
    }

    __device__ __forceinline__ static float quad_sum(float x) {
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        return x + __shfl_xor_sync(0xffffffffu, x, 2);
    }

    // Adds a page. `tiles` is how many key tiles hold a visible row, the same on every lane;
    // last[r] is the last row of the page row set r sees, 63 or more for all, -1 for none. `meta`
    // holds the page's scales and, for a sealed one, its means (PageMeta). `bias` (NoBias or a
    // RelativeBias) adds to the scores of page `number` for rows at `position`. Bit t of `visible`
    // clear hides row t from every row set.
    template <class Page, class Query, class Meta, class Relative>
    __device__ __forceinline__ void visit(const Page& page, const Query& query, const Meta& meta,
                                          int tiles, const int (&last)[Sets], int lane,
                                          const Relative& bias, int number,
                                          const int (&position)[Sets],
                                          std::uint64_t visible = ~std::uint64_t{0}) {
        constexpr bool Means = Meta::Means;
        const int lid        = lane & 3;
        unsigned key_scale[8], value_scale[8];
        meta.row_scales(lane, key_scale, value_scale);
        float block_score[kBlocks][Sets] = {};
        if constexpr (Means) { meta.block_scores(query, lane, query_sum, block_score); }

        bool whole = visible == ~std::uint64_t{0};
#pragma unroll
        for (int r = 0; r < Sets; ++r) { whole = whole && last[r] >= kPageRows - 1; }

        // Scores, then each row's largest over the page and over the pages so far.
        float score[8][2][Sets];
        float top[Sets];
#pragma unroll
        for (int r = 0; r < Sets; ++r) { top[r] = -CUDART_INF_F; }
        if constexpr (!Means) {
#pragma unroll
            for (int tile = 0; tile < 8; ++tile) {
#pragma unroll
                for (int r = 0; r < Sets; ++r) {
                    score[tile][0][r] = -CUDART_INF_F;
                    score[tile][1][r] = -CUDART_INF_F;
                }
            }
        }
        int products[Page::KeyGroup][4];
        unsigned own[4];
        page.key_steps(tiles, lane, [&](int t, int tile, int k, unsigned b0, unsigned b1) {
            int (&c)[4] = products[t];
            if (t == 0) { query.step(k, lane, own); }
            if (k == 0) { c[0] = c[1] = c[2] = c[3] = 0; }
            mma_keys(c, own, b0, b1);
            if (k != D / 32 - 1) { return; }
            const float scale[2] = {bf16_low(key_scale[tile]), bf16_high(key_scale[tile])};
#pragma unroll
            for (int r = 0; r < Sets; ++r) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float dot =
                        static_cast<float>(c[2 * r + e] - kOperandBias * query_sum[r]);
                    float s = query_scale[r] * __fmaf_rn(scale[e], dot, block_score[tile >> 1][r]);
                    const int row = column_row(tile, 2 * lid + e);
                    if (!whole && (row > last[r] || ((visible >> row) & 1U) == 0)) {
                        s = -CUDART_INF_F;
                    }
                    score[tile][e][r] = s;
                    top[r]            = fmaxf(top[r], s);
                }
            }
        });

        if constexpr (Relative::Active) {
            if (bias.reaches(number)) {
                bias.multiply(number, lane);
#pragma unroll
                for (int r = 0; r < Sets; ++r) {
                    if (last[r] < 0) { continue; }
                    top[r] = -CUDART_INF_F;
#pragma unroll
                    for (int tile = 0; tile < 8; ++tile) {
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            score[tile][e][r] += bias.at((lane >> 2) + 8 * r, position[r],
                                                         column_row(tile, 2 * lid + e));
                            top[r] = fmaxf(top[r], score[tile][e][r]);
                        }
                    }
                }
            }
        }

        float weight[8][2][Sets], block_weight[kBlocks][Sets], unit[Sets], inverse[Sets];
        bool fine[Sets];
        float mean_scale[kBlocks] = {};
        unsigned mean_ahead[4]    = {};
        if constexpr (Means) {
            meta.value_mean_scales(lane, mean_scale);
            meta.fetch_means(0, lane, mean_ahead);
        }
#pragma unroll
        for (int r = 0; r < Sets; ++r) {
            top[r] = quad_max(top[r]);
            if (top[r] > maximum[r]) {
                const float rescale = exp2_approx(maximum[r] - top[r]);
                maximum[r]          = top[r];
                mass[r] *= rescale;
                offset[r] *= rescale;
#pragma unroll
                for (int n = 0; n < ValueTiles; ++n) {
                    sum[n][0][r] *= rescale;
                    sum[n][1][r] *= rescale;
                }
            }
            // A row that has seen no key yet keeps every probability at zero.
            const float zero = maximum[r] > -CUDART_INF_F ? maximum[r] : 0.0F;
            float largest = 0.0F, taken = 0.0F;
#pragma unroll
            for (int block = 0; block < kBlocks; ++block) {
                float share = 0.0F;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int tile = 2 * block + (j >> 1), e = j & 1;
                    const float scale =
                        e == 0 ? bf16_low(value_scale[tile]) : bf16_high(value_scale[tile]);
                    const float p = exp2_approx(score[tile][e][r] - zero);
                    share += p;
                    // A hidden row's scale may be stale bytes.
                    const float w      = Means || p > 0.0F ? p * scale : 0.0F;
                    weight[tile][e][r] = w;
                    largest            = fmaxf(largest, w);
                }
                taken += share;
                if constexpr (Means) {
                    block_weight[block][r] = share * (mean_scale[block] * 0.0625F);
                    largest                = fmaxf(largest, block_weight[block][r]);
                }
            }
            mass[r] += taken;
            fine[r] = quad_sum(taken) > kFineShare * quad_sum(mass[r]);
            // The largest weight's code, and what one unit of a two-byte weight stands for.
            constexpr float Byte = static_cast<float>(kWeightRadix - 1);
            constexpr float Two  = static_cast<float>(kWeightRadix * kWeightRadix - 1);
            largest              = quad_max(largest);
            unit[r]              = largest * (fine[r] ? 1.0F / Two : 1.0F / (Byte * kWeightRadix));
            inverse[r]           = largest > 0.0F ? (fine[r] ? Two : Byte) / largest : 0.0F;
        }

        // The weights as A fragments: word `block` holds the rows 16 * block + 4 * lid + (0..3).
        // Plane 0 is the byte of kWeightRadix, the only one of a page that is not `fine`.
        unsigned a[2][2][4] = {}, mean_a[2][4] = {};
        bool low_bytes = false;
#pragma unroll
        for (int r = 0; r < Sets; ++r) {
            low_bytes        = low_bytes || fine[r];
            int codes        = 0;
            const auto bytes = [&](float w0, float w1, float w2, float w3, unsigned& high,
                                   unsigned& low) {
                // The nearest integer, in the low bits of the FP32 sum's fraction.
                const auto code = [&](float w) {
                    return __float_as_uint(__fmaf_rn(w, inverse[r], 12582912.0F));
                };
                const unsigned c0 = code(w0), c1 = code(w1), c2 = code(w2), c3 = code(w3);
                if constexpr (kWeightBits == 8) {
                    const unsigned pick = fine[r] ? 0x0051 : 0x0040;
                    high =
                        __byte_perm(__byte_perm(c0, c1, pick), __byte_perm(c2, c3, pick), 0x5410);
                    low = __byte_perm(__byte_perm(c0, c1, 0x0040), __byte_perm(c2, c3, 0x0040),
                                      0x5410);
                } else {
                    constexpr unsigned Mask = kWeightRadix - 1;
                    const auto word         = [&](int shift) {
                        return ((c0 >> shift) & Mask) | (((c1 >> shift) & Mask) << 8) |
                               (((c2 >> shift) & Mask) << 16) | (((c3 >> shift) & Mask) << 24);
                    };
                    high = word(fine[r] ? kWeightBits : 0);
                    low  = word(0);
                }
                if (!fine[r]) { low = 0u; }
                codes += byte_sum(high) * kWeightRadix + byte_sum(low);
            };
#pragma unroll
            for (int block = 0; block < kBlocks; ++block) {
                const int tile = 2 * block, word = 2 * (block & 1) + r;
                bytes(weight[tile][0][r], weight[tile][1][r], weight[tile + 1][0][r],
                      weight[tile + 1][1][r], a[0][block >> 1][word], a[1][block >> 1][word]);
            }
            if constexpr (Means) {
                bytes(block_weight[0][r], block_weight[1][r], block_weight[2][r],
                      block_weight[3][r], mean_a[0][r], mean_a[1][r]);
            }
            offset[r] = __fmaf_rn(unit[r], static_cast<float>(codes), offset[r]);
        }
        low_bytes = __any_sync(0xffffffffu, low_bytes) != 0;

        constexpr int Group   = Page::ValueGroup;
        unsigned mean_word[4] = {};
        page.value_steps(lane, [&](int n, const unsigned (&b)[Group][4]) {
            unsigned mean_bytes[Group] = {};
            if constexpr (Means) {
                if ((n & 7) == 0) {
                    meta.order_means(mean_ahead, mean_word);
                    if (n + 8 < ValueTiles) { meta.fetch_means(n + 8, lane, mean_ahead); }
                }
#pragma unroll
                for (int j = 0; j < Group; ++j) {
                    const unsigned word = mean_word[((n + j) >> 1) & 3];
                    // Sixteen times the nibble, so the bias is the values' own.
                    mean_bytes[j] =
                        (((n + j) & 1) == 0 ? (word << 4) & 0xf0f0f0f0u : word & 0xf0f0f0f0u) ^
                        kByteFlip;
                }
            }
            int d[Group][4]  = {};
            const auto plane = [&](int p) {
#pragma unroll
                for (int j = 0; j < Group; ++j) { mma_values(d[j], a[p][0], b[j][0], b[j][1]); }
#pragma unroll
                for (int j = 0; j < Group; ++j) { mma_values(d[j], a[p][1], b[j][2], b[j][3]); }
                if constexpr (Means) {
#pragma unroll
                    for (int j = 0; j < Group; ++j) {
                        mma_values(d[j], mean_a[p], mean_bytes[j], 0u);
                    }
                }
            };
            plane(0);
#pragma unroll
            for (int j = 0; j < Group; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) { d[j][i] *= kWeightRadix; }
            }
            if (low_bytes) { plane(1); }
#pragma unroll
            for (int j = 0; j < Group; ++j) {
#pragma unroll
                for (int r = 0; r < Sets; ++r) {
                    float (&to)[2][Sets] = sum[n + j];
                    to[0][r] = __fmaf_rn(unit[r], static_cast<float>(d[j][2 * r]), to[0][r]);
                    to[1][r] = __fmaf_rn(unit[r], static_cast<float>(d[j][2 * r + 1]), to[1][r]);
                }
            }
        });
    }

    // The rows' values once finish() has run: normalized and rotated back, in the sums' places.
    // Each row's sink (log2, or -inf) joins its softmax with a zero value.
    __device__ __forceinline__ void normalize(int lane, const float (&sinks)[Sets]) {
        const int lid = lane & 3;
#pragma unroll
        for (int r = 0; r < Sets; ++r) {
            const float sink = sinks[r];
            float share      = mass[r] > 0.0F ? 1.0F / mass[r] : 0.0F;
            if (sink > -CUDART_INF_F) {
                const float top = fmaxf(maximum[r], sink);
                const float own = mass[r] > 0.0F ? exp2_approx(maximum[r] - top) : 0.0F;
                share           = own / (mass[r] * own + exp2_approx(sink - top));
            }
            const float unit = share * (D == 256 ? 0x1p-4F : 0.08838834764831845F);
#pragma unroll
            for (int n = 0; n < ValueTiles; ++n) {
                const float a = (sum[n][0][r] - offset[r]) * unit;
                const float b = (sum[n][1][r] - offset[r]) * unit;
                sum[n][0][r]  = a + b;
                sum[n][1][r]  = a - b;
            }
#pragma unroll
            for (int bit = 1; bit <= 2; bit <<= 1) {
#pragma unroll
                for (int n = 0; n < ValueTiles; ++n) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float own  = sum[n][e][r];
                        const float peer = __shfl_xor_sync(0xffffffffu, own, bit);
                        sum[n][e][r]     = (lid & bit) == 0 ? own + peer : peer - own;
                    }
                }
            }
#pragma unroll
            for (int span = 1; span < ValueTiles; span <<= 1) {
#pragma unroll
                for (int n = 0; n < ValueTiles; ++n) {
                    if ((n & span) != 0) { continue; }
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float low     = sum[n][e][r];
                        const float high    = sum[n + span][e][r];
                        sum[n][e][r]        = low + high;
                        sum[n + span][e][r] = low - high;
                    }
                }
            }
        }
    }

    // The rows' sums over their quads, once every page is in.
    __device__ __forceinline__ void finish() {
#pragma unroll
        for (int r = 0; r < Sets; ++r) {
            mass[r]   = quad_sum(mass[r]);
            offset[r] = quad_sum(offset[r]) * static_cast<float>(kOperandBias);
        }
    }
};

} // namespace ninfer::ops::sealed
