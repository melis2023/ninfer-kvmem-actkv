#pragma once

// Loyal Puli TQ1_G block decoding: 256 values in 58 bytes
// (qs[48], qh[4], g[4], s[2]). Value e = 16*c + k (c in 0..15, k in 0..15):
//   chunk c trit+1 byte: c < 10 -> qs[16*(c%2) + k], digit d = c/2;
//                        10 <= c < 15 -> qs[32 + k], d = c - 10;
//                        c == 15 -> qh[k % 4], d = k / 4;
//   trit = ((((q * 3^d) & 0xFF) * 3) >> 8) - 1  in {-1, 0, +1};
//   factor = gain[(g[c/4] >> (2*(c%4))) & 3] * kScale[s[c/8]] (float32 product).
// Pure byte / 2-byte reads only: 58-byte blocks are only 2-byte aligned. The shared constants and
// the bit-sliced decoder live in third_party/ggml-quants/src/ggml-cuda/tq1_g.cuh so the integer
// tensor-core tile loader decodes the same blocks.

#include "ggml-cuda/tq1_g.cuh"

namespace ninfer::ops::gguf::detail::tq1g {

using namespace ::tq1_g;

} // namespace ninfer::ops::gguf::detail::tq1g
