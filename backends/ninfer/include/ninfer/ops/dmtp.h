#pragma once

#include "core/cyclic_kv_cache.h"
#include "core/tensor.h"

namespace ninfer::ops::dmtp {

// Qwen4-35B-A3B: one temporary block of eight BF16 columns, H=2048, four streams.
// Per-row device scalars stay live across CUDA Graph replay. The first two columns are the
// target anchor and MTP's prediction. Only columns 1..6 predict additional tokens.
void tokens(const int* pair, int stride, Tensor& ids, cudaStream_t stream);
void expand(const Tensor& embeddings, const Tensor& residual, Tensor& state, cudaStream_t stream);
void normalize_streams(const Tensor& state, const Tensor& gain, Tensor& normalized,
                       cudaStream_t stream);
void activate(Tensor& low, cudaStream_t stream);
void mix(const Tensor& normalized, const Tensor& gate, Tensor& mixed, cudaStream_t stream);
void convolve(const Tensor& input, const Tensor& base, const Tensor& coefficients, int phase,
              Tensor& output, cudaStream_t stream);
void inject(Tensor& state, const Tensor& branch, const Tensor& scales, bool clip,
            cudaStream_t stream);
void swiglu(Tensor& gate, const Tensor& up, cudaStream_t stream);

// Store the live prefix of each row. Overlapping ring writes retain the newest positions.
// The first four layers keep 2048 past positions, the fifth keeps all committed positions.
void append(const Tensor& keys, const Tensor& values, const Tensor& positions, const Tensor& counts,
            const Tensor& lanes, const CyclicKVCacheLayerView& cache, cudaStream_t stream);
// Noncausal GQA: Q[256,16,8], K/V[256,2,8], partial RoPE on 64 channels. All eight
// temporary columns are visible. Only committed columns outside the left window are masked.
void attention(Tensor& query, Tensor& keys, const Tensor& values, const Tensor& gate,
               const CyclicKVCacheLayerView& cache, const int* frontier, const int* lane,
               bool window, Tensor& out, cudaStream_t stream);
void store(const Tensor& drafts, int* result, int stride, int count, cudaStream_t stream);

} // namespace ninfer::ops::dmtp
