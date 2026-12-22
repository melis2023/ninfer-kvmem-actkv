#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Hyper-connection read and write of Qwen3.8-Flash-Next and dense Qwen4 (transformers
 * Qwen4ExpTextGatedResidual):
 * the residual is a stack of `streams` copies of the hidden width, and each block reads one mixed
 * input from it and writes its output back into every stream with a per-stream weight.
 *
 * `stack` is FP32 [hidden, streams, tokens] (stream c of token t at column-major offset
 * (t * streams + c) * hidden). `norm` [streams * hidden] is BF16 or FP32; the matrices are stored
 * as each row's input contiguous, in BF16 words, in ggml Q8_0 blocks (32 consecutive inputs of a
 * row as a binary16 scale d and 32 signed codes q, value d * q) or in the 12-bit blocks of
 * QType::BF16_C12_* (core/qtype.h), which hold BF16 words exactly: `down` [streams * hidden,
 * lowrank], `up` [lowrank, streams * hidden], and `inject` [streams * hidden, streams] (absent for
 * the final mixer), each matrix in its own format. With n = streams and xs = stack[:, :, t]
 * flattened stream-major, the read
 * computes in exact arithmetic over the represented values
 *
 *   xn[c, d]  = xs[c, d] / sqrt(mean_d xs[c, d]^2 + eps) * (offset + norm[c * hidden + d])
 *   lo        = silu((down . xn) / n)                                         (lowrank)
 *   gate      = sigmoid(up . lo)                                              (streams * hidden)
 *   mixed[d]  = (1 / n) * sum_c gate[c * hidden + d] * xn[c, d]               BF16 [hidden, tokens]
 *   inject[c] = 2 * sigmoid((inject . xn)[c] / n)                             FP32 [streams,
 * tokens]
 *
 * where offset is one for unit_offset and zero for stored multiplicative gamma. The write
 * updates stack[c, d] += y[d] * inject[c] for the block output y (BF16 or FP32
 * [hidden, tokens]; the MoE's output is FP32). The oracle evaluates these in FP64 from the
 * represented inputs; `mixed` is compared after its BF16 store, `inject` and the written stack as
 * FP32. Private arithmetic, including the FP32 intermediates in workspace, is
 * implementation-defined. The shapes this implements are streams 4 with hidden 2560 and lowrank
 * 320, 2048 and 256, or 5120 and 640 (lowrank hidden / 8); the stack's hidden width selects one.
 */
// One matrix of a hyper-connection, 16-byte aligned, in the geometry above.
struct HyperConnectionMatrix {
    // BF16_C12: blocks of 256 values at hidden 2048 (QType::BF16_C12_G256), of 320 at 2560 and 5120
    // (QType::BF16_C12_G320).
    enum class Format { BF16, Q8_0, BF16_C12 };
    const void* data = nullptr; // null: absent
    Format format    = Format::BF16;
};

struct HyperConnectionWeights {
    const Tensor* norm = nullptr;
    HyperConnectionMatrix down;
    HyperConnectionMatrix up;
    HyperConnectionMatrix inject; // the final mixer has none
    bool unit_offset = true;
};

[[nodiscard]] std::size_t hyper_connection_read_workspace_bytes(std::int32_t streams,
                                                                std::int32_t hidden,
                                                                std::int32_t lowrank,
                                                                std::int32_t tokens);

// The cluster and narrow schedules accumulate in different orders. For independent
// decode columns use the schedule of one token for the whole call (up to eight tokens).
enum class HyperConnectionOrder { Profiled, Decode };

// `inject_weights` must be null exactly when `weights.inject` is absent. Up to eight tokens the
// products accumulate in FP32 over FP32 activations; wider calls multiply BF16 activations by BF16
// weights (Q8_0 values rounded to BF16) on the tensor cores. In a 12-bit block the narrow products
// take a value below the block's range as the difference of two FP32 terms, both far below the
// block's largest value.
void hyper_connection_read(const Tensor& stack, const HyperConnectionWeights& weights, float eps,
                           WorkspaceArena& workspace, Tensor& mixed, Tensor* inject_weights,
                           cudaStream_t stream,
                           HyperConnectionOrder order = HyperConnectionOrder::Profiled);

void hyper_connection_write(Tensor& stack, const Tensor& y, const Tensor& inject_weights,
                            cudaStream_t stream);

// Write y with previous_inject, then read the updated stack with weights. The written FP32
// stack is an observable rounding boundary before the read. Uses the read workspace query.
// previous_inject may be the same tensor as inject_weights: the read consumes its old values
// before publishing the new ones. All other inputs/outputs and workspace must not overlap.
void hyper_connection_write_read(Tensor& stack, const Tensor& y, const Tensor& previous_inject,
                                 const HyperConnectionWeights& weights, float eps,
                                 WorkspaceArena& workspace, Tensor& mixed, Tensor* inject_weights,
                                 cudaStream_t stream,
                                 HyperConnectionOrder order = HyperConnectionOrder::Profiled);

// The stack's start (transformers repeats the embedding into every stream): stack[c, d] = x[d] for
// each stream c, x BF16 [hidden, tokens] widened exactly to FP32.
void hyper_connection_expand(const Tensor& x, Tensor& stack, cudaStream_t stream);

// The MTP layer's start (vLLM Qwen4ExpMultiTokenPredictor, whose fused input joins the token's
// projection to every stream's with unit weight): stack[c, d] = streams[d, c] + x[d], with
// `streams` BF16 [hidden, streams, tokens] (each stream's own projection) and x BF16
// [hidden, tokens] (the token's, shared by the streams), both widened exactly to FP32 and summed in
// FP32. The oracle is the FP64 sum; the stack is compared as FP32.
void hyper_connection_expand(const Tensor& x, const Tensor& streams, Tensor& stack,
                             cudaStream_t stream);

// A DFlash2 drafter's target feature (docs/maintainer/dflash.md): the streams' mean of a completed
// block's stack, out[d, t] = bf16((sum_c stack[c, d, t]) / streams), the sum in FP32 in stream
// order. stack is contiguous FP32 [hidden, streams, tokens]; out is BF16 [hidden, tokens] with
// contiguous columns of any even pitch of at least `hidden` elements (a row slice of a wider
// feature matrix). The oracle is the FP64 mean of the stored FP32 values; out is compared after its
// BF16 store. Nothing else is written.
void hyper_connection_stream_mean(const Tensor& stack, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
