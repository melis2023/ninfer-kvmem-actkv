// ninfer::ops - argmax wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/argmax.h"

#include "ops/launcher/argmax.h" // detail::argmax_launch

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

std::int64_t numel_allow_zero(const Tensor& t, const char* label) {
    bool has_zero = false;
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] < 0) {
            throw std::invalid_argument(std::string("argmax: ") + label +
                                        " dimensions must be nonnegative");
        }
        if (t.ne[d] == 0) { has_zero = true; }
    }
    if (has_zero) { return 0; }

    std::int64_t total = 1;
    for (int d = 0; d < 4; ++d) {
        if (total > std::numeric_limits<std::int64_t>::max() / t.ne[d]) {
            throw std::overflow_error("argmax: tensor size overflows int64");
        }
        total *= t.ne[d];
    }
    return total;
}

bool validate(const Tensor& logits, const Tensor& out, std::int32_t valid_rows) {
    if (logits.dtype != DType::BF16 && logits.dtype != DType::FP32) {
        throw std::invalid_argument("argmax: logits must be BF16 or FP32");
    }
    if (out.dtype != DType::I32) { throw std::invalid_argument("argmax: out must be I32"); }

    const std::int64_t logits_n = numel_allow_zero(logits, "logits");
    (void)numel_allow_zero(out, "out");

    if (logits.ne[2] != 1 || logits.ne[3] != 1) {
        throw std::invalid_argument("argmax: logits must be rank-2 [vocab,T]");
    }
    if (out.ne[1] != 1 || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("argmax: out must be rank-1 [T]");
    }
    if (logits.ne[0] <= 0) {
        throw std::invalid_argument("argmax: physical rows must be positive");
    }
    if (valid_rows <= 0 || valid_rows > logits.ne[0]) {
        throw std::invalid_argument("argmax: valid_rows must be in [1, logits.ne[0]]");
    }
    if (out.ne[0] != logits.ne[1]) {
        throw std::invalid_argument("argmax: out shape must be [logits.ne[1]]");
    }
    if (logits_n == 0) { return false; }

    if (!logits.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("argmax: logits/out must be contiguous");
    }
    if (logits.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("argmax: logits/out data must be non-null");
    }

    return true;
}

} // namespace

void argmax(const Tensor& logits, Tensor& out, std::int32_t valid_rows, cudaStream_t stream) {
    if (validate(logits, out, valid_rows)) {
        detail::argmax_launch(logits, out, valid_rows, stream);
    }
}

void argmax_shard(const Tensor& logits, std::int32_t first_row, std::int32_t valid_rows,
                  Tensor& keys, cudaStream_t stream) {
    if (logits.dtype != DType::BF16 || logits.ne[0] <= 0 || logits.ne[1] < 0 || logits.ne[2] != 1 ||
        logits.ne[3] != 1 || first_row < 0 || valid_rows < 0 || valid_rows > logits.ne[0] ||
        first_row > std::numeric_limits<std::int32_t>::max() - valid_rows ||
        keys.dtype != DType::I64 || keys.ne[0] != logits.ne[1] || keys.ne[1] != 1 ||
        keys.ne[2] != 1 || keys.ne[3] != 1) {
        throw std::invalid_argument("argmax_shard: BF16 shard, public row interval and I64 keys");
    }
    if (logits.ne[1] == 0) { return; }
    if (!logits.data || !keys.data || !logits.is_contiguous() || !keys.is_contiguous()) {
        throw std::invalid_argument("argmax_shard: contiguous logits and keys required");
    }
    detail::argmax_shard_launch(logits, first_row, valid_rows, keys, stream);
}

void argmax_merge_shards(const Tensor& keys, Tensor& tokens, cudaStream_t stream) {
    if (keys.dtype != DType::I64 || keys.ne[0] < 0 || keys.ne[1] <= 0 || keys.ne[2] != 1 ||
        keys.ne[3] != 1 || tokens.dtype != DType::I32 || tokens.ne[0] != keys.ne[0] ||
        tokens.ne[1] != 1 || tokens.ne[2] != 1 || tokens.ne[3] != 1) {
        throw std::invalid_argument("argmax_merge_shards: I64 [columns, shards] and I32 [columns]");
    }
    if (tokens.ne[0] == 0) { return; }
    if (!keys.data || !tokens.data || !keys.is_contiguous() || !tokens.is_contiguous()) {
        throw std::invalid_argument("argmax_merge_shards: contiguous keys and tokens required");
    }
    detail::argmax_merge_shards_launch(keys, tokens, stream);
}

void argmax_top2(const Tensor& logits, Tensor& first, Tensor& second,
                 std::int32_t valid_rows, cudaStream_t stream) {
    if (valid_rows < 2) { throw std::invalid_argument("argmax_top2 needs at least two tokens"); }
    if (logits.dtype != DType::BF16) { throw std::invalid_argument("argmax_top2: logits must be BF16"); }
    const bool populated = validate(logits, first, valid_rows);
    (void)validate(logits, second, valid_rows);
    if (!populated) { return; }
    if (first.data == second.data) {
        throw std::invalid_argument("argmax_top2 outputs must not overlap");
    }
    detail::argmax_launch(logits, first, valid_rows, stream);
    detail::argmax_second_launch(logits, first, second, valid_rows, stream);
}

void argmax_logprobs(const Tensor& logits, const std::int32_t* ids, std::int32_t valid_rows,
                     Tensor& out, Tensor& logprobs, WorkspaceArena& workspace,
                     cudaStream_t stream) {
    if (!validate(logits, out, valid_rows)) { return; }
    if (logprobs.dtype != DType::FP32 || logprobs.ne[0] != out.ne[0] || logprobs.ne[1] != 1 ||
        logprobs.ne[2] != 1 || logprobs.ne[3] != 1 || logprobs.data == nullptr ||
        logprobs.data == out.data) {
        throw std::invalid_argument("argmax_logprobs: logprobs must be FP32 [logits.ne[1]]");
    }
    if (logits.ne[1] > 65535) { throw std::invalid_argument("argmax_logprobs: too many columns"); }
    auto scope      = workspace.scope();
    Tensor partials = workspace.alloc(
        DType::FP32, {detail::kArgmaxPartialWords,
                      detail::argmax_logprobs_tiles(logits.dtype, valid_rows), logits.ne[1]});
    detail::argmax_logprobs_launch(logits, ids, valid_rows, out, logprobs,
                                   static_cast<float*>(partials.data), stream);
}

std::size_t argmax_logprobs_workspace_bytes(std::int32_t valid_rows, std::int32_t columns) {
    if (valid_rows <= 0 || columns <= 0) { return 0; }
    return (std::size_t(detail::argmax_logprobs_tiles(DType::FP32, valid_rows)) *
                std::size_t(columns) * detail::kArgmaxPartialWords * sizeof(float) +
            255) &
           ~std::size_t{255};
}

} // namespace ninfer::ops
