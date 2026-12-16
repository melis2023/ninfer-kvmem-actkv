#pragma once

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "ninfer/base.h"
#include "ninfer/ops/target_logprobs.h"

#include <cstdint>
#include <span>
#include <vector>

#include <cuda_runtime.h>

namespace ninfer::runtime {

// The log-probabilities of a window's tokens from `first_target` on, over the first `domain`
// vocabulary rows, from sequence 0 of `executor` (reset before). `targets` and `logprobs` hold the
// rows of one head call.
template <typename Executor>
[[nodiscard]] std::vector<float> score_window(Executor& executor, std::span<const TokenId> tokens,
                                              std::uint32_t first_target, std::int32_t domain,
                                              DeviceBuffer& targets, DeviceBuffer& logprobs) {
    std::vector<float> out;
    out.reserve(tokens.size() - first_target);
    std::vector<float> host;
    // Row p's logits predict token p + 1.
    executor.score(0, tokens.first(tokens.size() - 1), first_target - 1,
                   [&](std::size_t row, const Tensor& logits) {
                       const std::int32_t rows   = logits.ne[1];
                       const auto predicted      = tokens.subspan(row + 1, std::size_t(rows));
                       const cudaStream_t stream = executor.head_stream();
                       CUDA_CHECK(cudaMemcpyAsync(targets.p, predicted.data(),
                                                  predicted.size_bytes(), cudaMemcpyHostToDevice,
                                                  stream));
                       const Tensor ids(targets.p, DType::I32, {rows});
                       Tensor result(logprobs.p, DType::FP32, {rows});
                       ops::target_logprobs(logits, ids, domain, result, stream);
                       host.resize(std::size_t(rows));
                       CUDA_CHECK(cudaMemcpyAsync(host.data(), result.data, result.bytes(),
                                                  cudaMemcpyDeviceToHost, stream));
                       CUDA_CHECK(ninfer::wait_for_stream(stream));
                       if constexpr (requires { executor.check_experts(); }) {
                           executor.check_experts();
                       }
                       out.insert(out.end(), host.begin(), host.end());
                   });
    return out;
}

} // namespace ninfer::runtime
