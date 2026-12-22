#include "runtime/engine/prompt_scores.h"

#include "core/device_launch.h"
#include "core/device_wait.h"
#include "ninfer/ops/logprob_topk.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/target_logprobs.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninfer::runtime {

static_assert(ops::kLogprobTopK == static_cast<std::int32_t>(kMaximumTokenLogprobs));

PromptScores::PromptScores(std::uint32_t columns, std::int32_t domain)
    : columns_(columns), domain_(domain) {
    if (columns == 0 || domain < ops::kLogprobTopK) {
        throw std::invalid_argument("prompt scores need a column and a token domain of 20 or more");
    }
    const std::size_t top = std::size_t(columns) * kMaximumTokenLogprobs;
    config_               = DeviceBuffer(sizeof(ops::SamplingConfig));
    active_               = DeviceBuffer(sizeof(std::int32_t));
    targets_              = DeviceBuffer(columns * sizeof(std::int32_t));
    top_ids_              = DeviceBuffer(top * sizeof(std::int32_t));
    top_values_           = DeviceBuffer(top * sizeof(float));
    lse_                  = DeviceBuffer(columns * sizeof(float));
    target_values_        = DeviceBuffer(columns * sizeof(float));
    host_ = std::make_unique<PinnedHostBuffer>(columns * sizeof(std::int32_t) +
                                               top * (sizeof(std::int32_t) + sizeof(float)) +
                                               columns * sizeof(float));
    workspace_ = std::make_unique<WorkspaceArena>(ops::logprob_topk_workspace_capacity_bytes(
        domain, static_cast<std::int32_t>(columns)));
    // Temperature 0 divides by 1; no penalties, no mask (sampling.h).
    const ops::SamplingConfig greedy{};
    config_.copy_from_host(&greedy, sizeof(greedy));
    const std::int32_t enabled = 1;
    active_.copy_from_host(&enabled, sizeof(enabled));
}

RawTokenLogprob PromptScores::first(TokenId token) {
    RawTokenLogprob record{.id = token, .logprob = std::numeric_limits<float>::quiet_NaN()};
    record.top_ids.fill(-1);
    record.top_values.fill(-std::numeric_limits<float>::infinity());
    return record;
}

void PromptScores::read(const Tensor& logits, std::span<const TokenId> predicted,
                        cudaStream_t stream, std::vector<RawTokenLogprob>& out) {
    if (predicted.size() > static_cast<std::size_t>(logits.ne[1])) {
        throw std::logic_error("prompt scores read more columns than the logits hold");
    }
    const std::size_t top     = std::size_t(columns_) * kMaximumTokenLogprobs;
    auto* host_targets        = static_cast<std::int32_t*>(host_->data());
    auto* host_ids            = host_targets + columns_;
    auto* host_values         = reinterpret_cast<float*>(host_ids + top);
    auto* host_target_values  = host_values + top;
    const auto* config        = static_cast<const ops::SamplingConfig*>(config_.p);
    const Tensor active(active_.p, DType::I32, {1});
    const auto in_domain = [this](TokenId token) { return token >= 0 && token < domain_; };
    out.reserve(out.size() + predicted.size());
    for (std::size_t at = 0; at < predicted.size(); at += columns_) {
        const auto k = static_cast<std::int32_t>(
            std::min<std::size_t>(columns_, predicted.size() - at));
        // A token outside the domain has no logit to read: its column reads token 0's, and its
        // record keeps the sentinel.
        for (std::int32_t c = 0; c < k; ++c) {
            const TokenId token = predicted[at + std::size_t(c)];
            host_targets[c]     = in_domain(token) ? token : 0;
        }
        CUDA_CHECK(cudaMemcpyAsync(targets_.p, host_targets, std::size_t(k) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        const Tensor columns = logits.slice(1, static_cast<std::int32_t>(at), k);
        const Tensor table   = columns.view({columns.ne[0], k, 1});
        // No penalty reads the drafts overlay; the targets stand in for the one a multi-column
        // call names.
        const Tensor overlay(targets_.p, DType::I32, {std::max(k - 1, 1), 1});
        Tensor ids(top_ids_.p, DType::I32, {ops::kLogprobTopK, k, 1});
        Tensor values(top_values_.p, DType::FP32, {ops::kLogprobTopK, k, 1});
        Tensor lse(lse_.p, DType::FP32, {k, 1});
        {
            auto scope = workspace_->scope();
            ops::logprob_topk(table, config, k > 1 ? &overlay : nullptr, domain_, ids, values, lse,
                              active, *workspace_, stream);
        }
        const Tensor target_ids(targets_.p, DType::I32, {k});
        Tensor target_out(target_values_.p, DType::FP32, {k});
        ops::target_logprobs(columns.view({columns.ne[0], k}), target_ids, domain_, target_out,
                             stream);
        const std::size_t kept = std::size_t(k) * kMaximumTokenLogprobs;
        CUDA_CHECK(cudaMemcpyAsync(host_ids, top_ids_.p, kept * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(host_values, top_values_.p, kept * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(host_target_values, target_values_.p,
                                   std::size_t(k) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        for (std::int32_t c = 0; c < k; ++c) {
            const TokenId token = predicted[at + std::size_t(c)];
            RawTokenLogprob record{.id = token, .logprob = kLogprobSentinel};
            bool found = false;
            for (std::size_t j = 0; j < kMaximumTokenLogprobs; ++j) {
                const std::size_t slot = std::size_t(c) * kMaximumTokenLogprobs + j;
                record.top_ids[j]      = host_ids[slot];
                record.top_values[j]   = host_values[slot];
                if (!found && in_domain(token) && host_ids[slot] == token) {
                    record.logprob = host_values[slot];
                    found          = true;
                }
            }
            // A logit the model cannot reach (-inf) keeps the sentinel: JSON has no infinity.
            if (!found && in_domain(token) && std::isfinite(host_target_values[c])) {
                record.logprob = host_target_values[c];
            }
            out.push_back(record);
        }
    }
}

} // namespace ninfer::runtime
