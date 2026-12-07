#include "models/qwen4_exp/draft_mentions.h"

#include "core/device.h"
#include "core/qtype.h"
#include "ninfer/ops/embedding.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::qwen4_exp {

bool DraftMentions::takes(const Weight& head, std::int32_t listed, std::int32_t domain) {
    const bool rows = is_gguf(head.qtype)
                          ? head.input_columns == nullptr
                          : head.qtype == QType::BF16 || head.qtype == QType::Q4_G64_FP16 ||
                                head.qtype == QType::Q6_G64_FP16 ||
                                head.qtype == QType::Q8_G32_FP16 ||
                                head.qtype == QType::FP8_E4M3FN_ROW_BF16;
    return rows && head.n >= domain && listed % 8 == 0 && listed <= domain - kRows;
}

DraftMentions::DraftMentions(const Weight& head, const std::int32_t* listed, std::int32_t count,
                             std::int32_t domain)
    : head_(head), listed_(count), ids_((std::size_t(count) + kRows) * sizeof(std::int32_t)),
      rows_(std::size_t(kRows) * std::size_t(head.k) * 2), known_(std::size_t(domain)),
      tokens_(kRows) {
    std::vector<std::int32_t> listing(static_cast<std::size_t>(count));
    CUDA_CHECK(cudaMemcpy(listing.data(), listed, listing.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ids_.p, listing.data(), listing.size() * 4, cudaMemcpyHostToDevice));
    for (const std::int32_t token : listing) { known_.at(std::size_t(token)) = 1; }
    std::int32_t token = 0;
    for (std::int32_t& row : tokens_) {
        while (known_.at(std::size_t(token)) != 0) { ++token; }
        row                        = token;
        known_[std::size_t(token)] = 1;
    }
    weight_.payload       = rows_.p;
    weight_.payload_bytes = rows_.bytes;
    weight_.qtype         = QType::BF16;
    weight_.shape[0] = weight_.padded_shape[0] = weight_.n = kRows;
    weight_.shape[1] = weight_.padded_shape[1] = weight_.k = head.k;
    weight_.ndim                                           = 2;
    weight_.qdata                                          = rows_.p;
    weight_.layout                                         = QuantLayout::Contiguous;
    write(0, kRows, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
}

void DraftMentions::mention(std::span<const std::int32_t> tokens) {
    for (const std::int32_t token : tokens) {
        if (token < 0 || std::size_t(token) >= known_.size() || known_[std::size_t(token)] != 0) {
            continue;
        }
        std::int32_t& row          = tokens_[std::size_t(next_)];
        known_[std::size_t(row)]   = 0;
        known_[std::size_t(token)] = 1;
        row                        = token;
        next_                      = (next_ + 1) % kRows;
        fresh_                     = std::min(fresh_ + 1, kRows);
    }
}

void DraftMentions::publish(cudaStream_t stream) {
    if (fresh_ == 0) { return; }
    const std::int32_t first = (next_ - fresh_ + kRows) % kRows;
    const std::int32_t whole = std::min(fresh_, kRows - first);
    write(first, whole, stream);
    if (whole < fresh_) { write(0, fresh_ - whole, stream); }
    fresh_ = 0;
}

void DraftMentions::write(std::int32_t first, std::int32_t count, cudaStream_t stream) {
    const Tensor ids(static_cast<std::int32_t*>(ids_.p) + listed_ + first, DType::I32, {count});
    Tensor rows(static_cast<std::byte*>(rows_.p) + std::size_t(first) * std::size_t(head_.k) * 2,
                DType::BF16, {head_.k, count});
    // The driver stages a pageable copy this small before the call returns.
    CUDA_CHECK(cudaMemcpyAsync(ids.data, tokens_.data() + first, std::size_t(count) * 4,
                               cudaMemcpyHostToDevice, stream));
    ops::embedding(ids, head_, rows, stream);
}

} // namespace ninfer::models::qwen4_exp
