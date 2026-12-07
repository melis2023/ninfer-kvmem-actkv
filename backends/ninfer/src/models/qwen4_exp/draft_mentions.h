#pragma once

#include "core/device_buffer.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::qwen4_exp {

// The tokens a proposal head's drafts may take beside the ones it lists: the last kRows tokens of
// the running requests' texts that the head does not list, each with its row of the whole head in
// BF16. A text repeats its rare tokens, which a short list of frequent ones would never draft.
// Until a text fills them the rows hold the first unlisted tokens by id, so every row is always a
// token of its own. The host side runs on the Engine's worker thread.
class DraftMentions {
public:
    static constexpr std::int32_t kRows = 512;

    // Whether `head` (the whole output head) has rows that ops::embedding() reads and `listed` rows
    // leave enough of the `domain` public tokens.
    [[nodiscard]] static bool takes(const Weight& head, std::int32_t listed, std::int32_t domain);

    // `listed`: the proposal head's `count` tokens on the calling thread's device.
    DraftMentions(const Weight& head, const std::int32_t* listed, std::int32_t count,
                  std::int32_t domain);

    // The next tokens of a request's text.
    void mention(std::span<const std::int32_t> tokens);
    // Queues the rows mentioned since the last call; drafts queued on `stream` later take them.
    void publish(cudaStream_t stream);

    // The head's listed tokens, then the kRows of this table: I32 [rows()].
    [[nodiscard]] const std::int32_t* ids() const noexcept {
        return static_cast<const std::int32_t*>(ids_.p);
    }

    [[nodiscard]] std::int32_t rows() const noexcept { return listed_ + kRows; }

    [[nodiscard]] const Weight& weight() const noexcept { return weight_; } // BF16 [kRows, H]

    [[nodiscard]] std::size_t bytes() const noexcept { return ids_.bytes + rows_.bytes; }

private:
    void write(std::int32_t first, std::int32_t count, cudaStream_t stream);

    Weight head_;
    Weight weight_;
    std::int32_t listed_ = 0;
    DeviceBuffer ids_, rows_;
    std::vector<std::uint8_t> known_;  // by token: listed by the head, or in the table now
    std::vector<std::int32_t> tokens_; // the table's, a ring
    std::int32_t next_  = 0;           // the ring's oldest row
    std::int32_t fresh_ = 0;           // the rows before it that publish() has not queued
};

} // namespace ninfer::models::qwen4_exp
