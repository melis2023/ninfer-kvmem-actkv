#pragma once

// Which copy of a model (--copies) read which conversations, so that a conversation's next turn
// goes back to the copy whose context cache holds it.
//
// A request is a list of prefix marks: a hash of its text up to a point, at every 4 KiB of text and
// at the end of every message. Two requests with the same mark start with the same text up to it.
// Marks are per copy and bounded; they say what a copy read, not what its cache still holds.

#include "serve/request.h"

#include <cstddef>
#include <cstdint>
#include <list>
#include <unordered_map>
#include <vector>

namespace ninfer::serve {

struct PrefixMark {
    std::uint64_t hash = 0;
    // The text up to the mark, in bytes.
    std::uint64_t bytes = 0;

    friend bool operator==(const PrefixMark&, const PrefixMark&) = default;
};

// The marks of a request's messages, or of its raw prompt, shortest first. A turn's reasoning is
// left out: clients drop it from later requests.
[[nodiscard]] std::vector<PrefixMark> conversation_marks(const GenerationRequest& request);

class ConversationHomes {
public:
    ConversationHomes() = default;

    explicit ConversationHomes(std::size_t capacity) : capacity_(capacity) {}

    void record(const std::vector<PrefixMark>& marks);
    // The bytes of the longest mark of `marks` this copy has read; 0 when none.
    [[nodiscard]] std::uint64_t known_bytes(const std::vector<PrefixMark>& marks) const;

    void clear();

private:
    std::size_t capacity_ = 65536;
    // Most recently recorded first.
    std::list<std::uint64_t> order_;
    std::unordered_map<std::uint64_t, std::list<std::uint64_t>::iterator> marks_;
};

// What each copy offers a request, in the order --copies lists them.
struct CopyLoad {
    // It takes requests: loaded, and its Engine has not failed.
    bool available            = false;
    std::uint32_t running     = 0;
    std::uint32_t capacity    = 1;
    std::uint64_t known_bytes = 0;
};

// The copy a request of `bytes` of text runs on: the one with the least text left to read, where
// each request a copy already runs counts as 32 KiB of text more, and each one that has to wait
// for a lane there as 128 KiB; the first of equals. Returns copies.size() when none is available.
[[nodiscard]] std::size_t choose_copy(const std::vector<CopyLoad>& copies, std::uint64_t bytes);

} // namespace ninfer::serve
