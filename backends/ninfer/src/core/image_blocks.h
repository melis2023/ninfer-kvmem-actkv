#pragma once

// The block layout of a sequence image (--host-cache-sharing). The image starts with the
// append-only caches of its whole blocks of kImageBlockTokens positions, block after block, so
// every later image of the same state starts with the same bytes and the context cache keeps them
// once (runtime/engine/context_image_store.h).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ninfer {

inline constexpr std::uint32_t kImageBlockTokens = 1024;

// The whole blocks before `position` that a sequence there never writes again: an MTP block's next
// cell is that of `position` - 1.
[[nodiscard]] constexpr std::uint32_t whole_image_blocks(std::uint32_t position) noexcept {
    return (std::max(position, 1U) - 1) / kImageBlockTokens;
}

// Per sequence, the lowest position it moved back to since its last take() or loaded image: the
// state before it is the one they left. 0 at first.
class ImageFloors {
public:
    void assign(std::size_t sequences) { floors_.assign(sequences, 0); }
    void lower(std::uint32_t sequence, std::uint32_t position) {
        floors_.at(sequence) = std::min(floors_.at(sequence), position);
    }
    void loaded(std::uint32_t sequence) { floors_.at(sequence) = kNone; }
    std::uint32_t take(std::uint32_t sequence) {
        return std::exchange(floors_.at(sequence), kNone);
    }

private:
    static constexpr std::uint32_t kNone = ~0U;
    std::vector<std::uint32_t> floors_;
};

} // namespace ninfer
