#include "serve/conversation_homes.h"

#include <algorithm>
#include <limits>
#include <string_view>

namespace ninfer::serve {
namespace {

constexpr std::uint64_t kMarkBytes    = 4096;
constexpr std::uint64_t kRunningBytes = 32 * 1024;
constexpr std::uint64_t kWaitingBytes = 128 * 1024;

// FNV-1a over the text, finished by a 64-bit mix so that nearby states do not collide in a table.
class Marker {
public:
    void text(std::string_view value) {
        for (const char c : value) {
            state_ = (state_ ^ static_cast<unsigned char>(c)) * 0x100000001b3ULL;
            if (++bytes_ % kMarkBytes == 0) { mark(); }
        }
    }

    // Separates fields, so that moving text from one to the next changes the hash.
    void field(unsigned char tag) { state_ = (state_ ^ (0x100U + tag)) * 0x100000001b3ULL; }

    void mark() {
        std::uint64_t h = state_;
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        if (marks_.empty() || marks_.back().hash != h) { marks_.push_back({h, bytes_}); }
    }

    [[nodiscard]] std::vector<PrefixMark> take() { return std::move(marks_); }

private:
    std::uint64_t state_ = 0xcbf29ce484222325ULL;
    std::uint64_t bytes_ = 0;
    std::vector<PrefixMark> marks_;
};

} // namespace

std::vector<PrefixMark> conversation_marks(const GenerationRequest& request) {
    Marker marker;
    if (request.raw_prompt) {
        for (const RawPromptPiece& piece : *request.raw_prompt) {
            if (piece.token) {
                marker.field(1);
                marker.text(std::to_string(*piece.token));
            }
            marker.text(piece.text);
        }
        marker.mark();
        return marker.take();
    }
    for (const ChatTurn& turn : request.messages) {
        marker.field(static_cast<unsigned char>(2 + static_cast<int>(turn.role)));
        for (const ContentPart& part : turn.content) {
            marker.field(static_cast<unsigned char>(16 + static_cast<int>(part.kind)));
            marker.text(part.text);
            marker.text(part.source.value);
            marker.text({reinterpret_cast<const char*>(part.source.bytes.data()),
                         part.source.bytes.size()});
        }
        for (const ToolCall& call : turn.tool_calls) {
            marker.field(32);
            marker.text(call.name);
            marker.field(33);
            marker.text(call.arguments_json);
        }
        marker.mark();
    }
    return marker.take();
}

void ConversationHomes::record(const std::vector<PrefixMark>& marks) {
    for (const PrefixMark& mark : marks) {
        if (const auto found = marks_.find(mark.hash); found != marks_.end()) {
            order_.splice(order_.begin(), order_, found->second);
            continue;
        }
        order_.push_front(mark.hash);
        marks_.emplace(mark.hash, order_.begin());
        if (marks_.size() > capacity_) {
            marks_.erase(order_.back());
            order_.pop_back();
        }
    }
}

std::uint64_t ConversationHomes::known_bytes(const std::vector<PrefixMark>& marks) const {
    for (auto mark = marks.rbegin(); mark != marks.rend(); ++mark) {
        if (marks_.contains(mark->hash)) { return mark->bytes; }
    }
    return 0;
}

void ConversationHomes::clear() {
    order_.clear();
    marks_.clear();
}

std::size_t choose_copy(const std::vector<CopyLoad>& copies, std::uint64_t bytes) {
    std::size_t best        = copies.size();
    std::uint64_t best_cost = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t index = 0; index < copies.size(); ++index) {
        const CopyLoad& copy = copies[index];
        if (!copy.available) { continue; }
        const std::uint64_t waiting =
            copy.running >= copy.capacity ? copy.running - copy.capacity + 1 : 0;
        const std::uint64_t cost = bytes - std::min(bytes, copy.known_bytes) +
                                   kRunningBytes * copy.running + kWaitingBytes * waiting;
        if (cost < best_cost) {
            best      = index;
            best_cost = cost;
        }
    }
    return best;
}

} // namespace ninfer::serve
