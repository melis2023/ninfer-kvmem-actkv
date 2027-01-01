#pragma once

// Which routed experts a device expert cache holds, decided by how often and how recently decode
// and verification calls route to them, for every MoE family with host or disk experts. Each such
// call adds one to the count of every (token, expert) pair it routes. An expert's score is its
// count over the passes since a call last routed to it, plus one (LFRU: least frequently and
// recently used), and the held expert of the lowest score is the coldest. Where host memory pins
// only a part of the experts, a miss on another one costs more, and its score counts by that cost
// (weigh()).
//
// A miss the GPU copies anyway takes the slot of the coldest expert its call does not route: its
// copy crosses the bus either way. A miss the CPU computes moves no expert bytes and enters only
// through a round: every `every` decode passes a round swaps the missing experts of the highest
// scores into the slots of the coldest held ones, best gain first, each candidate counted at least
// `min_count` times. A round makes at most `swaps` swaps over all layers less the misses that
// entered on their own since the last one (admitted()), so rounds serve the caches whose misses the
// CPU computes and leave the bus to the others' copies. Pools that no miss enters on its own
// (Flash-Next's MTP block) and free slots keep at least a quarter of `swaps`. Then every count is
// multiplied by `decay`, so the cache follows the conversation and forgets what it stopped routing.
//
// A layer's counts settle near a steady sum: `every` passes of a token's routes between rounds,
// over 1 - decay (steady()). A routing profile seeds them at that sum (seed()).
//
// Slots of one pool are interchangeable: a candidate replaces a victim of its own pool (one pool
// per layer when every layer owns its slots, as Flash-Next's cache does; one for each slot size in
// ExpertDelivery's). The tier keeps no slots and copies nothing; the cache that owns the slots
// reports each expert's state and carries the swaps out: a victim leaves at once (the CPU or a copy
// serves it from then on), a candidate is pending until its copy has landed.
//
// The constants were chosen by replaying recorded routes (docs/flash-experts.md#the-expert-cache).

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace ninfer {

struct ExpertTierOptions {
    std::uint32_t every = 4;   // decode passes between rounds; 0: no rounds
    std::uint32_t swaps = 128; // swaps a round, at most, over every pool
    float decay         = 0.975F;
    float min_count     = 2.0F;
};

// What a miss costs by where the expert's bytes lie, against one that a copy reads from pinned
// memory: from ordinary host memory, which passes a staging buffer, and from the artifact's files.
inline constexpr float kStagedMissCost = 2.0F;
inline constexpr float kFileMissCost   = 4.0F;

class ExpertTier {
public:
    // Fixed: held for good, neither a candidate nor a victim.
    enum class State : std::uint8_t { Out, Pending, Held, Fixed };

    // pools[l][e]: the slot pool expert e of layer l lives in.
    explicit ExpertTier(const std::vector<std::vector<std::uint32_t>>& pools,
                        ExpertTierOptions options = {});
    // experts[l]: layer l's routed experts, which all live in the slot pool pools[l].
    ExpertTier(const std::vector<std::uint32_t>& experts, const std::vector<std::uint32_t>& pools,
               ExpertTierOptions options);

    [[nodiscard]] const ExpertTierOptions& options() const noexcept { return options_; }
    [[nodiscard]] std::size_t layers() const noexcept { return experts_.size(); }

    // One decode or verification call's routes through `layer`: every id in range counts once.
    void route(std::size_t layer, std::span<const std::int32_t> ids);
    void route(std::size_t layer, std::int32_t expert, float pairs);

    // What a miss on the expert costs, 1 by default; before the first route. reset() keeps it.
    void weigh(std::size_t layer, std::int32_t expert, float cost);

    void set(std::size_t layer, std::int32_t expert, State state);
    [[nodiscard]] State state(std::size_t layer, std::int32_t expert) const;
    [[nodiscard]] float count(std::size_t layer, std::int32_t expert) const;
    // The count by the miss's cost, and the score.
    [[nodiscard]] float weight(std::size_t layer, std::int32_t expert) const;
    [[nodiscard]] float score(std::size_t layer, std::int32_t expert) const;
    // Free slots of `pool` a round may fill without a victim.
    void set_free(std::uint32_t pool, std::uint32_t slots);
    // Forgets every count and state: nothing held, no free slots, no passes.
    void reset();
    // The sum a layer's counts settle near when each pass routes `per_pass` pairs through it; 0
    // without rounds or decay, where no sum is steady.
    [[nodiscard]] float steady(float per_pass) const noexcept;
    // Sets `layer`'s counts to the shares of `counts` (a routing profile's, per expert) of
    // steady(per_pass); without a steady sum, to the counts themselves.
    void seed(std::size_t layer, std::span<const std::uint64_t> counts, float per_pass);

    struct Victim {
        std::uint32_t layer = 0;
        std::int32_t expert = -1; // -1: none qualifies
    };

    // For a miss on `expert` of `layer` that the GPU copies anyway: the coldest held expert of its
    // pool that `busy` (a flag per expert of `layer`, the call's routes) does not mark.
    [[nodiscard]] Victim admission_victim(std::size_t layer, std::int32_t expert,
                                          std::span<const unsigned char> busy);

    // `experts` misses entered the owner's slots of `pool` with their calls' copies.
    void admitted(std::uint32_t pool, std::uint32_t experts) {
        admits_.at(pool) = 1;
        admitted_ += experts;
    }

    struct Swap {
        std::uint32_t layer = 0;
        std::int32_t in     = -1;
        // The victim (of the same pool), or out == -1 for a free slot.
        std::uint32_t out_layer = 0;
        std::int32_t out        = -1;
        float gain              = 0; // the candidate's score less the victim's
    };

    // Ends a decode pass. Every `every` passes: the round's swaps, best gain first, and the counts'
    // decay. The caller carries the swaps out and reports the states.
    [[nodiscard]] std::vector<Swap> end_pass();

private:
    struct Entry {
        float count        = 0;
        std::uint32_t last = 0; // the pass that routed to it, or placed it with a seed
        State state        = State::Out;
    };

    [[nodiscard]] float score_of(std::size_t i) const noexcept {
        const Entry& entry = entries_[i];
        return entry.count * costs_[i] / float(pass_ - entry.last + 1);
    }
    void refresh_cold();
    // The swaps that gain, at most `cap`.
    [[nodiscard]] std::vector<Swap> round_swaps(std::size_t cap) const;
    [[nodiscard]] std::size_t index(std::size_t layer, std::int32_t expert) const;

    ExpertTierOptions options_;
    std::vector<std::uint32_t> experts_;
    std::vector<std::size_t> offset_; // first entry of each layer
    std::vector<Entry> entries_;
    std::vector<float> costs_;        // by entry
    std::vector<std::uint32_t> free_; // by pool
    // By pool: held entries with their scores as the last pass ended, coldest first (lower entry
    // first among equal scores), and the first one still held. Within a pass a score only rises (a
    // route raises the count and ends the age), so a scan stops at the first listed score that is
    // no lower than the lowest current one it met. A pass orders only the first kColdOrdered of
    // them; a scan that reaches past the ordered ones orders the rest by the same scores
    // (cold_ordered_), so the order is a whole sort's at the cost of a selection.
    std::vector<std::vector<std::pair<float, std::size_t>>> cold_;
    std::vector<std::size_t> cold_next_, cold_ordered_;
    static constexpr std::size_t kColdOrdered = 512;
    void order_cold(std::uint32_t pool, std::size_t at);
    std::vector<std::uint32_t> layer_of_, pool_of_; // by entry
    std::vector<unsigned char> admits_;   // by pool: whether a miss entered it since the last round
    std::uint32_t pass_ = 0, admitted_ = 0; // admitted_: since the last round
};

} // namespace ninfer
