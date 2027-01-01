#include "models/qwen4_exp/expert_cache.h"

#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/mapped_host_copy.h"
#include "core/pinned_memory.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace ninfer::models::qwen4_exp {
namespace {

constexpr std::uint64_t kAlign = 256;
// Zero bytes after every slot's down matrix, which the expert matrix kernel reads past a down
// row's end (expert_stream.cpp says why they must be zeros, not the next slot's gate).
constexpr std::uint64_t kTail = 256;

// The slot of an expert that lives in device memory for good, which no slot holds.
constexpr std::int32_t kFixedSlot = std::numeric_limits<std::int32_t>::max();

std::uint64_t aligned(std::uint64_t value) { return (value + kAlign - 1) / kAlign * kAlign; }

} // namespace

struct ExpertCache::Layer {
    ExpertCacheLayer banks;
    std::uint32_t slots      = 0;
    std::uint64_t slot_bytes = 0;
    DeviceBuffer storage;
    // Slots from base_slots on live in `extra`, allocated by grow() once startup is done, and the
    // extra_slots after those in the lent buffers' blocks, from lent_first on (lend()).
    // An elastic cache's lie at `extra_base` in the rank's region: `extra_slots` addresses, of
    // which the first `extra_live` are backed.
    DeviceBuffer extra;
    std::byte* extra_base    = nullptr;
    std::uint64_t extra_at   = 0;
    std::uint32_t base_slots = 0, extra_slots = 0, extra_live = 0, lent_first = 0;
    struct Block {
        std::byte* base     = nullptr;
        std::uint32_t count = 0;
    };

    std::array<Block, 4> lent{};
    std::vector<std::int32_t> slot_of;   // a held or pending expert's slot, kFixedSlot, or -1
    std::size_t fixed = 0;               // experts in device memory for good
    std::vector<std::int32_t> expert_of; // a slot's held or pending expert, else -1
    std::vector<std::int32_t> free_slots;
    std::vector<unsigned char> pending;  // its copy is in flight: the tables still read the host
    std::vector<std::uint64_t> total;
    // Admitted by the misses since the last observe: its routes then were misses.
    std::vector<unsigned char> fresh;
    bool handed_over = false;
    bool dirty       = false;
    std::vector<const void*> current[3];
    std::size_t staging = 0; // byte offset of its three tables in the pinned staging

    [[nodiscard]] const ExpertBank& bank(int k) const {
        return k == 0 ? banks.gate : k == 1 ? banks.up : banks.down;
    }

    [[nodiscard]] const std::vector<const void*>& device_bank(int k) const {
        const auto& projection = bank(k);
        return projection.device.empty() ? projection.host : projection.device;
    }

    [[nodiscard]] std::byte* slot_base(std::int64_t slot) const {
        if (slot < std::int64_t(base_slots)) {
            return static_cast<std::byte*>(storage.p) + std::size_t(slot) * slot_bytes;
        }
        slot -= base_slots;
        if (slot < std::int64_t(extra_slots)) {
            return extra_base + std::size_t(slot) * slot_bytes;
        }
        slot -= extra_slots;
        std::size_t k = 0;
        while (k + 1 < lent.size() && slot >= std::int64_t(lent[k].count)) { slot -= lent[k++].count; }
        return lent[k].base + std::size_t(slot) * slot_bytes;
    }

    [[nodiscard]] std::uint32_t lent_end() const {
        std::uint32_t end = lent_first;
        for (const Block& block : lent) { end += block.count; }
        return end;
    }

    // The addresses of the fixed experts' gate entries.
    [[nodiscard]] std::pair<std::uintptr_t, std::uintptr_t> fixed_gates() const {
        std::pair<std::uintptr_t, std::uintptr_t> out{};
        for (std::size_t e = 0; e < experts() && fixed != 0; ++e) {
            if (!banks.gate.fixed(e)) { continue; }
            const auto at = reinterpret_cast<std::uintptr_t>(banks.gate.device[e]);
            out           = out.second == 0 ? std::pair{at, at + 1}
                                            : std::pair{std::min(out.first, at), std::max(out.second, at + 1)};
        }
        return out;
    }

    // The backed slots, which an elastic cache's `slots` numbers exceed.
    [[nodiscard]] std::uint32_t live() const { return slots - extra_slots + extra_live; }

    [[nodiscard]] std::uint64_t offset(int k) const {
        return k == 0   ? 0
               : k == 1 ? aligned(banks.gate.slot_bytes())
                        : aligned(banks.gate.slot_bytes()) + aligned(banks.up.slot_bytes());
    }

    [[nodiscard]] std::size_t experts() const { return slot_of.size(); }
    // The experts that slots can hold.
    [[nodiscard]] std::size_t movable() const { return experts() - fixed; }

    void point_slot(std::int32_t expert, std::int32_t slot) {
        const auto e = std::size_t(expert);
        for (int k = 0; k < 3; ++k) {
            current[k][e] = bank(k).p51.entry(slot_base(slot) + offset(k), e);
        }
        dirty = true;
    }
    // Names an expert in the device tables: a mapped host expert's device alias, not its CPU address.
    void point_device(std::int32_t expert) {
        for (int k = 0; k < 3; ++k) { current[k][std::size_t(expert)] = device_bank(k)[std::size_t(expert)]; }
        dirty = true;
    }
};

namespace {

// Slots each layer of one rank takes from `bytes` more, given the slots `have` it holds: an even
// share for every layer (the same number of slots each), unless a profile ranks the text layers'
// (layer, expert) pairs: then the last layer when it is the MTP block's keeps the even share, and
// the text layers take the ranked pairs in turn (each layer's `have` best already placed) while a
// slot fits the bytes left, then even shares of what remains.
std::vector<std::uint32_t> share_slots(std::uint64_t bytes, const std::vector<std::uint64_t>& slot_bytes,
                                       const std::vector<std::size_t>& experts,
                                       const std::vector<std::uint32_t>& have,
                                       const std::vector<const std::vector<std::uint64_t>*>& profile,
                                       std::size_t mtp) {
    const std::size_t n = slot_bytes.size();
    std::vector<std::uint32_t> out(n, 0);
    std::uint64_t per_slot = 0;
    for (const auto b : slot_bytes) { per_slot += b; }
    if (n == 0 || per_slot == 0) { return out; }
    const auto room = [&](std::size_t l) {
        return experts[l] > have[l] + out[l] ? experts[l] - have[l] - out[l] : std::size_t(0);
    };
    const bool ranked = std::any_of(profile.begin(), profile.end(), [](auto* p) { return p != nullptr; });
    const std::uint64_t even = bytes / per_slot;
    if (!ranked) {
        for (std::size_t l = 0; l < n; ++l) { out[l] = std::uint32_t(std::min<std::uint64_t>(even, room(l))); }
        return out;
    }
    if (mtp < n) {
        out[mtp] = std::uint32_t(std::min<std::uint64_t>(even, room(mtp)));
        bytes -= std::uint64_t(out[mtp]) * slot_bytes[mtp];
    }
    // (count, layer, expert rank within its layer), most routed first.
    std::vector<std::tuple<std::uint64_t, std::size_t, std::size_t>> pairs;
    for (std::size_t l = 0; l < n; ++l) {
        if (l == mtp || profile[l] == nullptr) { continue; }
        std::vector<std::uint64_t> counts = *profile[l];
        std::sort(counts.begin(), counts.end(), std::greater<>());
        for (std::size_t j = have[l]; j < counts.size() && counts[j] > 0; ++j) {
            pairs.emplace_back(counts[j], l, j);
        }
    }
    std::stable_sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        return std::get<0>(a) > std::get<0>(b);
    });
    for (const auto& [count, l, j] : pairs) {
        if (room(l) == 0 || slot_bytes[l] > bytes) { continue; }
        ++out[l];
        bytes -= slot_bytes[l];
    }
    // What the ranking leaves: one slot a layer in turn.
    for (bool placed = true; placed;) {
        placed = false;
        for (std::size_t l = 0; l < n; ++l) {
            if (l == mtp || room(l) == 0 || slot_bytes[l] > bytes) { continue; }
            ++out[l];
            bytes -= slot_bytes[l];
            placed = true;
        }
    }
    return out;
}

} // namespace

ExpertCache::ExpertCache(DeviceContext& device, std::vector<ExpertCacheLayer> layers,
                         std::span<const std::uint64_t> bytes_by_rank,
                         const std::vector<std::vector<std::uint64_t>>* profile, bool last_is_mtp,
                         ExpertTierOptions tier, ExpertFiles* files)
    : device_(device), files_(files) {
    const auto slot_bytes_of = [](const ExpertCacheLayer& banks) {
        return aligned(banks.gate.slot_bytes()) + aligned(banks.up.slot_bytes()) +
               aligned(banks.down.slot_bytes() + kTail);
    };
    if (profile != nullptr && profile->size() != layers.size()) {
        throw std::invalid_argument("expert cache: the profile describes other layers");
    }
    bool located              = false;
    std::size_t staging_bytes = 0;
    std::vector<std::uint32_t> experts_per_layer, pools;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        auto& banks               = layers[index];
        const std::size_t experts = banks.gate.host.size();
        if (experts == 0 || banks.up.host.size() != experts || banks.down.host.size() != experts) {
            throw std::invalid_argument("expert cache: a layer's banks differ in expert count");
        }
        for (const auto* bank : {&banks.gate, &banks.up, &banks.down}) {
            if (!bank->device.empty() && bank->device.size() != experts) {
                throw std::invalid_argument("expert cache: host and device alias counts differ");
            }
            if (!bank->p51.mask.empty() &&
                (bank->p51.mask.size() != experts || bank->device.size() != experts)) {
                throw std::invalid_argument(
                    "expert cache: a bank of two formats needs its entries");
            }
            if (!bank->located.empty() && (files_ == nullptr || bank->located.size() != experts)) {
                throw std::invalid_argument("expert cache: located experts need their files");
            }
            for (std::size_t e = 0; e < experts; ++e) {
                if (bank->fixed(e) != banks.gate.fixed(e)) {
                    throw std::invalid_argument("expert cache: a part of an expert is fixed");
                }
                if (bank->located.empty() && bank->host[e] == nullptr && !bank->fixed(e)) {
                    throw std::invalid_argument("expert cache: an expert has no bytes");
                }
            }
            located = located || !bank->located.empty();
        }
        if (profile != nullptr && (*profile)[index].size() != experts) {
            throw std::invalid_argument("expert cache: the profile's bank width differs");
        }
        Layer layer;
        layer.slot_bytes = slot_bytes_of(banks);
        layer.banks      = std::move(banks);
        layer.slot_of.assign(experts, -1);
        layer.pending.assign(experts, 0);
        layer.total.assign(experts, 0);
        layer.fresh.assign(experts, 0);
        for (std::size_t e = 0; e < experts; ++e) {
            if (!layer.banks.gate.fixed(e)) { continue; }
            layer.slot_of[e] = kFixedSlot;
            ++layer.fixed;
        }
        for (int k = 0; k < 3; ++k) { layer.current[k] = layer.device_bank(k); }
        layer.staging = staging_bytes;
        staging_bytes += 3 * experts * sizeof(void*);
        experts_per_layer.push_back(std::uint32_t(experts));
        pools.push_back(std::uint32_t(index));
        layers_.push_back(std::move(layer));
    }
    // The ranking that shares the slots counts the experts they can hold.
    if (profile != nullptr) {
        profile_ = *profile;
        for (std::size_t index = 0; index < layers_.size(); ++index) {
            for (std::size_t e = 0; e < layers_[index].experts(); ++e) {
                if (layers_[index].slot_of[e] == kFixedSlot) { profile_[index][e] = 0; }
            }
        }
    }
    std::map<std::size_t, std::vector<std::size_t>> on_rank;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        on_rank[layers_[index].banks.rank].push_back(index);
    }
    for (const auto& [rank, members] : on_rank) {
        std::vector<std::uint64_t> slot_bytes;
        std::vector<std::size_t> experts;
        std::vector<const std::vector<std::uint64_t>*> ranked;
        std::size_t mtp = members.size();
        for (std::size_t i = 0; i < members.size(); ++i) {
            const Layer& layer = layers_[members[i]];
            slot_bytes.push_back(layer.slot_bytes);
            experts.push_back(layer.movable());
            ranked.push_back(profile_.empty() ? nullptr : &profile_[members[i]]);
            if (last_is_mtp && members[i] + 1 == layers_.size()) { mtp = i; }
        }
        const std::uint64_t bytes = rank < bytes_by_rank.size() ? bytes_by_rank[rank] : 0;
        const auto counts = share_slots(bytes, slot_bytes, experts,
                                        std::vector<std::uint32_t>(members.size(), 0), ranked, mtp);
        for (std::size_t i = 0; i < members.size(); ++i) {
            Layer& layer = layers_[members[i]];
            layer.slots  = counts[i];
            layer.expert_of.assign(layer.slots, -1);
            for (std::int32_t s = std::int32_t(layer.slots) - 1; s >= 0; --s) { layer.free_slots.push_back(s); }
            if (layer.slots != 0) {
                RankBinding bind(device_, layer.banks.rank);
                layer.storage = DeviceBuffer(std::size_t(layer.slots) * layer.slot_bytes);
                layer.storage.fill(0);
            }
            layer.base_slots = layer.slots;
            stats_.slots += layer.slots;
        }
    }
    staging_ = std::make_unique<PinnedHostBuffer>(std::max<std::size_t>(staging_bytes, 64));
    void* mapped = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&mapped, staging_->data(), 0));
    staging_mapped_ = static_cast<const std::byte*>(mapped);
    tier_    = std::make_unique<ExpertTier>(experts_per_layer, pools, tier);
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        const auto& banks = layers_[index].banks;
        for (std::size_t e = 0; e < experts_per_layer[index]; ++e) {
            if (layers_[index].slot_of[e] == kFixedSlot) {
                tier_->set(index, std::int32_t(e), ExpertTier::State::Fixed);
                continue;
            }
            float cost = 1.0F;
            for (const auto* bank : {&banks.gate, &banks.up, &banks.down}) {
                if (bank->host[e] == nullptr) {
                    cost = std::max(cost, bank->located[e].miss_cost());
                }
            }
            tier_->weigh(index, std::int32_t(e), cost);
        }
    }
    if (last_is_mtp && !layers_.empty()) { mtp_ = layers_.size() - 1; }
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        tier_->set_free(std::uint32_t(index), layers_[index].slots);
    }
    side_.assign(device_.size(), nullptr);
    evicted_.assign(device_.size(), nullptr);
    uploaded_.assign(device_.size(), nullptr);
    handover_.assign(device_.size(), nullptr);
    holding_.assign(device_.size(), 0);
    spare_.assign(device_.size(), {});
    for (const auto& [rank, members] : on_rank) {
        RankBinding bind(device_, rank);
        CUDA_CHECK(cudaStreamCreateWithFlags(&side_[rank], cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&evicted_[rank], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&uploaded_[rank], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&handover_[rank], cudaEventDisableTiming));
        // upload() may first run while a layer waits on the device for its misses.
        load_mapped_copy();
    }
    if (located) { loader_ = std::make_unique<HostWorkerPool>(1, 4 * layers_.size()); }
}

ExpertCache::~ExpertCache() {
    loader_.reset();
    for (std::size_t r = 0; r < side_.size(); ++r) {
        if (side_[r] == nullptr) { continue; }
        RankBinding bind(device_, r);
        ninfer::wait_for_stream(side_[r]);
        cudaStreamDestroy(side_[r]);
        cudaEventDestroy(evicted_[r]);
        cudaEventDestroy(uploaded_[r]);
        cudaEventDestroy(handover_[r]);
    }
    for (const auto& copy : copies_) {
        auto& spare = spare_[layers_[copy.layer].banks.rank];
        if (copy.done != nullptr && std::find(spare.begin(), spare.end(), copy.done) == spare.end()) {
            spare.push_back(copy.done);
        }
    }
    for (std::size_t r = 0; r < spare_.size(); ++r) {
        if (spare_[r].empty()) { continue; }
        RankBinding bind(device_, r);
        for (auto event : spare_[r]) { cudaEventDestroy(event); }
    }
}

cudaEvent_t ExpertCache::take_event(std::size_t rank) {
    auto& spare = spare_[rank];
    if (!spare.empty()) {
        const cudaEvent_t event = spare.back();
        spare.pop_back();
        return event;
    }
    RankBinding bind(device_, rank);
    cudaEvent_t event = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
}

bool ExpertCache::copy_in(const Layer& layer, std::int32_t expert, std::int32_t slot,
                          cudaStream_t stream, std::vector<ExpertFiles::Item>& items) {
    const auto e      = static_cast<std::size_t>(expert);
    const bool pinned = layer.banks.gate.host[e] != nullptr && layer.banks.up.host[e] != nullptr &&
                        layer.banks.down.host[e] != nullptr;
    for (int k = 0; k < 3; ++k) {
        const ExpertBank& bank = layer.bank(k);
        std::byte* target      = layer.slot_base(slot) + layer.offset(k);
        if (pinned) {
            CUDA_CHECK(cudaMemcpyAsync(target, bank.host[e], std::size_t(bank.bytes_of(e)),
                                       cudaMemcpyHostToDevice, stream));
        } else {
            items.push_back({&bank.located[e], target});
        }
    }
    return pinned;
}

std::shared_ptr<ExpertCache::Load> ExpertCache::load(std::size_t rank,
                                                     std::vector<ExpertFiles::Item> items,
                                                     cudaEvent_t done) {
    auto out = std::make_shared<Load>();
    loading_ = loader_->submit([this, rank, done, out, items = std::move(items)] {
        try {
            RankBinding bind(device_, rank);
            files_->follow(rank, side_[rank]);
            files_->copy(rank, items, side_[rank]);
            CUDA_CHECK(cudaEventRecord(done, side_[rank]));
            out->state.store(Load::State::Queued, std::memory_order_release);
        } catch (...) {
            // The cache does without these experts; a call that routes to one reads it again and
            // reports what fails.
            out->state.store(Load::State::Failed, std::memory_order_release);
        }
    });
    return out;
}

void ExpertCache::wait_side(std::size_t rank) {
    if (loading_.valid()) { loading_.get(); }
    CUDA_CHECK(ninfer::wait_for_stream(side_[rank]));
}

void ExpertCache::drop(Layer& layer, std::size_t index, std::int32_t expert) {
    const std::int32_t slot = layer.slot_of[std::size_t(expert)];
    if (slot < 0) { return; }
    layer.slot_of[std::size_t(expert)] = -1;
    layer.expert_of[std::size_t(slot)] = -1;
    layer.pending[std::size_t(expert)] = 0;
    layer.point_device(expert);
    layer.free_slots.push_back(slot);
    tier_->set(index, expert, ExpertTier::State::Out);
    tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
}

void ExpertCache::revoke(std::size_t index, std::span<const std::int32_t> experts) {
    std::lock_guard lock(mutex_);
    Layer& layer = layers_.at(index);
    RankBinding bind(device_, layer.banks.rank);
    for (const std::int32_t expert : experts) { drop(layer, index, expert); }
    upload(layer, layer.banks.stream);
}

void ExpertCache::observe(std::size_t index, std::span<const std::int32_t> ids, bool learn) {
    std::lock_guard lock(mutex_);
    Layer& layer = layers_.at(index);
    if (maps_ != nullptr) {
        missed_.assign(layer.experts(), 0);
        held_.assign(layer.experts(), 0);
    }
    for (const std::int32_t id : ids) {
        if (id < 0 || std::size_t(id) >= layer.experts()) { continue; }
        ++layer.total[std::size_t(id)];
        ++stats_.routes;
        const bool hit = layer.slot_of[std::size_t(id)] >= 0 && !layer.pending[std::size_t(id)] &&
                         !layer.fresh[std::size_t(id)];
        if (hit) { ++stats_.hits; }
        if (maps_ != nullptr) { ++(hit ? held_ : missed_)[std::size_t(id)]; }
    }
    if (maps_ != nullptr && !ids.empty()) {
        for (std::size_t e = 0; e < layer.experts(); ++e) {
            maps_->add(index, e, ExpertMap::Served::Cached, held_[e]);
            maps_->add(index, e, ExpertMap::Served::Missed, missed_[e]);
        }
        maps_->end_call(index);
    }
    if (learn) { tier_->route(index, ids); }
    std::fill(layer.fresh.begin(), layer.fresh.end(), 0);
}

void ExpertCache::upload(Layer& layer, cudaStream_t stream) {
    auto* staging           = static_cast<std::byte*>(staging_->data());
    const std::size_t bytes = layer.experts() * sizeof(void*);
    // The copy engine takes a stream's queued copies in a row, so on the compute stream a table
    // would wait for a round's experts, up to 2.6 ms on an RTX 5060 Ti (PCIe 4.0 x8), and the next
    // pass with it. A kernel reads it past them.
    const bool compute = stream == layer.banks.stream;
    for (int k = 0; k < 3; ++k) {
        const std::size_t at = layer.staging + std::size_t(k) * bytes;
        std::memcpy(staging + at, layer.current[k].data(), bytes);
        if (compute) {
            copy_from_mapped(layer.bank(k).table, staging_mapped_ + at, bytes, stream);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(layer.bank(k).table, staging + at, bytes,
                                       cudaMemcpyHostToDevice, stream));
        }
    }
    layer.dirty = false;
}

void ExpertCache::land(std::optional<std::size_t> rank) {
    std::vector<std::pair<cudaEvent_t, std::size_t>> landed; // with the rank it was made on
    for (auto it = copies_.begin(); it != copies_.end();) {
        if (rank && layers_[it->layer].banks.rank != *rank) {
            ++it;
            continue;
        }
        const auto loaded = it->load ? it->load->state.load(std::memory_order_acquire)
                                     : Load::State::Queued;
        if (loaded == Load::State::Reading) {
            ++it;
            continue;
        }
        if (loaded == Load::State::Failed) {
            drop(layers_[it->layer], it->layer, it->expert);
            const std::pair<cudaEvent_t, std::size_t> event{it->done,
                                                            layers_[it->layer].banks.rank};
            if (std::find(landed.begin(), landed.end(), event) == landed.end()) {
                landed.push_back(event);
            }
            it = copies_.erase(it);
            continue;
        }
        const cudaError_t status = cudaEventQuery(it->done);
        if (status == cudaErrorNotReady) {
            ++it;
            continue;
        }
        CUDA_CHECK(status);
        Layer& layer = layers_[it->layer];
        layer.pending[std::size_t(it->expert)] = 0;
        layer.point_slot(it->expert, it->slot);
        tier_->set(it->layer, it->expert, ExpertTier::State::Held);
        const std::pair<cudaEvent_t, std::size_t> event{it->done, layer.banks.rank};
        if (std::find(landed.begin(), landed.end(), event) == landed.end()) { landed.push_back(event); }
        it = copies_.erase(it);
    }
    for (const auto& [event, on] : landed) {
        const bool used = std::any_of(copies_.begin(), copies_.end(),
                                      [&](const Copy& copy) { return copy.done == event; });
        if (!used) { spare_[on].push_back(event); }
    }
}

void ExpertCache::upload_landed(std::size_t rank) {
    for (Layer& layer : layers_) {
        if (layer.dirty && layer.banks.rank == rank) { upload(layer, layer.banks.stream); }
    }
}

void ExpertCache::adapt() {
    std::lock_guard lock(mutex_);
    // Candidates whose copies have landed: their entries move to their slots.
    land();
    // A round's swaps start over the passes until the next round, an even share each pass: a
    // whole round at once would hold the bus past the draft and delay the next pass's misses. A
    // started swap's victim leaves the tables now, its candidate's copy starts once it has.
    auto round = tier_->end_pass();
    if (!round.empty()) {
        queued_                 = std::move(round);
        const std::size_t every = std::max<std::uint32_t>(tier_->options().every, 1);
        // A small round goes at the pace of the smallest full one (expert_tier.h).
        const std::size_t least = (std::size_t(tier_->options().swaps) + 3) / 4;
        share_                  = (std::max(queued_.size(), least) + every - 1) / every;
    }
    const std::size_t take = std::min(share_, queued_.size());
    const std::vector<ExpertTier::Swap> swaps(queued_.begin(),
                                              queued_.begin() + std::ptrdiff_t(take));
    queued_.erase(queued_.begin(), queued_.begin() + std::ptrdiff_t(take));
    std::vector<Copy> started;
    for (const auto& swap : swaps) {
        Layer& layer = layers_[swap.layer];
        // The misses may have admitted the candidate or taken the victim since the round.
        if (layer.slot_of[std::size_t(swap.in)] >= 0) { continue; }
        std::int32_t slot = -1;
        if (swap.out >= 0) {
            slot = layer.slot_of[std::size_t(swap.out)];
            if (slot < 0 || layer.pending[std::size_t(swap.out)]) { continue; }
            layer.slot_of[std::size_t(swap.out)] = -1;
            layer.point_device(swap.out);
            tier_->set(swap.layer, swap.out, ExpertTier::State::Out);
        } else {
            if (layer.free_slots.empty()) { continue; }
            slot = layer.free_slots.back();
            layer.free_slots.pop_back();
        }
        layer.expert_of[std::size_t(slot)]  = swap.in;
        layer.slot_of[std::size_t(swap.in)] = slot;
        layer.pending[std::size_t(swap.in)] = 1;
        tier_->set(swap.layer, swap.in, ExpertTier::State::Pending);
        started.push_back({swap.layer, swap.in, slot, nullptr, nullptr});
    }
    // adapt runs once the last pass has ended, and the draft that may still run reads only the MTP
    // block's tables and slots. So the text layers' tables go up on the side stream at once, ahead
    // of its copies, and the compute stream waits for them before the next pass; the MTP block's
    // follow the draft on the compute stream.
    std::map<std::size_t, cudaStream_t> side_tables;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        if (!layer.dirty) { continue; }
        const std::size_t rank = layer.banks.rank;
        RankBinding bind(device_, rank);
        if (index == mtp_) {
            upload(layer, layer.banks.stream);
        } else {
            upload(layer, side_[rank]);
            side_tables[rank] = layer.banks.stream;
        }
    }
    for (const auto& [rank, compute] : side_tables) {
        RankBinding bind(device_, rank);
        CUDA_CHECK(cudaEventRecord(uploaded_[rank], side_[rank]));
        CUDA_CHECK(cudaStreamWaitEvent(compute, uploaded_[rank], 0));
    }
    // A text layer's candidates are copied right after: no kernel reads a text victim's slot
    // before the next pass, which reads its entries on the host. The MTP block's candidates wait
    // until the compute stream is done with its victims.
    // A located expert's copy follows its read on the loader thread, with an event of its own.
    struct Located {
        std::vector<ExpertFiles::Item> items;
        std::vector<Copy> copies;
    };
    std::map<std::size_t, cudaEvent_t> round_done;
    std::map<std::size_t, Located> located;
    std::map<std::size_t, bool> after_draft;
    for (const bool mtp : {false, true}) {
        for (auto copy : started) {
            if ((copy.layer == mtp_) != mtp) { continue; }
            Layer& layer           = layers_[copy.layer];
            const std::size_t rank = layer.banks.rank;
            RankBinding bind(device_, rank);
            if (mtp && !after_draft[rank]) {
                CUDA_CHECK(cudaEventRecord(evicted_[rank], layer.banks.stream));
                CUDA_CHECK(cudaStreamWaitEvent(side_[rank], evicted_[rank], 0));
                after_draft[rank] = true;
            }
            for (int k = 0; k < 3; ++k) {
                stats_.copied_bytes +=
                    std::uint64_t(layer.bank(k).bytes_of(std::size_t(copy.expert)));
            }
            ++stats_.admitted;
            if (!copy_in(layer, copy.expert, copy.slot, side_[rank], located[rank].items)) {
                located[rank].copies.push_back(copy);
                continue;
            }
            if (round_done.count(rank) == 0) { round_done[rank] = take_event(rank); }
            copy.done = round_done[rank];
            copies_.push_back(copy);
        }
    }
    for (const auto& [rank, done] : round_done) {
        RankBinding bind(device_, rank);
        CUDA_CHECK(cudaEventRecord(done, side_[rank]));
    }
    for (auto& [rank, group] : located) {
        if (group.copies.empty()) { continue; }
        const cudaEvent_t done = take_event(rank);
        const auto loading     = load(rank, std::move(group.items), done);
        for (Copy& copy : group.copies) {
            copy.done = done;
            copy.load = loading;
            copies_.push_back(copy);
        }
    }
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        tier_->set_free(std::uint32_t(index), std::uint32_t(layers_[index].free_slots.size()));
    }
}

void ExpertCache::seed(const std::vector<std::vector<std::uint64_t>>& counts) {
    std::lock_guard lock(mutex_);
    if (counts.size() != layers_.size()) {
        throw std::invalid_argument("expert cache: the profile describes other layers");
    }
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer              = layers_[index];
        const std::size_t experts = layer.experts();
        if (counts[index].size() != experts) {
            throw std::invalid_argument("expert cache: the profile's bank width differs");
        }
        std::vector<std::int32_t> order(experts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
            return counts[index][std::size_t(a)] > counts[index][std::size_t(b)];
        });
        RankBinding bind(device_, layer.banks.rank);
        std::vector<ExpertFiles::Item> items;
        for (const std::int32_t expert : order) {
            if (layer.free_slots.empty() || counts[index][std::size_t(expert)] == 0) { break; }
            if (layer.slot_of[std::size_t(expert)] >= 0) { continue; }
            const std::int32_t slot = layer.free_slots.back();
            layer.free_slots.pop_back();
            (void)copy_in(layer, expert, slot, layer.banks.stream, items);
            for (int k = 0; k < 3; ++k) {
                stats_.copied_bytes += std::uint64_t(layer.bank(k).bytes_of(std::size_t(expert)));
            }
            layer.slot_of[std::size_t(expert)] = slot;
            layer.expert_of[std::size_t(slot)] = expert;
            layer.point_slot(expert, slot);
            tier_->set(index, expert, ExpertTier::State::Held);
            ++stats_.admitted;
        }
        if (!items.empty()) { files_->copy(layer.banks.rank, items, layer.banks.stream); }
        if (layer.dirty) { upload(layer, layer.banks.stream); }
        CUDA_CHECK(ninfer::wait_for_stream(layer.banks.stream));
        tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
    }
}

std::vector<std::vector<std::uint64_t>> ExpertCache::totals() const {
    std::lock_guard lock(mutex_);
    std::vector<std::vector<std::uint64_t>> out;
    out.reserve(layers_.size());
    for (const Layer& layer : layers_) { out.push_back(layer.total); }
    return out;
}

const void* ExpertCache::cached(std::size_t index, int k, std::int32_t expert) const {
    std::lock_guard lock(mutex_);
    const Layer& layer = layers_.at(index);
    const auto e       = static_cast<std::size_t>(expert);
    return layer.slot_of.at(e) >= 0 && !layer.pending[e] ? layer.current[k][e] : nullptr;
}

ExpertCacheStats ExpertCache::stats() const noexcept {
    std::lock_guard lock(mutex_);
    return stats_;
}

void ExpertCache::hand_over(std::size_t index) {
    std::lock_guard lock(mutex_);
    layers_.at(index).handed_over = true;
}

void ExpertCache::counts(std::size_t index, std::span<const std::int32_t> experts,
                         std::span<float> out) const {
    std::lock_guard lock(mutex_);
    for (const std::int32_t e : experts) { out[std::size_t(e)] = tier_->weight(index, e); }
}

bool ExpertCache::admit(std::size_t index, std::int32_t expert,
                        std::span<const unsigned char> in_use, Admitted& out) {
    std::lock_guard lock(mutex_);
    Layer& layer = layers_.at(index);
    if (!layer.handed_over || layer.live() == 0 || expert < 0 ||
        std::size_t(expert) >= layer.experts() || layer.slot_of[std::size_t(expert)] >= 0 ||
        in_use.size() < layer.experts()) {
        return false;
    }
    std::int32_t slot = -1;
    out               = Admitted{};
    if (!layer.free_slots.empty()) {
        slot = layer.free_slots.back();
        layer.free_slots.pop_back();
        tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
    } else {
        const auto victim = tier_->admission_victim(index, expert, in_use);
        if (victim.expert < 0) { return false; }
        slot = layer.slot_of[std::size_t(victim.expert)];
        if (slot < 0 || layer.pending[std::size_t(victim.expert)]) { return false; }
        out.victim                                = victim.expert;
        layer.slot_of[std::size_t(victim.expert)] = -1;
        for (int k = 0; k < 3; ++k) { out.victim_entry[k] = layer.device_bank(k)[std::size_t(victim.expert)]; }
        const bool owed = layer.dirty;
        layer.point_device(victim.expert);
        layer.dirty = owed; // the caller patches the entry
        tier_->set(index, victim.expert, ExpertTier::State::Out);
    }
    tier_->admitted(std::uint32_t(index), 1);
    place(layer, index, expert, slot, out);
    return true;
}

bool ExpertCache::admit_free(std::size_t index, std::int32_t expert, Admitted& out) {
    std::lock_guard lock(mutex_);
    Layer& layer = layers_.at(index);
    if (!layer.handed_over || layer.free_slots.empty() || expert < 0 ||
        std::size_t(expert) >= layer.experts() || layer.slot_of[std::size_t(expert)] >= 0) {
        return false;
    }
    out                      = Admitted{};
    const std::int32_t slot = layer.free_slots.back();
    layer.free_slots.pop_back();
    tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
    place(layer, index, expert, slot, out);
    return true;
}

void ExpertCache::place(Layer& layer, std::size_t index, std::int32_t expert, std::int32_t slot,
                        Admitted& out) {
    // The caller copies the expert and counts its bytes.
    for (int k = 0; k < 3; ++k) { out.slot[k] = layer.slot_base(slot) + layer.offset(k); }
    // The caller patches the device tables itself; the mirror only keeps them for later uploads.
    const bool owed = layer.dirty;
    layer.point_slot(expert, slot);
    layer.dirty                        = owed;
    layer.slot_of[std::size_t(expert)] = slot;
    layer.expert_of[std::size_t(slot)] = expert;
    layer.fresh[std::size_t(expert)]   = 1;
    tier_->set(index, expert, ExpertTier::State::Held);
    ++stats_.admitted;
}

std::array<void*, 3> ExpertCache::tables(std::size_t index) const {
    const Layer& layer = layers_.at(index);
    return {layer.banks.gate.table, layer.banks.up.table, layer.banks.down.table};
}

ExpertCache::Ranges ExpertCache::storage(std::size_t index) const {
    std::lock_guard lock(mutex_);
    const Layer& layer = layers_.at(index);
    const auto range   = [](const DeviceBuffer& buffer) {
        const auto begin = reinterpret_cast<std::uintptr_t>(buffer.p);
        return std::pair<std::uintptr_t, std::uintptr_t>{begin, begin + buffer.bytes};
    };
    const auto block = [&](const Layer::Block& lent) {
        const auto begin = reinterpret_cast<std::uintptr_t>(lent.base);
        return std::pair<std::uintptr_t, std::uintptr_t>{begin, begin + std::uint64_t(lent.count) * layer.slot_bytes};
    };
    // An elastic cache's addresses, backed or not, hold nothing else.
    const auto elastic = reinterpret_cast<std::uintptr_t>(layer.extra_base);
    return {range(layer.storage),
            {elastic, elastic + std::uint64_t(layer.extra_slots) * layer.slot_bytes},
            block(layer.lent[0]),
            block(layer.lent[1]),
            block(layer.lent[2]),
            block(layer.lent[3]),
            layer.fixed_gates()};
}

std::vector<std::uint64_t> ExpertCache::grow(std::span<const std::uint64_t> bytes_by_rank) {
    std::lock_guard lock(mutex_);
    if (!loans_.empty() || elastic()) {
        throw std::logic_error("expert cache: grow before lending buffers, or an elastic cache");
    }
    std::vector<std::uint64_t> added(bytes_by_rank.size(), 0);
    // As at construction: the profile's ranking from where construction stopped, the MTP block
    // its even share, else the same number of slots for every growing layer of a rank.
    std::map<std::size_t, std::vector<std::size_t>> on_rank;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        const Layer& layer = layers_[index];
        if (layer.extra.p == nullptr && layer.slots < layer.movable()) {
            on_rank[layer.banks.rank].push_back(index);
        }
    }
    for (const auto& [rank, members] : on_rank) {
        if (rank >= bytes_by_rank.size()) { continue; }
        std::vector<std::uint64_t> slot_bytes;
        std::vector<std::size_t> experts;
        std::vector<std::uint32_t> have;
        std::vector<const std::vector<std::uint64_t>*> ranked;
        std::size_t mtp = members.size();
        for (std::size_t i = 0; i < members.size(); ++i) {
            const std::size_t index = members[i];
            slot_bytes.push_back(layers_[index].slot_bytes);
            experts.push_back(layers_[index].movable());
            have.push_back(layers_[index].slots);
            ranked.push_back(profile_.empty() ? nullptr : &profile_[index]);
            if (index == mtp_) { mtp = i; }
        }
        const auto more = share_slots(bytes_by_rank[rank], slot_bytes, experts, have, ranked, mtp);
        for (std::size_t i = 0; i < members.size(); ++i) {
            if (more[i] == 0) { continue; }
            const std::size_t index = members[i];
            Layer& layer            = layers_[index];
            RankBinding bind(device_, rank);
            layer.extra = DeviceBuffer(std::size_t(more[i]) * layer.slot_bytes);
            layer.extra.fill(0);
            layer.extra_base  = static_cast<std::byte*>(layer.extra.p);
            layer.base_slots  = layer.slots;
            layer.extra_slots = layer.extra_live = more[i];
            for (std::uint32_t s = 0; s < more[i]; ++s) {
                layer.free_slots.insert(layer.free_slots.begin(), std::int32_t(layer.slots + s));
            }
            layer.slots += more[i];
            layer.expert_of.resize(layer.slots, -1);
            stats_.slots += more[i];
            added[rank] += std::uint64_t(more[i]) * layer.slot_bytes;
            tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
        }
    }
    return added;
}

std::vector<std::uint64_t> ExpertCache::lend(std::span<const Loan> loans) {
    std::lock_guard lock(mutex_);
    if (!loans_.empty()) { throw std::logic_error("expert cache: buffers are lent once"); }
    std::vector<std::uint64_t> added(device_.size(), 0);
    std::map<std::size_t, std::vector<std::size_t>> on_rank;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        on_rank[layers_[index].banks.rank].push_back(index);
    }
    std::map<std::size_t, std::size_t> lent_by_rank;
    for (const Loan& loan : loans) {
        if (loan.rank >= device_.size() || loan.base == nullptr || loan.bytes == 0) {
            throw std::invalid_argument("expert cache: a lent buffer needs a rank and bytes");
        }
        const std::size_t k = lent_by_rank[loan.rank]++;
        if (k >= std::tuple_size_v<decltype(Layer::lent)>) {
            throw std::invalid_argument("expert cache: at most four lent buffers a rank");
        }
        const auto it = on_rank.find(loan.rank);
        if (it == on_rank.end()) { continue; }
        // As grow shares: the same number of slots for every layer that is not full.
        std::vector<std::size_t> members;
        std::vector<std::uint64_t> slot_bytes;
        std::vector<std::size_t> experts;
        std::vector<std::uint32_t> have;
        for (const auto index : it->second) {
            const Layer& layer = layers_[index];
            if (layer.live() >= layer.movable()) { continue; }
            members.push_back(index);
            slot_bytes.push_back(layer.slot_bytes);
            experts.push_back(layer.movable());
            have.push_back(layer.live());
        }
        const auto more = share_slots(loan.bytes, slot_bytes, experts, have,
                                      std::vector<const std::vector<std::uint64_t>*>(members.size(), nullptr),
                                      members.size());
        RankBinding bind(device_, loan.rank);
        CUDA_CHECK(ninfer::fill_and_wait(loan.base, 0, loan.bytes));
        auto* at = static_cast<std::byte*>(loan.base);
        for (std::size_t i = 0; i < members.size(); ++i) {
            if (more[i] == 0) { continue; }
            const std::size_t index = members[i];
            Layer& layer            = layers_[index];
            if (layer.lent_end() == layer.lent_first) { layer.lent_first = layer.slots; }
            layer.lent[k] = {at, more[i]};
            at += std::size_t(more[i]) * layer.slot_bytes;
            // Taken after the cache's own free slots, which survive the next prompt.
            for (std::uint32_t s = 0; s < more[i]; ++s) {
                layer.free_slots.insert(layer.free_slots.begin(), std::int32_t(layer.slots + s));
            }
            layer.slots += more[i];
            layer.expert_of.resize(layer.slots, -1);
            stats_.slots += more[i];
            added[loan.rank] += std::uint64_t(more[i]) * layer.slot_bytes;
            tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
        }
    }
    loans_.assign(loans.begin(), loans.end());
    for (const auto& [rank, count] : lent_by_rank) { holding_[rank] = 1; }
    return added;
}

void ExpertCache::vacate(std::size_t index, std::uint32_t first, std::uint32_t end,
                         std::uint32_t limit) {
    Layer& layer     = layers_[index];
    const auto score = [&](std::int32_t expert) { return tier_->score(index, expert); };
    std::vector<std::int32_t> leaving;
    for (auto slot = first; slot < end; ++slot) {
        if (layer.expert_of[slot] >= 0) { leaving.push_back(layer.expert_of[slot]); }
        layer.expert_of[slot] = -1;
    }
    std::stable_sort(leaving.begin(), leaving.end(),
                     [&](std::int32_t a, std::int32_t b) { return score(a) > score(b); });
    // The slots a leaving expert may take: the free ones, then the coldest held.
    std::vector<std::int32_t> rest, own_free, colder;
    for (const auto slot : layer.free_slots) {
        if (std::uint32_t(slot) < limit) {
            own_free.push_back(slot);
        } else if (std::uint32_t(slot) < first || std::uint32_t(slot) >= end) {
            rest.push_back(slot);
        }
    }
    for (std::uint32_t slot = 0; slot < limit; ++slot) {
        const auto expert = layer.expert_of[slot];
        if (expert >= 0 && !layer.pending[std::size_t(expert)]) {
            colder.push_back(std::int32_t(slot));
        }
    }
    std::stable_sort(colder.begin(), colder.end(), [&](std::int32_t a, std::int32_t b) {
        return score(layer.expert_of[std::size_t(a)]) < score(layer.expert_of[std::size_t(b)]);
    });
    std::size_t next = 0;
    for (const auto expert : leaving) {
        const auto from = layer.slot_of[std::size_t(expert)];
        std::int32_t to = -1;
        if (!own_free.empty()) {
            to = own_free.back();
            own_free.pop_back();
        } else if (next < colder.size() &&
                   score(layer.expert_of[std::size_t(colder[next])]) < score(expert)) {
            to                                 = colder[next++];
            const auto victim                  = layer.expert_of[std::size_t(to)];
            layer.slot_of[std::size_t(victim)] = -1;
            layer.point_device(victim);
            tier_->set(index, victim, ExpertTier::State::Out);
        }
        if (to < 0) {
            layer.slot_of[std::size_t(expert)] = -1;
            layer.point_device(expert);
            tier_->set(index, expert, ExpertTier::State::Out);
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(layer.slot_base(to), layer.slot_base(from), layer.slot_bytes,
                                   cudaMemcpyDeviceToDevice, layer.banks.stream));
        layer.slot_of[std::size_t(expert)] = to;
        layer.expert_of[std::size_t(to)]   = expert;
        layer.point_slot(expert, to);
    }
    layer.free_slots = std::move(rest);
    layer.free_slots.insert(layer.free_slots.end(), own_free.begin(), own_free.end());
    if (layer.dirty) { upload(layer, layer.banks.stream); }
    tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
}

void ExpertCache::refill(std::size_t index, std::uint32_t first, std::uint32_t end) {
    Layer& layer           = layers_[index];
    const std::size_t rank = layer.banks.rank;
    const auto score       = [&](std::int32_t expert) { return tier_->score(index, expert); };
    std::vector<std::int32_t> missing;
    for (std::int32_t expert = 0; expert < std::int32_t(layer.experts()); ++expert) {
        if (layer.slot_of[std::size_t(expert)] < 0 &&
            tier_->count(index, expert) >= tier_->options().min_count) {
            missing.push_back(expert);
        }
    }
    const std::size_t take = std::min<std::size_t>(end - first, missing.size());
    std::partial_sort(missing.begin(), missing.begin() + std::ptrdiff_t(take), missing.end(),
                      [&](std::int32_t a, std::int32_t b) { return score(a) > score(b); });
    cudaEvent_t done = nullptr;
    std::vector<ExpertFiles::Item> items;
    std::vector<Copy> located;
    auto slot = first;
    for (std::size_t i = 0; i < take; ++i, ++slot) {
        const std::int32_t expert          = missing[i];
        layer.expert_of[slot]              = expert;
        layer.slot_of[std::size_t(expert)] = std::int32_t(slot);
        layer.pending[std::size_t(expert)] = 1;
        tier_->set(index, expert, ExpertTier::State::Pending);
        for (int k = 0; k < 3; ++k) {
            stats_.copied_bytes += std::uint64_t(layer.bank(k).bytes_of(std::size_t(expert)));
        }
        ++stats_.admitted;
        if (!copy_in(layer, expert, std::int32_t(slot), side_[rank], items)) {
            located.push_back({index, expert, std::int32_t(slot), nullptr, nullptr});
            continue;
        }
        if (done == nullptr) { done = take_event(rank); }
        copies_.push_back({index, expert, std::int32_t(slot), done, nullptr});
    }
    if (done != nullptr) { CUDA_CHECK(cudaEventRecord(done, side_[rank])); }
    if (!located.empty()) {
        const cudaEvent_t read = take_event(rank);
        const auto loading     = load(rank, std::move(items), read);
        for (Copy& copy : located) {
            copy.done = read;
            copy.load = loading;
            copies_.push_back(copy);
        }
    }
    for (; slot < end; ++slot) {
        layer.free_slots.insert(layer.free_slots.begin(), std::int32_t(slot));
    }
    tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
}

void ExpertCache::make_elastic() {
    std::lock_guard lock(mutex_);
    if (!loans_.empty() || elastic()) {
        throw std::logic_error("expert cache: made elastic once, before lending buffers");
    }
    elastic_.resize(device_.size());
    for (std::size_t rank = 0; rank < device_.size(); ++rank) {
        std::vector<std::size_t> members;
        for (std::size_t index = 0; index < layers_.size(); ++index) {
            const Layer& layer = layers_[index];
            if (layer.banks.rank != rank) { continue; }
            if (layer.extra_base != nullptr) {
                throw std::logic_error("expert cache: make_elastic after grow");
            }
            if (layer.slots < layer.movable()) { members.push_back(index); }
        }
        if (members.empty()) { continue; }
        RankBinding bind(device_, rank);
        const int device          = device_.rank(rank).device;
        const std::uint64_t g     = vmm::granularity(device);
        std::uint64_t region_size = 0;
        if (g == 0) {
            throw std::invalid_argument("expert cache: the device lacks virtual memory");
        }
        for (const auto index : members) {
            Layer& layer      = layers_[index];
            layer.extra_slots = std::uint32_t(layer.movable()) - layer.slots;
            layer.extra_at    = region_size;
            region_size += (std::uint64_t(layer.extra_slots) * layer.slot_bytes + g - 1) / g * g;
            layer.slots += layer.extra_slots;
            layer.expert_of.resize(layer.slots, -1);
        }
        Elastic& own = elastic_[rank];
        own.region   = GrowableRegion(region_size, {.device = device});
        for (const auto index : members) {
            layers_[index].extra_base =
                static_cast<std::byte*>(own.region.data()) + layers_[index].extra_at;
        }
        // The text layers' order: the profile's pairs past each layer's own slots, most routed
        // first, then a slot a layer in turn; the MTP block takes its even share between them.
        std::vector<std::uint32_t> left(layers_.size(), 0);
        for (const auto index : members) { left[index] = layers_[index].extra_slots; }
        std::vector<std::uint32_t> text;
        std::size_t texts = 0;
        for (const auto index : members) { texts += index != mtp_; }
        if (!profile_.empty()) {
            std::vector<std::tuple<std::uint64_t, std::uint32_t>> pairs;
            for (const auto index : members) {
                if (index == mtp_) { continue; }
                std::vector<std::uint64_t> counts = profile_[index];
                std::sort(counts.begin(), counts.end(), std::greater<>());
                for (std::size_t j = layers_[index].base_slots; j < counts.size() && counts[j] > 0;
                     ++j) {
                    pairs.emplace_back(counts[j], std::uint32_t(index));
                }
            }
            std::stable_sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
                return std::get<0>(a) > std::get<0>(b);
            });
            for (const auto& [count, index] : pairs) {
                if (left[index] == 0) { continue; }
                --left[index];
                text.push_back(index);
            }
        }
        for (bool placed = true; placed;) {
            placed = false;
            for (const auto index : members) {
                if (index == mtp_ || left[index] == 0) { continue; }
                --left[index];
                text.push_back(std::uint32_t(index));
                placed = true;
            }
        }
        std::uint32_t block =
            mtp_ < layers_.size() && layers_[mtp_].banks.rank == rank ? left[mtp_] : 0;
        for (std::size_t i = 0; i < text.size(); ++i) {
            own.order.push_back(text[i]);
            if (block != 0 && (i + 1) % std::max<std::size_t>(texts, 1) == 0) {
                own.order.push_back(std::uint32_t(mtp_));
                --block;
            }
        }
        own.order.insert(own.order.end(), block, std::uint32_t(mtp_));
    }
}

std::uint64_t ExpertCache::base_bytes(std::size_t rank) const {
    std::uint64_t bytes = 0;
    for (const Layer& layer : layers_) {
        if (layer.banks.rank == rank) { bytes += layer.storage.bytes; }
    }
    return bytes;
}

std::uint64_t ExpertCache::elastic_bytes(std::size_t rank) const {
    std::lock_guard lock(mutex_);
    return rank < elastic_.size() ? elastic_[rank].region.mapped_bytes() : 0;
}

std::uint64_t ExpertCache::expand(std::size_t rank, std::uint64_t bytes, bool refilled) {
    std::lock_guard lock(mutex_);
    if (rank >= elastic_.size() || !elastic_[rank].region) { return 0; }
    Elastic& own          = elastic_[rank];
    const std::uint64_t g = own.region.granule();
    const auto granules   = [&](const Layer& layer, std::uint32_t live) {
        return (std::uint64_t(live) * layer.slot_bytes + g - 1) / g;
    };
    RankBinding bind(device_, rank);
    const std::uint64_t before = own.region.mapped_bytes();
    std::vector<std::uint32_t> more;
    for (std::uint64_t budget = bytes;; budget /= 2) {
        more.assign(layers_.size(), 0);
        std::size_t at     = own.taken;
        std::uint64_t left = budget;
        for (; at < own.order.size(); ++at) {
            const Layer& layer       = layers_[own.order[at]];
            const std::uint32_t live = layer.extra_live + more[own.order[at]];
            const std::uint64_t need = (granules(layer, live + 1) - granules(layer, live)) * g;
            if (need > left) { break; }
            left -= need;
            ++more[own.order[at]];
        }
        if (at == own.taken) { return 0; }
        // Another process may have taken the memory since the caller read what is free.
        bool backed = true;
        for (std::size_t index = 0; index < layers_.size() && backed; ++index) {
            const Layer& layer = layers_[index];
            if (more[index] == 0) { continue; }
            backed =
                own.region.map(layer.extra_at + std::uint64_t(layer.extra_live) * layer.slot_bytes,
                               std::uint64_t(more[index]) * layer.slot_bytes);
        }
        if (backed) {
            own.taken = at;
            break;
        }
        for (std::size_t index = 0; index < layers_.size(); ++index) {
            const Layer& layer = layers_[index];
            if (more[index] == 0) { continue; }
            const std::uint64_t used = granules(layer, layer.extra_live) * g;
            own.region.unmap(layer.extra_at + used, granules(layer, layer.extra_slots) * g - used);
        }
    }
    // A slot's down matrix is followed by zeros.
    cudaStream_t compute = nullptr;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        const Layer& layer = layers_[index];
        if (more[index] == 0) { continue; }
        compute = layer.banks.stream;
        CUDA_CHECK(
            cudaMemsetAsync(layer.extra_base + std::uint64_t(layer.extra_live) * layer.slot_bytes,
                            0, std::uint64_t(more[index]) * layer.slot_bytes, compute));
    }
    CUDA_CHECK(cudaEventRecord(handover_[rank], compute));
    CUDA_CHECK(cudaStreamWaitEvent(side_[rank], handover_[rank], 0));
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        if (more[index] == 0) { continue; }
        const std::uint32_t first = layer.base_slots + layer.extra_live;
        layer.extra_live += more[index];
        stats_.slots += more[index];
        if (refilled) {
            refill(index, first, first + more[index]);
            continue;
        }
        for (auto slot = first; slot < first + more[index]; ++slot) {
            layer.free_slots.insert(layer.free_slots.begin(), std::int32_t(slot));
        }
        tier_->set_free(std::uint32_t(index), std::uint32_t(layer.free_slots.size()));
    }
    return own.region.mapped_bytes() - before;
}

std::uint64_t ExpertCache::shrink(std::size_t rank, std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    if (rank >= elastic_.size() || elastic_[rank].taken == 0 || bytes == 0) { return 0; }
    Elastic& own          = elastic_[rank];
    const std::uint64_t g = own.region.granule();
    const auto granules   = [&](const Layer& layer, std::uint32_t live) {
        return (std::uint64_t(live) * layer.slot_bytes + g - 1) / g;
    };
    std::vector<std::uint32_t> less(layers_.size(), 0);
    std::uint64_t freed = 0;
    while (own.taken > 0 && freed < bytes) {
        const auto index         = own.order[--own.taken];
        const Layer& layer       = layers_[index];
        const std::uint32_t live = layer.extra_live - less[index];
        freed += (granules(layer, live) - granules(layer, live - 1)) * g;
        ++less[index];
    }
    RankBinding bind(device_, rank);
    const std::uint64_t before = own.region.mapped_bytes();
    // A round's copies may be writing the slots, and the draft may be reading its block's.
    wait_side(rank);
    land(rank);
    cudaStream_t compute = nullptr;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        if (less[index] == 0) { continue; }
        compute                 = layer.banks.stream;
        const std::uint32_t end = layer.base_slots + layer.extra_live;
        vacate(index, end - less[index], end, end - less[index]);
        layer.extra_live -= less[index];
        stats_.slots -= less[index];
    }
    upload_landed(rank);
    CUDA_CHECK(ninfer::wait_for_stream(compute));
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        const Layer& layer = layers_[index];
        if (less[index] == 0) { continue; }
        const std::uint64_t used = granules(layer, layer.extra_live) * g;
        own.region.unmap(layer.extra_at + used, granules(layer, layer.extra_slots) * g - used);
    }
    return before - own.region.mapped_bytes();
}

void ExpertCache::reclaim(std::size_t rank, cudaStream_t transfer) {
    std::lock_guard lock(mutex_);
    if (rank >= holding_.size() || !holding_[rank]) { return; }
    RankBinding bind(device_, rank);
    // A round's copies may be writing lent slots: they land first.
    wait_side(rank);
    land(rank);
    cudaStream_t compute = nullptr;
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        if (layer.banks.rank != rank || layer.lent_end() == layer.lent_first) { continue; }
        compute = layer.banks.stream;
        vacate(index, layer.lent_first, layer.lent_end(), layer.base_slots + layer.extra_live);
    }
    upload_landed(rank);
    if (compute != nullptr) {
        CUDA_CHECK(cudaEventRecord(handover_[rank], compute));
        CUDA_CHECK(cudaStreamWaitEvent(transfer, handover_[rank], 0));
    }
    holding_[rank] = 0;
}

void ExpertCache::give_back(std::size_t rank, cudaStream_t transfer) {
    std::lock_guard lock(mutex_);
    if (rank >= holding_.size() || holding_[rank] || loans_.empty()) { return; }
    RankBinding bind(device_, rank);
    cudaStream_t compute = nullptr;
    for (const Layer& layer : layers_) {
        if (layer.banks.rank == rank) { compute = layer.banks.stream; }
    }
    if (compute != nullptr) {
        CUDA_CHECK(cudaEventRecord(handover_[rank], transfer));
        CUDA_CHECK(cudaStreamWaitEvent(compute, handover_[rank], 0));
        // A slot's down matrix is followed by zeros, which the wide calls' copies overwrote.
        for (const Loan& loan : loans_) {
            if (loan.rank == rank) { CUDA_CHECK(cudaMemsetAsync(loan.base, 0, loan.bytes, compute)); }
        }
        CUDA_CHECK(cudaEventRecord(handover_[rank], compute));
        CUDA_CHECK(cudaStreamWaitEvent(side_[rank], handover_[rank], 0));
    }
    // The returned slots take the most routed experts outside the cache at once, rather than over
    // the rounds of the decode that follows: their copies run on the side stream after the
    // zeroing, and a layer's experts serve once its copies have landed. The rest stay free.
    for (std::size_t index = 0; index < layers_.size(); ++index) {
        Layer& layer = layers_[index];
        if (layer.banks.rank != rank || layer.lent_end() == layer.lent_first) { continue; }
        refill(index, layer.lent_first, layer.lent_end());
    }
    holding_[rank] = 1;
}

} // namespace ninfer::models::qwen4_exp
