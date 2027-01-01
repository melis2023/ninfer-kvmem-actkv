#pragma once

// --expert-map over this family's expert caches: one core/expert_map.h file per device with routed
// experts. Cache lookups (Cached, Missed) are counted where each cache counts its own statistics
// (ExpertCache::observe, ExpertStream, HybridExperts); CPU-computed token pairs (Cpu) are counted
// separately where they run (ExpertMisses, HybridExperts), so that the files' sums match /stats
// `hits`, `routes` (Cached + Missed), and `cpu_routes` (Cpu). A lookup is a token's use of an
// expert, or over disk / row-scaled FP8 experts (ExpertStream) a call's need of one.

#include "core/expert_map.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::qwen4_exp {

class ExpertMaps {
public:
    struct Layer {
        std::size_t rank    = 0;
        std::size_t experts = 0;
    };

    // `layers` as the cache numbers them. A device's file holds its own layers in their order.
    ExpertMaps(const std::filesystem::path& file, std::span<const Layer> layers) {
        std::vector<Layer> sizes; // by rank: its layers (as `rank`) and its widest layer's experts
        for (const Layer& layer : layers) {
            if (layer.rank >= sizes.size()) { sizes.resize(layer.rank + 1); }
            Layer& size  = sizes[layer.rank];
            size.experts = std::max(size.experts, layer.experts);
            places_.push_back({layer.rank, size.rank++});
        }
        for (std::size_t r = 0; r < sizes.size(); ++r) {
            files_.push_back(sizes[r].rank == 0 ? nullptr
                                                : ExpertMap::create(file, r, sizes[r].rank,
                                                                    sizes[r].experts));
        }
    }

    // Safe from concurrent writers (cache/stream lookups and ExpertMisses CPU workers).
    void add(std::size_t layer, std::size_t expert, ExpertMap::Served by,
             std::uint32_t routes) noexcept {
        if (ExpertMap* const file = file_of(layer); file != nullptr && routes != 0) {
            file->add(places_[layer].index, expert, by, routes);
        }
    }

    void end_call(std::size_t layer) noexcept {
        if (ExpertMap* const file = file_of(layer)) { file->end_call(); }
    }

    // Once the warm-up is done, while no call runs.
    void reset() noexcept {
        for (const auto& file : files_) {
            if (file) { file->reset(); }
        }
    }

private:
    struct Place {
        std::size_t rank = 0, index = 0;
    };

    [[nodiscard]] ExpertMap* file_of(std::size_t layer) const noexcept {
        return files_[places_[layer].rank].get();
    }

    std::vector<Place> places_;
    std::vector<std::unique_ptr<ExpertMap>> files_; // null: no layer, or no file could be made
};

} // namespace ninfer::models::qwen4_exp
