#include "core/qtype.h"
#include "models/qwen3_5/load/bindings.h"
#include "models/qwen3_5/expert_sources.h"

#include <algorithm>
#include <array>
#include <optional>

namespace ninfer::models::qwen3_5::loading {
namespace {

using Planes = std::array<ExpertPieces, 4>;

void append(ExpertPieces& spans, const artifact::PinnedPiece& span) {
    if (!spans.empty() && spans.back().object == span.object &&
        spans.back().begin + spans.back().bytes == span.begin) {
        spans.back().bytes += span.bytes;
    } else {
        spans.push_back(span);
    }
}

ExpertProjectionLayout layout(const artifact::Reader& reader,
                                std::span<const PendingWeight> pending,
                                std::span<const WeightId> parameters, std::uint32_t rows,
                                std::uint32_t columns, std::uint32_t divisor_rows) {
    const auto& first = pending[parameters.front().index].reference.binding.parts.front();
    const auto format = reader.geometry(first.object).format;
    return expert_projection_layout(format, rows, columns,
                                      format == QType::NVFP4 ? divisor_rows : 0);
}

Planes planes(const artifact::Reader& reader, std::span<const PendingWeight> pending,
               std::span<const WeightId> parameters, const ExpertProjectionLayout& slot) {
    Planes out;
    std::uint64_t row = 0;
    for (const auto id : parameters) {
        const auto& parameter = pending[id.index];
        for (const auto& use : parameter.uses) {
            if (use.hadamard_signs || use.input_columns) {
                throw artifact::ArtifactError(parameter.reference.name +
                                              ": native streamed experts require unrotated rows");
            }
        }
        for (const auto& part : parameter.reference.binding.parts) {
            const auto& g = reader.geometry(part.object);
            reader.validate_object(part.object);
            if (g.shape.size() != 2 || g.padded_columns != slot.columns ||
                part.begin % slot.columns || part.end % slot.columns) {
                throw artifact::ArtifactError(parameter.reference.name +
                                              ": native streamed expert needs complete rows");
            }
            const ExpertParentLayout parent{g.format, g.layout, g.shape[0], g.shape[1],
                                             g.high_offset, g.scale_offset, g.divisor_offset,
                                             g.divisor_count};
            const auto count = (part.end - part.begin) / slot.columns;
            const auto ranges = expert_projection_ranges(parent, part.begin / slot.columns,
                                                           count, slot, row);
            for (const auto& range : ranges) {
                unsigned plane = range.destination >= slot.divisors ? 3
                               : range.destination >= slot.scales ? 2
                               : slot.high_bytes && range.destination >= slot.high ? 1 : 0;
                append(out[plane], {part.object, range.source, range.bytes});
            }
            row += count;
        }
    }
    if (row != slot.rows) { throw artifact::ArtifactError("native expert rows are incomplete"); }
    return out;
}

ExpertBlob blob(const artifact::Reader& reader, const artifact::MaterializedArtifact& backing,
                std::span<const artifact::PinnedPiece> spans) {
    if (spans.size() == 1) { return stored_expert_blob(reader, backing, spans.front()); }
    ExpertBlob out;
    for (const auto& span : spans) {
        ExpertBlob part = stored_expert_blob(reader, backing, span);
        if (part.pinned) {
            throw artifact::ArtifactError(
                "native host expert plane must be contiguous; disk residency accepts fragments");
        }
        out.bytes = expert_add(out.bytes, part.bytes);
        out.extents.insert(out.extents.end(), part.extents.begin(), part.extents.end());
    }
    return out;
}

void add_projection(ExpertDeliveryLayer& layer, std::vector<ExpertBlob>& expert,
                     const artifact::Reader& reader, const artifact::MaterializedArtifact& backing,
                     const Planes& source, bool first) {
    const auto code_blob = expert.size();
    for (unsigned plane = 0; plane < 4; ++plane) {
        if (source[plane].empty()) {
            if (first) { layer.aliases.push_back({code_blob, 0}); }
            continue;
        }
        if (first) { layer.aliases.push_back({expert.size(), 0}); }
        expert.push_back(blob(reader, backing, source[plane]));
    }
}

// The layers whose experts stay off the device, in the order of the delivery: the text layers, then
// the MTP block's.
std::vector<MoeWeights*> offloaded_layers(std::span<const PendingWeight> pending,
                                          ModelWeights& weights) {
    std::vector<MoeWeights*> out;
    const auto add = [&](auto& ffn) {
        MoeWeights& moe = std::get<MoeWeights>(ffn);
        if (pending[moe.experts.front().gate.index].reference.residency !=
            artifact::Residency::Device) {
            out.push_back(&moe);
        }
    };
    for (auto& block : weights.text.layers) { add(block.ffn); }
    if (weights.mtp) { add(weights.mtp->layer.ffn); }
    return out;
}

// A layer's two projections, [gate; up] and down, with each expert's planes of them.
struct LayerPlanes {
    ExpertProjectionLayout gate_up, down;
    std::vector<std::array<Planes, 2>> experts;
};

LayerPlanes layer_planes(const artifact::Reader& reader, std::span<const PendingWeight> pending,
                         const MoeWeights& moe) {
    LayerPlanes out;
    const std::array gu{moe.experts.front().gate, moe.experts.front().up};
    const std::array down{moe.experts.front().down};
    out.gate_up = layout(reader, pending, gu, 1024, 2048, 512);
    out.down    = layout(reader, pending, down, 2048, 512, 2048);
    for (const auto& expert : moe.experts) {
        const std::array gu_ids{expert.gate, expert.up};
        const std::array down_ids{expert.down};
        out.experts.push_back({planes(reader, pending, gu_ids, out.gate_up),
                               planes(reader, pending, down_ids, out.down)});
    }
    return out;
}

void add_layer(NativeExpertSources& out, MoeWeights& moe, const artifact::Reader& reader,
               std::span<const PendingWeight> pending,
               const artifact::MaterializedArtifact& backing) {
    const LayerPlanes source = layer_planes(reader, pending, moe);
    NativeExpertLayer layer;
    layer.rank    = pending[moe.router.index].rank;
    layer.gate_up = source.gate_up;
    layer.down    = source.down;
    for (const auto& expert : source.experts) {
        std::vector<ExpertBlob> payload;
        const bool first = layer.delivery.experts.empty();
        for (const Planes& projection : expert) {
            add_projection(layer.delivery, payload, reader, backing, projection, first);
        }
        layer.delivery.experts.push_back(std::move(payload));
    }
    moe.delivery_layer = out.layers.size();
    out.layers.push_back(std::move(layer));
}

} // namespace

std::vector<std::vector<ExpertPieces>> host_expert_pieces(const artifact::Reader& reader,
                                                          std::span<const PendingWeight> pending,
                                                          ModelWeights& weights) {
    std::vector<std::vector<ExpertPieces>> out;
    for (const MoeWeights* moe : offloaded_layers(pending, weights)) {
        auto& layer = out.emplace_back();
        for (const auto& expert : layer_planes(reader, pending, *moe).experts) {
            auto& pieces = layer.emplace_back();
            for (const Planes& projection : expert) {
                for (const auto& plane : projection) {
                    pieces.insert(pieces.end(), plane.begin(), plane.end());
                }
            }
        }
    }
    return out;
}

NativeExpertSources expert_sources(const artifact::Reader& reader,
                                    std::span<const PendingWeight> pending, ModelWeights& weights,
                                    const artifact::MaterializedArtifact& backing,
                                    const LoadOptions& options,
                                    const std::filesystem::path& artifact_path) {
    NativeExpertSources out;
    if (options.expert_residency == ExpertResidency::Device) { return out; }
    // Host experts the pinned block could not hold are read from the files too.
    if (options.expert_residency == ExpertResidency::Disk || backing.stats().files_bytes > 0) {
        if (artifact_path.empty()) {
            throw std::invalid_argument("disk expert residency requires the artifact entry path");
        }
        for (const auto& file : reader.directory().files) {
            out.files.push_back(file.path ? artifact_path.parent_path() / *file.path
                                           : artifact_path);
        }
    }
    for (MoeWeights* moe : offloaded_layers(pending, weights)) {
        add_layer(out, *moe, reader, pending, backing);
    }
    return out;
}

} // namespace ninfer::models::qwen3_5::loading
