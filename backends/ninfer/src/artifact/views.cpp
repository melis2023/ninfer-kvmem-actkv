#include "artifact/views.h"

namespace ninfer::artifact {

WeightView bind_view(const ParameterReference& reference,
                     const MaterializedArtifact& materialized) {
    if (reference.residency == Residency::Values) {
        throw ArtifactError(reference.name + ": owning values do not have parent backing");
    }
    WeightView out;
    out.shape             = reference.shape;
    // An object the pinned block does not hold stays in the artifact's files: no backing.
    if (reference.residency == Residency::PinnedOrFiles) {
        for (const auto& part : reference.binding.parts) {
            if (!materialized.pinned(part.object)) { return out; }
        }
    }
    std::uint64_t covered = 0;
    for (const auto& part : reference.binding.parts) {
        const auto& parent = reference.residency == Residency::Device
                                 ? (reference.device_replica
                                        ? materialized.device_replica(part.object,
                                                                      *reference.device_replica)
                                        : materialized.device_parent(part.object))
                             : reference.residency == Residency::Pinned ||
                                       reference.residency == Residency::PinnedOrFiles
                                 ? materialized.pinned_parent(part.object)
                             : reference.residency == Residency::Mapped
                                 ? materialized.mapped_parent(part.object)
                                 : materialized.host_parent(part.object);
        if (part.begin >= part.end || part.end > parent.geometry.elements) {
            throw ArtifactError(reference.name + ": invalid materialized region");
        }
        covered = checked_add(covered, part.end - part.begin, reference.name);
        out.parts.push_back({&parent, part.begin, part.end});
    }
    if (covered != weight_element_count(out.shape)) {
        throw ArtifactError(reference.name + ": materialized coverage differs from logical shape");
    }
    return out;
}

} // namespace ninfer::artifact
