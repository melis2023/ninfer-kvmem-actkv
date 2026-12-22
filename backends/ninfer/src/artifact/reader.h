#pragma once

#include "artifact/framing.h"
#include "artifact/schema.h"
#include "core/weight_view.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace ninfer::artifact {

struct ReadSegment {
    std::size_t file_index           = 0;
    std::uint64_t file_offset        = 0;
    std::uint64_t destination_offset = 0;
    std::uint64_t bytes              = 0;
};

// What materialize() puts where an artifact's weights go: the files' bytes, or zeros in the same
// places, for a startup that only measures memory (EngineOptions::memory_plan). Resources, values
// the binder reads and NVFP4 divisors are the files' either way.
enum class WeightValues : std::uint8_t { Stored, Zero };

// Shares an immutable directory and owns its lazily opened files. Runtime views borrow
// materialized storage, never this Reader. Encodings are interpreted only for requested objects.
//
// Each overlay (parse_directory's DirectoryRole::Overlay) joins the base's directory in order: its
// components replace the base's components of the same names, with their bindings and uses, and
// its file follows the base's in the logical payload. The identity is then the base's and every
// overlay's together.
class Reader {
public:
    explicit Reader(const std::filesystem::path& path,
                    std::span<const std::filesystem::path> overlays = {},
                    WeightValues weights                            = WeightValues::Stored);
    ~Reader();
    Reader(Reader&&) noexcept;
    Reader& operator=(Reader&&) noexcept;
    Reader(const Reader&)            = delete;
    Reader& operator=(const Reader&) = delete;

    [[nodiscard]] const Directory& directory() const noexcept;
    [[nodiscard]] const ArtifactId& artifact_id() const noexcept;
    [[nodiscard]] std::uint64_t file_bytes() const noexcept;
    [[nodiscard]] WeightValues weights() const noexcept;
    [[nodiscard]] ObjectHandle find(std::string_view id) const;
    [[nodiscard]] const WeightGeometry& geometry(ObjectHandle handle) const;
    void validate_object(ObjectHandle handle) const;

    [[nodiscard]] std::vector<ReadSegment> segments(std::uint64_t offset,
                                                    std::uint64_t bytes) const;
    // Reuse storage across the many slices of an upload plan.
    [[nodiscard]] std::span<const ReadSegment> segments(std::uint64_t offset, std::uint64_t bytes,
                                                        std::vector<ReadSegment>& scratch) const;
    // Expose full pages to random row consumers. Ordinary ranges skip storage padding.
    [[nodiscard]] std::vector<ReadSegment> row_segments(std::uint64_t offset, std::uint64_t bytes,
                                                        std::uint32_t row_bytes,
                                                        std::uint32_t& page_bytes) const;
    void read_into(std::uint64_t offset, std::span<std::byte> destination) const;
    [[nodiscard]] std::vector<std::byte> read_range(std::uint64_t offset,
                                                    std::uint64_t bytes) const;
    [[nodiscard]] std::vector<std::byte> read_object(ObjectHandle handle) const;
    [[nodiscard]] std::size_t read_upload(std::size_t file_index, std::uint64_t file_offset,
                                          std::span<std::byte> destination) const;
    [[nodiscard]] std::size_t read_direct(std::size_t file_index, std::uint64_t file_offset,
                                          std::span<std::byte> destination) const;

private:
    const StorageExtent* extent(std::uint64_t offset) const;
    void physical_segments(std::uint64_t offset, std::uint64_t bytes, std::uint64_t destination,
                           std::vector<ReadSegment>& result) const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::artifact
