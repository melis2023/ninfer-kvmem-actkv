#include "artifact/reader.h"

#include "artifact/file_io.h"
#include "artifact/formats.h"
#include "artifact/layouts.h"
#include "artifact/package.h"

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::artifact {

namespace {

struct EntryFile {
    std::unique_ptr<InputFile> file;
    std::shared_ptr<const Directory> directory;
    std::byte version{};
    ArtifactId id{};
    std::uint64_t payload_start = 0;
};

// Family probes open separate Readers. Share the parse only when all parser inputs
// match. File handles, header IDs and length checks always belong to the current open.
struct ParsedDirectory {
    std::byte version;
    DirectoryRole role;
    std::string name;
    std::string text;
    std::once_flag once;
    std::shared_ptr<const Directory> directory;

    ParsedDirectory(std::byte version, DirectoryRole role, std::string name, std::string text)
        : version(version), role(role), name(std::move(name)), text(std::move(text)) {}
};

std::shared_ptr<ParsedDirectory> directory_entry(std::byte version, DirectoryRole role,
                                                 std::string name, std::string text) {
    static std::mutex mutex;
    static std::array<std::shared_ptr<ParsedDirectory>, 4> entries;
    static std::size_t next = 0;

    // Release the evicted JSON and directory after unlocking. An outstanding parse
    // keeps its own reference, and open Readers retain only the parsed directory.
    std::shared_ptr<ParsedDirectory> retired;
    const std::lock_guard lock(mutex);
    for (const auto& entry : entries) {
        if (entry && entry->version == version && entry->role == role && entry->name == name &&
            entry->text == text) {
            return entry;
        }
    }
    auto entry = std::make_shared<ParsedDirectory>(version, role, std::move(name), std::move(text));
    retired    = std::exchange(entries[next], entry);
    next       = (next + 1) % entries.size();
    return entry;
}

std::shared_ptr<const Directory> parsed_directory(std::byte version, DirectoryRole role,
                                                  std::string name, std::string text) {
    const auto entry = directory_entry(version, role, std::move(name), std::move(text));
    // Concurrent opens of this entry wait for its parse. Other entries can parse in parallel.
    std::call_once(entry->once, [&] {
        entry->directory = std::make_shared<const Directory>(
            version == std::byte{4} ? parse_package(entry->text, entry->name, entry->role)
                                    : parse_directory(parse_json(entry->text, "artifact directory"),
                                                      entry->name, entry->role));
    });
    return entry->directory;
}

EntryFile open_entry(const std::filesystem::path& path, DirectoryRole role) {
    EntryFile out;
    out.file = std::make_unique<InputFile>(path);
    std::array<std::byte, kHeaderBytes> header{};
    out.file->read_exact(0, header);
    out.version = header[7];
    if (!std::equal(kEntryMagic.begin(), kEntryMagic.end() - 1, header.begin()) ||
        (out.version != std::byte{3} && out.version != std::byte{4})) {
        if (std::equal(kEntryMagic.begin(), kEntryMagic.end() - 1, header.begin()) &&
            header[kEntryMagic.size() - 1] == std::byte{2}) {
            throw ArtifactError(
                path.string() +
                ": NInfer v2 artifact is not supported. Upgrade to v3 with: "
                "python3 tools/upgrade_ninfer_v2_to_v3.py INPUT.ninfer OUTPUT.ninfer");
        }
        throw ArtifactError(path.string() + ": expected NInfer v3 or v4 entry magic");
    }
    const auto directory_bytes = read_u64_le(header.data() + 8);
    if (!directory_bytes || directory_bytes > out.file->bytes() - kHeaderBytes ||
        directory_bytes > std::numeric_limits<std::size_t>::max()) {
        throw ArtifactError(path.string() + ": invalid directory length");
    }
    std::copy_n(header.begin() + 16, out.id.size(), out.id.begin());
    std::string text(static_cast<std::size_t>(directory_bytes), '\0');
    out.file->read_exact(kHeaderBytes, std::as_writable_bytes(std::span(text.data(), text.size())));
    out.directory = parsed_directory(out.version, role, path.filename().string(), std::move(text));
    out.payload_start = align_up(checked_add(kHeaderBytes, directory_bytes, "metadata end"),
                                 kPayloadAlignment, "entry payload start");
    const auto expected =
        checked_add(out.payload_start, out.directory->files[0].payload_bytes, "entry length");
    if (expected != out.file->bytes()) {
        throw ArtifactError(path.string() + ": entry length differs from directory");
    }
    return out;
}

// The identity of a base artifact with overlays: two FNV-1a words over the base's id and every
// overlay's, in order. Caches keyed by artifact identity keep a base's state apart from the same
// base's with an overlay.
ArtifactId combined_id(const ArtifactId& base, std::span<const ArtifactId> overlays) {
    std::uint64_t low  = 0xcbf29ce484222325ULL;
    std::uint64_t high = 0x6c62272e07bb0142ULL;
    const auto mix     = [&](const ArtifactId& id) {
        for (const std::byte byte : id) {
            low  = (low ^ std::to_integer<std::uint64_t>(byte)) * 0x100000001b3ULL;
            high = (high ^ std::to_integer<std::uint64_t>(byte) ^ (low >> 56)) * 0x100000001b3ULL;
        }
    };
    mix(base);
    for (const ArtifactId& id : overlays) { mix(id); }
    ArtifactId out{};
    for (unsigned i = 0; i < 8; ++i) {
        out[i]     = std::byte((low >> (8 * i)) & 0xff);
        out[8 + i] = std::byte((high >> (8 * i)) & 0xff);
    }
    return out;
}

void shift_handles(Binding& binding, std::size_t first) {
    for (Part& part : binding.parts) { part.object.index += first; }
}

// Joins `overlay` (the file at `path`, the `ordinal`th overlay) to `base`: see Reader.
void merge_overlay(Directory& base, Directory overlay, const std::filesystem::path& path,
                   std::size_t ordinal) {
    const std::string file = path.filename().string();
    const auto owned       = [&](std::string_view parameter) {
        return std::any_of(
            overlay.components.begin(), overlay.components.end(),
            [&](const auto& component) { return parameter.starts_with(component.first + "/"); });
    };
    for (const auto& [name, component] : overlay.components) {
        if (!base.components.contains(*component.target)) {
            throw ArtifactError(file + ": " + name + " targets " + *component.target +
                                ", which the base artifact lacks");
        }
        if (base.components.erase(name) != 0) {
            const std::string prefix = name + "/";
            std::erase_if(base.bindings,
                          [&](const auto& entry) { return entry.first.starts_with(prefix); });
            std::erase_if(base.uses,
                          [&](const auto& entry) { return entry.first.first.starts_with(prefix); });
        }
    }
    const std::size_t first      = base.objects.size();
    const std::uint64_t logical  = align_up(base.payload_bytes, kPayloadAlignment, "overlay start");
    const std::string namespace_ = "overlay" + std::to_string(ordinal) + ":";
    for (Object& object : overlay.objects) {
        std::visit(
            [&](auto& value) {
                value.id     = namespace_ + value.id;
                value.offset = checked_add(value.offset, logical, "overlay object offset");
            },
            object);
        base.object_index.emplace(object_id(object), ObjectHandle{base.objects.size()});
        base.objects.push_back(std::move(object));
    }
    for (auto& [name, binding] : overlay.bindings) {
        if (!owned(name)) {
            throw ArtifactError(file + ": " + name + " lies outside the overlay's components");
        }
        shift_handles(binding, first);
        base.bindings.emplace(name, std::move(binding));
    }
    for (auto& [key, use] : overlay.uses) {
        if (!owned(key.first)) {
            throw ArtifactError(file + ": the use of " + key.first +
                                " lies outside the overlay's components");
        }
        for (auto& [role, binding] : use.auxiliaries) { shift_handles(binding, first); }
        base.uses.emplace(key, std::move(use));
    }
    for (auto& [name, component] : overlay.components) {
        for (auto& [role, handle] : component.resources) { handle.index += first; }
        base.components.emplace(name, std::move(component));
    }
    // When either side is mapped, describe both. Logical gaps and trailing
    // page padding cannot then be read as if they were weights.
    if (base.extents.empty() && !overlay.extents.empty()) {
        for (const auto& file : base.files) {
            base.extents.push_back(
                {file.logical_begin, file.logical_begin, file.payload_bytes, 0, 0});
        }
    }
    if (!base.extents.empty() && overlay.extents.empty()) {
        base.extents.push_back({logical, logical, overlay.payload_bytes, 0, 0});
    }
    for (auto extent : overlay.extents) {
        extent.logical  = checked_add(extent.logical, logical, "overlay extent");
        extent.physical = checked_add(extent.physical, logical, "overlay storage");
        base.extents.push_back(extent);
    }
    base.files.push_back(FileRecord{.path          = std::filesystem::absolute(path).string(),
                                    .payload_bytes = overlay.files[0].payload_bytes,
                                    .logical_begin = logical});
    base.payload_bytes =
        checked_add(logical, overlay.files[0].payload_bytes, "total payload bytes");
}

} // namespace

struct Reader::Impl {
    std::filesystem::path entry;
    std::shared_ptr<const Directory> directory; // shared with other Readers of the same bytes
    // The artifact's identity: the entry's own, or with overlays their combination.
    ArtifactId id{};
    // The entry's id, which its continuation parts repeat in their headers.
    ArtifactId entry_id{};
    std::byte version{};
    // Where each file's payload begins in that file.
    std::vector<std::uint64_t> payload_starts;
    std::uint64_t file_bytes = 0;
    WeightValues weights     = WeightValues::Stored;
    // Continuation files open on first use, which may come from several reading threads at once.
    mutable std::mutex files_mutex;
    mutable std::vector<std::unique_ptr<InputFile>> files;
    mutable std::vector<std::optional<WeightGeometry>> geometries;

    Impl(const std::filesystem::path& path, std::span<const std::filesystem::path> overlays,
         WeightValues values)
        : entry(path), weights(values) {
        EntryFile base = open_entry(entry, DirectoryRole::Artifact);
        directory      = std::move(base.directory);
        entry_id       = base.id;
        version        = base.version;
        file_bytes     = checked_add(base.payload_start, directory->payload_bytes, "file bytes");
        file_bytes     = checked_add(
            file_bytes,
            checked_mul(directory->files.size() - 1, kPayloadAlignment, "continuation headers"),
            "file bytes");
        files.resize(directory->files.size());
        files[0] = std::move(base.file);
        payload_starts.assign(directory->files.size(), kPayloadAlignment);
        payload_starts[0] = base.payload_start;
        std::vector<ArtifactId> overlay_ids;
        // Overlays merge into a copy of this Reader's own, never into the shared directory.
        std::shared_ptr<Directory> merged;
        if (!overlays.empty()) { merged = std::make_shared<Directory>(*directory); }
        for (std::size_t i = 0; i < overlays.size(); ++i) {
            EntryFile layer = open_entry(overlays[i], DirectoryRole::Overlay);
            file_bytes      = checked_add(file_bytes, layer.file->bytes(), "file bytes");
            merge_overlay(*merged, Directory(*layer.directory), overlays[i], i);
            files.push_back(std::move(layer.file));
            payload_starts.push_back(layer.payload_start);
            overlay_ids.push_back(layer.id);
        }
        if (merged) { directory = std::move(merged); }
        id = overlays.empty() ? entry_id : combined_id(entry_id, overlay_ids);
        geometries.resize(directory->objects.size());
    }

    InputFile& file(std::size_t index) const {
        if (index >= files.size()) { throw ArtifactError("invalid continuation index"); }
        const std::lock_guard lock(files_mutex);
        if (!files[index]) {
            const auto& record = directory->files[index];
            auto input         = std::make_unique<InputFile>(entry.parent_path() / *record.path);
            std::array<std::byte, kHeaderBytes> header{};
            input->read_exact(0, header);
            if (!std::equal(kPartMagic.begin(), kPartMagic.end() - 1, header.begin()) ||
                header[7] != version || read_u64_le(header.data() + 8) != index ||
                !std::equal(entry_id.begin(), entry_id.end(), header.begin() + 16)) {
                throw ArtifactError(*record.path +
                                    ": continuation header does not belong to this entry");
            }
            if (input->bytes() !=
                checked_add(kPayloadAlignment, record.payload_bytes, "part length")) {
                throw ArtifactError(*record.path + ": continuation length differs from directory");
            }
            files[index] = std::move(input);
        }
        return *files[index];
    }
};

Reader::Reader(const std::filesystem::path& path, std::span<const std::filesystem::path> overlays,
               WeightValues weights)
    : impl_(std::make_unique<Impl>(path, overlays, weights)) {}

Reader::~Reader()                            = default;
Reader::Reader(Reader&&) noexcept            = default;
Reader& Reader::operator=(Reader&&) noexcept = default;

const Directory& Reader::directory() const noexcept { return *impl_->directory; }

const ArtifactId& Reader::artifact_id() const noexcept { return impl_->id; }

std::uint64_t Reader::file_bytes() const noexcept { return impl_->file_bytes; }

WeightValues Reader::weights() const noexcept { return impl_->weights; }

ObjectHandle Reader::find(std::string_view id) const {
    const auto found = directory().object_index.find(id);
    if (found == directory().object_index.end()) {
        throw ArtifactError("missing object " + std::string(id));
    }
    return found->second;
}

const WeightGeometry& Reader::geometry(ObjectHandle handle) const {
    const auto& tensor = directory().tensor(handle);
    auto& result       = impl_->geometries[handle.index];
    if (!result) { result = describe_tensor(tensor); }
    return *result;
}

void Reader::validate_object(ObjectHandle handle) const {
    const auto& object = directory().object(handle);
    if (std::holds_alternative<TensorObject>(object)) {
        (void)geometry(handle);
    } else if (std::get<ResourceObject>(object).encoding != kRawBytesEncoding) {
        throw ArtifactError(object_id(object) + ": unsupported resource encoding");
    }
}

void Reader::physical_segments(std::uint64_t offset, std::uint64_t bytes, std::uint64_t destination,
                               std::vector<ReadSegment>& result) const {
    const auto& data = directory();
    const auto found     = std::upper_bound(data.files.begin(), data.files.end(), offset,
                                            [](std::uint64_t position, const FileRecord& file) {
                                            return position < file.logical_begin;
                                        });
    std::size_t index    = static_cast<std::size_t>(found - data.files.begin() - 1);
    std::uint64_t copied = 0;
    while (copied < bytes) {
        const auto& file = data.files[index];
        if (offset + copied < file.logical_begin) { throw ArtifactError("unmapped file gap"); }
        const auto local = offset + copied - file.logical_begin;
        if (local >= file.payload_bytes) { throw ArtifactError("unmapped file gap"); }
        const auto count = std::min(bytes - copied, file.payload_bytes - local);
        const auto start = impl_->payload_starts[index];
        result.push_back(
            {index, checked_add(start, local, "file offset"), destination + copied, count});
        copied += count;
        ++index;
    }
}

const StorageExtent* Reader::extent(std::uint64_t offset) const {
    const auto& map = directory().extents;
    const auto next =
        std::upper_bound(map.begin(), map.end(), offset,
                         [](auto at, const StorageExtent& x) { return at < x.logical; });
    if (next == map.begin()) { return nullptr; }
    const auto& x = *std::prev(next);
    return offset - x.logical < x.bytes ? &x : nullptr;
}

std::vector<ReadSegment> Reader::row_segments(std::uint64_t offset, std::uint64_t bytes,
                                              std::uint32_t row, std::uint32_t& page) const {
    page          = 0;
    const auto* x = extent(offset);
    if (!x || !x->block) { return segments(offset, bytes); }
    if (x->logical != offset || x->bytes != bytes || !row || x->stride / row * row != x->block) {
        throw ArtifactError("invalid paged table geometry");
    }
    page = x->stride;
    std::vector<ReadSegment> result;
    physical_segments(x->physical, (1 + (bytes - 1) / x->block) * page, 0, result);
    return result;
}

std::vector<ReadSegment> Reader::segments(std::uint64_t offset, std::uint64_t bytes) const {
    std::vector<ReadSegment> result;
    (void)segments(offset, bytes, result);
    return result;
}

std::span<const ReadSegment> Reader::segments(std::uint64_t offset, std::uint64_t bytes,
                                              std::vector<ReadSegment>& result) const {
    result.clear();
    const auto& data = directory();
    if (offset > data.payload_bytes || bytes > data.payload_bytes - offset) {
        throw ArtifactError("read range exceeds logical payload");
    }
    if (!bytes) { return result; }
    if (data.extents.empty()) {
        physical_segments(offset, bytes, 0, result);
        return result;
    }
    std::uint64_t copied = 0;
    while (copied < bytes) {
        const auto pos = offset + copied;
        const auto* x  = extent(pos);
        if (!x) { throw ArtifactError("read outside logical extents"); }
        auto local = pos - x->logical;
        auto count = std::min(bytes - copied, x->bytes - local);
        if (x->block) {
            count = std::min<std::uint64_t>(count, x->block - local % x->block);
            local = local / x->block * x->stride + local % x->block;
        }
        physical_segments(x->physical + local, count, copied, result);
        copied += count;
    }
    return result;
}

void Reader::read_into(std::uint64_t offset, std::span<std::byte> destination) const {
    for (const auto& segment : segments(offset, destination.size())) {
        impl_->file(segment.file_index)
            .read_exact(segment.file_offset,
                        destination.subspan(static_cast<std::size_t>(segment.destination_offset),
                                            static_cast<std::size_t>(segment.bytes)));
    }
}

std::vector<std::byte> Reader::read_range(std::uint64_t offset, std::uint64_t bytes) const {
    if (bytes > std::numeric_limits<std::size_t>::max()) {
        throw ArtifactError("Host read size exceeds size_t");
    }
    const auto limit = directory().payload_bytes;
    if (offset > limit || bytes > limit - offset) {
        throw ArtifactError("read range exceeds logical payload");
    }
    std::vector<std::byte> result(static_cast<std::size_t>(bytes));
    read_into(offset, result);
    return result;
}

std::vector<std::byte> Reader::read_object(ObjectHandle handle) const {
    validate_object(handle);
    const auto& object = directory().object(handle);
    return read_range(object_offset(object), object_bytes(object));
}

std::size_t Reader::read_upload(std::size_t file_index, std::uint64_t file_offset,
                                std::span<std::byte> destination) const {
    return impl_->file(file_index).read_upload(file_offset, destination);
}

std::size_t Reader::read_direct(std::size_t file_index, std::uint64_t file_offset,
                                std::span<std::byte> destination) const {
    return impl_->file(file_index).read_direct(file_offset, destination);
}

} // namespace ninfer::artifact
