#include "artifact/reader.h"

#include "artifact/file_io.h"
#include "artifact/formats.h"
#include "artifact/layouts.h"

#include <algorithm>
#include <array>
#include <limits>
#include <mutex>
#include <string>
#include <variant>
#include <vector>

namespace ninfer::artifact {

namespace {

struct EntryFile {
    std::unique_ptr<InputFile> file;
    Directory directory;
    ArtifactId id{};
    std::uint64_t payload_start = 0;
};

EntryFile open_entry(const std::filesystem::path& path, DirectoryRole role) {
    EntryFile out;
    out.file = std::make_unique<InputFile>(path);
    std::array<std::byte, kHeaderBytes> header{};
    out.file->read_exact(0, header);
    if (!std::equal(kEntryMagic.begin(), kEntryMagic.end(), header.begin())) {
        if (std::equal(kEntryMagic.begin(), kEntryMagic.end() - 1, header.begin()) &&
            header[kEntryMagic.size() - 1] == std::byte{2}) {
            throw ArtifactError(
                path.string() +
                ": NInfer v2 artifact is not supported. Upgrade to v3 with: "
                "python3 tools/upgrade_ninfer_v2_to_v3.py INPUT.ninfer OUTPUT.ninfer");
        }
        throw ArtifactError(path.string() + ": expected NInfer v3 entry magic");
    }
    const auto json_bytes = read_u64_le(header.data() + 8);
    if (!json_bytes || json_bytes > out.file->bytes() - kHeaderBytes ||
        json_bytes > std::numeric_limits<std::size_t>::max()) {
        throw ArtifactError(path.string() + ": invalid directory length");
    }
    std::copy_n(header.begin() + 16, out.id.size(), out.id.begin());
    std::string text(static_cast<std::size_t>(json_bytes), '\0');
    out.file->read_exact(kHeaderBytes, std::as_writable_bytes(std::span(text.data(), text.size())));
    out.directory =
        parse_directory(parse_json(text, "artifact directory"), path.filename().string(), role);
    out.payload_start = align_up(checked_add(kHeaderBytes, json_bytes, "metadata end"),
                                 kPayloadAlignment, "entry payload start");
    const auto expected =
        checked_add(out.payload_start, out.directory.files[0].payload_bytes, "entry length");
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
    base.files.push_back(FileRecord{.path          = std::filesystem::absolute(path).string(),
                                    .payload_bytes = overlay.files[0].payload_bytes,
                                    .logical_begin = logical});
    base.payload_bytes =
        checked_add(logical, overlay.files[0].payload_bytes, "total payload bytes");
}

} // namespace

struct Reader::Impl {
    std::filesystem::path entry;
    Directory directory;
    // The artifact's identity: the entry's own, or with overlays their combination.
    ArtifactId id{};
    // The entry's id, which its continuation parts repeat in their headers.
    ArtifactId entry_id{};
    // Where each file's payload begins in that file.
    std::vector<std::uint64_t> payload_starts;
    std::uint64_t file_bytes = 0;
    // Continuation files open on first use, which may come from several reading threads at once.
    mutable std::mutex files_mutex;
    mutable std::vector<std::unique_ptr<InputFile>> files;
    mutable std::vector<std::optional<WeightGeometry>> geometries;

    Impl(const std::filesystem::path& path, std::span<const std::filesystem::path> overlays)
        : entry(path) {
        EntryFile base = open_entry(entry, DirectoryRole::Artifact);
        directory      = std::move(base.directory);
        entry_id       = base.id;
        file_bytes     = checked_add(base.payload_start, directory.payload_bytes, "file bytes");
        file_bytes     = checked_add(
            file_bytes,
            checked_mul(directory.files.size() - 1, kPayloadAlignment, "continuation headers"),
            "file bytes");
        files.resize(directory.files.size());
        files[0] = std::move(base.file);
        payload_starts.assign(directory.files.size(), kPayloadAlignment);
        payload_starts[0] = base.payload_start;
        std::vector<ArtifactId> overlay_ids;
        for (std::size_t i = 0; i < overlays.size(); ++i) {
            EntryFile layer = open_entry(overlays[i], DirectoryRole::Overlay);
            file_bytes      = checked_add(file_bytes, layer.file->bytes(), "file bytes");
            merge_overlay(directory, std::move(layer.directory), overlays[i], i);
            files.push_back(std::move(layer.file));
            payload_starts.push_back(layer.payload_start);
            overlay_ids.push_back(layer.id);
        }
        id = overlays.empty() ? entry_id : combined_id(entry_id, overlay_ids);
        geometries.resize(directory.objects.size());
    }

    InputFile& file(std::size_t index) const {
        if (index >= files.size()) { throw ArtifactError("invalid continuation index"); }
        const std::lock_guard lock(files_mutex);
        if (!files[index]) {
            const auto& record = directory.files[index];
            auto input         = std::make_unique<InputFile>(entry.parent_path() / *record.path);
            std::array<std::byte, kHeaderBytes> header{};
            input->read_exact(0, header);
            if (!std::equal(kPartMagic.begin(), kPartMagic.end(), header.begin()) ||
                read_u64_le(header.data() + 8) != index ||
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

Reader::Reader(const std::filesystem::path& path, std::span<const std::filesystem::path> overlays)
    : impl_(std::make_unique<Impl>(path, overlays)) {}

Reader::~Reader()                            = default;
Reader::Reader(Reader&&) noexcept            = default;
Reader& Reader::operator=(Reader&&) noexcept = default;

const Directory& Reader::directory() const noexcept { return impl_->directory; }

const ArtifactId& Reader::artifact_id() const noexcept { return impl_->id; }

std::uint64_t Reader::file_bytes() const noexcept { return impl_->file_bytes; }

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

std::vector<ReadSegment> Reader::segments(std::uint64_t offset, std::uint64_t bytes) const {
    const auto& data = directory();
    if (offset > data.payload_bytes || bytes > data.payload_bytes - offset) {
        throw ArtifactError("read range exceeds logical payload");
    }
    std::vector<ReadSegment> result;
    if (!bytes) { return result; }
    const auto found     = std::upper_bound(data.files.begin(), data.files.end(), offset,
                                            [](std::uint64_t position, const FileRecord& file) {
                                            return position < file.logical_begin;
                                        });
    std::size_t index    = static_cast<std::size_t>(found - data.files.begin() - 1);
    std::uint64_t copied = 0;
    while (copied < bytes) {
        const auto& file = data.files[index];
        const auto local = offset + copied - file.logical_begin;
        const auto count = std::min(bytes - copied, file.payload_bytes - local);
        const auto start = impl_->payload_starts[index];
        result.push_back({index, checked_add(start, local, "file offset"), copied, count});
        copied += count;
        ++index;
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
    (void)segments(offset, bytes);
    std::vector<std::byte> result(static_cast<std::size_t>(bytes));
    read_into(offset, result);
    return result;
}

std::vector<std::byte> Reader::read_object(ObjectHandle handle) const {
    validate_object(handle);
    const auto& object = directory().object(handle);
    return read_range(object_offset(object), object_bytes(object));
}

std::size_t Reader::read_direct(std::size_t file_index, std::uint64_t file_offset,
                                std::span<std::byte> destination) const {
    return impl_->file(file_index).read_direct(file_offset, destination);
}

} // namespace ninfer::artifact
