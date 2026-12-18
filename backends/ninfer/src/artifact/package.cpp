#include "artifact/package.h"

#include "artifact/framing.h"
#include "core/weight_view.h"

#include <algorithm>
#include <array>
#include <set>

namespace ninfer::artifact {
namespace {
using Bytes = std::string_view;

void require(bool ok, const char* message) {
    if (!ok) { throw ArtifactError(message); }
}

std::uint32_t u32(Bytes s, std::size_t at) {
    require(at <= s.size() && s.size() - at >= 4, "short v4 field");
    return read_u32_le(reinterpret_cast<const std::byte*>(s.data() + at));
}

std::uint64_t u64(Bytes s, std::size_t at) {
    require(at <= s.size() && s.size() - at >= 8, "short v4 field");
    return read_u64_le(reinterpret_cast<const std::byte*>(s.data() + at));
}

std::uint32_t checksum(Bytes bytes) {
    static constexpr auto table = [] {
        std::array<std::uint32_t, 256> out{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            auto v = i;
            for (int j = 0; j < 8; ++j) { v = (v >> 1) ^ ((v & 1) ? 0xedb88320U : 0U); }
            out[i] = v;
        }
        return out;
    }();
    std::uint32_t crc = 0xffffffffU;
    for (char c : bytes) { crc = table[(crc ^ static_cast<unsigned char>(c)) & 255] ^ (crc >> 8); }
    return ~crc;
}

struct Sections {
    std::array<Bytes, 14> data{};

    explicit Sections(Bytes raw) {
        const auto count = u32(raw, 0);
        require(raw.size() >= 16 && count <= (raw.size() - 16) / 24 && !u32(raw, 4) &&
                    !u32(raw, 12) && checksum(raw.substr(16)) == u32(raw, 8),
                "invalid v4 directory or checksum");
        std::size_t at = 16 + 24ULL * count;
        std::set<std::uint32_t> seen;
        for (std::size_t i = 16; i < 16 + 24ULL * count; i += 24) {
            const auto tag  = u32(raw, i);
            const auto size = u64(raw, i + 16);
            require(seen.insert(tag).second &&
                        u32(raw, i + 4) == (tag >= 1 && tag <= 11 ? 1U : 0U) &&
                        u64(raw, i + 8) == at && size <= raw.size() - at,
                    "invalid or unsupported required v4 section");
            if (tag < data.size()) { data[tag] = raw.substr(at, size); }
            at += size;
        }
        for (unsigned i = 1; i <= 11; ++i) { require(seen.contains(i), "missing v4 section"); }
        require(at == raw.size() && data[1].starts_with('\0'), "invalid v4 directory size");
        constexpr std::size_t widths[] = {1, 1, 12, 48, 8, 12, 20, 20, 12, 1, 32};
        for (unsigned i = 2; i <= 10; ++i) {
            require(data[i].size() % widths[i] == 0, "partial v4 record");
        }
        require(!seen.contains(12) || !data[12].empty(), "empty expert profile");
        require(!seen.contains(13) || (!data[13].empty() && data[13].size() % 8 == 0),
                "invalid hot profile reference");
    }

    std::string text(std::size_t offset) const {
        const auto s = data[1];
        require(offset && offset < s.size() && !s[offset - 1], "invalid v4 string reference");
        const auto end = s.find('\0', offset);
        require(end != Bytes::npos && end > offset, "invalid v4 string");
        return std::string(s.substr(offset, end - offset));
    }

    Binding binding(const Directory& out, Bytes record) const {
        const std::uint64_t first = u32(record, 4), count = u32(record, 8);
        const auto n = std::max<std::uint64_t>(1, count);
        require(first + n <= data[6].size() / 20, "invalid v4 part range");
        Binding result;
        result.whole_object = !count;
        for (auto i = first; i < first + n; ++i) {
            const auto part = data[6].substr(i * 20, 20);
            const ObjectHandle object{u32(part, 0)};
            const auto size  = weight_element_count(out.tensor(object).shape);
            const auto begin = u64(part, 4);
            auto end         = u64(part, 12);
            if (!count) {
                require(!begin && !end, "invalid whole binding");
                end = size;
            }
            require(begin < end && end <= size, "invalid v4 binding range");
            result.parts.push_back({object, begin, end});
            result.elements = checked_add(result.elements, end - begin, "binding size");
        }
        return result;
    }
};

void read_storage(Directory& out, Bytes bytes) {
    if (bytes.empty()) { return; }
    std::uint64_t logical = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    for (; !bytes.empty(); bytes.remove_prefix(32)) {
        StorageExtent x{u64(bytes, 0), u64(bytes, 8), u64(bytes, 16), u32(bytes, 24),
                        u32(bytes, 28)};
        require(x.logical == logical && x.bytes, "invalid logical extent");
        logical   = checked_add(logical, x.bytes, "extent end");
        auto size = x.bytes;
        if (x.block || x.stride) {
            require(x.block && x.block <= x.stride && !(x.stride & (x.stride - 1)) &&
                        !(x.physical % x.stride),
                    "invalid page geometry");
            size = checked_mul(1 + (size - 1) / x.block, x.stride, "stored pages");
        }
        ranges.emplace_back(x.physical, checked_add(x.physical, size, "physical end"));
        out.extents.push_back(x);
    }
    std::sort(ranges.begin(), ranges.end());
    std::uint64_t end = 0;
    for (auto [start, stop] : ranges) {
        require(start >= end, "overlapping physical extents");
        end = stop;
    }
    const auto& last = out.objects.back();
    require(end == out.payload_bytes && logical == object_offset(last) + object_bytes(last),
            "incomplete extent map");
}
} // namespace

Directory parse_package(std::string_view bytes, std::string_view name, DirectoryRole role) {
    const Sections sections(bytes);
    const auto& d   = sections.data;
    const auto text = [&](auto p) { return sections.text(p); };
    auto root       = parse_json(d[9], "v4 configuration");
    require_members(root, {"components"}, {"metadata", "provenance"}, "v4 configuration");
    auto& files = root["files"] = Json::array();
    for (auto f = d[2]; !f.empty(); f.remove_prefix(12)) {
        auto path = u32(f, 0);
        files.push_back(
            {{"path", path ? Json(text(path)) : Json(nullptr)}, {"payload_bytes", u64(f, 4)}});
    }
    auto& objects = root["objects"] = Json::array();
    for (auto obj = d[3]; !obj.empty(); obj.remove_prefix(48)) {
        const auto layout       = u32(obj, 8);
        const std::size_t first = u32(obj, 12), rank = u32(obj, 16);
        const auto divisors = u64(obj, 40);
        require(!u32(obj, 20) && rank <= 16 && first + rank <= d[4].size() / 8 && divisors,
                "invalid v4 object");
        Json item{{"id", text(u32(obj, 0))}, {"offset", u64(obj, 24)}, {"bytes", u64(obj, 32)}};
        if (layout) {
            item["kind"]     = "tensor";
            item["format"]   = text(u32(obj, 4));
            item["layout"]   = text(layout);
            item["divisors"] = divisors;
            auto& shape = item["shape"] = Json::array();
            for (auto i = first; i < first + rank; ++i) { shape.push_back(u64(d[4], i * 8)); }
        } else {
            require(!rank && divisors == 1, "invalid v4 resource");
            item["kind"]     = "resource";
            item["encoding"] = text(u32(obj, 4));
        }
        objects.push_back(std::move(item));
    }
    for (auto r = d[13]; !r.empty(); r.remove_prefix(8)) {
        const auto component = text(u32(r, 0));
        const auto ref       = u32(r, 4);
        require(ref < objects.size() && objects[ref]["kind"] == "resource" &&
                    root["components"].contains(component),
                "invalid hot profile object");
        auto& table = root["components"][component];
        require(table.is_object() &&
                    (!table.contains("resources") || (table["resources"].is_object() &&
                                                      !table["resources"].contains("hot_profile"))),
                "invalid hot profile resources");
        table["resources"]["hot_profile"] = objects[ref]["id"];
    }
    root["bindings"] = Json::object();
    root["uses"]     = Json::array();
    auto out         = parse_directory(root, name, role);
    require(d[11].size() == 64 + out.objects.size() * 32, "invalid digest table");
    for (auto b = d[5]; !b.empty(); b.remove_prefix(12)) {
        require(out.bindings.emplace(text(u32(b, 0)), sections.binding(out, b)).second,
                "duplicate parameter");
    }
    for (auto u = d[7]; !u.empty(); u.remove_prefix(20)) {
        Use use;
        use.parameter     = text(u32(u, 0));
        use.input         = text(u32(u, 4));
        const auto policy = u32(u, 8);
        require(out.bindings.contains(use.parameter) && policy <= 3, "invalid v4 use");
        if (policy) { use.activation_policy = static_cast<ActivationPolicy>(policy - 1); }
        const std::size_t first = u32(u, 12), count = u32(u, 16);
        require(first + count <= d[8].size() / 12, "invalid auxiliary range");
        for (auto i = first; i < first + count; ++i) {
            auto b = d[8].substr(i * 12, 12);
            require(use.auxiliaries.emplace(text(u32(b, 0)), sections.binding(out, b)).second,
                    "duplicate auxiliary");
        }
        const auto key = std::pair{use.parameter, use.input};
        require(out.uses.emplace(key, std::move(use)).second, "duplicate use");
    }
    read_storage(out, d[10]);
    if (auto profile = d[12]; !profile.empty()) {
        const auto layers = u32(profile, 0);
        profile.remove_prefix(4);
        for (unsigned i = 0; i < layers; ++i) {
            const auto n = u32(profile, 0);
            profile.remove_prefix(4);
            require(n && n <= profile.size() / 8, "invalid expert count width");
            auto& counts = out.expert_counts.emplace_back();
            for (unsigned j = 0; j < n; ++j) { counts.push_back(u64(profile, j * 8ULL)); }
            profile.remove_prefix(n * 8ULL);
        }
        require(layers && profile.empty(), "invalid expert profile");
    }
    return out;
}
} // namespace ninfer::artifact
