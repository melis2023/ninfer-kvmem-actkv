#include "models/hy4_flash/engram.h"

#include "artifact/formats.h"
#include "ninfer/ops/ngram_rows.h"

#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::models::hy4_flash {
namespace {

using artifact::ArtifactError;
using artifact::Json;

constexpr const char* kTableBinding = "engram/table";

QType parse_row_format(const std::string& format, std::uint64_t width,
                       const std::filesystem::path& artifact) {
    const QType type = artifact::parse_format(format);
    if (!ops::ngram_row_supported(type, width)) {
        throw ArtifactError(artifact.string() + ": the Hy4-Flash Engram table is stored as " +
                            format + "; the runtime decodes rows of " + std::to_string(width) +
                            " values in bf16 or GGUF blocks that fill them");
    }
    return type;
}

struct Descriptor {
    std::string format;
    QType qtype = QType::GGUF_Q4_0;
    std::string digest;
    std::uint64_t rows  = 0;
    std::uint32_t width = 0;
};

Descriptor descriptor(const artifact::Reader& reader, const std::filesystem::path& artifact,
                      const TextConfig& config) {
    const auto& directory = reader.directory();
    if (!directory.components.contains("engram")) {
        throw ArtifactError(artifact.string() + " lacks an `engram` component");
    }
    const Json& c = directory.component("engram").config;
    if (!c.contains("architectures") || !c.at("architectures").is_array() ||
        c.at("architectures").size() != 1 || c.at("architectures")[0] != "HYV4FlashEngramTable") {
        throw ArtifactError(artifact.string() + ": `engram` is not a Hy4-Flash Engram table");
    }
    const auto& hash = config.engram;
    const std::uint64_t rows  = artifact::require_u64(c.at("rows"), "rows");
    const std::uint64_t width = artifact::require_u64(c.at("row_width"), "row_width");
    if (rows != hash.total_rows || width != hash.head_dim) {
        throw ArtifactError(artifact.string() + ": Engram table geometry differs from model");
    }
    Descriptor out;
    out.rows   = rows;
    out.width  = static_cast<std::uint32_t>(width);
    out.format = artifact::require_id(c.at("format"), "format");
    out.qtype  = parse_row_format(out.format, width, artifact);
    out.digest = c.at("table_sha256").get<std::string>();
    if (out.digest.size() != 64 ||
        out.digest.find_first_not_of("0123456789abcdef") != std::string::npos) {
        throw ArtifactError(artifact.string() + ": invalid table_sha256");
    }
    return out;
}

qwen4_exp::NgramTableLayout stored_rows(const artifact::Reader& reader,
                                        const std::filesystem::path& artifact,
                                        const Descriptor& d) {
    const auto& directory = reader.directory();
    const auto found      = directory.bindings.find(kTableBinding);
    if (found == directory.bindings.end() || found->second.parts.size() != 1) {
        throw ArtifactError(artifact.string() + ": Engram table must be one stored object");
    }
    const auto& part   = found->second.parts.front();
    const auto& tensor = directory.tensor(part.object);
    if (tensor.format != d.format) {
        throw ArtifactError(artifact.string() + ": Engram table format mismatch");
    }
    const std::uint32_t row_bytes   = ops::ngram_row_bytes(d.qtype, d.width);
    const std::uint64_t table_bytes = d.rows * row_bytes;
    if (tensor.shape != artifact::Shape{d.rows, d.width} || part.begin != 0 ||
        tensor.bytes != table_bytes) {
        throw ArtifactError(artifact.string() + ": Engram table byte geometry mismatch");
    }
    qwen4_exp::NgramTableLayout out;
    out.row_bytes = row_bytes;
    out.rows      = d.rows;
    (void)reader.geometry(part.object);
    for (const auto& segment :
         reader.row_segments(tensor.offset, table_bytes, out.row_bytes, out.page_bytes)) {
        const auto& record = directory.files.at(segment.file_index);
        const std::filesystem::path file =
            segment.file_index == 0 ? artifact : artifact.parent_path() / record.path.value();
        out.segments.push_back({file, segment.file_offset, segment.bytes});
    }
    return out;
}

} // namespace

bool is_engram_table_artifact(const artifact::Reader& reader) {
    const auto& d = reader.directory();
    return !d.components.contains("text") && d.components.contains("engram") &&
           d.bindings.contains(kTableBinding) &&
           d.component("engram").config.value("model_type", "") == "hy4_flash_engram";
}

EngramTableSource engram_table_source(const artifact::Reader& reader,
                                      const std::filesystem::path& artifact,
                                      const TextConfig& config,
                                      const std::filesystem::path& table, bool /*read_hot_profile*/) {
    const Descriptor model = descriptor(reader, artifact, config);
    if (table.empty()) {
        if (!reader.directory().bindings.contains(kTableBinding)) {
            throw ArtifactError(artifact.string() +
                                ": Hy4-Flash Engram table is stored separately; pass "
                                "--ngram-table PATH or --no-ngram-table");
        }
        return {.layout      = stored_rows(reader, artifact, model),
                .row_format  = model.qtype,
                .hot_profile = std::nullopt};
    }
    const artifact::Reader other(table);
    if (!other.directory().bindings.contains(kTableBinding)) {
        throw ArtifactError(table.string() + " stores no Engram table");
    }
    const Descriptor theirs = descriptor(other, table, config);
    if (theirs.digest != model.digest || theirs.format != model.format) {
        throw ArtifactError(table.string() + " holds a different Hy4-Flash Engram table");
    }
    return {.layout      = stored_rows(other, table, theirs),
            .row_format  = theirs.qtype,
            .hot_profile = std::nullopt};
}

std::vector<std::int32_t> engram_token_map(const artifact::Reader& reader,
                                           const TextConfig& config) {
    const auto& resources = reader.directory().component("text").resources;
    const auto found      = resources.find("engram_token_map");
    if (found == resources.end()) {
        throw ArtifactError("Hy4-Flash artifact lacks engram_token_map resource");
    }
    const auto bytes = reader.read_object(found->second);
    if (bytes.size() != std::size_t(config.vocab_size) * sizeof(std::int32_t)) {
        throw ArtifactError("Hy4-Flash engram_token_map size mismatch");
    }
    std::vector<std::int32_t> out(config.vocab_size);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

EngramHasher::EngramHasher(const EngramHash& hash, std::vector<std::int32_t> token_map)
    : hash_(hash), token_map_(std::move(token_map)) {}

std::int32_t EngramHasher::compressed(std::int32_t token) const noexcept {
    if (token < 0 || std::size_t(token) >= token_map_.size()) { return kDead; }
    return token_map_[std::size_t(token)];
}

void EngramHasher::History::push(std::int32_t compressed_id, std::uint32_t keep) noexcept {
    if (keep == 0) { return; }
    if (count < keep) {
        ids[count++] = compressed_id;
    } else {
        for (std::uint32_t i = 1; i < keep; ++i) { ids[i - 1] = ids[i]; }
        ids[keep - 1] = compressed_id;
    }
}

void EngramHasher::rows(History& history, std::span<const std::int32_t> tokens, std::uint64_t* out,
                        std::uint8_t* valid, bool advance) const {
    History local = history;
    const std::uint32_t n_gram = hash_.ngram_size;
    const std::uint32_t keep   = n_gram - 1;
    const std::uint32_t n_head = hash_.heads;
    const std::uint32_t n_cols = hash_.columns();
    const std::size_t n_e      = hash_.layers.size();
    const std::uint64_t pad    = static_cast<std::uint64_t>(hash_.pad_id);

    std::uint64_t toks[8] = {};
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        const std::int32_t c0 = compressed(tokens[t]);
        const bool dead       = c0 == kDead;
        if (valid != nullptr) { valid[t] = dead ? 0U : 1U; }
        toks[0] = dead ? pad : static_cast<std::uint64_t>(c0);
        for (std::uint32_t s = 1; s < n_gram; ++s) {
            const std::int32_t cs =
                s <= local.count ? local.ids[local.count - s] : kDead;
            toks[s] = cs == kDead ? pad : static_cast<std::uint64_t>(cs);
        }
        std::uint64_t* dst = out + t * n_e * n_cols;
        for (std::size_t e = 0; e < n_e; ++e) {
            const auto& mult   = hash_.multipliers[e];
            const auto& primes = hash_.primes[e];
            const auto& offs   = hash_.offsets[e];
            std::uint64_t rolling = toks[0] * mult[0];
            for (std::uint32_t o = 1; o < n_gram; ++o) {
                rolling ^= toks[o] * mult[o];
                for (std::uint32_t h = 0; h < n_head; ++h) {
                    const std::uint32_t col = (o - 1) * n_head + h;
                    dst[e * n_cols + col]   = (rolling % primes[col]) + offs[col];
                }
            }
        }
        local.push(c0, keep);
    }
    if (advance) { history = local; }
}

} // namespace ninfer::models::hy4_flash
