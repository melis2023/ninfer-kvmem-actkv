#include "models/qwen4_exp/ngram_component.h"

#include "models/qwen4_exp/ngram_hash.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen4_exp {
namespace {

using artifact::ArtifactError;
using artifact::Json;

constexpr const char* kTableBinding = "ngram/table";

std::vector<std::uint64_t> u64_array(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_array()) { throw ArtifactError(std::string(name) + " must be an array"); }
    std::vector<std::uint64_t> out;
    for (const auto& item : value) { out.push_back(artifact::require_u64(item, name)); }
    return out;
}

void require_equal(const std::filesystem::path& artifact, std::uint64_t actual,
                   std::uint64_t expected, const char* name) {
    if (actual != expected) {
        throw ArtifactError(artifact.string() + ": the n-gram table's " + name + " is " +
                            std::to_string(actual) + "; the model needs " +
                            std::to_string(expected));
    }
}

ops::NgramRowFormat row_format(const std::filesystem::path& artifact, const std::string& format) {
    if (format == "gguf_iq4_nl") { return ops::NgramRowFormat::Iq4Nl; }
    if (format == "gguf_q8_0") { return ops::NgramRowFormat::Q8_0; }
    if (format == "bf16") { return ops::NgramRowFormat::Bf16; }
    if (format == "fp8_e4m3fn_row_fp16") { return ops::NgramRowFormat::Fp8E4M3RowScale; }
    throw ArtifactError(artifact.string() + ": the n-gram table is stored as " + format +
                        "; the runtime decodes gguf_iq4_nl, gguf_q8_0, bf16, nf4_g16_e4m3fn and fp8_e4m3fn_row_fp16 rows");
}

// What a `ngram` component says about its table, checked against the model's text config.
struct Descriptor {
    std::string format;
    std::string digest; // SHA-256 of the table's bytes, lowercase hex
    std::uint64_t rows  = 0;
    std::uint64_t width = 0;
};

Descriptor descriptor(const artifact::Reader& reader, const std::filesystem::path& artifact,
                      const TextConfig& config) {
    const auto& directory = reader.directory();
    if (!directory.components.contains("ngram")) {
        throw ArtifactError(artifact.string() +
                            " describes no n-gram table (its `ngram` component); convert it "
                            "with its table source, --source ngram=PATH");
    }
    const Json& c = directory.component("ngram").config;
    artifact::require_members(c,
                              {"architectures", "model_type", "vocab_size", "eos_token_id",
                               "ngram_size", "heads_per_ngram", "row_width", "rows", "multipliers",
                               "head_vocab", "head_offset", "format", "table_sha256"},
                              {}, "n-gram table config");
    if (!c.at("architectures").is_array() || c.at("architectures").size() != 1 ||
        c.at("architectures")[0] != "Qwen4ExpNgramTable") {
        throw ArtifactError(artifact.string() +
                            ": the `ngram` component is not a Qwen3.8-Flash-Next n-gram table");
    }
    const NgramHashConstants expected = derive_ngram_hash_constants(config.ngram);
    require_equal(artifact, artifact::require_u64(c.at("vocab_size"), "vocab_size"),
                  config.vocab_size, "vocab_size");
    require_equal(artifact, artifact::require_u64(c.at("eos_token_id"), "eos_token_id"),
                  static_cast<std::uint64_t>(config.eos_token_id), "eos_token_id");
    require_equal(artifact, artifact::require_u64(c.at("ngram_size"), "ngram_size"),
                  config.ngram.ngram_size, "ngram_size");
    require_equal(artifact, artifact::require_u64(c.at("heads_per_ngram"), "heads_per_ngram"),
                  config.ngram.heads_per_ngram, "heads_per_ngram");
    Descriptor out;
    out.width = config.ngram_width();
    out.rows  = expected.rows;
    require_equal(artifact, artifact::require_u64(c.at("row_width"), "row_width"), out.width,
                  "row_width");
    require_equal(artifact, artifact::require_u64(c.at("rows"), "rows"), out.rows, "rows");
    if (u64_array(c, "multipliers") != expected.multipliers ||
        u64_array(c, "head_vocab") != expected.head_vocab ||
        u64_array(c, "head_offset") != expected.head_offset) {
        throw ArtifactError(artifact.string() +
                            ": the n-gram table's hash constants differ from the model's");
    }
    out.format = artifact::require_id(c.at("format"), "n-gram table format");
    if (!c.at("table_sha256").is_string()) {
        throw ArtifactError(artifact.string() + ": table_sha256 must be a string");
    }
    out.digest = c.at("table_sha256").get<std::string>();
    if (out.digest.size() != 64 ||
        out.digest.find_first_not_of("0123456789abcdef") != std::string::npos) {
        throw ArtifactError(artifact.string() +
                            ": table_sha256 must be 64 lowercase hexadecimal digits");
    }
    return out;
}

// The rows `reader` stores for the table `d` describes.
NgramTableSource stored_rows(const artifact::Reader& reader, const std::filesystem::path& artifact,
                             const Descriptor& d, const TextConfig& config, bool read_profile) {
    const auto& directory = reader.directory();
    const auto found      = directory.bindings.find(kTableBinding);
    if (found == directory.bindings.end() || found->second.parts.size() != 1) {
        throw ArtifactError(artifact.string() + ": the n-gram table must be one stored object");
    }
    const auto& part   = found->second.parts.front();
    const auto& tensor = directory.tensor(part.object);
    const bool nf4     = d.format == "nf4_g16_e4m3fn";
    if (tensor.format != (nf4 ? "uint16" : d.format)) {
        throw ArtifactError(artifact.string() + ": the n-gram table is stored as " +
                            tensor.format + " but described as " + d.format);
    }
    NgramTableSource out;
    out.table_format                = d.format;
    out.table_digest                = d.digest;
    out.format = nf4 ? ops::NgramRowFormat::Bf16 : row_format(artifact, tensor.format);
    out.layout.row_bytes =
        ops::ngram_row_bytes(out.format, static_cast<std::uint32_t>(d.width));
    out.layout.rows                 = d.rows;
    if (nf4) {
        const auto lut = directory.bindings.find("ngram/nf4_lut");
        if (lut == directory.bindings.end() || !lut->second.whole_object) {
            throw ArtifactError("NF4 table needs one lookup table object");
        }
        const auto handle  = lut->second.parts.front().object;
        const auto& values = directory.tensor(handle);
        if (values.format != "bf16" || values.shape.size() != 3 || values.shape[1] != 127 ||
            values.shape[2] != 16 || d.rows % values.shape[0]) {
            throw ArtifactError("invalid NF4 lookup table");
        }
        out.layout.nf4_lut   = reader.read_object(handle);
        out.layout.row_bytes = static_cast<std::uint32_t>(d.width / 16 * 9);
    }
    const std::uint64_t table_bytes = out.layout.rows * out.layout.row_bytes;
    if (tensor.shape != artifact::Shape{d.rows, nf4 ? out.layout.row_bytes / 2 : d.width} ||
        part.begin != 0 || part.end != tensor.shape[0] * tensor.shape[1] ||
        tensor.bytes != table_bytes) {
        throw ArtifactError(artifact.string() + ": the n-gram table has an unexpected geometry");
    }
    // Validate the format/layout pair as well as byte count before treating the object as rows.
    (void)reader.geometry(part.object);
    for (const auto& segment : reader.row_segments(tensor.offset, table_bytes, out.layout.row_bytes,
                                                   out.layout.page_bytes)) {
        const auto& record = directory.files.at(segment.file_index);
        const std::filesystem::path file =
            segment.file_index == 0 ? artifact : artifact.parent_path() / record.path.value();
        out.layout.segments.push_back({file, segment.file_offset, segment.bytes});
    }
    if (read_profile) {
        const auto& resources = directory.component("ngram").resources;
        const auto found_profile = resources.find("hot_profile");
        if (found_profile != resources.end()) {
            const auto bytes = reader.read_object(found_profile->second);
            out.hot_profile = decode_ngram_profile(bytes, artifact.string() + ":ngram.hot_profile");
            check_ngram_profile(*out.hot_profile, derive_ngram_hash_constants(config.ngram), artifact);
        }
    }
    return out;
}

} // namespace

bool is_ngram_table_artifact(const artifact::Reader& reader) {
    const auto& directory = reader.directory();
    return !directory.components.contains("text") && directory.components.contains("ngram") &&
           directory.bindings.contains(kTableBinding);
}

NgramTableSource ngram_table_source(const artifact::Reader& reader,
                                    const std::filesystem::path& artifact,
                                    const TextConfig& config,
                                    const std::filesystem::path& table, bool read_hot_profile) {
    const Descriptor model = descriptor(reader, artifact, config);
    if (table.empty()) {
        if (!reader.directory().bindings.contains(kTableBinding)) {
            throw ArtifactError(
                artifact.string() + ": the model's n-gram table (sha256 " +
                model.digest.substr(0, 16) +
                "...) is stored separately; pass its table artifact with --ngram-table PATH. "
                "--no-ngram-table runs the model without it, a non-standard experimental mode "
                "that badly degrades the output");
        }
        NgramTableSource out = stored_rows(reader, artifact, model, config, read_hot_profile);
        out.model_format     = model.format;
        out.model_digest     = model.digest;
        return out;
    }
    const artifact::Reader other(table);
    if (!other.directory().bindings.contains(kTableBinding)) {
        throw ArtifactError(table.string() + " stores no n-gram table");
    }
    // Any table of the model's hash constants and geometry: the one the model names, the same table
    // in another row format, or another table of that shape. Its values are not compared.
    const Descriptor theirs = descriptor(other, table, config);
    NgramTableSource out    = stored_rows(other, table, theirs, config, read_hot_profile);
    out.model_format        = model.format;
    out.model_digest        = model.digest;
    return out;
}

} // namespace ninfer::models::qwen4_exp
