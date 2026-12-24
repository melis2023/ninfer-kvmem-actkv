#include "models/expert_banks.h"

#include "core/weight_view.h"

#include <stdexcept>
#include <utility>

namespace ninfer::models {
namespace {

// Zero bytes after a GGUF or BF16 expert whose rows are not whole 256-value steps: the matrix
// kernels read past the last row's end (gguf_project, moe_matrix_product). The MXFP8 products read
// no byte past a row.
constexpr std::uint64_t kRowTail = 512;

struct StoredBank {
    artifact::ObjectHandle object;
    QType format{};
    std::uint64_t first_row = 0, row_bytes = 0;
    std::uint64_t scale_offset = 0, scale_row_bytes = 0; // MXFP8
};

StoredBank stored_bank(const artifact::Reader& reader,
                       const artifact::ParameterReference& reference, std::uint64_t rows,
                       std::uint64_t k, bool mxfp8_rows) {
    const auto& parts = reference.binding.parts;
    if (parts.size() != 1) {
        throw artifact::ArtifactError(reference.name + ": expert bank must be one stored region");
    }
    const auto& part     = parts.front();
    const auto& geometry = reader.geometry(part.object);
    const bool bf16      = geometry.format == QType::BF16;
    const bool mxfp8     = mxfp8_rows && geometry.format == QType::MXFP8;
    if ((!is_gguf(geometry.format) && !bf16 && !mxfp8) || geometry.shape.size() != 2 ||
        geometry.shape[1] != k || part.begin % k || part.end - part.begin != rows * k) {
        throw artifact::ArtifactError(reference.name + ": experts must be stored GGUF block" +
                                      (mxfp8_rows ? ", BF16 or MXFP8 rows" : " or BF16 rows"));
    }
    StoredBank out{part.object, geometry.format, part.begin / k};
    if (bf16) {
        out.row_bytes = k * 2;
    } else if (mxfp8) {
        // The expert products step through K unpadded: a row of codes is K bytes, of scales K/32.
        if (geometry.layout != QuantLayout::RowSplit || geometry.padded_columns != k ||
            geometry.code_bytes_per_row != k || geometry.scale_bytes_per_row != k / 32) {
            throw artifact::ArtifactError(
                reference.name + ": MXFP8 experts need row-split rows of K a multiple of 128");
        }
        out.row_bytes       = k;
        out.scale_offset    = geometry.scale_offset;
        out.scale_row_bytes = k / 32;
    } else {
        const auto block = gguf_block_shape(geometry.format);
        if (k % block.elements) {
            throw artifact::ArtifactError(reference.name + ": partial stored quantization block");
        }
        out.row_bytes = k / block.elements * block.bytes;
    }
    reader.validate_object(part.object);
    return out;
}

} // namespace

bool split_expert_banks(const artifact::Binder& binder, const std::string& prefix) {
    return binder.contains(prefix + "up");
}

ExpertBankReferences expert_bank_references(artifact::Binder& binder, const std::string& prefix,
                                            const std::string& product_input,
                                            const std::string& down_input, std::uint64_t experts,
                                            std::uint64_t width, std::uint64_t input,
                                            artifact::Residency residency) {
    ExpertBankReferences out;
    const auto bank = [&](const std::string& name, std::uint64_t rows, std::uint64_t k,
                          const std::string& activation) {
        out.push_back(binder.parameter(name, {experts * rows, k}, residency));
        // Uses still belong to the family contract, even without a resident operand.
        const auto& contract = binder.use(name, activation);
        if (!contract.activation_policy || !contract.auxiliaries.empty()) {
            throw artifact::ArtifactError(
                name + ": streamed GGUF experts require an activation policy and no auxiliaries");
        }
    };
    if (split_expert_banks(binder, prefix)) {
        bank(prefix + "gate", width, input, product_input);
        bank(prefix + "up", width, input, product_input);
    } else {
        bank(prefix + "gate_up", 2 * width, input, product_input);
    }
    bank(prefix + "down", input, width, down_input);
    return out;
}

StoredExpertBanks::StoredExpertBanks(const artifact::Reader& reader,
                                     std::span<const ExpertBankReferences> layers,
                                     const ExpertBankShape& shape)
    : width_(shape.gated ? shape.width : 0) {
    const std::uint64_t down_rows = shape.input;
    for (const ExpertBankReferences& references : layers) {
        const bool split = references.size() == 3;
        if (references.size() != 2 && !(split && shape.gated)) {
            throw std::invalid_argument("expert banks: [gate; up] and down, or gate, up and down");
        }
        const auto& gate_up_reference    = references.front();
        const auto& down_reference       = references.back();
        const std::uint64_t gate_up_rows = split ? shape.width : shape.width + width_;
        const StoredBank gate_up = stored_bank(reader, gate_up_reference,
                                               shape.experts * gate_up_rows, shape.input,
                                               shape.mxfp8_rows);
        const StoredBank up              = split
                                               ? stored_bank(reader, references[1], shape.experts * shape.width,
                                                             shape.input, shape.mxfp8_rows)
                                               : gate_up;
        const StoredBank down = stored_bank(reader, down_reference, shape.experts * down_rows,
                                            shape.width, shape.mxfp8_rows);
        const bool mxfp8 = gate_up.format == QType::MXFP8;
        if (split && (mxfp8 || up.format == QType::MXFP8)) {
            throw artifact::ArtifactError(gate_up_reference.name +
                                          ": MXFP8 experts keep gate and up rows in one bank");
        }
        if (mxfp8 != (down.format == QType::MXFP8)) {
            throw artifact::ArtifactError(gate_up_reference.name +
                                          ": a layer's expert banks are both MXFP8 or neither");
        }
        const auto rows = [](const StoredBank& bank, std::uint64_t expert, std::uint64_t count) {
            return artifact::PinnedPiece{bank.object,
                                         (bank.first_row + expert * count) * bank.row_bytes,
                                         count * bank.row_bytes};
        };
        const auto scales = [](const StoredBank& bank, std::uint64_t expert, std::uint64_t count) {
            return artifact::PinnedPiece{
                bank.object,
                bank.scale_offset + (bank.first_row + expert * count) * bank.scale_row_bytes,
                count * bank.scale_row_bytes};
        };
        auto& experts = pieces_.emplace_back();
        for (std::uint64_t e = 0; e < shape.experts; ++e) {
            experts.push_back({rows(gate_up, e, gate_up_rows)});
            if (split) { experts.back().push_back(rows(up, e, shape.width)); }
            experts.back().push_back(rows(down, e, down_rows));
            if (mxfp8) {
                experts.back().push_back(scales(gate_up, e, gate_up_rows));
                experts.back().push_back(scales(down, e, down_rows));
            }
        }
        banks_.push_back({gate_up.format,
                          up.format,
                          down.format,
                          gate_up.row_bytes,
                          up.row_bytes,
                          down.row_bytes,
                          split,
                          {}});
    }
}

std::vector<ExpertBanks>
StoredExpertBanks::resolve(const artifact::Reader& reader,
                           const artifact::MaterializedArtifact& backing) && {
    for (std::size_t layer = 0; layer < banks_.size(); ++layer) {
        ExpertBanks& bank = banks_[layer];
        const bool mxfp8  = bank.gate_up_type == QType::MXFP8;
        for (const ExpertPieces& expert : pieces_[layer]) {
            auto& blobs = bank.delivery.experts.emplace_back();
            for (const auto& piece : expert) {
                blobs.push_back(stored_expert_blob(reader, backing, piece, mxfp8 ? 0 : kRowTail));
            }
        }
        // The executors' expert tables: gate rows, up rows, the [gate; up] parent (split banks: the
        // gate rows again) and down rows, or for MXFP8 the [gate; up] scales, down scales,
        // [gate; up] codes and down codes.
        if (mxfp8) {
            bank.delivery.aliases = {{2, 0}, {3, 0}, {0, 0}, {1, 0}};
        } else if (bank.split) {
            bank.delivery.aliases = {{0, 0}, {1, 0}, {0, 0}, {2, 0}};
        } else {
            bank.delivery.aliases = {{0, 0}, {0, width_ * bank.gate_up_row_bytes}, {0, 0}, {1, 0}};
        }
    }
    return std::move(banks_);
}

} // namespace ninfer::models
