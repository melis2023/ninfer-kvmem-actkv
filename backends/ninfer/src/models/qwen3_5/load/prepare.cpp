#include "models/qwen3_5/load/bindings.h"

#include "artifact/formats.h"
#include "artifact/selection.h"
#include "artifact/transcode.h"
#include "artifact/views.h"
#include "core/qtype.h"
#include "ninfer/ops/linear.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::qwen3_5::loading {
// The auxiliaries of an STQ matrix's Use: the input basis of Weight::rpbh.
constexpr std::string_view kRpbhPermutation    = "rpbh_permutation";
constexpr std::string_view kRpbhSigns          = "rpbh_signs";
constexpr std::string_view kActivationCodebook = "activation_codebook";
constexpr std::string_view kActivationCodes    = "activation_codes";

#if defined(NINFER_SM8X_COMPAT)
namespace {

#    if defined(NINFER_SM120_NVFP4)
constexpr bool kNvfp4A4Built = true;
#    else
constexpr bool kNvfp4A4Built = false;
#    endif
// The A8 unit is compiled when the build carries the 120a block-scaled code or the sm_89 plain
// E4M3 m16n8k32 code (ops/common/mma.cuh gates the instruction by image).
#    if defined(NINFER_SM120_FP8) || defined(NINFER_SM89_FP8)
constexpr bool kFp8A8Built = true;
#    else
constexpr bool kFp8A8Built = false;
#    endif

bool stored_as(const artifact::Binder& binder, const artifact::ParameterReference& reference,
               QType format) {
    for (const auto& part : reference.binding.parts) {
        if (binder.geometry(part.object).format != format) { return false; }
    }
    return !reference.binding.parts.empty();
}

bool keeps_permission(const artifact::Binder& binder, const artifact::ParameterReference& reference,
                      ops::LinearPolicy policy) {
    if (ops::allows_a8(policy) && stored_as(binder, reference, QType::T5_G128_FP16)) {
        return true; // Integer tensor cores; independent of FP8/FP4 architecture support.
    }
    switch (policy) {
    case ops::LinearPolicy::AllowA4:
        return kNvfp4A4Built && stored_as(binder, reference, QType::NVFP4);
    case ops::LinearPolicy::AllowA8:
        return kFp8A8Built && stored_as(binder, reference, QType::FP8_E4M3FN_ROW_BF16);
    default:
        return false;
    }
}

} // namespace
#endif

namespace {

// The sm_89 plain-E4M3 A8 code is the unit an sm_89 rank runs: the 120a unit is a 120a image and
// does not run on sm_89. apply_rank_policies reads it on every build, so it sits outside the
// SM8X_COMPAT guard the other build flags live under.
#if defined(NINFER_SM89_FP8)
constexpr bool kFp8A8Sm89Built = true;
#else
constexpr bool kFp8A8Sm89Built = false;
#endif

[[noreturn]] void refuse_rpbh_columns(const std::string& name, const std::string& input) {
    throw std::invalid_argument(name + "@" + input +
                                ": an RPBH rotation mixes all columns of its input, so devices "
                                "cannot divide them (tensor parallelism)");
}

// Only the GGUF linears read their input through a gather (Weight::input_columns): every other
// format stores its columns in the logical order and has no route that applies one.
void require_gguf_gather(const artifact::Binder& binder, const std::string& name,
                         const std::string& input) {
    const auto& bindings = binder.reader().directory().bindings;
    const auto found     = bindings.find(name);
    if (found == bindings.end()) {
        throw artifact::ArtifactError("missing logical parameter " + name);
    }
    for (const auto& part : found->second.parts) {
        const auto format = binder.reader().geometry(part.object).format;
        if (!is_gguf(format)) {
            throw artifact::ArtifactError(name + "@" + input +
                                          ": an input gather (input_columns) needs GGUF blocks, "
                                          "not " +
                                          std::string(artifact::format_name(format)));
        }
    }
}

} // namespace

void apply_rank_policies(Bindings& bindings, std::span<const ops::DeviceTier> rank_tiers,
                         std::span<const int> rank_ccs, bool ada_fp8) {
    // --ada-fp8 promises the sm_89 A8 routes, so a build without their unit or a pipeline with a
    // rank that cannot run them refuses to load rather than run A16 under a flag it cannot honor.
    if (ada_fp8 && rank_ccs.size() != rank_tiers.size()) {
        throw std::invalid_argument("--ada-fp8 requires a compute capability for every rank");
    }
    if (ada_fp8) {
        if (!kFp8A8Sm89Built) {
            throw std::invalid_argument(
                "--ada-fp8 requires a build that includes CUDA architecture 89");
        }
        for (std::size_t rank = 0; rank < rank_tiers.size(); ++rank) {
            if (rank_tiers[rank] != ops::DeviceTier::Blackwell &&
                rank_ccs[rank] != ops::kSm89ComputeCapability) {
                throw std::invalid_argument(
                    "--ada-fp8: pipeline rank " + std::to_string(rank) +
                    " is not an sm_89 (RTX 40 series) card");
            }
        }
    }
    for (PendingWeight& weight : bindings.weights) {
        if (weight.rank >= rank_tiers.size()) {
            throw std::logic_error("rank policies: no device tier for pipeline rank " +
                                   std::to_string(weight.rank));
        }
        // A Blackwell rank keeps every permission the build and the artifact gave it.
        if (rank_tiers[weight.rank] == ops::DeviceTier::Blackwell) { continue; }
        // Elsewhere the FP8 A8 permission runs only with --ada-fp8 on an sm_89 rank, and the NVFP4
        // A4 permission nowhere, as a 120a route. A T5 matrix has no A16 fallback: its integer
        // tensor cores run on every rank tier, so its permission is never dropped.
        const auto& parts = weight.reference.binding.parts;
        bool t5           = !parts.empty();
        for (const auto& part : parts) {
            t5 = t5 && bindings.binder.reader().geometry(part.object).format == QType::T5_G128_FP16;
        }
        if (t5) { continue; }
        const bool sm89_a8 =
            ada_fp8 && rank_ccs[weight.rank] == ops::kSm89ComputeCapability;
        for (WeightUse& use : weight.uses) {
            if (use.policy == ops::LinearPolicy::AllowA4) {
                use.policy = ops::LinearPolicy::A16Only;
            } else if (use.policy == ops::LinearPolicy::AllowA8 && !sm89_a8) {
                use.policy = ops::LinearPolicy::A16Only;
            }
        }
    }
}

void Bindings::finalize_tally() {
    PolicyTally final;
    final.stored_a8 = tally_.stored_a8;
    final.stored_a4 = tally_.stored_a4;
    for (const PendingWeight& weight : weights) {
        for (const WeightUse& use : weight.uses) {
            if (use.policy == ops::LinearPolicy::AllowA8) { ++final.fp8_a8_kept; }
            else if (use.policy == ops::LinearPolicy::AllowA4) { ++final.nvfp4_a4_kept; }
        }
    }
    // A use policy only ever drops (allowance to A16Only), never rises, so the demoted count is
    // the gap between what the artifact stored and what the final policies kept.
    final.fp8_a8_demoted   = final.stored_a8 - final.fp8_a8_kept;
    final.nvfp4_a4_demoted = final.stored_a4 - final.nvfp4_a4_kept;
    tally_                 = final;
}

WeightUseId Bindings::use(WeightId id, std::string_view input) const {
    const auto& parameter = at(id);
    for (std::size_t i = 0; i < parameter.uses.size(); ++i) {
        if (parameter.uses[i].input == input) { return {id, i}; }
    }
    throw artifact::ArtifactError(parameter.reference.name + ": unresolved Use " +
                                  std::string(input));
}

WeightId Bindings::parameter(std::string name, artifact::Shape shape,
                             std::vector<std::string> inputs, std::optional<QType> exact_format,
                             artifact::Residency residency) {
    if (parameters_.contains(name)) {
        throw artifact::ArtifactError(name + ": duplicate model parameter declaration");
    }
    PendingWeight pending;
    pending.reference = binder.parameter(name, std::move(shape), residency, exact_format);
    add_uses(pending, name, inputs);
    for (const auto& part : pending.reference.binding.parts) {
        pending.source_objects.push_back(binder.object_id(part.object));
    }
    const WeightId id{weights.size()};
    parameters_.emplace(std::move(name), id);
    weights.push_back(std::move(pending));
    return id;
}

WeightId Bindings::piece(const std::string& name, const artifact::Shape& shape,
                         const std::vector<std::string>& inputs, std::optional<QType> exact_format,
                         std::size_t rank, const ParameterPiece& piece, const std::string& label) {
    const auto found = binder.reader().directory().bindings.find(name);
    if (found == binder.reader().directory().bindings.end()) {
        throw artifact::ArtifactError("missing logical parameter " + name);
    }
    const artifact::Binding& whole = found->second;
    if (shape.empty() || shape.size() > 2 || weight_element_count(shape) != whole.elements) {
        throw artifact::ArtifactError(name + ": logical shape differs from Binding coverage");
    }
    const std::uint64_t columns = shape.back();
    const bool matrix           = shape.size() == 2;
    if (piece.ranges.empty() || (piece.cut == ParameterPiece::Cut::Rows && !matrix)) {
        throw std::invalid_argument(name + ": a row piece takes ranges of a matrix's rows");
    }
    for (std::size_t i = 1; i < piece.ranges.size(); ++i) {
        if (piece.ranges[i].first < piece.ranges[i - 1].second) {
            throw std::invalid_argument(name + ": a piece's ranges ascend apart");
        }
    }
    // A matrix whose input is gathered (`input_columns`) stores its columns in gathered order: a
    // piece of logical columns [lo, hi) is the stored columns that read an element of it, and its
    // own gather is those columns' entries less lo.
    std::optional<artifact::Binding> gather;
    for (const auto& input : inputs) {
        for (const auto& [role, binding] : binder.use(name, input).auxiliaries) {
            if (role == "input_columns") {
                require_gguf_gather(binder, name, input);
                gather = binding;
            }
            if (role == kRpbhPermutation && piece.cut == ParameterPiece::Cut::Columns) {
                refuse_rpbh_columns(name, input);
            }
        }
    }
    ParameterPiece stored_piece = piece;
    if (gather && piece.cut == ParameterPiece::Cut::Columns) {
        if (!matrix || piece.ranges.size() != 1) {
            throw std::invalid_argument(name + ": a gathered input splits by one range of columns");
        }
        const auto order        = binder.values(*gather, QType::INT32).integers();
        const auto [lo, hi]     = piece.ranges.front();
        stored_piece.ranges.clear();
        if (order.size() != columns) {
            throw artifact::ArtifactError(name + ": the input gather does not cover the columns");
        }
        for (std::uint64_t column = 0; column < columns; ++column) {
            const auto element = static_cast<std::uint64_t>(order[column]);
            if (element < lo || element >= hi) { continue; }
            if (!stored_piece.ranges.empty() && stored_piece.ranges.back().second == column) {
                ++stored_piece.ranges.back().second;
            } else {
                stored_piece.ranges.emplace_back(column, column + 1);
            }
        }
    }
    artifact::Binding binding;
    std::uint64_t logical   = 0; // the first logical row (matrix) or column (vector) of a part
    std::uint64_t picked    = 0; // rows (row piece) or columns of the piece
    for (const auto& part : whole.parts) {
        const auto stored = binder.reader().geometry(part.object);
        if (exact_format && stored.format != *exact_format) {
            throw artifact::ArtifactError(name +
                                          ": representation does not match its mathematical value type");
        }
        if (matrix && (stored.shape.size() != 2 || stored.shape[1] != columns ||
                       part.begin % columns != 0 || part.end % columns != 0)) {
            throw artifact::ArtifactError(name + ": a tensor-parallel piece needs parts of whole rows");
        }
        if (!matrix && stored.shape.size() != 1) {
            throw artifact::ArtifactError(name + ": a vector piece needs vector parts");
        }
        const std::uint64_t first = matrix ? part.begin / columns : part.begin;
        const std::uint64_t count = matrix ? (part.end - part.begin) / columns : part.end - part.begin;
        artifact::ObjectSelection selection;
        if (piece.cut == ParameterPiece::Cut::Rows) {
            for (const auto& [begin, end] : piece.ranges) {
                const std::uint64_t lo = std::max(begin, logical);
                const std::uint64_t hi = std::min(end, logical + count);
                if (lo < hi) { selection.rows.emplace_back(first + lo - logical, first + hi - logical); }
            }
            if (!selection.rows.empty()) { selection.columns = {{0, columns}}; }
        } else if (matrix) {
            selection.rows    = {{first, first + count}};
            selection.columns = stored_piece.ranges;
        } else {
            selection.rows = {{0, 1}};
            for (const auto& [begin, end] : stored_piece.ranges) {
                const std::uint64_t lo = std::max(begin, logical);
                const std::uint64_t hi = std::min(end, logical + count);
                if (lo < hi) { selection.columns.emplace_back(first + lo - logical, first + hi - logical); }
            }
        }
        logical += count;
        if (selection.columns.empty()) { continue; }
        const artifact::ObjectHandle handle =
            binder.select_device(part.object, std::move(selection), rank);
        const auto elements = binder.geometry(handle).elements;
        binding.parts.push_back({handle, 0, elements});
        binding.elements += elements;
    }
    artifact::Shape piece_shape;
    if (piece.cut == ParameterPiece::Cut::Rows) {
        for (const auto& [begin, end] : piece.ranges) { picked += end - begin; }
        piece_shape = {picked, columns};
    } else {
        for (const auto& [begin, end] : piece.ranges) { picked += end - begin; }
        piece_shape = matrix ? artifact::Shape{shape[0], picked} : artifact::Shape{picked};
    }
    if (binding.elements != weight_element_count(piece_shape)) {
        throw artifact::ArtifactError(name + ": a tensor-parallel piece leaves the parameter");
    }
    PendingWeight pending;
    pending.reference = {label.empty() ? name + "@" + std::to_string(rank) : label,
                         std::move(piece_shape),
                         std::move(binding), artifact::Residency::Device};
    add_uses(pending, name, inputs, piece.cut == ParameterPiece::Cut::Rows, false);
    for (WeightUse& use : pending.uses) {
        // A rotated input turns in blocks of 1024 columns: a row piece reads the whole input and a
        // column piece whole blocks of it, each with its own slice of the whole sign vector, which
        // the model copies to every rank that reads it (AuxiliaryReplicas).
        for (const auto& [role, signs] : binder.use(name, use.input).auxiliaries) {
            if (role != "hadamard_signs") { continue; }
            const auto [begin, end] = piece.cut == ParameterPiece::Cut::Rows
                                          ? std::pair<std::uint64_t, std::uint64_t>{0, columns}
                                          : piece.ranges.front();
            if (!matrix || piece.ranges.size() != 1 || begin % 1024 != 0 || end % 1024 != 0) {
                throw std::invalid_argument(name + "@" + use.input +
                                            ": a rotated input splits at whole 1024-column blocks");
            }
            use.hadamard_signs = hadamard_signs(signs, columns, name + "@" + use.input);
            use.hadamard_begin = begin;
        }
        // A row piece reads the whole input and keeps the whole gather.
        if (gather && piece.cut == ParameterPiece::Cut::Columns) {
            use.input_columns = gather_piece(*gather, stored_piece.ranges,
                                             piece.ranges.front().first, rank, name + "@" + use.input);
        }
    }
    for (const auto& part : pending.reference.binding.parts) {
        pending.source_objects.push_back(binder.object_id(part.object));
    }
    pending.rank = rank;
    const WeightId id{weights.size()};
    weights.push_back(std::move(pending));
    return id;
}

std::vector<WeightId> Bindings::joint_piece(std::span<const JointPart> parts, std::size_t rank) {
    if (parts.empty()) { throw std::invalid_argument("a joint piece needs parameters"); }
    const auto& bindings = binder.reader().directory().bindings;
    const auto columns   = parts.front().shape.back();
    std::optional<artifact::ObjectHandle> object;
    std::uint64_t first = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t last  = 0;
    std::uint64_t rows  = 0;
    for (const JointPart& part : parts) {
        const auto found = bindings.find(part.name);
        if (found == bindings.end()) {
            throw artifact::ArtifactError("missing logical parameter " + part.name);
        }
        if (part.shape.size() != 2 || part.shape[1] != columns ||
            weight_element_count(part.shape) != found->second.elements) {
            throw artifact::ArtifactError(part.name +
                                          ": logical shape differs from Binding coverage");
        }
        for (const auto& stored : found->second.parts) {
            if (object && stored.object.index != object->index) {
                throw artifact::ArtifactError(part.name +
                                              ": a joint piece needs its parameters in one object");
            }
            object              = stored.object;
            const auto geometry = binder.reader().geometry(stored.object);
            if (geometry.shape.size() != 2 || geometry.shape[1] != columns ||
                stored.begin % columns != 0 || stored.end % columns != 0) {
                throw artifact::ArtifactError(part.name +
                                              ": a joint piece needs parts of whole rows");
            }
            first = std::min(first, stored.begin / columns);
            last  = std::max(last, stored.end / columns);
            rows += (stored.end - stored.begin) / columns;
        }
    }
    const auto geometry = binder.reader().geometry(*object);
    const auto row_unit = artifact::selection_row_unit(geometry);
    if (rows != last - first || first % row_unit != 0 ||
        (last % row_unit != 0 && last != geometry.shape[0])) {
        throw artifact::ArtifactError(
            parts.front().name + ": a joint piece must cover one whole run of its object's rows");
    }
    artifact::ObjectSelection selection;
    selection.rows                      = {{first, last}};
    selection.columns                   = {{0, columns}};
    const artifact::ObjectHandle handle = binder.select_device(*object, std::move(selection), rank);
    std::vector<WeightId> out;
    out.reserve(parts.size());
    for (const JointPart& part : parts) {
        const artifact::Binding& whole = bindings.at(part.name);
        artifact::Binding binding;
        binding.elements = whole.elements;
        for (const auto& stored : whole.parts) {
            binding.parts.push_back(
                {handle, stored.begin - first * columns, stored.end - first * columns});
        }
        PendingWeight pending;
        pending.reference = {part.name + "@" + std::to_string(rank), part.shape, std::move(binding),
                             artifact::Residency::Device};
        add_uses(pending, part.name, part.inputs);
        pending.source_objects.push_back(binder.object_id(handle));
        pending.rank = rank;
        out.push_back({weights.size()});
        weights.push_back(std::move(pending));
    }
    return out;
}

std::vector<WeightId> Bindings::joint_piece(std::span<const JointPart> parts, std::size_t rank,
                                            const ParameterPiece& piece) {
    if (parts.empty()) { throw std::invalid_argument("a joint piece needs parameters"); }
    const bool rows_cut = piece.cut == ParameterPiece::Cut::Rows;
    if (piece.ranges.empty() ||
        (rows_cut && piece.ranges.size() != 1 && piece.ranges.size() != parts.size())) {
        throw std::invalid_argument("a joint piece cuts one row range, one per part, or some "
                                    "column ranges");
    }
    const auto& bindings = binder.reader().directory().bindings;
    const auto columns   = parts.front().shape.back();
    std::uint64_t width  = 0;
    for (const auto& [begin, end] : piece.ranges) {
        if (begin >= end || (!rows_cut && end > columns)) {
            throw std::invalid_argument("a joint piece range is empty or outside its parameters");
        }
        width += end - begin;
    }
    // A row cut's range of part i: the one range, or the part's own.
    const auto part_rows = [&](std::size_t i) {
        return piece.ranges.size() == 1 ? piece.ranges.front() : piece.ranges[i];
    };
    // Each part's first stored row in the object and its rows.
    std::optional<artifact::ObjectHandle> object;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    for (const JointPart& part : parts) {
        const auto found = bindings.find(part.name);
        if (found == bindings.end()) {
            throw artifact::ArtifactError("missing logical parameter " + part.name);
        }
        if (part.shape.size() != 2 || part.shape[1] != columns ||
            weight_element_count(part.shape) != found->second.elements ||
            found->second.parts.size() != 1) {
            throw artifact::ArtifactError(part.name +
                                          ": a joint piece needs one stored run of each parameter");
        }
        const auto& stored = found->second.parts.front();
        if (object && stored.object.index != object->index) {
            throw artifact::ArtifactError(part.name +
                                          ": a joint piece needs its parameters in one object");
        }
        object              = stored.object;
        const auto geometry = binder.reader().geometry(stored.object);
        if (geometry.shape.size() != 2 || geometry.shape[1] != columns ||
            stored.begin % columns != 0 || stored.end % columns != 0) {
            throw artifact::ArtifactError(part.name + ": a joint piece needs parts of whole rows");
        }
        const std::uint64_t first = stored.begin / columns;
        const std::uint64_t rows  = (stored.end - stored.begin) / columns;
        if (rows_cut && part_rows(spans.size()).second > rows) {
            throw std::invalid_argument(part.name + ": a joint row piece leaves the parameter");
        }
        if (!spans.empty() && first < spans.back().first + spans.back().second) {
            throw artifact::ArtifactError(part.name + ": a joint piece lists its parts in order");
        }
        spans.emplace_back(first, rows);
        if (!rows_cut) {
            for (const auto& input : part.inputs) {
                for (const auto& [role, binding] : binder.use(part.name, input).auxiliaries) {
                    if (role == "hadamard_signs" || role == "input_columns" ||
                        role == kRpbhPermutation) {
                        throw std::invalid_argument(part.name + "@" + input +
                                                    ": a joint column piece cannot cut a rotated "
                                                    "or gathered input");
                    }
                }
            }
        }
    }
    artifact::ObjectSelection selection;
    if (rows_cut) {
        for (std::size_t i = 0; i < spans.size(); ++i) {
            const auto [begin, end] = part_rows(i);
            selection.rows.emplace_back(spans[i].first + begin, spans[i].first + end);
        }
        selection.columns = {{0, columns}};
    } else {
        const auto first      = spans.front().first;
        const auto last       = spans.back().first + spans.back().second;
        std::uint64_t covered = 0;
        for (const auto& span : spans) { covered += span.second; }
        if (covered != last - first) {
            throw artifact::ArtifactError(parts.front().name +
                                          ": a joint column piece covers one run of rows");
        }
        selection.rows    = {{first, last}};
        selection.columns = piece.ranges;
    }
    const artifact::ObjectHandle handle = binder.select_device(*object, std::move(selection), rank);
    const std::uint64_t piece_columns   = rows_cut ? columns : width;
    std::vector<WeightId> out;
    out.reserve(parts.size());
    std::uint64_t row = 0; // the part's first row in the selected object
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const JointPart& part     = parts[i];
        const std::uint64_t rows =
            rows_cut ? part_rows(i).second - part_rows(i).first : spans[i].second;
        artifact::Binding binding;
        binding.elements = rows * piece_columns;
        binding.parts.push_back({handle, row * piece_columns, (row + rows) * piece_columns});
        row += rows;
        PendingWeight pending;
        pending.reference = {part.name + "@" + std::to_string(rank),
                             artifact::Shape{rows, piece_columns}, std::move(binding),
                             artifact::Residency::Device};
        add_uses(pending, part.name, part.inputs, rows_cut, rows_cut);
        pending.source_objects.push_back(binder.object_id(handle));
        pending.rank = rank;
        out.push_back({weights.size()});
        weights.push_back(std::move(pending));
    }
    return out;
}

std::vector<bool> Bindings::column_ends(const std::string& name, const artifact::Shape& shape,
                                        const std::vector<std::string>& inputs) {
    const auto found = binder.reader().directory().bindings.find(name);
    if (found == binder.reader().directory().bindings.end()) {
        throw artifact::ArtifactError("missing logical parameter " + name);
    }
    if (shape.size() != 2) { throw std::invalid_argument(name + ": column ends need a matrix"); }
    const std::uint64_t columns = shape[1];
    // Columns per indivisible run of stored bytes in every part, per K step of the share's route,
    // and per block of a rotated input's Hadamard transform.
    std::uint64_t unit = 1;
    for (const auto& part : found->second.parts) {
        const auto stored = binder.reader().geometry(part.object);
        unit = std::lcm(unit, artifact::selection_column_unit(stored));
        unit = std::lcm(unit, ops::linear_share_units(stored.format).columns);
    }
    std::optional<artifact::Binding> gather;
    for (const auto& input : inputs) {
        for (const auto& [role, binding] : binder.use(name, input).auxiliaries) {
            if (role == "input_columns") {
                require_gguf_gather(binder, name, input);
                gather = binding;
            }
            if (role == "hadamard_signs") { unit = std::lcm<std::uint64_t>(unit, 1024); }
            if (role == kRpbhPermutation) { refuse_rpbh_columns(name, input); }
        }
    }
    std::vector<bool> out(columns + 1, false);
    out.front() = true;
    out.back()  = true;
    if (columns % unit != 0) { return out; }
    if (!gather) {
        for (std::uint64_t end = unit; end < columns; end += unit) { out[end] = true; }
        return out;
    }
    // A block of stored columns reading logical columns lo..hi forbids every end in (lo, hi].
    const auto order = binder.values(*gather, QType::INT32).integers();
    if (order.size() != columns) {
        throw artifact::ArtifactError(name + ": the input gather does not cover the columns");
    }
    std::vector<std::int64_t> forbidden(columns + 2, 0);
    for (std::uint64_t block = 0; block < columns; block += unit) {
        std::int64_t lo = order[block];
        std::int64_t hi = order[block];
        for (std::uint64_t column = block + 1; column < block + unit; ++column) {
            lo = std::min<std::int64_t>(lo, order[column]);
            hi = std::max<std::int64_t>(hi, order[column]);
        }
        ++forbidden[static_cast<std::size_t>(lo + 1)];
        --forbidden[static_cast<std::size_t>(hi + 1)];
    }
    std::int64_t open = 0;
    for (std::uint64_t end = 1; end < columns; ++end) {
        open += forbidden[end];
        out[end] = open == 0;
    }
    return out;
}

std::vector<bool> Bindings::row_ends(const std::string& name, const artifact::Shape& shape) {
    const auto found = binder.reader().directory().bindings.find(name);
    if (found == binder.reader().directory().bindings.end()) {
        throw artifact::ArtifactError("missing logical parameter " + name);
    }
    if (shape.size() != 2) { throw std::invalid_argument(name + ": row ends need a matrix"); }
    const std::uint64_t columns = shape[1];
    // A cut at a part's first row begins a piece there; at its last, ends one; inside, both.
    std::vector<bool> out(shape[0] + 1, true);
    std::uint64_t logical = 0;
    for (const auto& part : found->second.parts) {
        const auto stored = binder.reader().geometry(part.object);
        if (stored.shape.size() != 2 || stored.shape[1] != columns || part.begin % columns != 0 ||
            part.end % columns != 0) {
            throw artifact::ArtifactError(name + ": a tensor-parallel piece needs parts of whole rows");
        }
        const std::uint64_t first = part.begin / columns;
        const std::uint64_t count = (part.end - part.begin) / columns;
        const std::uint64_t unit  = std::lcm(artifact::selection_row_unit(stored),
                                             ops::linear_share_units(stored.format).rows);
        if (logical + count > shape[0]) {
            throw artifact::ArtifactError(name + ": parts exceed the parameter's rows");
        }
        for (std::uint64_t row = 0; row <= count; ++row) {
            const std::uint64_t at = first + row;
            const bool bound       = at % unit == 0 || (row == count && at == stored.shape[0]);
            out[logical + row]     = out[logical + row] && bound;
        }
        logical += count;
    }
    out.front() = true;
    out.back()  = true;
    return out;
}

void Bindings::add_uses(PendingWeight& pending, const std::string& name,
                        const std::vector<std::string>& inputs, bool whole_gathers,
                        bool whole_signs) {
    const auto& parts = pending.reference.binding.parts;
    const bool stq    = std::any_of(parts.begin(), parts.end(), [&](const auto& part) {
        return is_stq(binder.reader().geometry(part.object).format);
    });
    for (const auto& input : inputs) {
        const auto& use = binder.use(name, input);
        if (!use.activation_policy) {
            throw artifact::ArtifactError(name + "@" + input + ": missing activation policy");
        }
        WeightUse result;
        result.input = input;
        switch (*use.activation_policy) {
        case artifact::ActivationPolicy::A16Only:
            result.policy = ops::LinearPolicy::A16Only;
            break;
        case artifact::ActivationPolicy::AllowA8:
            result.policy = ops::LinearPolicy::AllowA8;
            // STQ's INT8 activations are part of the format: the build has nothing to demote.
            if (!stq) { ++tally_.stored_a8; }
            break;
        case artifact::ActivationPolicy::AllowA4:
            result.policy = ops::LinearPolicy::AllowA4;
            ++tally_.stored_a4;
            break;
        }
#if defined(NINFER_SM8X_COMPAT)
        // sm_86 has no FP8 or FP4 tensor cores; early Ada (sm_89) has FP8 but no FP4. A stored
        // permission for A8/A4 activations is an upper bound, not a requirement, so where the
        // build lacks the unit FP8 and NVFP4 weights run their A16 routes, which dequantize the
        // stored codes before the matmul. A 120a build on this path keeps the FP8 A8 and NVFP4
        // W4A4 units, and an 89 build keeps the FP8 A8 unit; there such a weight keeps its
        // permission. The stored-permission count feeds finalize_tally's final tally.
        if (result.policy == ops::LinearPolicy::AllowA8 ||
            result.policy == ops::LinearPolicy::AllowA4) {
            if (!keeps_permission(binder, pending.reference, result.policy)) {
                result.policy = ops::LinearPolicy::A16Only;
            }
        }
#endif
        for (const auto& [role, binding] : use.auxiliaries) {
            if (role == "hadamard_signs") {
                if (!whole_signs) { continue; }
                if (pending.reference.shape.size() != 2) {
                    throw artifact::ArtifactError(name + "@" + input +
                                                  ": Hadamard signs require a matrix");
                }
                result.hadamard_signs =
                    hadamard_signs(binding, pending.reference.shape[1], name + "@" + input);
                continue;
            }
            if (role == "input_columns") {
                require_gguf_gather(binder, name, input);
                if (!whole_gathers) { continue; }
                if (pending.reference.shape.size() != 2) {
                    throw artifact::ArtifactError(name + "@" + input +
                                                  ": an input gather requires a matrix");
                }
                result.input_columns =
                    input_columns(binding, pending.reference.shape[1], name + "@" + input);
                continue;
            }
            if (role == kRpbhPermutation || role == kRpbhSigns || role == kActivationCodebook ||
                role == kActivationCodes) {
                if (result.rpbh) { continue; }
                if (pending.reference.shape.size() != 2) {
                    throw artifact::ArtifactError(name + "@" + input +
                                                  ": an RPBH input basis requires a matrix");
                }
                result.rpbh = rpbh(use, pending.reference.shape[1], name + "@" + input);
                continue;
            }
            if (role != "activation_input_divisor") {
                throw artifact::ArtifactError(name + "@" + input + ": unknown auxiliary " + role);
            }
            const auto value = binder.values(binding, QType::FP32).scalar_f32();
            if (!std::isfinite(value) || value <= 0) {
                throw artifact::ArtifactError(name + "@" + input +
                                              ": activation divisor must be positive finite FP32");
            }
            result.activation_input_divisor = value;
        }
        if (use.auxiliaries.contains("hadamard_signs") && result.rpbh) {
            throw artifact::ArtifactError(name + "@" + input +
                                          ": a matrix takes its input in one basis, Hadamard signs "
                                          "or RPBH tables");
        }
        if (stq != result.rpbh.has_value()) {
            throw artifact::ArtifactError(name + "@" + input +
                                          ": an STQ matrix requires an RPBH input basis, and no "
                                          "other matrix takes one");
        }
        pending.uses.push_back(std::move(result));
    }
}

WeightId Bindings::hadamard_signs(const artifact::Binding& binding, std::uint64_t width,
                                  const std::string& use) {
    if (width == 0 || width % 1024 != 0) {
        throw artifact::ArtifactError(use + ": Hadamard rotation needs a multiple of 1024 columns");
    }
    std::string key = std::to_string(width);
    for (const auto& part : binding.parts) {
        const auto& object = binder.reader().directory().object(part.object);
        key += "|" + artifact::object_id(object) + ":" + std::to_string(part.begin) + "-" +
               std::to_string(part.end);
    }
    if (const auto found = signs_.find(key); found != signs_.end()) { return found->second; }
    PendingWeight pending;
    pending.reference = binder.binding("hadamard_signs/" + std::to_string(signs_.size()), binding,
                                       {width}, artifact::Residency::Device, QType::BF16);
    for (const auto& part : pending.reference.binding.parts) {
        pending.source_objects.push_back(
            artifact::object_id(binder.reader().directory().object(part.object)));
    }
    const WeightId id{weights.size()};
    weights.push_back(std::move(pending));
    signs_.emplace(std::move(key), id);
    return id;
}

WeightId Bindings::input_columns(const artifact::Binding& binding, std::uint64_t width,
                                 const std::string& use) {
    std::string key = std::to_string(width);
    for (const auto& part : binding.parts) {
        const auto& object = binder.reader().directory().object(part.object);
        key += "|" + artifact::object_id(object) + ":" + std::to_string(part.begin) + "-" +
               std::to_string(part.end);
    }
    if (const auto found = columns_.find(key); found != columns_.end()) { return found->second; }
    PendingWeight pending;
    pending.reference = binder.binding("input_columns/" + std::to_string(columns_.size()), binding,
                                       {width}, artifact::Residency::Device, QType::INT32);
    const auto columns = binder.values(pending.reference.binding, QType::INT32).integers();
    std::vector<bool> seen(width, false);
    for (const auto column : columns) {
        if (column < 0 || std::uint64_t(column) >= width || seen[column]) {
            throw artifact::ArtifactError(use + ": the input gather must permute [0, K)");
        }
        seen[column] = true;
    }
    for (const auto& part : pending.reference.binding.parts) {
        pending.source_objects.push_back(
            artifact::object_id(binder.reader().directory().object(part.object)));
    }
    const WeightId id{weights.size()};
    weights.push_back(std::move(pending));
    columns_.emplace(std::move(key), id);
    return id;
}

WeightId Bindings::rpbh_table(const artifact::Binding& binding, QType format,
                              const std::string& use) {
    if (binding.parts.size() != 1 ||
        binding.elements != binder.reader().geometry(binding.parts.front().object).elements) {
        throw artifact::ArtifactError(use + ": a table of an input basis is one whole object");
    }
    const auto object = binding.parts.front().object;
    const std::pair key{std::string(artifact::object_id(binder.reader().directory().object(object))),
                        format};
    if (const auto found = tables_.find(key); found != tables_.end()) { return found->second; }
    // Matrices that store equal tables of their own share the first one's: an input that several of
    // them read is then turned and quantized once (RpbhInput's comparison).
    const auto stored = binder.values(binding, format).data;
    std::string content(reinterpret_cast<const char*>(stored.data()), stored.size());
    for (const auto extent : binder.reader().geometry(object).shape) {
        content += "|" + std::to_string(extent);
    }
    const auto [same, first] =
        table_contents_.try_emplace({std::move(content), format}, WeightId{weights.size()});
    if (!first) {
        tables_.emplace(key, same->second);
        return same->second;
    }
    PendingWeight pending;
    pending.reference =
        binder.binding("rpbh/" + std::to_string(tables_.size()), binding,
                       binder.reader().geometry(object).shape, artifact::Residency::Device, format);
    pending.source_objects.push_back(key.first);
    const WeightId id{weights.size()};
    weights.push_back(std::move(pending));
    tables_.emplace(key, id);
    return id;
}

std::optional<RpbhUse> Bindings::input_basis(const std::string& name, const std::string& input,
                                             std::uint64_t width) {
    const auto& use = binder.use(name, input);
    if (!use.auxiliaries.contains(std::string(kRpbhPermutation))) { return std::nullopt; }
    return rpbh(use, width, name + "@" + input);
}

std::optional<RpbhUse> Bindings::table_basis(const std::string& name, std::uint64_t width) {
    if (!binder.reader().directory().uses.contains({name, "text/token_row"})) {
        return std::nullopt;
    }
    return input_basis(name, "text/token_row", width);
}

RpbhUse Bindings::rpbh(const artifact::Use& stored, std::uint64_t width, const std::string& use) {
    const auto refuse = [&](const std::string& what) {
        throw artifact::ArtifactError(use + ": " + what);
    };
    const auto role = [&](std::string_view name) -> const artifact::Binding* {
        const auto found = stored.auxiliaries.find(name);
        return found == stored.auxiliaries.end() ? nullptr : &found->second;
    };
    const auto* permutation = role(kRpbhPermutation);
    const auto* signs       = role(kRpbhSigns);
    const auto* codebook    = role(kActivationCodebook);
    const auto* codes       = role(kActivationCodes);
    if (permutation == nullptr || signs == nullptr || (codebook == nullptr) != (codes == nullptr)) {
        refuse("an RPBH input basis needs its permutation and signs, and a codebook its codes");
    }
    RpbhUse out;
    out.permutation   = rpbh_table(*permutation, QType::INT32, use);
    out.signs         = rpbh_table(*signs, QType::INT8, use);
    const auto& shape = at(out.permutation).reference.shape;
    if (shape.size() != 3 || at(out.signs).reference.shape != shape || shape[0] > 2 ||
        shape[1] * shape[2] != width || (shape[2] & (shape[2] - 1)) != 0) {
        refuse("RPBH tables must be [rounds, K / block, block], one or two rounds of blocks of a "
               "power of two over the input's K columns");
    }
    out.rounds = static_cast<std::int32_t>(shape[0]);
    out.block  = static_cast<std::int32_t>(shape[2]);
    if (checked_rotations_.emplace(out.permutation.index, out.signs.index).second) {
        const auto order = binder.values(*permutation, QType::INT32).integers();
        for (std::uint64_t round = 0; round < shape[0]; ++round) {
            std::vector<bool> seen(width, false);
            for (std::uint64_t i = 0; i < width; ++i) {
                const auto column = order[round * width + i];
                if (column < 0 || std::uint64_t(column) >= width || seen[column]) {
                    refuse("an RPBH round must permute [0, K)");
                }
                seen[column] = true;
            }
        }
        const auto values = binder.values(*signs, QType::INT8).data;
        if (!std::all_of(values.begin(), values.end(), [](std::byte value) {
                return value == std::byte{0x01} || value == std::byte{0xFF};
            })) {
            refuse("RPBH signs must be 1 or -1");
        }
    }
    if (codebook == nullptr) { return out; }
    out.codebook      = rpbh_table(*codebook, QType::FP32, use);
    out.codes         = rpbh_table(*codes, QType::INT8, use);
    const auto levels = codes->elements;
    const auto values = binder.values(*codebook, QType::FP32).floats();
    if (levels < 4 || levels > 64 || (levels & (levels - 1)) != 0 || values.size() != levels + 1 ||
        !std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }) ||
        !std::is_sorted(values.begin(), values.end() - 2)) {
        refuse("an activation codebook must be 4 to 64 levels, a power of two, as their ascending "
               "boundaries, the scale of the codes and the norm's epsilon");
    }
    out.levels     = static_cast<std::int32_t>(levels);
    out.code_scale = values[levels - 1];
    out.eps        = values[levels];
    if (out.code_scale <= 0 || out.eps < 0) {
        refuse("an activation codebook's scale must be positive and its epsilon not negative");
    }
    return out;
}

WeightId Bindings::gather_piece(const artifact::Binding& gather,
                                const std::vector<std::pair<std::uint64_t, std::uint64_t>>& columns,
                                std::uint64_t base, std::size_t rank, const std::string& use) {
    std::string key = std::to_string(rank) + "|" + std::to_string(base);
    for (const auto& part : gather.parts) {
        key += "|" + binder.object_id(part.object) + ":" + std::to_string(part.begin) + "-" +
               std::to_string(part.end);
    }
    for (const auto& [begin, end] : columns) {
        key += "|" + std::to_string(begin) + "-" + std::to_string(end);
    }
    if (const auto found = gather_pieces_.find(key); found != gather_pieces_.end()) {
        return found->second;
    }
    // The selected entries, then their check: less `base`, they must permute [0, width).
    const auto order = binder.values(gather, QType::INT32).integers();
    std::uint64_t width = 0;
    std::vector<bool> seen;
    for (const auto& [begin, end] : columns) { width += end - begin; }
    seen.assign(width, false);
    for (const auto& [begin, end] : columns) {
        for (std::uint64_t column = begin; column < end; ++column) {
            const auto local = static_cast<std::uint64_t>(order[column]) - base;
            if (local >= width || seen[local]) {
                throw artifact::ArtifactError(use + ": the piece's gather must permute its columns");
            }
            seen[local] = true;
        }
    }
    if (base > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw artifact::ArtifactError(use + ": the gather base exceeds int32");
    }
    artifact::Binding binding;
    std::uint64_t logical = 0;
    for (const auto& part : gather.parts) {
        const std::uint64_t count = part.end - part.begin;
        artifact::ObjectSelection selection{.rows = {{0, 1}}, .columns = {},
                                            .rebase = static_cast<std::int32_t>(base)};
        for (const auto& [begin, end] : columns) {
            const std::uint64_t lo = std::max(begin, logical);
            const std::uint64_t hi = std::min(end, logical + count);
            if (lo < hi) {
                selection.columns.emplace_back(part.begin + lo - logical, part.begin + hi - logical);
            }
        }
        logical += count;
        if (selection.columns.empty()) { continue; }
        const artifact::ObjectHandle handle =
            binder.select_device(part.object, std::move(selection), rank);
        const auto elements = binder.geometry(handle).elements;
        binding.parts.push_back({handle, 0, elements});
        binding.elements += elements;
    }
    PendingWeight pending;
    pending.reference = {"input_columns/piece" + std::to_string(gather_pieces_.size()),
                         {width}, std::move(binding), artifact::Residency::Device};
    for (const auto& part : pending.reference.binding.parts) {
        pending.source_objects.push_back(binder.object_id(part.object));
    }
    pending.rank = rank;
    const WeightId id{weights.size()};
    weights.push_back(std::move(pending));
    gather_pieces_.emplace(std::move(key), id);
    return id;
}

WeightId Bindings::direct(std::string name, artifact::Shape shape, QType format,
                          artifact::Residency residency) {
    return parameter(std::move(name), std::move(shape), {}, format, residency);
}

void Bindings::evict(WeightId id, std::uint32_t rank) {
    const auto& parameter = at(id);
    if (parameter.reference.residency != artifact::Residency::Device) {
        throw artifact::ArtifactError(parameter.reference.name +
                                      ": only a device parameter can be evictable");
    }
    for (const auto& part : parameter.reference.binding.parts) {
        binder.evict_device(part.object, rank);
    }
}

void Bindings::place(WeightId id, std::size_t rank) {
    // Rank 0 is recorded too, so an object shared between a rank-0 layer and a later stage's layer
    // is refused as a conflicting placement instead of silently living on one of them.
    const auto& parameter = at(id);
    if (parameter.reference.residency == artifact::Residency::Device) {
        for (const auto& part : parameter.reference.binding.parts) {
            binder.device_rank(part.object, rank);
        }
    }
    weights.at(id.index).rank = rank;
}

bool Bindings::transcode(WeightId id, QType target, std::string_view option) {
    const auto& parameter = at(id);
    bool requested        = false;
    for (const auto& part : parameter.reference.binding.parts) {
        const auto geometry = binder.geometry(part.object);
        if (geometry.format == target) { continue; }
        if (geometry.layout != QuantLayout::RowSplit ||
            !artifact::row_split_transcode_supported(geometry.format, target)) {
            throw std::invalid_argument(std::string(option) + " requires " +
                                        parameter.reference.name +
                                        " to be stored as row-split Q8_G32");
        }
        binder.transcode_device(part.object, target);
        requested = true;
    }
    return requested;
}

std::vector<BoundWeight> resolve_weights(std::vector<PendingWeight>&& pending,
                                         const artifact::MaterializedArtifact& materialized) {
    std::vector<BoundWeight> out;
    out.reserve(pending.size());
    for (auto& item : pending) {
        // Disk expert parameters retain geometry in NativeExpertSources. They have no resident
        // WeightInput and are never passed to a resident Op preparation routine.
        auto view = item.reference.residency == artifact::Residency::Values
                        ? WeightView{item.reference.shape, {}}
                        : artifact::bind_view(item.reference, materialized);
        out.push_back({std::move(item.reference.name), std::move(item.source_objects),
                       std::move(view), std::move(item.uses), item.rank});
    }
    return out;
}

} // namespace ninfer::models::qwen3_5::loading
