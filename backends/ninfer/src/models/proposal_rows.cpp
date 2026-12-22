#include "models/proposal_rows.h"

#include "core/qtype.h"
#include "core/weight_view.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models {
namespace {

// The part of a parameter that binds one whole object, or null.
const artifact::Part* whole_object(const artifact::Reader& reader, std::string_view name) {
    const auto& bindings = reader.directory().bindings;
    const auto found     = bindings.find(name);
    if (found == bindings.end() || found->second.parts.size() != 1) { return nullptr; }
    const artifact::Part& part = found->second.parts.front();
    return part.begin == 0 && part.end == found->second.elements &&
                   reader.geometry(part.object).elements == found->second.elements
               ? &part
               : nullptr;
}

} // namespace

bool proposal_head_layout(const artifact::Reader& reader, std::string_view input) {
    const artifact::Part* proposal = whole_object(reader, "proposal/head");
    const artifact::Part* head     = whole_object(reader, "text/output_head");
    const artifact::Part* ids      = whole_object(reader, "proposal/token_ids");
    if (proposal == nullptr || head == nullptr || ids == nullptr ||
        !reader.directory().uses.contains(
            std::pair<std::string, std::string>{"text/output_head", std::string(input)})) {
        return false;
    }
    const WeightGeometry& p = reader.geometry(proposal->object);
    const WeightGeometry& h = reader.geometry(head->object);
    const WeightGeometry& t = reader.geometry(ids->object);
    return is_gguf(p.format) && p.format != QType::GGUF_PTQ1_0 && p.format == h.format &&
           p.layout == h.layout && p.shape.size() == 2 && h.shape.size() == 2 &&
           p.shape[1] == h.shape[1] && p.shape[0] <= h.shape[0] &&
           p.shape[1] % gguf_block_shape(p.format).elements == 0 && t.format == QType::INT32 &&
           t.elements == p.shape[0];
}

bool proposal_reads_head(const artifact::Reader& reader, std::string_view input,
                         ProposalRowCheck check) {
    if (!proposal_head_layout(reader, input)) { return false; }
    const auto& directory         = reader.directory();
    const auto proposal_object    = whole_object(reader, "proposal/head")->object;
    const auto head_object        = whole_object(reader, "text/output_head")->object;
    const auto ids_object         = whole_object(reader, "proposal/token_ids")->object;
    const std::uint64_t proposal_at = directory.tensor(proposal_object).offset;
    const std::uint64_t head_at   = directory.tensor(head_object).offset;
    const WeightGeometry& stored  = reader.geometry(proposal_object);
    const std::uint64_t rows      = stored.shape[0];
    const std::uint64_t head_rows = reader.geometry(head_object).shape[0];
    const auto block              = gguf_block_shape(stored.format);
    const std::uint64_t row_bytes = stored.shape[1] / block.elements * block.bytes;

    std::vector<std::int32_t> tokens(rows);
    reader.read_into(directory.tensor(ids_object).offset, std::as_writable_bytes(std::span(tokens)));
    for (const std::int32_t token : tokens) {
        if (token < 0 || std::uint64_t(token) >= head_rows) { return false; }
    }

    if (check == ProposalRowCheck::Sampled) {
        constexpr std::uint64_t kSamples = 64;
        std::vector<std::byte> mine(row_bytes), theirs(row_bytes);
        for (std::uint64_t i = 0; i < std::min(kSamples, rows); ++i) {
            const std::uint64_t r = i * rows / std::min(kSamples, rows);
            reader.read_into(proposal_at + r * row_bytes, mine);
            reader.read_into(head_at + std::uint64_t(tokens[r]) * row_bytes, theirs);
            if (mine != theirs) { return false; }
        }
        return true;
    }

    // The proposal whole, the head in runs in its own order, each of its rows that the proposal
    // lists compared with the proposal's copy.
    const std::vector<std::byte> proposal = reader.read_range(proposal_at, rows * row_bytes);
    std::vector<std::pair<std::int32_t, std::uint32_t>> order(rows);
    for (std::uint64_t r = 0; r < rows; ++r) { order[r] = {tokens[r], std::uint32_t(r)}; }
    std::sort(order.begin(), order.end());
    constexpr std::uint64_t kRunBytes = std::uint64_t(64) << 20;
    const std::uint64_t run_rows      = std::max<std::uint64_t>(1, kRunBytes / row_bytes);
    std::vector<std::byte> run(std::min(head_rows, run_rows) * row_bytes);
    auto next = order.begin();
    while (next != order.end()) {
        const std::uint64_t first = std::uint64_t(next->first);
        const std::uint64_t n     = std::min(run_rows, head_rows - first);
        reader.read_into(head_at + first * row_bytes, std::span(run).first(n * row_bytes));
        for (; next != order.end() && std::uint64_t(next->first) < first + n; ++next) {
            if (std::memcmp(run.data() + (std::uint64_t(next->first) - first) * row_bytes,
                            proposal.data() + std::uint64_t(next->second) * row_bytes,
                            row_bytes) != 0) {
                return false;
            }
        }
    }
    return true;
}

} // namespace ninfer::models
