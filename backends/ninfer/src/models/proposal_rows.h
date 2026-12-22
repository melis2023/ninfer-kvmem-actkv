#pragma once

#include "artifact/reader.h"

#include <string_view>

namespace ninfer::models {

// A proposal head converted from a head imported in its source's own encoding holds that head's
// encoded rows (tools/convert/proposal.py): the drafts can then read the rows from the head itself
// through an output-row gather (Weight::output_rows) and leave the copy in the file.

// Whether `proposal/head` and `text/output_head` are whole objects of one GGUF block type whose
// vector kernels gather output rows (every type but PTQ1_0), over one input width, the proposal
// no taller than the head, with `proposal/token_ids` a whole INT32 object of the proposal's rows,
// and the head declares a Use of the drafts' `input` (mtp/final_hidden, dflash2/final_hidden):
// the layout in which the proposal can be the head's rows. Reads nothing.
[[nodiscard]] bool proposal_head_layout(const artifact::Reader& reader, std::string_view input);

enum class ProposalRowCheck {
    // 64 rows spread over the proposal: a few kilobytes read, for startup sizing.
    Sampled,
    // Every row: the proposal's bytes held in host memory once while the head streams past them.
    Every,
};

// Whether the layout holds and the proposal's rows are, byte for byte, the head's rows that its
// token IDs name (all of them, or the sample `check` names).
[[nodiscard]] bool proposal_reads_head(const artifact::Reader& reader, std::string_view input,
                                       ProposalRowCheck check);

} // namespace ninfer::models
