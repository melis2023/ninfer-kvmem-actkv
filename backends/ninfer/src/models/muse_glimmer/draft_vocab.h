#pragma once

#include <cstdint>
#include <vector>

namespace ninfer::models::muse_glimmer {

// The DFlash2 draft-vocabulary shortlist for Muse Glimmer's tokenizer: the most frequent tokens
// of a mixed English/code/Chinese corpus, all 256 byte tokens and the model's control tokens,
// sorted ascending by token id.
[[nodiscard]] std::vector<std::int32_t> dflash2_shortlist_tokens();

} // namespace ninfer::models::muse_glimmer
