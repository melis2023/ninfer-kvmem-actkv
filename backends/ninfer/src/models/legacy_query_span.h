#pragma once
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "kvmem/query_policy.hpp"

namespace ninfer::models::qwen3_5::detail {
inline qwen3_5::TokenSpan bounded_memory_query(const PreparedPromptData& prompt, uint32_t limit) {
    const auto source = prompt.memory_query.value_or(qwen3_5::TokenSpan{});
    auto bounded      = kvmem::bounded_query(source.begin, source.count, prompt.token_ids.size(),
                                             limit ? limit : UINT32_MAX);
    for (const auto& item : prompt.vision_items)
        for (const auto& span : item.token_spans)
            if (span.begin <= bounded.begin && bounded.begin < span.begin + span.count)
                bounded.begin = std::min(bounded.end, span.begin + span.count);
    return {bounded.begin, bounded.end - bounded.begin};
}
} // namespace ninfer::models::qwen3_5::detail
