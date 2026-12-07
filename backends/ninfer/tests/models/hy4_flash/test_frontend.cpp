// Host unit tests for Tencent Hy4-Flash frontend dialect (tool-call decoder, markup parsing) and
// Engram n-gram hasher determinism.

#include "models/hy4_flash/engram.h"
#include "models/qwen3_5/frontend/hy4_output.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"

#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer::models::qwen3_5::frontend;
using namespace ninfer::models::hy4_flash;

void require(bool cond, const char* msg) {
    if (!cond) { throw std::runtime_error(msg); }
}

void test_hy4_tool_decoder() {
    auto contract = std::make_shared<ToolCallOutputContract>();
    const std::string payload =
        "Let me check.\n"
        "<tool_calls:opensource>"
        "<tool_call:opensource>get_weather"
        "<arg_key:opensource>city</arg_key:opensource>"
        "<arg_value:opensource>Tokyo</arg_value:opensource>"
        "<arg_key:opensource>days</arg_key:opensource>"
        "<arg_value:opensource>3</arg_value:opensource>"
        "</tool_call:opensource>"
        "<tool_call:opensource>get_time"
        "<arg_key:opensource>tz</arg_key:opensource>"
        "<arg_value:opensource>Asia/Tokyo</arg_value:opensource>"
        "</tool_call:opensource>"
        "</tool_calls:opensource>";

    // Single-shot parse
    std::vector<ninfer::GeneratedToolCall> calls;
    ninfer::ToolCallParseDiagnostics diag;
    const auto open_pos = payload.find(kHy4CallsOpen);
    const auto inner    = std::string_view(payload).substr(
        open_pos + kHy4CallsOpen.size(),
        payload.find(kHy4CallsClose) - (open_pos + kHy4CallsOpen.size()));
    require(parse_hy4_calls(inner, *contract, calls, diag), "parse_hy4_calls failed");
    require(calls.size() == 2, "expected 2 parsed tool calls");
    require(calls[0].name == "get_weather", "first tool call name mismatch");
    require(calls[0].arguments_json.find("\"city\":\"Tokyo\"") != std::string::npos,
            "missing city arg");
    require(calls[0].arguments_json.find("\"days\":3") != std::string::npos,
            "missing numeric days arg");
    require(calls[1].name == "get_time", "second tool call name mismatch");

    // Incremental byte-by-byte streaming through Hy4ToolCallDecoder
    Hy4ToolCallDecoder dec(contract);
    std::string content;
    for (std::size_t i = 0; i < payload.size(); ++i) {
        content += dec.feed(std::string_view(payload).substr(i, 1));
    }
    auto tail = dec.finish();
    content += tail.content;
    require(content == "Let me check.\n", "streamed content mismatch");
    require(tail.tool_calls.size() == 2, "streamed tool call count mismatch");
    require(tail.tool_calls[0].name == "get_weather" && tail.tool_calls[1].name == "get_time",
            "streamed tool call names mismatch");
}

void test_engram_hasher() {
    EngramHash cfg;
    cfg.layers      = {1, 11};
    cfg.layer_rows  = {420, 500};
    cfg.total_rows  = 920;
    cfg.ngram_size  = 3;
    cfg.heads       = 2;
    cfg.head_dim    = 32;
    cfg.pad_id      = 0;
    cfg.multipliers = {{13, 29, 47}, {17, 31, 53}};
    cfg.primes      = {{101, 103, 107, 109}, {113, 127, 131, 137}};
    cfg.offsets     = {{0, 101, 204, 311}, {420, 533, 660, 791}};

    std::vector<std::int32_t> tok_map = {5, 7, -1, 11, 13};
    EngramHasher hasher(cfg, tok_map);
    require(hasher.columns() == 4, "expected 4 columns for ngram_size=3, heads=2");
    require(hasher.rows_per_token() == 8, "expected 8 rows_per_token");

    EngramHasher::History h1;
    std::vector<std::int32_t> seq = {0, 1, 2, 3, 4};
    std::vector<std::uint64_t> ids(seq.size() * hasher.rows_per_token());
    std::vector<std::uint8_t> valid(seq.size());
    hasher.rows(h1, seq, ids.data(), valid.data(), true);
    require(valid[0] == 1 && valid[1] == 1 && valid[2] == 0 && valid[3] == 1 && valid[4] == 1,
            "dead token mask mismatch");
    for (std::uint64_t id : ids) { require(id < cfg.total_rows, "row id out of range"); }

    // Incremental 1-token calls must reproduce batch call bit-for-bit
    EngramHasher::History h2;
    std::vector<std::uint64_t> inc(seq.size() * hasher.rows_per_token());
    std::vector<std::uint8_t> inc_v(seq.size());
    for (std::size_t t = 0; t < seq.size(); ++t) {
        hasher.rows(h2, std::span<const std::int32_t>(seq.data() + t, 1),
                    inc.data() + t * hasher.rows_per_token(), inc_v.data() + t, true);
    }
    require(ids == inc && valid == inc_v, "incremental vs batch EngramHasher mismatch");
}

} // namespace

int main() {
    try {
        test_hy4_tool_decoder();
        test_engram_hasher();
        std::cout << "hy4_flash_frontend_test: PASS\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
