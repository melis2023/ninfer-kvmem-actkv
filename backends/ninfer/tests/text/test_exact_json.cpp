#include "text/exact_json.h"

#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

// The numbers that a 64-bit integer or a double cannot hold keep their digits; everything else is
// what Json::parse gives.
int main() {
    using Json = nlohmann::ordered_json;
    using namespace ninfer::text;
    int failures     = 0;
    const auto check = [&](const std::string& text, const std::string& expected) {
        const std::string got = dump_exact_json(parse_exact_json(text));
        if (got == expected) { return; }
        ++failures;
        std::cerr << text << " came back as " << got << '\n';
    };
    for (const char* text :
         {"18446744073709551616", "-9223372036854775809", "123456789012345678901234567890",
          "0.12345678901234567890123", "1e23", "-1.000000000000000000001e-7", "1e-400",
          "[1,-2,0.5,18446744073709551615,340282366920938463463374607431768211456]",
          R"({"a":{"b":[98765432109876543210,"98765432109876543210",{}]},"c":[],"d":null})",
          R"({"key \"q\"":100000000000000000000,"é":"\n"})", "true", "\"text\"", "{}"}) {
        check(text, text);
    }
    // A number that a double holds is written as before, and a repeated key keeps its last value.
    for (const char* text : {"1.10", "1e2", "0.0", "-0.0", "5e-324", "0.30000000000000004",
                             "9007199254740992.0", R"({"a":1,"b":2,"a":3})"}) {
        check(text, Json::parse(text).dump());
        if (parse_exact_json(text) != Json::parse(text)) {
            ++failures;
            std::cerr << text << " parsed into another value\n";
        }
    }
    for (const char* text : {"", "{", "1e999", "[1,]", "01", "{\"a\":1} x"}) {
        if (!parse_exact_json(text).is_discarded()) {
            ++failures;
            std::cerr << text << " was accepted\n";
        }
    }
    const auto nested = [](std::size_t levels, const std::string& inside) {
        return std::string(levels, '[') + inside + std::string(levels, ']');
    };
    // Brackets in strings nest nothing, behind any number of backslashes and quotes.
    for (const std::string& text :
         {nested(kMaxJsonNesting, "1"), Json(std::string(1000, '[')).dump(),
          nested(kMaxJsonNesting - 1, Json("\\\"[{" + std::string(500, '{')).dump() + ",[]"),
          Json(std::vector<int>(1000)).dump()}) {
        if (nests_too_deep(text) || parse_exact_json(text) != Json::parse(text)) {
            ++failures;
            std::cerr << "refused as too deep: " << text.substr(0, 200) << '\n';
        }
    }
    for (const std::string& text :
         {nested(kMaxJsonNesting + 1, "1"), nested(100000, ""),
          "[" + Json("\\").dump() + "," + nested(kMaxJsonNesting, "") + "]",
          "[" + Json("\"").dump() + "," + nested(kMaxJsonNesting, "{}") + "]"}) {
        if (!nests_too_deep(text) || !parse_exact_json(text).is_discarded()) {
            ++failures;
            std::cerr << "accepted at " << text.size() << " bytes: " << text.substr(0, 200) << '\n';
        }
    }
    if (exact_number(Json(7)) || exact_number(parse_exact_json("7")) ||
        exact_number(parse_exact_json("18446744073709551616")) != "18446744073709551616") {
        ++failures;
        std::cerr << "exact_number\n";
    }
    const std::string broken = dump_exact_json(
        Json{{"n", parse_exact_json("18446744073709551616")}, {"text", "\xff"}},
        Json::error_handler_t::replace);
    if (broken != "{\"n\":18446744073709551616,\"text\":\"\xef\xbf\xbd\"}") {
        ++failures;
        std::cerr << "a byte that is not UTF-8: " << broken << '\n';
    }
    return failures == 0 ? 0 : 1;
}
