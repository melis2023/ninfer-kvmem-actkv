#pragma once

#include <nlohmann/json.hpp>

#include <string>

namespace ninfer::serve {

// A response body as compact JSON text. Bytes that are not UTF-8 become U+FFFD: a response must
// not fail for the text it carries.
template <class Json>
[[nodiscard]] std::string dump_response(const Json& value) {
    return value.dump(-1, ' ', false, Json::error_handler_t::replace);
}

} // namespace ninfer::serve
