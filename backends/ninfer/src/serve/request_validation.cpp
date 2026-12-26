#include "serve/request_validation.h"

#include "text/bad_words.h"
#include "text/banned_scripts.h"
#include "text/exact_json.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::serve {

[[noreturn]] void bad_request(std::string message, std::string param, std::string code) {
    ApiError error;
    error.status  = 400;
    error.type    = "invalid_request_error";
    error.message = std::move(message);
    error.param   = std::move(param);
    error.code    = std::move(code);
    throw ApiException(std::move(error));
}

void refuse_deep_json(std::string_view json, const std::string& what, const std::string& param) {
    if (!text::nests_too_deep(json)) { return; }
    bad_request(what + " nests arrays and objects more than " +
                    std::to_string(text::kMaxJsonNesting) + " levels deep",
                param);
}

void settle_image_details(std::vector<ChatTurn>& turns, const RequestLimits& limits,
                          const std::string& param, const std::string& field) {
    for (ChatTurn& turn : turns) {
        for (ContentPart& part : turn.content) {
            if (part.unknown_image_detail.empty()) { continue; }
            if (!limits.lenient_image_detail) {
                bad_request(field + "='" + part.unknown_image_detail +
                                "' is not one of 'auto', 'low' or 'high'",
                            param, "image_detail_not_supported");
            }
            part.unknown_image_detail.clear();
        }
    }
}

std::optional<int> optional_int(const RequestJson& object, const char* key) {
    if (!object.contains(key) || object.at(key).is_null()) { return std::nullopt; }
    const RequestJson& value = object.at(key);
    if (!value.is_number_integer()) { bad_request(std::string(key) + " must be an integer", key); }
    if (value.is_number_unsigned()) {
        const std::uint64_t converted = value.get<std::uint64_t>();
        if (converted > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
            bad_request(std::string(key) + " is out of range", key);
        }
        return static_cast<int>(converted);
    }
    const std::int64_t converted = value.get<std::int64_t>();
    if (converted < std::numeric_limits<int>::min() ||
        converted > std::numeric_limits<int>::max()) {
        bad_request(std::string(key) + " is out of range", key);
    }
    return static_cast<int>(converted);
}

std::optional<double> optional_number(const RequestJson& object, const char* key) {
    if (!object.contains(key) || object.at(key).is_null()) { return std::nullopt; }
    if (!object.at(key).is_number()) { bad_request(std::string(key) + " must be a number", key); }
    const double value = object.at(key).get<double>();
    if (!std::isfinite(value)) { bad_request(std::string(key) + " must be finite", key); }
    return value;
}

bool optional_bool(const RequestJson& object, const char* key, bool fallback) {
    if (!object.contains(key) || object.at(key).is_null()) { return fallback; }
    if (!object.at(key).is_boolean()) { bad_request(std::string(key) + " must be a boolean", key); }
    return object.at(key).get<bool>();
}

std::optional<std::string> parse_graft_field(const RequestJson& body) {
    if (!body.contains("graft") || body.at("graft").is_null()) { return std::nullopt; }
    if (!body.at("graft").is_string()) { bad_request("graft must be a string or null", "graft"); }
    return body.at("graft").get<std::string>();
}

std::optional<std::vector<ninfer::LoraScale>> parse_lora_field(const RequestJson& body) {
    if (!body.contains("lora") || body.at("lora").is_null()) { return std::nullopt; }
    const RequestJson& entries = body.at("lora");
    if (!entries.is_array()) { bad_request("lora must be an array", "lora"); }
    if (entries.size() > ninfer::kMaximumLoraAdapters) {
        bad_request("lora lists more adapters than a server loads", "lora");
    }
    std::vector<ninfer::LoraScale> out;
    out.reserve(entries.size());
    for (const RequestJson& entry : entries) {
        if (!entry.is_object() || !entry.contains("id") || !entry.contains("scale")) {
            bad_request("each lora entry must be an object with id and scale", "lora");
        }
        const RequestJson& id    = entry.at("id");
        const RequestJson& scale = entry.at("scale");
        if (!id.is_number_integer() || id.get<std::int64_t>() < 0 ||
            id.get<std::int64_t>() >= static_cast<std::int64_t>(ninfer::kMaximumLoraAdapters)) {
            bad_request("lora id must be the index of a loaded adapter", "lora");
        }
        if (!scale.is_number() || !std::isfinite(scale.get<double>())) {
            bad_request("lora scale must be a finite number", "lora");
        }
        out.push_back(ninfer::LoraScale{.id    = static_cast<std::uint32_t>(id.get<std::int64_t>()),
                                        .scale = static_cast<float>(scale.get<double>())});
    }
    return out;
}

std::vector<std::string> parse_bad_words_field(const RequestJson& body) {
    if (!body.contains("bad_words") || body.at("bad_words").is_null()) { return {}; }
    const RequestJson& field = body.at("bad_words");
    if (!field.is_array()) {
        bad_request("bad_words must be an array of strings", "bad_words", "invalid_bad_words");
    }
    std::vector<std::string> words;
    words.reserve(field.size());
    for (const RequestJson& value : field) {
        if (!value.is_string()) {
            bad_request("bad_words entries must be strings", "bad_words", "invalid_bad_words");
        }
        words.push_back(value.get<std::string>());
    }
    try {
        return text::normalize_bad_words(words);
    } catch (const std::invalid_argument& e) {
        bad_request(e.what(), "bad_words", "invalid_bad_words");
    }
}

std::optional<std::vector<std::string>> parse_banned_scripts_field(const RequestJson& body) {
    if (!body.contains("banned_scripts") || body.at("banned_scripts").is_null()) {
        return std::nullopt;
    }
    const RequestJson& field = body.at("banned_scripts");
    if (!field.is_array()) {
        bad_request("banned_scripts must be an array of strings", "banned_scripts",
                    "invalid_banned_scripts");
    }
    std::vector<std::string> names;
    names.reserve(field.size());
    for (const RequestJson& value : field) {
        if (!value.is_string()) {
            bad_request("banned_scripts entries must be strings", "banned_scripts",
                        "invalid_banned_scripts");
        }
        names.push_back(value.get<std::string>());
    }
    try {
        return text::normalize_banned_scripts(names);
    } catch (const std::invalid_argument& e) {
        bad_request(e.what(), "banned_scripts", "invalid_banned_scripts");
    }
}

std::optional<std::uint32_t> parse_thinking_budget_field(const RequestJson& body) {
    const std::optional<int> budget = optional_int(body, "thinking_budget");
    if (!budget) { return std::nullopt; }
    if (*budget < 1) { bad_request("thinking_budget must be a positive integer", "thinking_budget"); }
    return static_cast<std::uint32_t>(*budget);
}

bool valid_tool_name(std::string_view name, std::size_t maximum_length) noexcept {
    if (name.empty() || name.size() > maximum_length) { return false; }
    for (const unsigned char character : name) {
        if (std::isalnum(character) == 0 && character != '_' && character != '-') { return false; }
    }
    return true;
}

const char* request_json_type_name(const RequestJson& value) noexcept {
    switch (value.type()) {
    case RequestJson::value_t::null: return "null";
    case RequestJson::value_t::object: return "object";
    case RequestJson::value_t::array: return "array";
    case RequestJson::value_t::string: return "string";
    case RequestJson::value_t::boolean: return "boolean";
    case RequestJson::value_t::number_integer:
    case RequestJson::value_t::number_unsigned:
    case RequestJson::value_t::number_float: return "number";
    case RequestJson::value_t::binary: return "binary";
    case RequestJson::value_t::discarded: return "discarded";
    }
    return "value";
}

std::string ascii_preview(std::string_view value, std::size_t limit) {
    static constexpr char kHexDigits[] = "0123456789abcdef";
    std::string out;
    out.reserve(value.size() < limit ? value.size() : limit);
    std::size_t shown = 0;
    for (const unsigned char character : value) {
        if (shown == limit) {
            out += "...";
            break;
        }
        if (character >= 0x20 && character <= 0x7e) {
            out.push_back(static_cast<char>(character));
        } else {
            out += "\\x";
            out.push_back(kHexDigits[character >> 4]);
            out.push_back(kHexDigits[character & 0x0f]);
        }
        ++shown;
    }
    return out;
}

std::optional<SamplingParams> parse_post_thinking(const RequestJson& body) {
    if (!body.contains("post_thinking") || body.at("post_thinking").is_null()) {
        return std::nullopt;
    }
    const RequestJson& object = body.at("post_thinking");
    if (!object.is_object()) { bad_request("post_thinking must be an object", "post_thinking"); }
    static constexpr std::string_view kFields[] = {
        "temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "seed"};
    for (const auto& [key, value] : object.items()) {
        (void)value;
        if (std::find(std::begin(kFields), std::end(kFields), key) == std::end(kFields)) {
            bad_request("post_thinking." + key + " is not a sampling field", "post_thinking");
        }
    }
    const auto ranged = [&](const char* key, double low, double high) {
        const std::optional<double> value = optional_number(object, key);
        if (value && !(*value >= low && *value <= high)) {
            bad_request(std::string("post_thinking.") + key + " is out of range",
                        std::string("post_thinking.") + key);
        }
        return value;
    };
    constexpr double kLargest = std::numeric_limits<float>::max();
    SamplingParams out;
    out.temperature       = ranged("temperature", 0.0, kLargest);
    out.top_p             = ranged("top_p", 0.0, 1.0);
    out.min_p             = ranged("min_p", 0.0, 1.0);
    out.presence_penalty  = ranged("presence_penalty", -kLargest, kLargest);
    out.frequency_penalty = ranged("frequency_penalty", -kLargest, kLargest);
    out.top_k             = optional_int(object, "top_k");
    if (out.top_k && *out.top_k < 0) {
        bad_request("post_thinking.top_k must not be negative", "post_thinking.top_k");
    }
    if (out.top_k) { out.top_k = clamp_request_top_k(*out.top_k); }
    if (object.contains("seed") && !object.at("seed").is_null()) {
        const RequestJson& seed = object.at("seed");
        if (!seed.is_number_integer()) {
            bad_request("post_thinking.seed must be an integer", "post_thinking.seed");
        }
        out.seed = seed.is_number_unsigned() ? seed.get<std::uint64_t>()
                                             : static_cast<std::uint64_t>(seed.get<std::int64_t>());
    }
    return out;
}

} // namespace ninfer::serve
