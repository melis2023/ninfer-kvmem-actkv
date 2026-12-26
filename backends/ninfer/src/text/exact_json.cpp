#include "text/exact_json.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace ninfer::text {
namespace {

using Json = nlohmann::ordered_json;

// The significant digits of a number's text.
std::string significant(std::string_view number) {
    std::string out;
    for (const char byte : number.substr(0, number.find_first_of("eE"))) {
        if (byte >= '0' && byte <= '9' && (byte != '0' || !out.empty())) { out.push_back(byte); }
    }
    while (!out.empty() && out.back() == '0') { out.pop_back(); }
    return out;
}

class Builder final : public nlohmann::json_sax<Json> {
public:
    Json root;

    bool null() override { return add(nullptr); }
    bool boolean(bool value) override { return add(value); }
    bool number_integer(number_integer_t value) override { return add(value); }
    bool number_unsigned(number_unsigned_t value) override { return add(value); }
    bool number_float(number_float_t value, const string_t& written) override {
        // An integer arrives here when it does not fit 64 bits.
        if (written.find_first_of(".eE") != std::string::npos &&
            significant(written) == significant(Json(value).dump())) {
            return add(value);
        }
        return add(Json::binary(std::vector<std::uint8_t>(written.begin(), written.end())));
    }
    bool string(string_t& value) override { return add(std::move(value)); }
    bool binary(binary_t&) override { return false; }
    bool start_object(std::size_t) override { return open(Json::object()); }
    bool key(string_t& name) override {
        member_ = &(*open_.back())[name];
        return true;
    }
    bool end_object() override { return close(); }
    bool start_array(std::size_t) override { return open(Json::array()); }
    bool end_array() override { return close(); }
    bool parse_error(std::size_t, const std::string&, const Json::exception&) override {
        return false;
    }

private:
    bool add(Json value) {
        (void)place(std::move(value));
        return true;
    }
    Json* place(Json value) {
        if (open_.empty()) {
            root = std::move(value);
            return &root;
        }
        if (open_.back()->is_array()) {
            open_.back()->push_back(std::move(value));
            return &open_.back()->back();
        }
        *member_ = std::move(value);
        return member_;
    }
    bool open(Json value) {
        open_.push_back(place(std::move(value)));
        return true;
    }
    bool close() {
        open_.pop_back();
        return true;
    }

    std::vector<Json*> open_; // an open value's parent does not change before it closes
    Json* member_ = nullptr;
};

bool keeps_number(const Json& value) {
    return value.is_binary() ||
           (value.is_structured() && std::any_of(value.begin(), value.end(), keeps_number));
}

void write(const Json& value, Json::error_handler_t errors, std::string& out) {
    if (const auto number = exact_number(value)) {
        out += *number;
    } else if (value.is_structured()) {
        out.push_back(value.is_object() ? '{' : '[');
        const char* separator = "";
        for (const auto& item : value.items()) {
            out += std::exchange(separator, ",");
            if (value.is_object()) { out += Json(item.key()).dump(-1, ' ', false, errors) + ":"; }
            write(item.value(), errors, out);
        }
        out.push_back(value.is_object() ? '}' : ']');
    } else {
        out += value.dump(-1, ' ', false, errors);
    }
}

} // namespace

bool nests_too_deep(std::string_view json, std::size_t levels) noexcept {
    std::size_t depth = 0;
    for (std::size_t i = 0; i < json.size(); ++i) {
        const char c = json[i];
        if (c == '[' || c == '{') {
            if (++depth > levels) { return true; }
        } else if (c == ']' || c == '}') {
            if (depth > 0) { --depth; }
        } else if (c == '"') {
            // To the string's end: a quote behind an even number of backslashes
            for (++i;; ++i) {
                i = json.find('"', i);
                if (i == std::string_view::npos) { return false; }
                std::size_t escapes = 0;
                while (json[i - 1 - escapes] == '\\') { ++escapes; }
                if (escapes % 2 == 0) { break; }
            }
        }
    }
    return false;
}

Json parse_exact_json(std::string_view text) {
    if (nests_too_deep(text)) { return Json(Json::value_t::discarded); }
    Builder builder;
    if (!Json::sax_parse(text.begin(), text.end(), &builder)) {
        return Json(Json::value_t::discarded);
    }
    return std::move(builder.root);
}

std::optional<std::string_view> exact_number(const Json& value) {
    if (!value.is_binary()) { return std::nullopt; }
    const auto& bytes = value.get_binary();
    return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

std::string dump_exact_json(const Json& value, Json::error_handler_t errors) {
    if (!keeps_number(value)) { return value.dump(-1, ' ', false, errors); }
    std::string out;
    write(value, errors, out);
    return out;
}

} // namespace ninfer::text
