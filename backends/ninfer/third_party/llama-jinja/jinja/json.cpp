#include "value.h"

#include <nlohmann/json.hpp>

#include <charconv>

namespace jinja {
namespace {

// The shortest text that reads back as `number`, laid out as Python's repr() does: an exponent
// below 1e-4 and from 1e16, a fraction otherwise.
std::string float_text(double number) {
    char buffer[32];
    const auto written =
        std::to_chars(buffer, buffer + sizeof(buffer), number, std::chars_format::scientific);
    std::string text(buffer, written.ptr); // -d.ddde+dd
    const size_t mark  = text.find('e');
    const int exponent = std::stoi(text.substr(mark + 1));
    if (exponent < -4 || exponent >= 16) return text;
    text.resize(mark);
    const size_t first = text.starts_with('-') ? 1 : 0;
    std::erase(text, '.');
    if (exponent < 0) {
        text.insert(first, "0." + std::string(static_cast<size_t>(-exponent - 1), '0'));
        return text;
    }
    const size_t point = first + 1 + static_cast<size_t>(exponent);
    if (text.size() <= point) text.append(point - text.size() + 1, '0');
    return text.insert(point, ".");
}

std::string json_float(double number) {
    if (std::isnan(number)) return "NaN";
    if (std::isinf(number)) return number < 0 ? "-Infinity" : "Infinity";
    return float_text(number);
}

void write_json(std::ostringstream& out, const value& input, int level, int indent,
                std::string_view item_separator, std::string_view key_separator, bool ensure_ascii,
                bool sort_keys, std::vector<const value_t*>& ancestors) {
    using Json = nlohmann::ordered_json;
    if (is_val<value_none>(input))
        out << "null";
    else if (is_val<value_bool>(input))
        out << (input->as_bool() ? "true" : "false");
    else if (is_val<value_int>(input))
        out << input->as_string().str();
    else if (is_val<value_float>(input))
        out << json_float(input->as_float());
    else if (is_val<value_string>(input)) {
        out << Json(input->as_string().str()).dump(-1, ' ', ensure_ascii);
    } else if (is_val<value_array>(input) || is_val<value_object>(input)) {
        if (std::find(ancestors.begin(), ancestors.end(), input.get()) != ancestors.end()) {
            throw std::runtime_error("Circular value cannot be serialized to JSON");
        }
        ancestors.push_back(input.get());
        const bool object = is_val<value_object>(input);
        auto entries      = input->val_obj;
        if (object && sort_keys) {
            std::stable_sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
                return value_compare(a.first, b.first, lt);
            });
        }
        const auto size = object ? entries.size() : input->val_arr.size();
        out << (object ? '{' : '[');
        for (size_t i = 0; i < size; ++i) {
            if (i) out << item_separator;
            if (indent >= 0) out << '\n' << std::string((level + 1) * indent, ' ');
            if (object) {
                const auto& key = entries[i].first;
                std::string name;
                if (is_val<value_string>(key))
                    name = key->as_string().str();
                else if (is_val<value_bool>(key))
                    name = key->as_bool() ? "true" : "false";
                else if (key->is_none())
                    name = "null";
                else if (is_val<value_float>(key))
                    name = json_float(key->as_float());
                else if (key->is_numeric())
                    name = key->as_string().str();
                else
                    throw std::runtime_error("Invalid JSON object key: " + key->type());
                out << Json(name).dump(-1, ' ', ensure_ascii) << key_separator;
            }
            write_json(out, object ? entries[i].second : input->val_arr[i], level + 1, indent,
                       item_separator, key_separator, ensure_ascii, sort_keys, ancestors);
        }
        if (size && indent >= 0) out << '\n' << std::string(level * indent, ' ');
        out << (object ? '}' : ']');
        ancestors.pop_back();
    } else {
        throw std::runtime_error("Cannot serialize " + input->type() + " to JSON");
    }
}

} // namespace

string value_float_t::as_string() const {
    if (std::isnan(val_flt)) return std::string("nan");
    if (std::isinf(val_flt)) return std::string(val_flt < 0 ? "-inf" : "inf");
    return float_text(val_flt);
}

std::string value_to_json(const value& input, int indent, std::string_view item_separator,
                          std::string_view key_separator, bool ensure_ascii, bool sort_keys) {
    std::ostringstream out;
    std::vector<const value_t*> ancestors;
    write_json(out, input, 0, indent, item_separator, key_separator, ensure_ascii, sort_keys,
               ancestors);
    return out.str();
}

} // namespace jinja
