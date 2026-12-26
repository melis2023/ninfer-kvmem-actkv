#include "runtime.h"
#include "unicode.h"
#include "value.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <time.h>
namespace {
// localtime_r is a POSIX extension not provided by MSVC; emulate it with the
// thread-safe localtime_s (note the reversed argument order).
std::tm* localtime_r(const std::time_t* time, std::tm* result) {
    return ::localtime_s(result, time) == 0 ? result : nullptr;
}
} // namespace
#endif

namespace jinja {

// func_args method implementations

value func_args::get_kwarg(const std::string& key, value default_val) const {
    for (const auto& arg : args) {
        if (is_val<value_kwarg>(arg)) {
            auto* kwarg = cast_val<value_kwarg>(arg);
            if (kwarg->key == key) { return kwarg->val; }
        }
    }
    return default_val;
}

value func_args::get_kwarg_or_pos(const std::string& key, size_t pos) const {
    value val = get_kwarg(key, mk_val<value_undefined>());

    if (val->is_undefined() && pos < count() && !is_val<value_kwarg>(args[pos])) {
        return args[pos];
    }

    return val;
}

value func_args::get_pos(size_t pos) const {
    if (count() > pos) { return args[pos]; }
    throw raised_exception("Function '" + func_name + "' expected at least " +
                           std::to_string(pos + 1) + " arguments, got " + std::to_string(count()));
}

value func_args::get_pos(size_t pos, value default_val) const {
    if (count() > pos) { return args[pos]; }
    return default_val;
}

void func_args::push_back(const value& val) { args.push_back(val); }

void func_args::push_front(const value& val) { args.insert(args.begin(), val); }

const std::vector<value>& func_args::get_args() const { return args; }

func_args func_args::tail(size_t first) const {
    func_args rest(ctx);
    rest.func_name = func_name;
    for (size_t i = first; i < args.size(); ++i) rest.push_back(args[i]);
    return rest;
}

static std::optional<int64_t> slice_bound(const value& val) {
    if (val->is_undefined() || val->is_none()) return std::nullopt;
    return val->as_int();
}

value slice_value(const value& input, const value& start, const value& stop, const value& step,
                  const context& ctx) {
    const auto begin = slice_bound(start);
    const auto end   = slice_bound(stop);
    const auto by    = slice_bound(step).value_or(1);
    if (is_val<value_string>(input)) {
        return mk_val<value_string>(input->as_string().slice(begin, end, by));
    }
    if (!is_val<value_array>(input)) {
        if (input->is_undefined()) throw raised_exception("Cannot slice an undefined value");
        return mk_val<value_undefined>("slice");
    }
    const auto& array = input->as_array();
    const auto bounds = unicode::slice_indices(array.size(), begin, end, by);
    std::vector<value> result;
    for (int64_t i = bounds.start; by > 0 ? i < bounds.stop : i > bounds.stop;) {
        if (ctx.checkpoint) ctx.checkpoint();
        result.push_back(array[static_cast<size_t>(i)]);
        if ((by > 0 && i > INT64_MAX - by) || (by < 0 && i < INT64_MIN - by)) break;
        i += by;
    }
    return is_val<value_tuple>(input) ? value(mk_val<value_tuple>(std::move(result)))
                                      : value(mk_val<value_array>(std::move(result)));
}

std::vector<value> sequence_items(const value& input) {
    std::vector<value> items;
    if (is_val<value_array>(input)) {
        items = input->as_array();
    } else if (is_val<value_object>(input)) {
        for (const auto& entry : input->as_ordered_object()) items.push_back(entry.first);
    } else if (is_val<value_string>(input)) {
        const auto str = input->as_string();
        for (const auto& ch : unicode::characters(str.str())) {
            items.push_back(mk_val<value_string>(str.cut_bytes(ch.begin, ch.end)));
        }
    } else if (!input->is_undefined()) {
        throw raised_exception(input->type() + " is not iterable");
    }
    return items;
}

static value split_string(const func_args& args, bool reverse) {
    args.ensure_count(1, 3);
    const auto separator = args.get_kwarg_or_pos("sep", 1);
    const auto count     = args.get_kwarg_or_pos("maxsplit", 2);
    const auto source    = args.get_pos(0)->as_string();
    std::optional<std::string> delimiter;
    if (!separator->is_undefined() && !separator->is_none())
        delimiter = separator->as_string().str();
    auto result = mk_val<value_array>();
    for (const auto& part :
         source.split(delimiter, count->is_undefined() ? -1 : count->as_int(), reverse)) {
        result->push_back(mk_val<value_string>(part));
    }
    return result;
}

template <typename T>
static value empty_value_fn(const func_args&) {
    if constexpr (std::is_same_v<T, value_int>) {
        return mk_val<T>(0);
    } else if constexpr (std::is_same_v<T, value_float>) {
        return mk_val<T>(0.0);
    } else if constexpr (std::is_same_v<T, value_bool>) {
        return mk_val<T>(false);
    } else {
        return mk_val<T>();
    }
}

template <typename... Types>
struct type_test {
    static value call(const func_args& args) {
        args.ensure_count(1);
        const value input = args.get_pos(0);
        return mk_val<value_bool>((is_val<Types>(input) || ...));
    }
};

template <value_compare_op op>
static value test_compare_fn(const func_args& args) {
    args.ensure_count(2, 2);
    return mk_val<value_bool>(value_compare(args.get_pos(0), args.get_pos(1), op));
}

static value tojson(const func_args& args) {
    args.ensure_count(1, 5);
    value val_ascii      = args.get_kwarg_or_pos("ensure_ascii", 1);
    value val_indent     = args.get_kwarg_or_pos("indent", 2);
    value val_separators = args.get_kwarg_or_pos("separators", 3);
    value val_sort       = args.get_kwarg_or_pos("sort_keys", 4);
    int indent           = -1;

    if (is_val<value_int>(val_indent)) { indent = static_cast<int>(val_indent->as_int()); }
    if (is_val<value_string>(val_indent)) {
        throw not_implemented_exception("tojson: an indent that is a string");
    }
    const bool ensure_ascii = val_ascii->as_bool(); // undefined == false
    auto separators =
        (is_val<value_array>(val_separators) ? val_separators : mk_val<value_array>())->as_array();
    std::string item_sep =
        separators.size() > 0 ? separators[0]->as_string().str() : (indent < 0 ? ", " : ",");
    std::string key_sep  = separators.size() > 1 ? separators[1]->as_string().str() : ": ";
    std::string json_str = value_to_json(args.get_pos(0), indent, item_sep, key_sep, ensure_ascii,
                                         val_sort->as_bool());
    // Serialization produces data, including nested keys and values.
    auto result = mk_val<value_string>(string(json_str, 0, true));
    if (args.get_pos(0)->origin)
        result->val_str.tag(args.get_pos(0)->origin, false);
    else if (is_val<value_string>(args.get_pos(0))) {
        const auto& parts = args.get_pos(0)->val_str.parts;
        const string_part* source = nullptr;
        for (const auto& part : parts) {
            if (part.collapsed_source_end) continue;
            if (source) {
                source = nullptr;
                break;
            }
            source = &part;
        }
        if (source) result->val_str.tag(source->origin, false);
    }
    return result;
}

// The `attribute` of map, join, sort and other filters: a name, a path like `function.name`, an
// index or `0.1`. Nothing for an attribute that is not given: the item itself.
class attribute_getter {
public:
    explicit attribute_getter(const value& attribute, value fallback = nullptr)
        : fallback(fallback && !fallback->is_undefined() && !fallback->is_none()
                       ? std::move(fallback)
                       : nullptr) {
        if (attribute->is_undefined() || attribute->is_none()) return;
        if (is_val<value_int>(attribute)) {
            parts.push_back(attribute);
        } else if (is_val<value_string>(attribute)) {
            const auto path = attribute->as_string().str();
            for (size_t begin = 0; begin <= path.size();) {
                const auto end  = std::min(path.find('.', begin), path.size());
                const auto part = path.substr(begin, end - begin);
                const bool index =
                    !part.empty() && part.size() < 19 &&
                    std::all_of(
                        part.begin(), part.end(), [](char c) { return c >= '0' && c <= '9'; });
                parts.push_back(index ? value(mk_val<value_int>(std::stoll(part)))
                                      : value(mk_val<value_string>(part)));
                begin = end + 1;
            }
        } else {
            throw raised_exception("attribute must be a string or an integer");
        }
    }

    value operator()(value item) const {
        for (const auto& part : parts) {
            item = get_item(item, part);
            if (fallback && item->is_undefined()) item = fallback;
        }
        return item;
    }

private:
    std::vector<value> parts;
    value fallback;
};

// select and reject by a test of the item or by its truth, selectattr and rejectattr by the same of
// its attribute: `select('odd')`, `selectattr('role', '==', 'user')`.
template <bool by_attribute, bool rejected>
static value select_items(const func_args& args) {
    args.ensure_count(by_attribute ? 2 : 1);
    const attribute_getter get(by_attribute ? args.get_pos(1) : mk_val<value_undefined>());
    const size_t test = by_attribute ? 2 : 1;
    const bool tested = args.count() > test;
    const auto name   = tested ? args.get_pos(test)->as_string().str() : std::string();
    const auto rest   = args.tail(test + 1);
    auto out          = mk_val<value_array>();
    for (const auto& item : sequence_items(args.get_pos(0))) {
        const value subject = get(item);
        const bool selected = tested ? apply_test(name, subject, rest) : subject->as_bool();
        if (selected != rejected) out->push_back(item);
    }
    return out;
}

static value default_value(const func_args& args) {
    args.ensure_count(1, 3);
    const auto input       = args.get_pos(0);
    const bool use_default = input->is_undefined() ||
                             (args.get_kwarg_or_pos("boolean", 2)->as_bool() && !input->as_bool());
    if (!use_default) return input;
    const auto fallback = args.get_kwarg_or_pos("default_value", 1);
    return args.count() < 2 ? value(mk_val<value_string>("")) : fallback;
}

// dict(), dict(mapping), dict(pairs), each with keyword arguments behind it. namespace() takes the
// same.
static value_object make_object(const func_args& args) {
    auto out = mk_val<value_object>();
    for (size_t i = 0; i < args.count(); ++i) {
        const value arg = args.get_pos(i);
        if (is_val<value_kwarg>(arg)) {
            const auto* keyword = cast_val<value_kwarg>(arg);
            if (keyword->given) {
                out->insert(keyword->given, keyword->val);
            } else {
                out->insert(keyword->key, keyword->val);
            }
        } else if (i > 0) {
            throw raised_exception(args.func_name + "() takes one positional argument");
        } else if (is_val<value_object>(arg)) {
            for (const auto& [key, val] : arg->as_ordered_object()) out->insert(key, val);
        } else {
            for (const auto& entry : sequence_items(arg)) {
                const auto pair = sequence_items(entry);
                if (pair.size() != 2) {
                    throw raised_exception(args.func_name + "() needs pairs of a key and a value");
                }
                out->insert(pair[0], pair[1]);
            }
        }
    }
    return out;
}

static bool remainder_is(const value& number, const value& divisor, int64_t remainder) {
    if (!number->is_numeric()) throw raised_exception(number->type() + " is not a number");
    return *arithmetic(operation::modulo, number, divisor) == *mk_val<value_int>(remainder);
}

const func_builtins& global_builtins() {
    static const func_builtins builtins = {
        {"raise_exception",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             std::string msg = args.get_pos(0)->as_string().str();
             throw raised_exception("Jinja Exception: " + msg);
         }},
        {"dict", [](const func_args& args) -> value { return make_object(args); }},
        {"namespace",
         [](const func_args& args) -> value {
             auto out          = make_object(args);
             out->has_builtins = false;
             return out;
         }},
        {"strftime_now",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             std::string format = args.get_pos(0)->as_string().str();
             std::tm local{};
#ifdef _WIN32
             // MSVC has localtime_s, with the destination first and errno_t on failure.
             if (localtime_s(&local, &args.ctx.current_time) != 0) {
#else
             if (!localtime_r(&args.ctx.current_time, &local)) {
#endif
                 throw raised_exception("strftime_now: invalid time");
             }
             if (format.empty()) return mk_val<value_string>("");
             for (size_t capacity = 128; capacity <= 65536; capacity *= 2) {
                 std::string buffer(capacity, '\0');
                 const auto size =
                     std::strftime(buffer.data(), buffer.size(), format.c_str(), &local);
                 if (size) {
                     buffer.resize(size);
                     return mk_val<value_string>(string(buffer, 0, true));
                 }
             }
             throw raised_exception("strftime_now: failed to format time");
         }},
        {"range",
         [](const func_args& args) -> value {
             args.ensure_count(1, 3);
             args.ensure_vals<value_int, value_int, value_int>(true, false, false);

             auto arg0 = args.get_pos(0);
             auto arg1 = args.get_pos(1, mk_val<value_undefined>());
             auto arg2 = args.get_pos(2, mk_val<value_undefined>());

             int64_t start, stop, step;
             if (args.count() == 1) {
                 start = 0;
                 stop  = arg0->as_int();
                 step  = 1;
             } else if (args.count() == 2) {
                 start = arg0->as_int();
                 stop  = arg1->as_int();
                 step  = 1;
             } else {
                 start = arg0->as_int();
                 stop  = arg1->as_int();
                 step  = arg2->as_int();
             }

             auto out = mk_val<value_array>();
             if (step == 0) { throw raised_exception("range() step argument must not be zero"); }
             for (int64_t i = start; step > 0 ? i < stop : i > stop;) {
                 if (args.ctx.checkpoint) args.ctx.checkpoint();
                 out->push_back(mk_val<value_int>(i));
                 if ((step > 0 && i > INT64_MAX - step) || (step < 0 && i < INT64_MIN - step))
                     break;
                 i += step;
             }
             return out;
         }},
        {"tojson", tojson},

        // tests
        {"test_is_boolean", type_test<value_bool>::call},
        {"test_is_callable", type_test<value_func>::call},
        {"test_is_odd",
         [](const func_args& args) -> value {
             args.ensure_count(1, 1);
             return mk_val<value_bool>(remainder_is(args.get_pos(0), mk_val<value_int>(2), 1));
         }},
        {"test_is_even",
         [](const func_args& args) -> value {
             args.ensure_count(1, 1);
             return mk_val<value_bool>(remainder_is(args.get_pos(0), mk_val<value_int>(2), 0));
         }},
        {"test_is_false",
         [](const func_args& args) -> value {
             args.ensure_count(1);
             bool val = is_val<value_bool>(args.get_pos(0)) && !args.get_pos(0)->as_bool();
             return mk_val<value_bool>(val);
         }},
        {"test_is_true",
         [](const func_args& args) -> value {
             args.ensure_count(1);
             bool val = is_val<value_bool>(args.get_pos(0)) && args.get_pos(0)->as_bool();
             return mk_val<value_bool>(val);
         }},
        {"test_is_divisibleby",
         [](const func_args& args) -> value {
             args.ensure_count(2, 2);
             return mk_val<value_bool>(remainder_is(args.get_pos(0), args.get_pos(1), 0));
         }},
        {"test_is_string", type_test<value_string>::call},
        {"test_is_integer", type_test<value_int>::call},
        {"test_is_float", type_test<value_float>::call},
        {"test_is_number", type_test<value_int, value_float, value_bool>::call},
        {"test_is_iterable",
         type_test<value_array, value_object, value_string, value_undefined>::call},
        {"test_is_sequence",
         type_test<value_array, value_object, value_string, value_undefined>::call},
        {"test_is_mapping", type_test<value_object>::call},
        {"test_is_lower",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             return mk_val<value_bool>(args.get_pos(0)->val_str.is_lowercase());
         }},
        {"test_is_upper",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             return mk_val<value_bool>(args.get_pos(0)->val_str.is_uppercase());
         }},
        {"test_is_none", type_test<value_none>::call},
        {"test_is_defined",
         [](const func_args& args) -> value {
             args.ensure_count(1);
             bool res = !args.get_pos(0)->is_undefined();
             return mk_val<value_bool>(res);
         }},
        {"test_is_undefined", type_test<value_undefined>::call},
        {"test_is_eq", test_compare_fn<value_compare_op::eq>},
        {"test_is_equalto", test_compare_fn<value_compare_op::eq>},
        {"test_is_==", test_compare_fn<value_compare_op::eq>},
        {"test_is_!=", test_compare_fn<value_compare_op::ne>},
        {"test_is_>=", test_compare_fn<value_compare_op::ge>},
        {"test_is_>", test_compare_fn<value_compare_op::gt>},
        {"test_is_<=", test_compare_fn<value_compare_op::le>},
        {"test_is_<", test_compare_fn<value_compare_op::lt>},
        {"test_is_le", test_compare_fn<value_compare_op::le>},
        {"test_is_ge", test_compare_fn<value_compare_op::ge>},
        {"test_is_gt", test_compare_fn<value_compare_op::gt>},
        {"test_is_greaterthan", test_compare_fn<value_compare_op::gt>},
        {"test_is_lt", test_compare_fn<value_compare_op::lt>},
        {"test_is_lessthan", test_compare_fn<value_compare_op::lt>},
        {"test_is_ne", test_compare_fn<value_compare_op::ne>},
        {"test_is_in",
         [](const func_args& args) -> value {
             args.ensure_count(2, 2);
             return mk_val<value_bool>(value_contains(args.get_pos(1), args.get_pos(0)));
         }},
        {"test_is_test",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             auto& builtins        = global_builtins();
             std::string test_name = args.get_pos(0)->val_str.str();
             auto it               = builtins.find("test_is_" + test_name);
             bool res              = it != builtins.end();
             return mk_val<value_bool>(res);
         }},
        {"test_is_sameas",
         [](const func_args& args) -> value {
             // Python's identity for the values templates compare this way (`x is sameas false`):
             // booleans of one value, none, and the integers that Python keeps one object of; any
             // other value only when both sides are the same object.
             args.ensure_count(2);
             const auto lhs = args.get_pos(0);
             const auto rhs = args.get_pos(1);
             if (is_val<value_bool>(lhs) && is_val<value_bool>(rhs)) {
                 return mk_val<value_bool>(lhs->as_bool() == rhs->as_bool());
             }
             if (is_val<value_none>(lhs) && is_val<value_none>(rhs)) {
                 return mk_val<value_bool>(true);
             }
             if (is_val<value_int>(lhs) && is_val<value_int>(rhs) && lhs->as_int() >= -5 &&
                 lhs->as_int() <= 256) {
                 return mk_val<value_bool>(lhs->as_int() == rhs->as_int());
             }
             return mk_val<value_bool>(lhs.get() == rhs.get());
         }},
        {"test_is_escaped",
         [](const func_args& args) -> value {
             (void)args;
             throw not_implemented_exception("escaped test not implemented");
         }},
        {"test_is_filter",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             return mk_val<value_bool>(is_filter(args.get_pos(0)->as_string().str()));
         }},
    };
    return builtins;
}

// The integer that `text` writes in `base` as Python's int() reads it, or nothing: a sign, a prefix
// that fits the base, digits with single underscores between them. In base 0 the prefix gives it.
static value parse_integer(std::string_view text, int64_t base) {
    if (base != 0 && (base < 2 || base > 36)) {
        throw raised_exception("int() base must be 0 or between 2 and 36");
    }
    const bool negative = text.starts_with('-');
    if (negative || text.starts_with('+')) text.remove_prefix(1);
    bool prefixed = false;
    if (text.size() > 1 && text[0] == '0') {
        const char kind   = static_cast<char>(text[1] | 0x20);
        const int written = kind == 'x' ? 16 : kind == 'o' ? 8 : kind == 'b' ? 2 : 0;
        if (written != 0 && (base == 0 || base == written)) {
            base     = written;
            prefixed = true;
            text.remove_prefix(2);
        }
    }
    const bool leading_zero = base == 0 && text.size() > 1 && text[0] == '0';
    if (base == 0) base = 10;
    std::string digits;
    bool separated = !prefixed; // an underscore may stand between digits and behind a prefix
    for (const char c : text) {
        if (c == '_') {
            if (separated) return nullptr;
            separated = true;
            continue;
        }
        const int digit = c >= '0' && c <= '9'   ? c - '0'
                          : c >= 'a' && c <= 'z' ? c - 'a' + 10
                          : c >= 'A' && c <= 'Z' ? c - 'A' + 10
                                                 : 36;
        if (digit >= base) return nullptr;
        digits += c;
        separated = false;
    }
    if (digits.empty() || separated) return nullptr;
    digits.erase(0, std::min(digits.find_first_not_of('0'), digits.size() - 1));
    if (leading_zero && digits != "0") return nullptr;
    if (negative) digits.insert(digits.begin(), '-');
    int64_t number = 0;
    if (std::from_chars(digits.data(), digits.data() + digits.size(), number,
                        static_cast<int>(base))
            .ec == std::errc()) {
        return mk_val<value_int>(number);
    }
    if (base != 10) throw raised_exception("int(): a number past 64 bits in another base than 10");
    return mk_val<value_int>(std::move(digits));
}

// The number that `text` writes as Python's float() reads it, or nothing.
static std::optional<double> parse_float(std::string text) {
    std::string lower;
    for (const char c : text)
        lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const std::string_view name =
        std::string_view(lower).substr(lower.starts_with('-') || lower.starts_with('+') ? 1 : 0);
    if (name != "inf" && name != "infinity" && name != "nan") {
        // Digits, a point, an exponent: strtod() also reads hexadecimal and stops at garbage.
        std::string number;
        bool digits = false, point = false, exponent = false;
        for (size_t i = 0; i < lower.size(); ++i) {
            const char c     = lower[i];
            const bool digit = c >= '0' && c <= '9';
            if (c == '_') {
                if (i == 0 || i + 1 == lower.size() ||
                    !std::isdigit(static_cast<unsigned char>(lower[i - 1])) ||
                    !std::isdigit(static_cast<unsigned char>(lower[i + 1]))) {
                    return std::nullopt;
                }
                continue;
            }
            if (digit) {
                digits = true;
            } else if (c == '.' && !point && !exponent) {
                point = true;
            } else if (c == 'e' && digits && !exponent) {
                exponent = true;
                digits   = false;
            } else if ((c != '-' && c != '+') || (i != 0 && lower[i - 1] != 'e')) {
                return std::nullopt;
            }
            number += c;
        }
        if (!digits) return std::nullopt;
        lower = std::move(number);
    }
    return std::strtod(lower.c_str(), nullptr);
}

static value truncated(double number) {
    if (number >= -0x1p63 && number < 0x1p63)
        return mk_val<value_int>(static_cast<int64_t>(number));
    char digits[400];
    std::snprintf(digits, sizeof(digits), "%.0f", std::trunc(number));
    return mk_val<value_int>(std::string(digits));
}

// {{ x|int }}: the default, 0 without one, for what is not a number.
static value int_filter(const func_args& args) {
    args.ensure_count(1, 3);
    const value input = args.get_pos(0);
    if (is_val<value_int>(input)) return input;
    if (is_val<value_bool>(input)) return mk_val<value_int>(input->as_int());
    std::optional<double> number;
    if (is_val<value_float>(input)) {
        number = input->as_float();
    } else if (is_val<value_string>(input)) {
        const auto base = args.get_kwarg_or_pos("base", 2);
        const auto text = input->as_string().strip(true, true).str();
        if (value parsed = parse_integer(text, base->is_undefined() ? 10 : base->as_int())) {
            return parsed;
        }
        number = parse_float(text); // "42.9" is 42
        if (number && std::isinf(*number)) number.reset();
    }
    if (number && std::isinf(*number)) throw raised_exception("int(): infinity is not an integer");
    if (number && !std::isnan(*number)) return truncated(*number);
    const value fallback = args.get_kwarg_or_pos("default", 1);
    return fallback->is_undefined() ? value(mk_val<value_int>(0)) : fallback;
}

// {{ x|float }}, with the same rule
static value float_filter(const func_args& args) {
    args.ensure_count(1, 2);
    const value input = args.get_pos(0);
    if (input->is_numeric()) return mk_val<value_float>(input->as_float());
    if (is_val<value_string>(input)) {
        if (const auto number = parse_float(input->as_string().strip(true, true).str())) {
            return mk_val<value_float>(*number);
        }
    }
    const value fallback = args.get_kwarg_or_pos("default", 1);
    return fallback->is_undefined() ? value(mk_val<value_float>(0.0)) : fallback;
}

static value abs_filter(const func_args& args) {
    args.ensure_count(1, 1);
    const value input = args.get_pos(0);
    if (is_val<value_float>(input)) return mk_val<value_float>(std::fabs(input->as_float()));
    if (is_val<value_bool>(input)) return mk_val<value_int>(input->as_int());
    const value zero = mk_val<value_int>(0);
    return value_compare(input, zero, value_compare_op::lt)
               ? arithmetic(operation::subtract, zero, input)
               : input;
}

static value round_filter(const func_args& args) {
    args.ensure_count(1, 3);
    const value input     = args.get_pos(0);
    const value precision = args.get_kwarg_or_pos("precision", 1);
    const value given     = args.get_kwarg_or_pos("method", 2);
    const auto method     = given->is_undefined() ? "common" : given->as_string().str();
    const int64_t places  = precision->is_undefined() ? 0 : precision->as_int();
    if (places < 0 || places > 300)
        throw not_implemented_exception("round: precision out of range");
    const double number = input->as_float();
    if (method == "common") {
        if (is_val<value_int>(input) || !std::isfinite(number)) return input;
        // printf rounds the exact value, as Python does.
        char text[700];
        std::snprintf(text, sizeof(text), "%.*f", static_cast<int>(places), number);
        return mk_val<value_float>(std::strtod(text, nullptr));
    }
    if (method != "ceil" && method != "floor") {
        throw raised_exception("round: method must be common, ceil or floor");
    }
    const double scale  = std::pow(10.0, static_cast<double>(places));
    const double scaled = number * scale;
    return mk_val<value_float>((method == "ceil" ? std::ceil(scaled) : std::floor(scaled)) / scale);
}

static value string_filter(const func_args& args) {
    args.ensure_count(1, 1);
    return mk_val<value_string>(args.get_pos(0)->as_string());
}

static const func_builtins& number_filters() {
    static const func_builtins builtins = {
        {"default", default_value}, {"abs", abs_filter},     {"int", int_filter},
        {"float", float_filter},    {"round", round_filter}, {"safe", string_filter},
        {"string", string_filter},  {"tojson", tojson},
    };
    return builtins;
}

const func_builtins& value_int_t::get_builtins() const { return number_filters(); }

const func_builtins& value_float_t::get_builtins() const { return number_filters(); }

const func_builtins& value_bool_t::get_builtins() const { return number_filters(); }

const func_builtins& value_t::get_methods() const {
    static const func_builtins none;
    return none;
}

static bool string_startswith(const std::string& str, const std::string& prefix) {
    if (str.length() < prefix.length()) return false;
    return str.compare(0, prefix.length(), prefix) == 0;
}

static bool string_endswith(const std::string& str, const std::string& suffix) {
    if (str.length() < suffix.length()) return false;
    return str.compare(str.length() - suffix.length(), suffix.length(), suffix) == 0;
}

// `text` padded with spaces to `width` characters
static string padded(string text, size_t width, bool left) {
    const size_t length = text.length();
    if (length >= width) return text;
    const string spaces(std::string(width - length, ' '));
    return left ? text.append(spaces) : string(spaces).append(text);
}

// Python's `format % args`: {{ '%d of %s'|format(n, name) }} and {{ '%d' % n }}. `named` has the
// values of %(name)s.
static string percent_format(const string& format, const std::vector<value>& given,
                             const value_t* named) {
    const std::string text = format.str();
    string result;
    size_t done = 0, used = 0;
    for (size_t i = text.find('%'); i != std::string::npos; i = text.find('%', done)) {
        result.append(format.cut_bytes(done, i));
        size_t pos = i + 1;
        value argument;
        if (pos < text.size() && text[pos] == '(') {
            const auto end = text.find(')', pos);
            if (end == std::string::npos) throw raised_exception("format: incomplete format key");
            if (!named) throw raised_exception("format requires a mapping");
            const value key = mk_val<value_string>(text.substr(pos + 1, end - pos - 1));
            for (const auto& entry : named->as_ordered_object()) {
                if (*entry.first == *key) argument = entry.second;
            }
            if (!argument) throw raised_exception("format: no value for " + key->as_string().str());
            pos = end + 1;
        }
        const auto run = [&](const char* set) {
            const size_t begin = pos;
            while (pos < text.size() && std::string_view(set).find(text[pos]) != std::string::npos)
                ++pos;
            return text.substr(begin, pos - begin);
        };
        const auto flags = run("-+ #0");
        const auto width = run("0123456789");
        std::optional<std::string> precision;
        if (pos < text.size() && text[pos] == '.') {
            ++pos;
            precision = run("0123456789");
        }
        if (width.size() > 4 || (precision && precision->size() > 4)) {
            throw raised_exception("format: a field this wide is not supported");
        }
        (void)run("hlL");
        if (pos >= text.size()) throw raised_exception("format: incomplete format");
        const char kind = text[pos];
        done            = pos + 1;
        if (kind == '%') {
            result.append(string("%"));
            continue;
        }
        if (!argument) {
            if (used == given.size()) throw raised_exception("format: not enough arguments");
            argument = given[used++];
        }
        const bool left = flags.find('-') != std::string::npos;
        if (kind == 's' || kind == 'r') {
            string shown = kind == 's' || argument->is_numeric()
                               ? argument->as_string()
                               : string(value_to_string_repr(argument), 0, true);
            if (precision) {
                shown = shown.slice(0, precision->empty() ? 0 : std::stoll(*precision));
            }
            result.append(padded(std::move(shown), width.empty() ? 0 : std::stoul(width), left));
            continue;
        }
        if (!argument->is_numeric()) {
            throw raised_exception(std::string("format: %") + kind + " needs a number, not " +
                                   argument->type());
        }
        std::string spec = "%" + flags + width + (precision ? "." + *precision : "");
        const auto print = [&](auto number) {
            const int size = std::snprintf(nullptr, 0, spec.c_str(), number);
            std::string out(static_cast<size_t>(std::max(size, 0)) + 1, '\0');
            std::snprintf(out.data(), out.size(), spec.c_str(), number);
            out.pop_back();
            result.append(string(out));
        };
        if (kind == 'd' || kind == 'i' || kind == 'u' || kind == 'x' || kind == 'X' ||
            kind == 'o') {
            const value number =
                is_val<value_float>(argument) ? truncated(argument->as_float()) : argument;
            if (is_val<value_float>(argument) && (kind == 'x' || kind == 'X' || kind == 'o')) {
                throw raised_exception("format: an integer is required, not a float");
            }
            if (const auto* wide = cast_val<value_int>(number); wide && !wide->digits.empty()) {
                throw raised_exception("format: an integer past 64 bits");
            }
            const bool decimal         = kind == 'd' || kind == 'i' || kind == 'u';
            const int64_t signed_value = number->as_int();
            const bool negative = !decimal && signed_value < 0; // -%x, where C prints 2^64 - n
            if (negative && spec.size() > 1) {
                throw not_implemented_exception("format: a padded negative number in another base");
            }
            if (negative) result.append(string("-"));
            spec += "ll";
            spec += decimal ? 'd' : kind;
            print(negative ? static_cast<long long>(0 - static_cast<uint64_t>(signed_value))
                           : static_cast<long long>(signed_value));
        } else if (std::string_view("eEfFgG").find(kind) != std::string_view::npos) {
            spec += kind;
            print(argument->as_float());
        } else {
            throw raised_exception(std::string("format: unsupported character ") + kind);
        }
    }
    if (!named && used != given.size()) {
        throw raised_exception("format: not all arguments converted");
    }
    return result.append(format.cut_bytes(done, text.size()));
}

// {{ '%s-%s'|format(a, b) }} or {{ '%(x)s'|format(x=a) }}
static value format_filter(const func_args& args) {
    std::vector<value> given;
    auto named = mk_val<value_object>();
    for (size_t i = 1; i < args.count(); ++i) {
        const value arg = args.get_pos(i);
        if (const auto* keyword = cast_val<value_kwarg>(arg)) {
            named->insert(keyword->key, keyword->val);
        } else {
            given.push_back(arg);
        }
    }
    const bool keywords = named->as_bool();
    if (keywords && !given.empty()) {
        throw raised_exception("format: positional and keyword arguments at the same time");
    }
    return mk_val<value_string>(
        percent_format(args.get_pos(0)->as_string(), given, keywords ? named.get() : nullptr));
}

// '{} of {name}'.format(n, name=x): fields by order, number or name, without format specs
static value format_method(const func_args& args) {
    const auto format      = args.get_pos(0)->as_string();
    const std::string text = format.str();
    jinja::string result;
    size_t done = 0, next = 0;
    bool counted = false, numbered = false;
    for (size_t i = text.find_first_of("{}"); i != std::string::npos;
         i        = text.find_first_of("{}", done)) {
        result.append(format.cut_bytes(done, i));
        if (i + 1 < text.size() && text[i + 1] == text[i]) {
            result.append(format.cut_bytes(i, i + 1));
            done = i + 2;
            continue;
        }
        const auto end = text.find('}', i + 1);
        if (text[i] == '}' || end == std::string::npos) {
            throw raised_exception("format(): single brace in the format string");
        }
        const auto field = text.substr(i + 1, end - i - 1);
        done             = end + 1;
        if (field.find_first_of("{:!.[") != std::string::npos) {
            throw not_implemented_exception("format() takes fields without a format spec: {" +
                                            field + "}");
        }
        const bool number = !field.empty() && field.size() < 9 &&
                            field.find_first_not_of("0123456789") == std::string::npos;
        value argument;
        if (field.empty() || number) {
            (number ? numbered : counted) = true;
            if (counted && numbered) {
                throw raised_exception("format(): fields with and without numbers");
            }
            argument = args.get_pos((number ? std::stoul(field) : next++) + 1);
            if (is_val<value_kwarg>(argument)) argument = nullptr;
        } else {
            argument = args.get_kwarg(field, nullptr);
        }
        if (!argument) throw raised_exception("format(): no argument for {" + field + "}");
        result.append(argument->as_string());
    }
    return mk_val<value_string>(result.append(format.cut_bytes(done, text.size())));
}

// ', '.join(items)
static value join_method(const func_args& args) {
    args.ensure_count(2, 2);
    const auto separator = args.get_pos(0)->as_string();
    jinja::string result;
    bool first = true;
    for (const auto& item : sequence_items(args.get_pos(1))) {
        if (!is_val<value_string>(item)) {
            throw raised_exception("join() takes strings, not " + item->type());
        }
        if (!first) result.append(separator);
        first = false;
        result.append(item->as_string());
    }
    return mk_val<value_string>(result);
}

// text.find(part, start, end) and its kin, in characters
template <bool last, bool required>
static value find_text(const func_args& args) {
    args.ensure_count(2, 4);
    const auto bound = [&](size_t index) {
        return slice_bound(args.get_pos(index, mk_val<value_undefined>()));
    };
    const auto text  = args.get_pos(0)->as_string().str();
    const auto part  = args.get_pos(1)->as_string().str();
    const auto chars = unicode::characters(text);
    const auto range = unicode::slice_indices(chars.size(), bound(2), bound(3), 1);
    const auto byte  = [&](int64_t index) {
        return index < static_cast<int64_t>(chars.size()) ? chars[index].begin : text.size();
    };
    int64_t found = -1;
    if (range.start <= range.stop) {
        const auto begin = byte(range.start);
        const auto span  = std::string_view(text).substr(begin, byte(range.stop) - begin);
        const auto at    = last ? span.rfind(part) : span.find(part);
        if (at != std::string_view::npos) {
            found = range.start + static_cast<int64_t>(unicode::length(span.substr(0, at)));
        }
    }
    if (required && found < 0) throw raised_exception("index(): substring not found");
    return mk_val<value_int>(found);
}

static value count_method(const func_args& args) {
    args.ensure_count(2, 2);
    const auto text = args.get_pos(0)->as_string().str();
    const auto part = args.get_pos(1)->as_string().str();
    if (part.empty()) return mk_val<value_int>(static_cast<int64_t>(unicode::length(text)) + 1);
    int64_t count = 0;
    for (size_t at = text.find(part); at != std::string::npos;
         at        = text.find(part, at + part.size())) {
        ++count;
    }
    return mk_val<value_int>(count);
}

// isalnum() and its kin: every character is of the kind, and there is one.
template <bool (*kind)(std::int32_t)>
static value every_character(const func_args& args) {
    args.ensure_count(1, 1);
    const auto chars = unicode::characters(args.get_pos(0)->as_string().str());
    return mk_val<value_bool>(
        !chars.empty() &&
        std::all_of(chars.begin(), chars.end(), [](auto ch) { return kind(ch.value); }));
}

template <bool suffix>
static value remove_affix(const func_args& args) {
    args.ensure_vals<value_string, value_string>();
    const auto source = args.get_pos(0)->as_string();
    const auto text   = source.str();
    const auto affix  = args.get_pos(1)->as_string().str();
    if (!(suffix ? text.ends_with(affix) : text.starts_with(affix))) return args.get_pos(0);
    return mk_val<value_string>(suffix ? source.cut_bytes(0, text.size() - affix.size())
                                       : source.cut_bytes(affix.size(), text.size()));
}

static value escape_filter(const func_args& args) {
    args.ensure_vals<value_string>();
    const auto source = args.get_pos(0)->as_string();
    const auto text   = source.str();
    jinja::string result;
    size_t done = 0;
    for (size_t i = text.find_first_of("&<>'\""); i != std::string::npos;
         i        = text.find_first_of("&<>'\"", done)) {
        result.append(source.cut_bytes(done, i));
        const char c = text[i];
        result.append(string(c == '&'   ? "&amp;"
                             : c == '<' ? "&lt;"
                             : c == '>' ? "&gt;"
                             : c == '"' ? "&#34;"
                                        : "&#39;",
                             0, true));
        done = i + 1;
    }
    return mk_val<value_string>(result.append(source.cut_bytes(done, text.size())));
}

struct text_line {
    size_t begin, end, next; // the text, and where the next line starts
};

// The lines of `text` as Python's splitlines() has them.
static std::vector<text_line> split_lines(std::string_view text) {
    std::vector<text_line> lines;
    size_t begin = 0;
    for (const auto& ch : unicode::characters(text)) {
        const auto c = ch.value;
        if (c == '\n' && ch.begin > 0 && text[ch.begin - 1] == '\r') {
            lines.back().next = begin = ch.end;
        } else if ((c >= '\n' && c <= '\r') || (c >= 0x1c && c <= 0x1e) || c == 0x85 ||
                   c == 0x2028 || c == 0x2029) {
            lines.push_back({begin, ch.begin, ch.end});
            begin = ch.end;
        }
    }
    if (begin < text.size()) lines.push_back({begin, text.size(), text.size()});
    return lines;
}

static value splitlines_method(const func_args& args) {
    args.ensure_count(1, 2);
    const auto source = args.get_pos(0)->as_string();
    const bool keep   = args.get_kwarg_or_pos("keepends", 1)->as_bool();
    auto out          = mk_val<value_array>();
    for (const auto& line : split_lines(source.str())) {
        out->push_back(
            mk_val<value_string>(source.cut_bytes(line.begin, keep ? line.next : line.end)));
    }
    return out;
}

// {{ x|title }}: a capital behind each hyphen, white space or opening bracket, small letters else.
// The method title() also has one behind any other character that is not a letter.
static value title_filter(const func_args& args) {
    args.ensure_vals<value_string>();
    const auto source = args.get_pos(0)->as_string();
    const auto chars  = unicode::characters(source.str());
    jinja::string result;
    size_t word    = 0; // where the current word starts
    const auto end = [&](size_t stop) {
        if (stop == word) return;
        const auto rest = chars[word].end;
        result.append(source.cut_bytes(chars[word].begin, rest).uppercase());
        result.append(source.cut_bytes(rest, chars[stop - 1].end).lowercase());
    };
    for (size_t i = 0; i < chars.size(); ++i) {
        const auto c = chars[i].value;
        if (c != '-' && c != '(' && c != '{' && c != '[' && c != '<' && !unicode::whitespace(c)) {
            continue;
        }
        end(i);
        result.append(source.cut_bytes(chars[i].begin, chars[i].end));
        word = i + 1;
    }
    end(chars.size());
    return mk_val<value_string>(result);
}

static func_builtins with_sequence_filters(func_builtins own);

template <bool left, bool right>
static value strip_filter(const func_args& args) {
    args.ensure_count(1, 2);
    args.ensure_vals<value_string>();
    const auto chars = args.get_kwarg_or_pos("chars", 1);
    const auto text  = args.get_pos(0)->as_string();
    return mk_val<value_string>(chars->is_undefined() || chars->is_none()
                                    ? text.strip(left, right)
                                    : text.strip(left, right, chars->as_string().str()));
}

const func_builtins& value_string_t::get_builtins() const {
    static const func_builtins builtins = with_sequence_filters({
        {"default", default_value},
        {"upper",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             jinja::string str = args.get_pos(0)->as_string().uppercase();
             return mk_val<value_string>(str);
         }},
        {"lower",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             jinja::string str = args.get_pos(0)->as_string().lowercase();
             return mk_val<value_string>(str);
         }},
        {"strip", strip_filter<true, true>},
        {"rstrip", strip_filter<false, true>},
        {"lstrip", strip_filter<true, false>},
        {"title", title_filter},
        {"capitalize",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             jinja::string str = args.get_pos(0)->as_string().capitalize();
             return mk_val<value_string>(str);
         }},
        {"length",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             jinja::string str = args.get_pos(0)->as_string();
             return mk_val<value_int>(str.length());
         }},
        {"startswith",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string, value_string>();
             std::string str    = args.get_pos(0)->as_string().str();
             std::string prefix = args.get_pos(1)->as_string().str();
             return mk_val<value_bool>(string_startswith(str, prefix));
         }},
        {"endswith",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string, value_string>();
             std::string str    = args.get_pos(0)->as_string().str();
             std::string suffix = args.get_pos(1)->as_string().str();
             return mk_val<value_bool>(string_endswith(str, suffix));
         }},
        {"split", [](const func_args& args) { return split_string(args, false); }},
        {"rsplit", [](const func_args& args) { return split_string(args, true); }},
        {"replace",
         [](const func_args& args) -> value {
             args.ensure_count(3, 4);
             const auto source  = args.get_pos(0)->as_string();
             const auto old_str = args.get_kwarg_or_pos("old", 1)->as_string().str();
             const auto new_str = args.get_kwarg_or_pos("new", 2)->as_string();
             const auto limit   = args.get_kwarg_or_pos("count", 3);
             int64_t remaining  = limit->is_undefined() || limit->is_none() ? -1 : limit->as_int();
             if (!remaining) return mk_val<value_string>(source);
             const auto text = source.str();
             string result;
             size_t cursor = 0;
             if (old_str.empty()) {
                 result.append(new_str);
                 if (remaining > 0) --remaining;
                 for (const auto& ch : unicode::characters(text)) {
                     result.append(source.cut_bytes(ch.begin, ch.end));
                     cursor = ch.end;
                     if (remaining == 0) break;
                     result.append(new_str);
                     if (remaining > 0) --remaining;
                 }
             } else {
                 while (remaining != 0) {
                     if (args.ctx.checkpoint) args.ctx.checkpoint();
                     const auto pos = text.find(old_str, cursor);
                     if (pos == std::string::npos) break;
                     result.append(source.cut_bytes(cursor, pos)).append(new_str);
                     cursor = pos + old_str.size();
                     if (remaining > 0) --remaining;
                 }
             }
             result.append(source.cut_bytes(cursor, text.size()));
             return mk_val<value_string>(result);
         }},
        {"format", format_filter},
        {"int", int_filter},
        {"float", float_filter},
        {"escape", escape_filter},
        {"reverse",
         [](const func_args& args) -> value {
             args.ensure_vals<value_string>();
             return mk_val<value_string>(
                 args.get_pos(0)->as_string().slice(std::nullopt, std::nullopt, -1));
         }},
        {"string",
         [](const func_args& args) -> value {
             // no-op
             args.ensure_vals<value_string>();
             return mk_val<value_string>(args.get_pos(0)->as_string());
         }},
        {"safe",
         [](const func_args& args) -> value {
             // no-op for now
             args.ensure_vals<value_string>();
             return args.get_pos(0);
         }},
        {"tojson", tojson},
        {"indent",
         [](const func_args& args) -> value {
             args.ensure_count(1, 4);
             value val_input  = args.get_pos(0);
             value val_width  = args.get_kwarg_or_pos("width", 1);
             const bool first = args.get_kwarg_or_pos("first", 2)->as_bool(); // undefined == false
             const bool blank = args.get_kwarg_or_pos("blank", 3)->as_bool(); // undefined == false
             if (!is_val<value_string>(val_input)) {
                 throw raised_exception("indent() first argument must be a string");
             }
             jinja::string indent;
             if (is_val<value_int>(val_width)) {
                 indent = string(std::string(val_width->as_int(), ' '));
             } else if (is_val<value_string>(val_width)) {
                 indent = val_width->as_string();
             } else {
                 indent = string("    ");
             }
             const auto source = val_input->as_string();
             const auto input  = source.str();
             jinja::string result;
             if (first) result.append(indent);
             // A line's end at the end of the text has one more, empty line behind it.
             for (const auto& line : split_lines(input + "\n")) {
                 if (line.begin > 0) {
                     const bool newline =
                         line.begin <= input.size() && input[line.begin - 1] == '\n';
                     result.append(newline ? source.cut_bytes(line.begin - 1, line.begin)
                                           : string("\n"));
                     if (blank || line.begin != line.end) result.append(indent);
                 }
                 result.append(source.cut_bytes(line.begin, line.end));
             }
             return mk_val<value_string>(result);
         }},
    });
    return builtins;
}

const func_builtins& value_string_t::get_methods() const {
    static const func_builtins methods = [&] {
        func_builtins out = {
            {"format", format_method},
            {"join", join_method},
            {"find", find_text<false, false>},
            {"rfind", find_text<true, false>},
            {"index", find_text<false, true>},
            {"count", count_method},
            {"splitlines", splitlines_method},
            {"title",
             [](const func_args& args) -> value {
                 args.ensure_vals<value_string>();
                 return mk_val<value_string>(args.get_pos(0)->as_string().titlecase());
             }},
            {"removeprefix", remove_affix<false>},
            {"removesuffix", remove_affix<true>},
            {"isalnum", every_character<unicode::is_alphanumeric>},
            {"isalpha", every_character<unicode::is_letter>},
            {"isdigit", every_character<unicode::is_digit>},
            {"isspace", every_character<unicode::whitespace>},
        };
        for (const char* shared : {"upper", "lower", "strip", "lstrip", "rstrip", "capitalize",
                                   "startswith", "endswith", "split", "rsplit", "replace"}) {
            out.emplace(shared, get_builtins().at(shared));
        }
        return out;
    }();
    return methods;
}

// What sort, min, max and unique compare: strings without their case unless asked.
static value comparison_key(const value& item, bool case_sensitive) {
    return !case_sensitive && is_val<value_string>(item)
               ? mk_val<value_string>(item->as_string().lowercase())
               : item;
}

// Orders `items` by the keys `keys_of` gives, equal ones as they were, also in reverse.
template <typename Keys>
static std::vector<value> sorted(const std::vector<value>& items, bool reverse, Keys&& keys_of) {
    struct entry {
        std::vector<value> keys;
        value item;
    };

    std::vector<entry> entries;
    entries.reserve(items.size());
    for (const auto& item : items) entries.push_back({keys_of(item), item});
    std::stable_sort(entries.begin(), entries.end(), [&](const entry& a, const entry& b) {
        for (size_t i = 0; i < a.keys.size(); ++i) {
            if (*a.keys[i] == *b.keys[i]) continue;
            return value_compare(a.keys[i], b.keys[i],
                                 reverse ? value_compare_op::gt : value_compare_op::lt);
        }
        return false;
    });
    std::vector<value> out;
    out.reserve(entries.size());
    for (auto& ordered : entries) out.push_back(std::move(ordered.item));
    return out;
}

static value sort_filter(const func_args& args) {
    args.ensure_count(1, 4);
    const bool reverse        = args.get_kwarg_or_pos("reverse", 1)->as_bool();
    const bool case_sensitive = args.get_kwarg_or_pos("case_sensitive", 2)->as_bool();
    const value attribute     = args.get_kwarg_or_pos("attribute", 3);
    // attribute="a,b" sorts by a, then by b
    std::vector<attribute_getter> getters;
    if (is_val<value_string>(attribute)) {
        for (const auto& part : attribute->as_string().split(",", -1, false)) {
            getters.emplace_back(mk_val<value_string>(part));
        }
    } else {
        getters.emplace_back(attribute);
    }
    return mk_val<value_array>(
        sorted(sequence_items(args.get_pos(0)), reverse, [&](const value& item) {
            std::vector<value> keys;
            for (const auto& get : getters)
                keys.push_back(comparison_key(get(item), case_sensitive));
            return keys;
        }));
}

// min and max: the first of the items that no other one is below, or above
template <value_compare_op better>
static value extreme_filter(const func_args& args) {
    args.ensure_count(1, 3);
    const bool case_sensitive = args.get_kwarg_or_pos("case_sensitive", 1)->as_bool();
    const attribute_getter get(args.get_kwarg_or_pos("attribute", 2));
    value best = mk_val<value_undefined>(), best_key;
    for (const auto& item : sequence_items(args.get_pos(0))) {
        value key = comparison_key(get(item), case_sensitive);
        if (best_key && !value_compare(key, best_key, better)) continue;
        best     = item;
        best_key = std::move(key);
    }
    return best;
}

// The first item of each distinct value (of `attribute` when given), in order.
static value unique_filter(const func_args& args) {
    args.ensure_count(1, 3);
    const bool case_sensitive = args.get_kwarg_or_pos("case_sensitive", 1)->as_bool();
    const attribute_getter get(args.get_kwarg_or_pos("attribute", 2));
    auto out = mk_val<value_array>();
    std::vector<value> keys;
    for (const auto& item : sequence_items(args.get_pos(0))) {
        value key = comparison_key(get(item), case_sensitive);
        if (std::none_of(keys.begin(), keys.end(),
                         [&](const value& seen) { return *seen == *key; })) {
            keys.push_back(std::move(key));
            out->push_back(item);
        }
    }
    return out;
}

static value sum_filter(const func_args& args) {
    args.ensure_count(1, 3);
    const attribute_getter get(args.get_kwarg_or_pos("attribute", 1));
    value total = args.get_kwarg_or_pos("start", 2);
    if (total->is_undefined()) total = mk_val<value_int>(0);
    for (const auto& item : sequence_items(args.get_pos(0))) {
        total = arithmetic(operation::add, total, get(item));
    }
    return total;
}

static value join_filter(const func_args& args) {
    args.ensure_count(1, 3);
    const auto separator = args.get_kwarg_or_pos("d", 1)->as_string();
    const attribute_getter get(args.get_kwarg_or_pos("attribute", 2));
    jinja::string result;
    bool first = true;
    for (const auto& item : sequence_items(args.get_pos(0))) {
        if (!first) result.append(separator);
        first = false;
        result.append(get(item)->as_string());
    }
    return mk_val<value_string>(result);
}

// map(attribute='name', default=x), or map('filter', arguments...)
static value map_filter(const func_args& args) {
    args.ensure_count(2);
    auto out          = mk_val<value_array>();
    const value first = args.get_pos(1);
    if (is_val<value_kwarg>(first)) {
        const attribute_getter get(args.get_kwarg("attribute", mk_val<value_undefined>()),
                                   args.get_kwarg("default", nullptr));
        for (size_t i = 1; i < args.count(); ++i) {
            const value arg     = args.get_pos(i);
            const auto* keyword = cast_val<value_kwarg>(arg);
            if (!keyword || (keyword->key != "attribute" && keyword->key != "default")) {
                throw raised_exception("map: takes attribute and default, or the name of a filter");
            }
        }
        for (const auto& item : sequence_items(args.get_pos(0))) out->push_back(get(item));
    } else {
        const auto name = first->as_string().str();
        const auto rest = args.tail(2);
        for (const auto& item : sequence_items(args.get_pos(0))) {
            out->push_back(apply_filter(name, item, rest));
        }
    }
    return out;
}

// The item at an end of what a loop would take, without a copy of a list.
static value end_item(const func_args& args, bool last) {
    args.ensure_count(1, 1);
    const value input = args.get_pos(0);
    if (is_val<value_array>(input)) {
        const auto& items = input->as_array();
        if (items.empty()) return mk_val<value_undefined>();
        return last ? items.back() : items.front();
    }
    const auto items = sequence_items(input);
    if (items.empty()) return mk_val<value_undefined>();
    return last ? items.back() : items.front();
}

static value length_filter(const func_args& args) {
    args.ensure_count(1, 1);
    const value input = args.get_pos(0);
    const size_t size = is_val<value_array>(input)    ? input->as_array().size()
                        : is_val<value_object>(input) ? input->as_ordered_object().size()
                                                      : sequence_items(input).size();
    return mk_val<value_int>(static_cast<int64_t>(size));
}

// The filters that take whatever a loop does.
static func_builtins with_sequence_filters(func_builtins own) {
    static const func_builtins shared = {
        {"first", [](const func_args& args) -> value { return end_item(args, false); }},
        {"last", [](const func_args& args) -> value { return end_item(args, true); }},
        {"list",
         [](const func_args& args) -> value {
             args.ensure_count(1, 1);
             return mk_val<value_array>(sequence_items(args.get_pos(0)));
         }},
        {"length", length_filter},
        {"reverse",
         [](const func_args& args) -> value {
             args.ensure_count(1, 1);
             auto items = sequence_items(args.get_pos(0));
             std::reverse(items.begin(), items.end());
             return mk_val<value_array>(std::move(items));
         }},
        {"join", join_filter},
        {"map", map_filter},
        {"max", extreme_filter<value_compare_op::gt>},
        {"min", extreme_filter<value_compare_op::lt>},
        {"reject", select_items<false, true>},
        {"rejectattr", select_items<true, true>},
        {"select", select_items<false, false>},
        {"selectattr", select_items<true, false>},
        {"safe", string_filter},
        {"sort", sort_filter},
        {"string", string_filter},
        {"sum", sum_filter},
        {"tojson", tojson},
        {"unique", unique_filter},
    };
    own.insert(shared.begin(), shared.end());
    return own;
}

const func_builtins& value_array_t::get_builtins() const {
    static const func_builtins builtins = with_sequence_filters({
        {"default", default_value},
        {"int", int_filter},
        {"float", float_filter},
    });
    return builtins;
}

const func_builtins& value_array_t::get_methods() const {
    static const func_builtins methods = {
        {"append",
         [](const func_args& args) -> value {
             args.ensure_count(2, 2);
             value array = args.get_pos(0);
             cast_val<value_array>(array)->push_back(args.get_pos(1));
             return array;
         }},
        {"count",
         [](const func_args& args) -> value {
             args.ensure_count(2, 2);
             const auto& items = args.get_pos(0)->as_array();
             const value item  = args.get_pos(1);
             return mk_val<value_int>(std::count_if(
                 items.begin(), items.end(), [&](const value& other) { return *other == *item; }));
         }},
        {"pop",
         [](const func_args& args) -> value {
             args.ensure_count(1, 2);
             args.ensure_vals<value_array, value_int>(true, false);
             value array = args.get_pos(0);
             return cast_val<value_array>(array)->pop_at(
                 args.count() == 2 ? args.get_pos(1)->as_int() : -1);
         }},
    };
    return methods;
}

static value object_items(const func_args& args) {
    args.ensure_vals<value_object>();
    auto result = mk_val<value_array>();
    for (const auto& pair : args.get_pos(0)->as_ordered_object()) {
        result->push_back(mk_val<value_tuple>(pair));
    }
    return result;
}

const func_builtins& value_object_t::get_builtins() const {
    static const func_builtins builtins = with_sequence_filters({
        {"default", default_value},
        {"int", int_filter},
        {"float", float_filter},
        {"items", object_items},
        {"dictsort",
         [](const func_args& args) -> value {
             args.ensure_count(1, 4);
             const bool case_sensitive = args.get_kwarg_or_pos("case_sensitive", 1)->as_bool();
             const value by            = args.get_kwarg_or_pos("by", 2);
             const bool reverse        = args.get_kwarg_or_pos("reverse", 3)->as_bool();
             const auto name           = by->is_undefined() ? "key" : by->as_string().str();
             if (name != "key" && name != "value") {
                 throw raised_exception("dictsort: by must be key or value");
             }
             const size_t position = name == "key" ? 0 : 1;
             const auto pairs      = object_items(args.tail(0));
             return mk_val<value_array>(sorted(pairs->as_array(), reverse, [&](const value& pair) {
                 return std::vector<value>{
                     comparison_key(pair->as_array()[position], case_sensitive)};
             }));
         }},
    });
    return builtins;
}

const func_builtins& value_object_t::get_methods() const {
    static const func_builtins none;
    if (!has_builtins) return none;
    static const func_builtins methods = {
        {"get",
         [](const func_args& args) -> value {
             args.ensure_count(2, 3);
             const value key = args.get_pos(1);
             value fallback  = args.get_pos(2, mk_val<value_none>());
             return key->is_undefined() ? fallback : args.get_pos(0)->at(key, fallback);
         }},
        {"items", object_items},
        {"keys",
         [](const func_args& args) -> value {
             args.ensure_vals<value_object>();
             return mk_val<value_array>(sequence_items(args.get_pos(0)));
         }},
        {"values",
         [](const func_args& args) -> value {
             args.ensure_vals<value_object>();
             auto result = mk_val<value_array>();
             for (const auto& pair : args.get_pos(0)->as_ordered_object()) {
                 result->push_back(pair.second);
             }
             return result;
         }},
    };
    return methods;
}

const func_builtins& value_none_t::get_builtins() const {
    static const func_builtins builtins = {
        {"default", default_value},
        {"tojson", tojson},
        {"int", int_filter},
        {"float", float_filter},
        {"string", string_filter},
        {"safe", string_filter},
        {"items", empty_value_fn<value_array>},
        {"map", empty_value_fn<value_array>},
        {"reject", empty_value_fn<value_array>},
        {"rejectattr", empty_value_fn<value_array>},
        {"select", empty_value_fn<value_array>},
        {"selectattr", empty_value_fn<value_array>},
        {"unique", empty_value_fn<value_array>},
    };
    return builtins;
}

const func_builtins& value_undefined_t::get_builtins() const {
    static const func_builtins builtins = {
        {"default", default_value},
        {"capitalize", empty_value_fn<value_string>},
        {"escape", empty_value_fn<value_string>},
        {"first", empty_value_fn<value_undefined>},
        {"items", empty_value_fn<value_array>},
        {"join", empty_value_fn<value_string>},
        {"last", empty_value_fn<value_undefined>},
        {"length", empty_value_fn<value_int>},
        {"list", empty_value_fn<value_array>},
        {"lower", empty_value_fn<value_string>},
        {"map", empty_value_fn<value_array>},
        {"max", empty_value_fn<value_undefined>},
        {"min", empty_value_fn<value_undefined>},
        {"reject", empty_value_fn<value_array>},
        {"rejectattr", empty_value_fn<value_array>},
        {"replace", empty_value_fn<value_string>},
        {"reverse", empty_value_fn<value_array>},
        {"safe", empty_value_fn<value_string>},
        {"select", empty_value_fn<value_array>},
        {"selectattr", empty_value_fn<value_array>},
        {"sort", empty_value_fn<value_array>},
        {"string", empty_value_fn<value_string>},
        {"strip", empty_value_fn<value_string>},
        {"sum", empty_value_fn<value_int>},
        {"title", empty_value_fn<value_string>},
        {"truncate", empty_value_fn<value_string>},
        {"unique", empty_value_fn<value_array>},
        {"upper", empty_value_fn<value_string>},
        {"wordcount", empty_value_fn<value_int>},
    };
    return builtins;
}

//////////////////////////////////


static bool is_integer(const value& val) {
    return is_val<value_int>(val) || is_val<value_bool>(val);
}

// The digits of an integer past 64 bits, or nothing.
static std::string wide_digits(const value& val) {
    const auto* number = cast_val<value_int>(val);
    return number ? number->digits : std::string();
}

// Negative, zero or positive as a is below, equal to or above b
static int compare_integers(const value& a, const value& b) {
    const std::string wide_a = wide_digits(a), wide_b = wide_digits(b);
    if (wide_a.empty() && wide_b.empty()) {
        return a->as_int() < b->as_int() ? -1 : a->as_int() > b->as_int();
    }
    const bool negative = a->as_int() < 0;
    if (negative != (b->as_int() < 0)) return negative ? -1 : 1;
    const auto x    = wide_a.empty() ? std::to_string(a->as_int()) : wide_a;
    const auto y    = wide_b.empty() ? std::to_string(b->as_int()) : wide_b;
    const int order = x.size() != y.size() ? (x.size() < y.size() ? -1 : 1) : x.compare(y);
    return negative ? -order : order;
}

bool value_compare(const value& a, const value& b, value_compare_op op) {
    if (op == eq) return *a == *b;
    if (op == ne) return !(*a == *b);
    const auto compare = [op](const auto& lhs, const auto& rhs) {
        if (op == ge) return lhs >= rhs;
        if (op == gt) return lhs > rhs;
        if (op == le) return lhs <= rhs;
        return lhs < rhs;
    };
    if (is_integer(a) && is_integer(b)) return compare(compare_integers(a, b), 0);
    if (a->is_numeric() && b->is_numeric()) {
        const auto number = [](const value& val) {
            return is_integer(val) && wide_digits(val).empty() ? static_cast<double>(val->as_int())
                                                               : val->as_float();
        };
        return compare(number(a), number(b));
    }
    if (is_val<value_string>(a) && is_val<value_string>(b)) {
        return compare(a->as_string().str(), b->as_string().str());
    }
    if (is_val<value_array>(a) && a->type() == b->type()) {
        // The first items that differ decide, then the lengths.
        const auto& x = a->as_array();
        const auto& y = b->as_array();
        for (size_t i = 0; i < std::min(x.size(), y.size()); ++i) {
            if (!(*x[i] == *y[i])) return value_compare(x[i], y[i], op);
        }
        return compare(x.size(), y.size());
    }
    throw raised_exception("Cannot order " + a->type() + " and " + b->type());
}

bool value_contains(const value& container, const value& item) {
    if (is_val<value_array>(container)) {
        const auto& items = container->as_array();
        return std::any_of(items.begin(), items.end(),
                           [&](const value& other) { return *item == *other; });
    }
    if (is_val<value_string>(container)) {
        if (!is_val<value_string>(item)) {
            throw raised_exception("'in' a string takes a string, not " + item->type());
        }
        return container->as_string().str().find(item->as_string().str()) != std::string::npos;
    }
    if (is_val<value_object>(container)) {
        return !item->is_undefined() && container->has_key(item);
    }
    if (container->is_undefined()) return false;
    throw raised_exception("'in' needs a container, not " + container->type());
}

static int64_t integer_arithmetic(operation op, int64_t a, int64_t b) {
    const auto check = [](bool fits) {
        if (!fits) throw raised_exception("Integer result past 64 bits");
    };
    switch (op) {
    case operation::add:
        check(b > 0 ? a <= INT64_MAX - b : a >= INT64_MIN - b);
        return a + b;
    case operation::subtract:
        check(b > 0 ? a >= INT64_MIN + b : a <= INT64_MAX + b);
        return a - b;
    case operation::multiply:
        if (a == 0 || b == 0) return 0;
        check(a > 0 ? (b > 0 ? a <= INT64_MAX / b : b >= INT64_MIN / a)
                    : (b > 0 ? a >= INT64_MIN / b : b >= INT64_MAX / a));
        return a * b;
    case operation::floor_divide:
    case operation::modulo: {
        if (b == 0) throw raised_exception("Division by zero");
        if (b == -1)
            return op == operation::modulo ? 0 : integer_arithmetic(operation::subtract, 0, a);
        // The remainder has the divisor's sign.
        const int64_t remainder = a % b;
        const bool adjust       = remainder != 0 && (remainder < 0) != (b < 0);
        if (op == operation::modulo) return adjust ? remainder + b : remainder;
        return a / b - (adjust ? 1 : 0);
    }
    case operation::power: {
        int64_t result = 1;
        for (int64_t base = a; b > 0; b >>= 1) {
            if (b & 1) result = integer_arithmetic(operation::multiply, result, base);
            if (b > 1) base = integer_arithmetic(operation::multiply, base, base);
        }
        return result;
    }
    default:
        throw std::runtime_error("Not an integer operation");
    }
}

static double float_arithmetic(operation op, double a, double b) {
    switch (op) {
    case operation::add:
        return a + b;
    case operation::subtract:
        return a - b;
    case operation::multiply:
        return a * b;
    case operation::power:
        return std::pow(a, b);
    default:
        break;
    }
    if (b == 0.0) throw raised_exception("Division by zero");
    if (op == operation::divide) return a / b;
    double remainder = std::fmod(a, b);
    double quotient  = (a - remainder) / b;
    if (remainder != 0.0) {
        if ((b < 0) != (remainder < 0)) {
            remainder += b;
            quotient -= 1.0;
        }
    } else {
        remainder = std::copysign(0.0, b);
    }
    if (op == operation::modulo) return remainder;
    if (quotient == 0.0) return std::copysign(0.0, a / b);
    const double floored = std::floor(quotient);
    return quotient - floored > 0.5 ? floored + 1.0 : floored;
}

value arithmetic(operation op, const value& left, const value& right) {
    if (op == operation::concatenate) {
        return mk_val<value_string>(left->as_string().append(right->as_string()));
    }
    if (left->is_numeric() && right->is_numeric()) {
        if (is_integer(left) && is_integer(right) && op != operation::divide &&
            !(op == operation::power && right->as_int() < 0)) {
            if (!wide_digits(left).empty() || !wide_digits(right).empty()) {
                throw raised_exception("Arithmetic on an integer past 64 bits");
            }
            return mk_val<value_int>(integer_arithmetic(op, left->as_int(), right->as_int()));
        }
        const auto number = [](const value& val) {
            return is_integer(val) && wide_digits(val).empty() ? static_cast<double>(val->as_int())
                                                               : val->as_float();
        };
        return mk_val<value_float>(float_arithmetic(op, number(left), number(right)));
    }
    if (op == operation::add) {
        if (is_val<value_string>(left) && is_val<value_string>(right)) {
            return mk_val<value_string>(left->as_string().append(right->as_string()));
        }
        if (is_val<value_array>(left) && is_val<value_array>(right)) {
            const auto& first = left->as_array();
            const auto& more  = right->as_array();
            std::vector<value> items;
            items.reserve(first.size() + more.size());
            items.insert(items.end(), first.begin(), first.end());
            items.insert(items.end(), more.begin(), more.end());
            return is_val<value_tuple>(left) && is_val<value_tuple>(right)
                       ? value(mk_val<value_tuple>(std::move(items)))
                       : value(mk_val<value_array>(std::move(items)));
        }
    }
    if (op == operation::multiply && (is_integer(left) || is_integer(right))) {
        // 'ab' * 3 and [0] * 3, from either side
        const value& sequence = is_integer(left) ? right : left;
        const int64_t repeat  = is_integer(left) ? left->as_int() : right->as_int();
        if (is_val<value_string>(sequence)) {
            const auto text = sequence->as_string();
            auto result     = mk_val<value_string>();
            if (repeat <= 0 || text.byte_size() == 0) return result;
            if (text.byte_size() > (size_t{1} << 24) / static_cast<size_t>(repeat)) {
                throw raised_exception("A string repeated past 16 MiB");
            }
            for (int64_t i = 0; i < repeat; ++i) result->val_str.append(text);
            return result;
        }
        if (is_val<value_array>(sequence)) {
            const auto& items = sequence->as_array();
            if (repeat > 0 && items.size() > (size_t{1} << 24) / static_cast<size_t>(repeat)) {
                throw raised_exception("An array repeated past 16 million items");
            }
            std::vector<value> result;
            for (int64_t i = 0; i < repeat && !items.empty(); ++i) {
                result.insert(result.end(), items.begin(), items.end());
            }
            return is_val<value_tuple>(sequence) ? value(mk_val<value_tuple>(std::move(result)))
                                                 : value(mk_val<value_array>(std::move(result)));
        }
    }
    if (op == operation::modulo && is_val<value_string>(left)) {
        const bool mapping = is_val<value_object>(right);
        return mk_val<value_string>(percent_format(
            left->as_string(),
            is_val<value_tuple>(right) ? right->as_array() : std::vector<value>{right},
            mapping ? right.get() : nullptr));
    }
    throw raised_exception("Unsupported operand types: " + left->type() + " and " + right->type());
}

std::string value_to_string_repr(const value& val) {
    if (!is_val<value_string>(val)) return val->as_repr();
    const std::string text = val->as_string().str();
    const char quote =
        text.find('\'') != std::string::npos && text.find('"') == std::string::npos ? '"' : '\'';
    std::string out(1, quote);
    for (const auto& ch : unicode::characters(text)) {
        const auto code = ch.value;
        if (code == quote || code == '\\') {
            out += '\\';
            out += static_cast<char>(code);
        } else if (code == '\n' || code == '\r' || code == '\t') {
            out += code == '\n' ? "\\n" : code == '\r' ? "\\r" : "\\t";
        } else if (code == ' ' || unicode::is_printable(code)) {
            out.append(text, ch.begin, ch.end - ch.begin);
        } else {
            char escaped[12];
            std::snprintf(escaped, sizeof(escaped),
                          code < 0x100     ? "\\x%02x"
                          : code < 0x10000 ? "\\u%04x"
                                           : "\\U%08x",
                          static_cast<unsigned>(code));
            out += escaped;
        }
    }
    return out + quote;
}

} // namespace jinja
