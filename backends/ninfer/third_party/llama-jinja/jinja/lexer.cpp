#include "lexer.h"
#include "runtime.h"

#include <cctype>
#include <string>
#include <vector>

namespace jinja {

static void string_lstrip(std::string& s, const char* chars) {
    size_t start = s.find_first_not_of(chars);
    if (start == std::string::npos) {
        s.clear();
    } else {
        s.erase(0, start);
    }
}

static void string_rstrip(std::string& s, const char* chars) {
    size_t end = s.find_last_not_of(chars);
    if (end == std::string::npos) {
        s.clear();
    } else {
        s.erase(end + 1);
    }
}

lexer_result lexer::tokenize(const std::string& source) {
    std::vector<token> tokens;

    // NOTE: do NOT transform the source string (i.e. preprocessing), as we need to keep
    //       the original character positions for error reporting etc.
    std::string src = source;

    if (source.empty()) { return {tokens, src}; }

    // Normalize \r\n or \r to \n
    for (std::string::size_type pos = 0; (pos = src.find("\r\n", pos)) != std::string::npos;) {
        src.erase(pos, 1);
        ++pos;
    }
    for (std::string::size_type pos = 0; (pos = src.find("\r", pos)) != std::string::npos;) {
        src.replace(pos, 1, 1, '\n');
        ++pos;
    }

    // In the default configuration:
    //  - a single trailing newline is stripped if present
    //  - other whitespace (spaces, tabs, newlines etc.) is returned unchanged
    if (source.back() == '\n') { src.pop_back(); }

    size_t pos                 = 0;
    size_t start_pos           = 0;
    size_t curly_bracket_depth = 0;

    const auto at = [&](size_t index) { return index < src.size() ? src[index] : '\0'; };

    auto consume_while = [&](bool (*predicate)(char)) -> std::string {
        std::string str;
        while (pos < src.size() && predicate(src[pos])) { str += src[pos++]; }
        return str;
    };

    // The code point of an escape of `count` hexadecimal digits at pos, as UTF-8.
    const auto escaped_code_point = [&](size_t count) -> std::string {
        if (pos + count > src.size()) {
            throw lexer_exception("truncated \\x, \\u or \\U escape", source, pos);
        }
        unsigned long code = 0;
        for (size_t i = 0; i < count; ++i) {
            const char hex = src[pos + i];
            if (!std::isxdigit(static_cast<unsigned char>(hex))) {
                throw lexer_exception("invalid \\x, \\u or \\U escape", source, pos);
            }
            code = code * 16 + static_cast<unsigned long>(
                                   is_integer(hex) ? hex - '0' : std::tolower(hex) - 'a' + 10);
        }
        if (code > 0x10FFFF) throw lexer_exception("escape past U+10FFFF", source, pos);
        pos += count;
        std::string out;
        if (code < 0x80) {
            out += static_cast<char>(code);
        } else {
            const int continuation         = code < 0x800 ? 1 : code < 0x10000 ? 2 : 3;
            constexpr unsigned long lead[] = {0, 0xC0, 0xE0, 0xF0};
            out += static_cast<char>(lead[continuation] | (code >> (6 * continuation)));
            for (int shift = 6 * (continuation - 1); shift >= 0; shift -= 6) {
                out += static_cast<char>(0x80 | ((code >> shift) & 0x3F));
            }
        }
        return out;
    };

    // The text of a string literal whose opening quote is behind pos, with Python's escapes: one
    // that Python does not know keeps its backslash.
    auto consume_string = [&](char quote) -> std::string {
        std::string str;
        while (pos < src.size() && src[pos] != quote) {
            if (src[pos] != '\\') {
                str += src[pos++];
                continue;
            }
            if (++pos >= src.size()) {
                throw lexer_exception("unexpected end of input after escape character", source,
                                      pos);
            }
            const char escaped = src[pos++];
            if (escaped == 'x' || escaped == 'u' || escaped == 'U') {
                str += escaped_code_point(escaped == 'x' ? 2 : escaped == 'u' ? 4 : 8);
            } else if (escaped >= '0' && escaped <= '7') {
                int code = escaped - '0';
                for (int i = 0; i < 2 && at(pos) >= '0' && at(pos) <= '7'; ++i) {
                    code = code * 8 + (src[pos++] - '0');
                }
                if (code >= 0x80) str += static_cast<char>(0xC0 | (code >> 6));
                str += static_cast<char>(code >= 0x80 ? 0x80 | (code & 0x3F) : code);
            } else if (const auto it = escape_chars.find(escaped); it != escape_chars.end()) {
                str += it->second;
            } else if (escaped != '\n') { // a line continuation leaves nothing
                str += '\\';
                str += escaped;
            }
        }
        if (pos >= src.size()) {
            throw lexer_exception("unexpected end of input in a string", source, start_pos);
        }
        ++pos; // Skip closing quote
        return str;
    };

    // A number: 12, 1_000, 0x1f, 0o17, 0b11, 1.5, 1e-3. Behind a dot it is an index, so `a.1.0`
    // reads two of them.
    auto consume_numeric = [&](bool index) -> std::string {
        const auto digit_of = [](char c) {
            return is_integer(c)                                  ? c - '0'
                   : std::isxdigit(static_cast<unsigned char>(c)) ? std::tolower(c) - 'a' + 10
                                                                  : 99;
        };
        const auto digits = [&](int base) {
            std::string out;
            while (digit_of(at(pos)) < base ||
                   (at(pos) == '_' && !out.empty() && digit_of(at(pos + 1)) < base)) {
                if (src[pos] != '_') out += src[pos];
                ++pos;
            }
            return out;
        };
        if (!index && src[pos] == '0') {
            const char kind =
                static_cast<char>(std::tolower(static_cast<unsigned char>(at(pos + 1))));
            const int base = kind == 'x' ? 16 : kind == 'o' ? 8 : kind == 'b' ? 2 : 0;
            if (base != 0 && digit_of(at(pos + 2)) < base) {
                pos += 2;
                try {
                    return std::to_string(std::stoll(digits(base), nullptr, base));
                } catch (const std::out_of_range&) {
                    throw lexer_exception("integer literal past 64 bits", source, start_pos);
                }
            }
        }
        std::string num = digits(10);
        if (index) return num;
        if (at(pos) == '.' && is_integer(at(pos + 1))) {
            ++pos; // Consume '.'
            num += "." + digits(10);
        }
        const bool sign = at(pos + 1) == '+' || at(pos + 1) == '-';
        if ((at(pos) == 'e' || at(pos) == 'E') && is_integer(at(pos + (sign ? 2 : 1)))) {
            num += 'e';
            ++pos;
            if (sign) num += src[pos++];
            num += digits(10);
        }
        return num;
    };

    auto next_pos_is = [&](std::initializer_list<char> chars, size_t n = 1) -> bool {
        if (pos + n >= src.size()) return false;
        for (char c : chars) {
            if (src[pos + n] == c) return true;
        }
        return false;
    };

    // note: default config for chat template: lstrip_blocks = true, trim_blocks = true

    // text\n[space]{block} --> text\n{block}
    bool opt_lstrip_blocks = true;

    // {block}\n[space]text --> {block}[space]text
    bool opt_trim_blocks = true;

    // options set dynamically based on current/last block
    bool is_lstrip_block = false; // example: {%-
    bool is_rstrip_block = false; // example: -%}

    while (pos < src.size()) {
        start_pos = pos;

        // First, consume all text that is outside of a Jinja statement or expression
        token::type last_token_type = tokens.empty() ? token::close_statement // initial state
                                                     : tokens.back().t;
        if (last_token_type == token::close_statement ||
            last_token_type == token::close_expression || last_token_type == token::comment) {

            bool last_block_can_rm_newline = false;
            is_rstrip_block                = false;
            if (pos > 3) {
                char c0 = src[pos - 3];
                char c1 = src[pos - 2];
                char c2 = src[pos - 1];
                // strip if: -[%}#]}text
                is_rstrip_block = c0 == '-' && (c1 == '%' || c1 == '}' || c1 == '#') && c2 == '}';
                // match behavior of hf.js: exclude {{ and }} cases, regex: ([#%-]})
                last_block_can_rm_newline =
                    c0 != '+' && (c1 == '#' || c1 == '%' || c1 == '-') && c2 == '}';
            }

            size_t start = pos;
            size_t end   = start;
            while (pos < src.size() &&
                   // Keep going until we hit the next Jinja statement or expression
                   !(src[pos] == '{' && next_pos_is({'%', '{', '#'}))) {
                end = ++pos;
            }

            // equivalent to hf.js code: template.replace(/^[ \t]*({[#%-])/gm, "$1");
            // {%+ keeps the space before the block, +%} the line break behind it
            if (opt_lstrip_blocks && src[pos] == '{' && next_pos_is({'%', '#', '-'}) &&
                !next_pos_is({'+'}, 2)) {
                size_t current = end;
                while (current > start) {
                    char c = src[current - 1];
                    if (c == '\n') {
                        end = current; // Trim from the start of the line
                        break;
                    }
                    if (!std::isspace(static_cast<unsigned char>(c))) {
                        break; // Found non-whitespace before newline, keep
                    }
                    if (current == 1) {
                        end = 0; // Trim from the start of the string
                        break;
                    }
                    --current;
                }
            }

            std::string text = src.substr(start, end - start);

            // equivalent to hf.js code: template.replace(/([#%-]})\n/g, "$1");
            if (opt_trim_blocks && last_block_can_rm_newline) {
                if (!text.empty() && text.front() == '\n') { text.erase(text.begin()); }
            }

            if (is_rstrip_block) {
                // example: {last_block}[space]text
                // doing lstrip on text, effectively rstrip the LAST block
                string_lstrip(text, " \t\r\n");
            }

            is_lstrip_block =
                src[pos] == '{' && next_pos_is({'{', '%', '#'}) && next_pos_is({'-'}, 2);
            if (is_lstrip_block) {
                // example: text[space]{current_block}
                // doing rstrip on text, effectively lstrip the CURRENT block
                string_rstrip(text, " \t\r\n");
            }

            if (!text.empty()) {
                tokens.push_back({token::text, text, start_pos});
                continue;
            }
        }

        // Possibly consume a comment
        // TODO: handle lstrip/rstrip for comments? (not important for now)
        if (src[pos] == '{' && next_pos_is({'#'})) {
            start_pos = pos;
            pos += 2; // Skip the opening {#
            std::string comment;
            while (!(src[pos] == '#' && next_pos_is({'}'}))) {
                if (pos + 2 >= src.size()) {
                    throw lexer_exception("missing end of comment tag", source, pos);
                }
                comment += src[pos++];
            }
            tokens.push_back({token::comment, comment, start_pos});
            pos += 2; // Skip the closing #}
            continue;
        }

        // Consume (and ignore) all whitespace inside Jinja statements or expressions
        consume_while([](char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; });

        if (pos >= src.size()) break;

        char ch = src[pos];

        // Try to match one of the tokens in the mapping table
        bool matched = false;
        for (const auto& [seq, typ] : ordered_mapping_table) {
            start_pos = pos;
            // Inside an object literal, don't treat "}}" as expression-end
            if (seq == "}}" && curly_bracket_depth > 0) { continue; }
            if (pos + seq.size() <= src.size() && src.substr(pos, seq.size()) == seq) {
                tokens.push_back({typ, seq, start_pos});
                if (typ == token::open_expression) {
                    curly_bracket_depth = 0;
                } else if (typ == token::open_curly_bracket) {
                    ++curly_bracket_depth;
                } else if (typ == token::close_curly_bracket) {
                    --curly_bracket_depth;
                }

                pos += seq.size();
                matched = true;
                break; // continue main loop
            }
        }
        if (matched) continue; // continue main loop

        // Strings
        if (ch == '\'' || ch == '"') {
            start_pos = pos;
            ++pos; // Skip opening quote
            tokens.push_back({token::string_literal, consume_string(ch), start_pos});
            continue;
        }

        // Numbers
        if (is_integer(ch)) {
            start_pos        = pos;
            const bool index = !tokens.empty() && tokens.back().t == token::dot;
            std::string num  = consume_numeric(index);
            tokens.push_back({token::numeric_literal, num, start_pos});
            continue;
        }

        // Identifiers
        if (is_word(ch)) {
            start_pos        = pos;
            std::string word = consume_while(is_word);
            tokens.push_back({token::identifier, word, start_pos});
            continue;
        }

        throw lexer_exception(std::string("unexpected character: ") + ch, source, pos);
    }

    return {std::move(tokens), src};
}

} // namespace jinja
