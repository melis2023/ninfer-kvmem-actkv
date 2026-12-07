#pragma once

#include <string>
#include <string_view>

namespace ninfer::serve {

// Some model artifacts do not expose their thinking close marker to the Engine.
// The whole reply then arrives in the reasoning channel, including the literal
// "</think>" and the answer that follows it. Left as-is, the client receives an
// assistant message with empty `content` and an answer stuffed into reasoning;
// echoing that history makes the next turn continue the same "thinking" and
// loop. Repair the split at the serving boundary.

inline void trim_left(std::string & value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        value.clear();
        return;
    }
    if (first != 0) value.erase(0, first);
}

inline void trim_right(std::string & value) {
    const auto last = value.find_last_not_of(" \t\r\n");
    if (last == std::string::npos) {
        value.clear();
        return;
    }
    value.resize(last + 1);
}

inline size_t find_think_tag(const std::string & text, size_t from, bool closing) {
    const std::string needle = closing ? "</think" : "<think";
    for (size_t p = text.find(needle, from); p != std::string::npos;
         p = text.find(needle, p + needle.size())) {
        size_t q = p + needle.size();
        while (q < text.size() && (text[q] == ' ' || text[q] == '\t' ||
                                   text[q] == '\r' || text[q] == '\n')) {
            ++q;
        }
        if (q < text.size() && text[q] == '>') return p;
    }
    return std::string::npos;
}

inline void strip_think_tags(std::string & text) {
    for (bool closing : {false, true}) {
        for (;;) {
            const size_t p = find_think_tag(text, 0, closing);
            if (p == std::string::npos) break;
            const size_t gt = text.find('>', p);
            text.erase(p, gt == std::string::npos ? text.size() - p : gt + 1 - p);
        }
    }
}

// If reasoning swallowed the close marker, move everything after it to `text`.
inline void split_leaked_thinking(std::string & reasoning, std::string & text) {
    const size_t close = reasoning.find("</think>");
    if (close == std::string::npos) return;
    std::string answer = reasoning.substr(close + 8);
    reasoning.resize(close);
    strip_think_tags(reasoning);
    trim_right(reasoning);
    trim_left(answer);
    if (answer.empty()) return;
    if (text.empty()) {
        text = std::move(answer);
    } else {
        text = answer + text;
    }
}

} // namespace ninfer::serve
