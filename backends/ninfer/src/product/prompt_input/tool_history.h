#pragma once

#include "ninfer/request.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ninfer::product {

// The tool calls of a conversation's history as the chat templates need them. Message is ChatMessage
// for a messages file and the server's ChatTurn for the HTTP endpoints, so that both render a
// conversation alike.

// Calls and results without an id, as the legacy function_call and function messages have none:
// each call gets one that its place in the history names, and the results after it take the ids of
// those calls in order. A template may look a result's function up by it.
template <class Message>
void name_calls_without_ids(std::vector<Message>& messages) {
    for (std::size_t index = 0; index < messages.size(); ++index) {
        std::vector<std::string> made;
        for (auto& call : messages[index].tool_calls) {
            if (!call.id.empty()) { continue; }
            call.id = "call_" + std::to_string(index) + "_" + std::to_string(made.size());
            made.push_back(call.id);
        }
        std::size_t next = 0;
        for (std::size_t result = index + 1; result < messages.size() &&
                                             messages[result].role == ChatRole::Tool &&
                                             next < made.size();
             ++result) {
            if (messages[result].tool_call_id.empty()) {
                messages[result].tool_call_id = made[next++];
            }
        }
    }
}

// Puts the tool results that directly follow an assistant message into the order of its calls: the
// chat templates print no call id, so a result reads as the answer to the call in its place.
// Results that do not each name a different call of that message keep their order.
template <class Message>
void order_tool_results(std::vector<Message>& messages) {
    for (auto message = messages.begin(); message != messages.end(); ++message) {
        if (message->tool_calls.size() < 2) { continue; }
        std::unordered_map<std::string_view, std::size_t> positions;
        for (const auto& call : message->tool_calls) {
            positions.emplace(call.id, positions.size());
        }
        const auto first = message + 1;
        const auto last  = std::find_if(first, messages.end(), [](const Message& next) {
            return next.role != ChatRole::Tool;
        });
        std::unordered_set<std::size_t> answered;
        const bool matched = std::all_of(first, last, [&](const Message& result) {
            const auto position = positions.find(result.tool_call_id);
            return position != positions.end() && answered.insert(position->second).second;
        });
        if (!matched) { continue; }
        std::sort(first, last, [&](const Message& left, const Message& right) {
            return positions.at(left.tool_call_id) < positions.at(right.tool_call_id);
        });
    }
}

} // namespace ninfer::product
