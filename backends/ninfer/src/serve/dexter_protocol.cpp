#include "serve/dexter_protocol.h"

#include "text/exact_json.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::serve::dexter {
namespace {

using Json = nlohmann::json;

[[noreturn]] void fail(const std::string& message) { throw std::invalid_argument(message); }

const Json& field(const Json& map, const char* name) {
    if (!map.is_object() || !map.contains(name)) {
        fail("missing field '" + std::string(name) + "'");
    }
    return map.at(name);
}

[[noreturn]] void wrong(const char* name, const char* kind) {
    fail("field '" + std::string(name) + "' must be " + kind);
}

std::int64_t integer(const Json& map, const char* name) {
    const Json& value = field(map, name);
    if (!value.is_number_integer() ||
        (value.is_number_unsigned() &&
         value.get<std::uint64_t>() > std::uint64_t(std::numeric_limits<std::int64_t>::max()))) {
        wrong(name, "an integer");
    }
    return value.get<std::int64_t>();
}

double number(const Json& value, const char* name) {
    if (!value.is_number()) { wrong(name, "a finite number"); }
    const double out = value.get<double>();
    if (!std::isfinite(out)) { wrong(name, "a finite number"); }
    return out;
}

std::string string(const Json& map, const char* name) {
    const Json& value = field(map, name);
    if (!value.is_string()) { wrong(name, "a string"); }
    try {
        (void)value.dump(); // refuses bytes that are not UTF-8
    } catch (const Json::exception&) { wrong(name, "UTF-8"); }
    return value.get<std::string>();
}

std::vector<std::uint8_t> binary(const Json& map, const char* name) {
    const Json& value = field(map, name);
    if (!value.is_binary()) { wrong(name, "bytes"); }
    return value.get_binary();
}

std::vector<std::uint8_t> base64(const Json& map, const char* name) {
    const Json& value = field(map, name);
    if (!value.is_string()) { wrong(name, "base64"); }
    std::string_view text = value.get_ref<const std::string&>();
    constexpr auto digits = [] {
        std::array<std::int8_t, 256> out{};
        out.fill(-1);
        constexpr std::string_view kDigits =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (std::size_t i = 0; i < kDigits.size(); ++i) {
            out[static_cast<unsigned char>(kDigits[i])] = std::int8_t(i);
        }
        return out;
    }();
    if (text.size() % 4 != 0) { wrong(name, "base64"); }
    for (int i = 0; i < 2 && text.ends_with('='); ++i) { text.remove_suffix(1); }
    std::vector<std::uint8_t> out;
    out.reserve(text.size() / 4 * 3 + 2);
    std::uint32_t bits = 0;
    int held           = 0;
    for (const char c : text) {
        const int digit = digits[static_cast<unsigned char>(c)];
        if (digit < 0) { wrong(name, "base64"); }
        bits = bits << 6 | std::uint32_t(digit);
        held += 6;
        if (held >= 8) {
            held -= 8;
            out.push_back(std::uint8_t(bits >> held));
        }
    }
    return out;
}

CursorRow cursor_row(const Json& map) {
    CursorRow out{};
    const Json& state = field(map, "state");
    if (!state.is_array() || state.size() != out.size()) {
        fail("state must have " + std::to_string(out.size()) + " values");
    }
    for (std::size_t i = 0; i < out.size(); ++i) { out[i] = float(number(state[i], "state")); }
    return out;
}

std::string session_id(const Json& map) {
    auto id          = string(map, "session_id");
    const bool valid = !id.empty() && id.size() <= 64 && std::ranges::all_of(id, [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
               c == '_' || c == '-';
    });
    if (!valid) { fail("bad session id"); }
    return id;
}

ActionRect rect(const Json& map, const char* name) {
    const Json& value     = field(map, name);
    const auto coordinate = [&](const char* part, int least) {
        // Bounds the sums of two coordinates to int.
        constexpr std::int64_t kMost = 1 << 24;
        const auto out               = integer(value, part);
        if (out < least || out > kMost) {
            fail("field '" + std::string(part) + "' of '" + name + "' is out of range");
        }
        return int(out);
    };
    return {coordinate("x", -(1 << 24)), coordinate("y", -(1 << 24)), coordinate("w", 1),
            coordinate("h", 1)};
}

Hello hello(const Json& map) {
    if (integer(map, "protocol_version") != kProtocolVersion) {
        fail("the protocol version is not " + std::to_string(kProtocolVersion));
    }
    Hello out{string(map, "package_version"), string(map, "platform")};
    if (out.platform != "macos" && out.platform != "linux") {
        fail("unknown platform '" + out.platform + "'");
    }
    const Json& features = field(map, "features");
    if (!features.is_array()) { wrong("features", "a list"); }
    for (const Json& feature : features) {
        if (feature != "play_settings" && feature != "step_mode" && feature != "debug_data") {
            fail("unknown feature in field 'features'");
        }
        if (std::ranges::count(features, feature) != 1) {
            fail("field 'features' names a feature twice");
        }
    }
    return out;
}

Instruction instruction(const Json& map) {
    Instruction out{session_id(map), string(map, "text"), integer(map, "frame_id")};
    if (out.text.find_first_not_of(" \t\n\r\f\v") == std::string::npos) {
        fail("the instruction is blank");
    }
    return out;
}

Observation observation(const Json& map) {
    Observation out;
    out.session_id = session_id(map);
    if (map.contains("frame") && !map.at("frame").is_null()) { out.frame = binary(map, "frame"); }
    out.state           = cursor_row(map);
    out.frame_id        = integer(map, "frame_id");
    out.time            = number(field(map, "t"), "t");
    const Json& request = field(map, "request");
    if (!request.is_boolean()) { wrong("request", "a boolean"); }
    out.request = request.get<bool>();
    return out;
}

// Reads msgpack with a bounded number of arrays and maps in one another: the parser calls itself
// for each, on a thread's stack.
Json from_msgpack(std::string_view bytes) {
    struct Nesting final : nlohmann::json_sax<Json> {
        std::size_t depth = 0;

        bool open() { return ++depth <= text::kMaxJsonNesting; }

        bool close() {
            --depth;
            return true;
        }

        bool null() override { return true; }

        bool boolean(bool) override { return true; }

        bool number_integer(number_integer_t) override { return true; }

        bool number_unsigned(number_unsigned_t) override { return true; }

        bool number_float(number_float_t, const string_t&) override { return true; }

        bool string(string_t&) override { return true; }

        bool binary(binary_t&) override { return true; }

        bool start_object(std::size_t) override { return open(); }

        bool key(string_t&) override { return true; }

        bool end_object() override { return close(); }

        bool start_array(std::size_t) override { return open(); }

        bool end_array() override { return close(); }

        bool parse_error(std::size_t, const std::string&, const Json::exception&) override {
            return false; // from_msgpack() below says what is wrong
        }
    } nesting;

    (void)Json::sax_parse(bytes, &nesting, Json::input_format_t::msgpack);
    if (nesting.depth > text::kMaxJsonNesting) { fail("arrays and maps nested too deeply"); }
    return Json::from_msgpack(bytes);
}

std::string encode(const Json& message) {
    std::string out;
    Json::to_msgpack(message, out);
    return out;
}

} // namespace

ClientMessage decode(std::string_view bytes) {
    Json map;
    try {
        map = from_msgpack(bytes);
    } catch (const Json::exception& error) { fail(std::string("not msgpack: ") + error.what()); }
    if (!map.is_object()) { fail("a message must be a map"); }
    const std::string type = string(map, "type");
    if (type == "obs") { return observation(map); }
    if (type == "keepalive") { return KeepAlive{}; }
    if (type == "config") { return hello(map); }
    if (type == "view") { return View{rect(map, "display"), rect(map, "wanted")}; }
    if (type == "warmup") { return Warmup{binary(map, "frame")}; }
    if (type == "session_begin") { return SessionBegin{session_id(map)}; }
    if (type == "session_end") { return SessionEnd{session_id(map)}; }
    if (type == "instruction") { return instruction(map); }
    fail("unexpected message type '" + type + "'");
}

StepCall decode_step(std::string_view body, BodyFormat format) {
    const bool json = format == BodyFormat::Json;
    Json map;
    try {
        map = json ? Json::parse(body) : from_msgpack(body);
    } catch (const Json::exception& error) {
        fail(std::string(json ? "not JSON: " : "not msgpack: ") + error.what());
    }
    StepCall out{.session_id = session_id(map), .instruction = {}, .observations = {}};
    if (map.contains("instruction")) { out.instruction = string(map, "instruction"); }
    const Json& seen = field(map, "observations");
    if (!seen.is_array() || seen.empty()) { wrong("observations", "a list that is not empty"); }
    for (const Json& one : seen) {
        auto& to = out.observations.emplace_back();
        if (one.is_object() && one.contains("frame") && !one.at("frame").is_null()) {
            to.frame = json ? base64(one, "frame") : binary(one, "frame");
        }
        to.state = cursor_row(one);
        to.time  = number(field(one, "t"), "t");
    }
    if (out.observations.back().frame.empty()) { fail("the last observation needs a frame"); }
    return out;
}

std::string server_config(const ActionModelInfo& model) {
    return encode({{"type", "server_config"},
                   {"protocol_version", kProtocolVersion},
                   {"control_hz", model.control_hz},
                   {"image_schedule",
                    {{"request_stride", model.rows},
                     {"images_per_request", 1},
                     {"image_stride", 1},
                     {"image_on_every_capture", true}}},
                   {"play",
                    {{"button_threshold", model.button_threshold},
                     {"cursor_deadzone", model.cursor_deadzone},
                     {"scroll_threshold", model.scroll_threshold},
                     {"scroll_gain", model.scroll_gain}}},
                   {"combine", {{"name", "play_steps"}, {"numbers", Json::object()}}},
                   {"model", model.name},
                   {"allowed_features", Json::array()}});
}

std::string view_set(const ActionRect& capture) {
    return encode(
        {{"type", "view_set"},
         {"capture",
          {{"x", capture.x}, {"y", capture.y}, {"w", capture.width}, {"h", capture.height}}}});
}

std::string view_refused(std::string_view reason) {
    return encode({{"type", "view_refused"}, {"reason", reason}});
}

std::string warmup_done() { return encode({{"type", "warmup_done"}}); }

std::string session_ready(std::string_view session_id) {
    return encode({{"type", "session_ready"}, {"session_id", session_id}});
}

std::string session_ended(std::string_view session_id) {
    return encode({{"type", "session_ended"}, {"session_id", session_id}});
}

std::string observation_ack(std::string_view session_id, std::int64_t frame_id) {
    return encode({{"type", "obs_ack"}, {"session_id", session_id}, {"frame_id", frame_id}});
}

namespace {

const char* status_name(ActionTaskStatus status) {
    return status == ActionTaskStatus::Complete     ? "complete"
           : status == ActionTaskStatus::Impossible ? "impossible"
                                                    : "none";
}

} // namespace

std::string step_answer(const ActionStep& step, double first_time, double inference_ms,
                        BodyFormat format) {
    const Json answer = {{"rows", step.rows},
                         {"first_t", first_time},
                         {"step_status", status_name(step.status)},
                         {"inference_ms", inference_ms}};
    return format == BodyFormat::Json ? answer.dump() : encode(answer);
}

std::string actions(std::string_view session_id, const ActionStep& step,
                    const ActionModelInfo& model, double inference_ms) {
    return encode({{"type", "actions"},
                   {"session_id", session_id},
                   {"rows", step.rows},
                   {"first_frame_id", step.frame_id + model.action_offset},
                   {"read_frame_id", step.frame_id},
                   {"inference_ms", inference_ms},
                   {"step_status", status_name(step.status)}});
}

} // namespace ninfer::serve::dexter
