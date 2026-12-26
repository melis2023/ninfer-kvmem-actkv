// Dexter's client messages (serve/dexter_protocol.h): what a client sends is read field by field,
// anything else is refused, and the server's messages carry the release's fields.

#include "serve/dexter_protocol.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace dx = ninfer::serve::dexter;
using Json   = nlohmann::json;

int failures = 0;

void report(bool ok, const std::string& what) {
    if (!ok) { std::cerr << "FAIL " << what << '\n'; }
    failures += ok ? 0 : 1;
}

std::string pack(const Json& message) {
    std::string out;
    Json::to_msgpack(message, out);
    return out;
}

template <class T>
T read(const Json& message) {
    return std::get<T>(dx::decode(pack(message)));
}

void refuse(const std::string& what, std::string bytes) {
    try {
        (void)dx::decode(bytes);
    } catch (const std::invalid_argument&) { return; }
    report(false, "took " + what);
}

const Json kHello = {{"type", "config"},
                     {"protocol_version", 106},
                     {"package_version", "0.4.1"},
                     {"platform", "macos"},
                     {"features", Json::array({"step_mode"})}};
const Json kView  = {{"type", "view"},
                     {"display", {{"x", -1920}, {"y", 0}, {"w", 1920}, {"h", 1080}}},
                     {"wanted", {{"x", -1800}, {"y", 40}, {"w", 700}, {"h", 900}}}};
const Json kTask  = {
    {"type", "instruction"}, {"session_id", "a-B_9"}, {"text", "open the menu"}, {"frame_id", 7}};

Json observation() {
    return {{"type", "obs"},
            {"session_id", "s"},
            {"frame", Json::binary({0xff, 0xd8, 0x00})},
            {"state", {0.25, 0.5, 1, 0, -2.5}},
            {"frame_id", std::int64_t(1) << 40},
            {"t", 12.5},
            {"request", true}};
}

void test_client_messages() {
    const auto hello = read<dx::Hello>(kHello);
    report(hello.package_version == "0.4.1" && hello.platform == "macos", "config");
    const auto view = read<dx::View>(kView);
    report(view.display == ninfer::ActionRect{-1920, 0, 1920, 1080} &&
               view.wanted == ninfer::ActionRect{-1800, 40, 700, 900},
           "view");
    const auto task = read<dx::Instruction>(kTask);
    report(task.session_id == "a-B_9" && task.text == "open the menu" && task.frame_id == 7,
           "instruction");
    const auto seen = read<dx::Observation>(observation());
    report(seen.session_id == "s" && seen.frame == std::vector<std::uint8_t>{0xff, 0xd8, 0x00} &&
               seen.state == ninfer::CursorRow{0.25F, 0.5F, 1.0F, 0.0F, -2.5F} &&
               seen.frame_id == std::int64_t(1) << 40 && seen.time == 12.5 && seen.request,
           "observation");
    for (const bool null : {true, false}) { // a row without an image
        auto message = observation();
        if (null) {
            message["frame"] = nullptr;
        } else {
            message.erase("frame");
        }
        report(read<dx::Observation>(message).frame.empty(), "observation without a frame");
    }
    report(read<dx::Warmup>({{"type", "warmup"}, {"frame", Json::binary({1, 2})}}).frame.size() ==
               2,
           "warmup");
    report(read<dx::SessionBegin>({{"type", "session_begin"}, {"session_id", "x"}}).session_id ==
               "x",
           "session_begin");
    report(read<dx::SessionEnd>({{"type", "session_end"}, {"session_id", "x"}}).session_id == "x",
           "session_end");
    (void)read<dx::KeepAlive>({{"type", "keepalive"}});
}

void test_refusals() {
    refuse("no bytes", "");
    refuse("text", "hello");
    refuse("a list", pack(Json::array({1, 2})));
    refuse("a cut message", pack(observation()).substr(0, 40));
    refuse("bytes past the message", pack(kView) + "x");
    refuse("no type", pack(Json::object()));
    refuse("a server's message", pack({{"type", "actions"}}));

    const auto changed = [](Json message, const std::string& path, const Json& value) {
        message[Json::json_pointer(path)] = value;
        refuse(path + " = " + value.dump(), pack(message));
    };
    const auto without = [](Json message, const std::string& name) {
        message.erase(name);
        refuse("no " + name, pack(message));
    };
    changed(kHello, "/protocol_version", 105);
    changed(kHello, "/protocol_version", "106");
    changed(kHello, "/platform", "windows");
    changed(kHello, "/features", "step_mode");
    changed(kHello, "/features", {"speech"});
    changed(kHello, "/features", {"step_mode", "step_mode"});
    without(kHello, "features");
    changed(kView, "/wanted/w", 0);
    changed(kView, "/wanted/x", (1 << 24) + 1);
    changed(kView, "/display/h", 10.5);
    changed(kView, "/display", nullptr);
    changed(kTask, "/text", " \t\n");
    changed(kTask, "/session_id", "");
    changed(kTask, "/session_id", "a b");
    changed(kTask, "/session_id", std::string(65, 'a'));
    changed(kTask, "/frame_id", std::numeric_limits<std::uint64_t>::max());
    auto bytes    = kTask;
    bytes["text"] = "\xff\xfe";
    refuse("text that is not UTF-8", pack(bytes));
    changed(observation(), "/frame", "jpeg");
    changed(observation(), "/state", {0.25, 0.5, 1, 0});
    changed(observation(), "/state/0", "0.25");
    changed(observation(), "/state/0", std::nan(""));
    changed(observation(), "/t", std::numeric_limits<double>::infinity());
    changed(observation(), "/request", 1);
    for (const char* name : {"session_id", "state", "frame_id", "t", "request"}) {
        without(observation(), name);
    }
}

void test_step_calls() {
    const Json row  = {{"state", {0.25, 0.5, 1, 0, -2.5}}, {"t", 1.5}};
    auto seen       = row;
    seen["t"]       = 1.75;
    const auto call = [&](const Json& frame, const Json& last) {
        auto with     = last;
        with["frame"] = frame;
        return Json{{"session_id", "s-1"}, {"instruction", "open"}, {"observations", {row, with}}};
    };
    const std::vector<std::uint8_t> bytes{0xff, 0xd8, 0x00, 0x7f};
    const auto check = [&](const dx::StepCall& got, const std::string& what) {
        report(got.session_id == "s-1" && got.instruction == "open" &&
                   got.observations.size() == 2 && got.observations[0].frame.empty() &&
                   got.observations[0].time == 1.5 && got.observations[1].frame == bytes &&
                   got.observations[1].time == 1.75 &&
                   got.observations[1].state == ninfer::CursorRow{0.25F, 0.5F, 1.0F, 0.0F, -2.5F},
               what);
    };
    const auto msgpack = dx::BodyFormat::Msgpack, json = dx::BodyFormat::Json;
    check(dx::decode_step(pack(call(Json::binary(bytes), seen)), msgpack), "a msgpack step");
    check(dx::decode_step(call("/9gAfw==", seen).dump(), json), "a JSON step");
    auto later = call("/9gA", seen);
    later.erase("instruction");
    const auto got = dx::decode_step(later.dump(), json);
    report(got.instruction.empty() && got.observations[1].frame.size() == 3, "a later step");

    const auto wrong = [](const std::string& what, const std::string& body, dx::BodyFormat format) {
        try {
            (void)dx::decode_step(body, format);
        } catch (const std::invalid_argument&) { return; }
        report(false, "took a step with " + what);
    };
    wrong("msgpack for JSON", pack(call(Json::binary(bytes), seen)), json);
    wrong("JSON for msgpack", call("/9gA", seen).dump(), msgpack);
    wrong("bytes for base64", call(Json::array({1, 2}), seen).dump(), json);
    wrong("base64 of a wrong length", call("/9g", seen).dump(), json);
    wrong("base64 with another character", call("/9g*", seen).dump(), json);
    wrong("no frame at the end", call(nullptr, seen).dump(), json);
    wrong("base64 in msgpack", pack(call("/9gA", seen)), msgpack);
    // A list in a list, 200,000 times: the parser calls itself for each.
    wrong("nested lists", std::string(200000, '\x91') + '\x01', msgpack);
    for (const char* name : {"session_id", "observations"}) {
        auto without = call("/9gA", seen);
        without.erase(name);
        wrong(std::string("no ") + name, without.dump(), json);
    }
    auto empty            = call("/9gA", seen);
    empty["observations"] = Json::array();
    wrong("no observations", empty.dump(), json);
    wrong("a number for an observation", Json{{"session_id", "s"}, {"observations", {1}}}.dump(),
          json);

    ninfer::ActionStep step;
    step.rows   = {{0.5F, 0.25F, 1, 0, 0}};
    step.status = ninfer::ActionTaskStatus::Complete;
    for (const auto format : {msgpack, json}) {
        const std::string body = dx::step_answer(step, 2.5, 3.5, format);
        const Json answer      = format == json ? Json::parse(body) : Json::from_msgpack(body);
        report(answer == Json({{"rows", {{0.5, 0.25, 1.0, 0.0, 0.0}}},
                               {"first_t", 2.5},
                               {"step_status", "complete"},
                               {"inference_ms", 3.5}}),
               "a step's answer");
    }
}

void test_server_messages() {
    const auto unpack = [](const std::string& bytes) { return Json::from_msgpack(bytes); };
    ninfer::ActionModelInfo model;
    model.name = "dexter-1", model.control_hz = 30, model.rows = 4, model.action_offset = 2;
    model.button_threshold = 0.5, model.cursor_deadzone = 0.001;
    model.scroll_threshold = 0.25, model.scroll_gain = 3;
    const Json config = unpack(dx::server_config(model));
    report(config.at("type") == "server_config" && config.at("protocol_version") == 106 &&
               config.at("control_hz") == 30 && config.at("model") == "dexter-1" &&
               config.at("image_schedule").at("request_stride") == 4 &&
               config.at("play").at("scroll_gain") == 3.0 && config.at("allowed_features").empty(),
           "server_config");

    ninfer::ActionStep step;
    step.frame_id      = 41;
    step.rows          = {{0.5F, 0.25F, 1, 0, 0}, {0.5F, 0.25F, 0, 0, -1}};
    step.status        = ninfer::ActionTaskStatus::Complete;
    const Json actions = unpack(dx::actions("s", step, model, 3.5));
    report(actions.at("type") == "actions" && actions.at("session_id") == "s" &&
               actions.at("read_frame_id") == 41 && actions.at("first_frame_id") == 43 &&
               actions.at("rows").size() == 2 && actions.at("rows")[1][4] == -1.0 &&
               actions.at("inference_ms") == 3.5 && actions.at("step_status") == "complete",
           "actions");
    step.status = ninfer::ActionTaskStatus::Impossible;
    report(unpack(dx::actions("s", step, model, 0)).at("step_status") == "impossible",
           "impossible");
    step.status = ninfer::ActionTaskStatus::InProgress;
    report(unpack(dx::actions("s", step, model, 0)).at("step_status") == "none", "in progress");

    report(
        unpack(dx::view_set({-5, 6, 70, 80})) ==
            Json({{"type", "view_set"}, {"capture", {{"x", -5}, {"y", 6}, {"w", 70}, {"h", 80}}}}),
        "view_set");
    report(unpack(dx::view_refused("small")) ==
               Json({{"type", "view_refused"}, {"reason", "small"}}),
           "view_refused");
    report(unpack(dx::warmup_done()) == Json({{"type", "warmup_done"}}), "warmup_done");
    report(unpack(dx::session_ready("s")) == Json({{"type", "session_ready"}, {"session_id", "s"}}),
           "session_ready");
    report(unpack(dx::session_ended("s")) == Json({{"type", "session_ended"}, {"session_id", "s"}}),
           "session_ended");
    report(unpack(dx::observation_ack("s", 9)) ==
               Json({{"type", "obs_ack"}, {"session_id", "s"}, {"frame_id", 9}}),
           "obs_ack");
}

} // namespace

int main() {
    test_client_messages();
    test_refusals();
    test_step_calls();
    test_server_messages();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " Dexter's protocol\n";
    return failures == 0 ? 0 : 1;
}
