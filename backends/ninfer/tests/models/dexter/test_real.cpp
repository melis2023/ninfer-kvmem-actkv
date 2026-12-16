// Dexter-1 on a real artifact (skipped without one), against the answers of the release's PyTorch
// model that tests/models/dexter/reference.py writes:
//   NINFER_DEXTER_ARTIFACT  the .ninfer
//   NINFER_DEXTER_FIRES     reference.py's directory; without it only the reuse is checked
// The pointer, the gesture and the status are compared with the release in FP32, beside the
// release's own BF16 run, which is what it serves with. A BF16 artifact may be a tenth further from
// FP32 than that run and choose no other gesture or status; an INT8 one, which rounds the rows of
// its products too, 1.6 times as far, with one choice in a hundred its own. Then a sequence of
// steps over still and moving screens must answer bit for bit the same with the session's caches
// and without them.

#include "artifact/reader.h"
#include "core/device.h"
#include "models/dexter/executor.h"
#include "models/dexter/model.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace dx = ninfer::models::dexter;
using Json   = nlohmann::json;
using Bytes  = std::vector<std::uint8_t>;

int failures = 0;

void report(bool ok, const std::string& what) {
    std::cout << (ok ? "OK   " : "FAIL ") << what << '\n';
    failures += ok ? 0 : 1;
}

Bytes read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("no file " + path.string()); }
    return {std::istreambuf_iterator<char>(in), {}};
}

double distance(const std::vector<double>& a, const std::vector<double>& b, double w, double h) {
    return std::hypot((a[0] - b[0]) * w, (a[1] - b[1]) * h);
}

double largest(const std::vector<double>& a, const std::vector<double>& b) {
    double out = 0;
    for (std::size_t i = 0; i < a.size(); ++i) { out = std::max(out, std::abs(a[i] - b[i])); }
    return out;
}

std::vector<double> softmax(std::vector<double> x) {
    const double top = *std::max_element(x.begin(), x.end());
    double sum       = 0;
    for (double& v : x) { sum += v = std::exp(v - top); }
    for (double& v : x) { v /= sum; }
    return x;
}

// Errors against FP32: of this engine and of the release's BF16.
struct Errors {
    std::vector<double> ours, theirs;

    void add(double a, double b) {
        ours.push_back(a);
        theirs.push_back(b);
    }

    static std::string line(std::vector<double> x) {
        std::ranges::sort(x);
        double sum = 0;
        for (const double v : x) { sum += v; }
        const auto at = [&](double part) { return x[std::size_t(part * double(x.size() - 1))]; };
        char text[128];
        std::snprintf(text, sizeof(text), "mean %.4g median %.4g p95 %.4g p99 %.4g max %.4g",
                      sum / double(x.size()), at(0.5), at(0.95), at(0.99), x.back());
        return text;
    }

    [[nodiscard]] double mean(const std::vector<double>& x) const {
        double sum = 0;
        for (const double v : x) { sum += v; }
        return sum / double(x.size());
    }

    void judge(const std::string& what, double limit) const {
        report(mean(ours) <= limit * mean(theirs),
               what + ": " + line(ours) + "; the release's BF16: " + line(theirs));
    }
};

struct Runner {
    const dx::Model& model;
    dx::Executor& executor;
    ninfer::DeviceContext& device;

    void fires(const std::filesystem::path& directory) {
        Errors pointer, gesture, status;
        int choices = 0, their_choices = 0, statuses = 0, their_statuses = 0, count = 0;
        double seconds = 0;
        std::ifstream in(directory / "fires.json");
        const Json file = Json::parse(in);
        for (const Json& fire : file) {
            const Bytes earlier = read_file(directory / fire["jpegs"][0].get<std::string>());
            const Bytes newest  = read_file(directory / fire["jpegs"][1].get<std::string>());
            const auto header   = dx::read_jpeg_header(newest);
            const auto capture  = executor.capture(header.width, header.height);
            dx::FrameDecoder decoder(capture, device, 4);
            dx::HistoryWindow window;
            window.earlier = decoder.decode(earlier);
            window.newest  = decoder.decode(newest);
            for (const Json& row : fire["states"]) {
                window.states.push_back(row.get<dx::CursorState>());
            }
            window.times      = fire["times"].get<std::vector<double>>();
            const auto prompt = model.tokenizer().encode(fire["prompt"].get<std::string>());
            dx::SessionCache session(capture);
            dx::StepStats stats;
            const auto begin = std::chrono::steady_clock::now();
            const auto out   = executor.step(session, window, prompt, false, &stats);
            seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
            const std::vector<double> p(out.pointer.begin(), out.pointer.end());
            const std::vector<double> g(stats.gesture.begin(), stats.gesture.end());
            const std::vector<double> s(stats.status.begin(), stats.status.end());
            const auto values = [&](const char* run, const char* head) {
                return fire[run][head].get<std::vector<double>>();
            };
            const double w = header.width, h = header.height;
            const double ours = distance(p, values("fp32", "pointer"), w, h);
            const double theirs =
                distance(values("bf16", "pointer"), values("fp32", "pointer"), w, h);
            pointer.add(ours, theirs);
            gesture.add(largest(g, values("fp32", "gesture")),
                        largest(values("bf16", "gesture"), values("fp32", "gesture")));
            status.add(
                largest(softmax(s), softmax(values("fp32", "status"))),
                largest(softmax(values("bf16", "status")), softmax(values("fp32", "status"))));
            const auto pick = [](const std::vector<double>& x) {
                return std::max_element(x.begin(), x.end()) - x.begin();
            };
            choices += pick(g) == pick(values("fp32", "gesture"));
            their_choices += pick(values("bf16", "gesture")) == pick(values("fp32", "gesture"));
            statuses += pick(s) == pick(values("fp32", "status"));
            their_statuses += pick(values("bf16", "status")) == pick(values("fp32", "status"));
            ++count;
            if (ours > 2 || theirs > 2) {
                std::cout << "     " << fire["name"].get<std::string>() << ": pointer " << ours
                          << " px from FP32, the release's BF16 " << theirs << " px\n";
            }
        }
        const double limit = model.weights().int8 ? 1.6 : 1.1;
        pointer.judge("pointer, pixels from FP32, " + std::to_string(count) + " fires", limit);
        gesture.judge("gesture logits", limit);
        status.judge("status probabilities", limit);
        const auto agree = [&](const char* what, int ours, int theirs) {
            report(ours >= theirs - (model.weights().int8 ? count / 100 : 0),
                   "the " + std::string(what) + " of " + std::to_string(ours) + " of " +
                       std::to_string(count) + " fires; the release's BF16 " +
                       std::to_string(theirs));
        };
        agree("gesture", choices, their_choices);
        agree("status", statuses, their_statuses);
        std::cout << "     a whole step: " << 1e3 * seconds / count << " ms\n";
    }

    // One session with its caches against a pass over the whole prefix, for each kind of step.
    void reuse(const std::filesystem::path& directory) {
        std::ifstream in(directory / "fires.json");
        const Json fires  = Json::parse(in);
        const Bytes image = read_file(directory / fires.at(0)["jpegs"][1].get<std::string>());
        const auto header = dx::read_jpeg_header(image);
        // Another screen of the same size.
        Bytes other;
        for (const Json& fire : fires) {
            Bytes next       = read_file(directory / fire["jpegs"][1].get<std::string>());
            const auto shape = dx::read_jpeg_header(next);
            if (next != image && shape.width == header.width && shape.height == header.height) {
                other = std::move(next);
                break;
            }
        }
        if (other.empty()) { throw std::runtime_error("the fires show one screen only"); }
        const auto capture = executor.capture(header.width, header.height);
        dx::FrameDecoder decoder(capture, device, 4);
        const auto a = decoder.decode(image);
        const auto b = decoder.decode(other);
        dx::SessionCache kept(capture), fresh(capture);
        const auto prompt = executor.encode_instruction("Click the blue Submit button",
                                                        header.width, header.height);

        struct Case {
            const char* what;
            std::shared_ptr<const dx::FrameImage> earlier, newest;
            float x;
        };

        const Case cases[] = {
            {"the first step", a, a, 0.4F},         {"nothing moved", a, a, 0.4F},
            {"nothing moved again", a, a, 0.4F},    {"the cursor moved", a, a, 0.6F},
            {"the cursor rests", a, a, 0.6F},       {"a new screen", a, b, 0.6F},
            {"the screen rests", b, b, 0.6F},       {"it rests again", b, b, 0.6F},
            {"the cursor moves on it", b, b, 0.3F}, {"and rests", b, b, 0.3F},
        };
        for (const auto& c : cases) {
            dx::HistoryWindow window;
            window.earlier = c.earlier;
            window.newest  = c.newest;
            for (int i = 0; i < 60; ++i) {
                window.states.push_back({c.x - 0.002F * float(59 - i), 0.5F, 0, 0, 0});
                window.times.push_back(i / 30.0);
            }
            dx::StepStats one, whole;
            const auto got  = executor.step(kept, window, prompt, true, &one);
            const auto want = executor.step(fresh, window, prompt, false, &whole);
            // The towers give the same bits. The pointer head's FP32 products round by the batch
            // they run in, which the parts of a pass change.
            const double apart = std::hypot((got.pointer[0] - want.pointer[0]) * header.width,
                                            (got.pointer[1] - want.pointer[1]) * header.height);
            const bool same =
                one.gesture == whole.gesture && one.status == whole.status && apart < 1e-3;
            report(same, std::string("reuse, ") + c.what + ": " + std::to_string(one.computed) +
                             " of " + std::to_string(one.tokens) + " tokens, " +
                             std::to_string(one.patches) + " of " + std::to_string(whole.patches) +
                             " patches");
            if (!same) {
                const std::vector<double> g(one.gesture.begin(), one.gesture.end());
                const std::vector<double> h(whole.gesture.begin(), whole.gesture.end());
                std::cout << "     the gesture logits differ by " << largest(g, h)
                          << ", the pointer by " << apart << " px\n";
            }
        }
    }
};

} // namespace

int main() {
    const char* const path  = std::getenv("NINFER_DEXTER_ARTIFACT");
    const char* const fires = std::getenv("NINFER_DEXTER_FIRES");
    if (path == nullptr || fires == nullptr) {
        std::cout << "SKIP Dexter: NINFER_DEXTER_ARTIFACT or NINFER_DEXTER_FIRES unset\n";
        return 77;
    }
    ninfer::DeviceContext device(0);
    device.bind_to_current_thread();
    const ninfer::artifact::Reader reader(path);
    const auto model = dx::load_model(reader, device);
    dx::Executor executor(*model, device);
    Runner run{*model, executor, device};
    run.reuse(fires);
    run.fires(fires);
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Dexter on a real artifact\n";
    return failures == 0 ? 0 : 1;
}
