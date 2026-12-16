// The host half of a Dexter-1 step against the release: JPEG pixels and resizes (CRC-32 of the
// release's bytes), the prefix layout, the timestamps, the cursor history and its click placement,
// the readout of the heads, and the fitting of a view. The expected values in vectors.h and below
// come from the release's own code.

#include "models/dexter/frame.h"
#include "models/dexter/history.h"
#include "models/dexter/jpeg.h"
#include "models/dexter/layout.h"
#include "models/dexter/pixels.h"
#include "models/dexter/readout.h"
#include "models/dexter/view.h"
#include "models/dexter/pictures.h"
#include "models/dexter/vectors.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

namespace dx = ninfer::models::dexter;
using dexter_pictures::base64;
using dexter_pictures::crc32;

int failures = 0;

void report(bool ok, const std::string& what) {
    std::cout << (ok ? "OK   " : "FAIL ") << what << '\n';
    failures += ok ? 0 : 1;
}

template <class F>
bool refuses(F&& run) {
    try {
        run();
    } catch (const std::exception&) { return true; }
    return false;
}

std::vector<std::uint8_t> decode(std::span<const std::uint8_t> bytes) {
    const auto header = dx::read_jpeg_header(bytes);
    std::vector<std::uint32_t> blocks(header.blocks), values(std::size_t(header.blocks) * 64);
    (void)dx::decode_jpeg_coefficients(bytes, header, blocks, values);
    std::vector<std::uint8_t> samples(std::size_t(header.blocks) * 64);
    std::array<dx::SamplePlane, 3> planes{};
    for (int c = 0; c < header.components; ++c) {
        const auto& from = header.component[c];
        auto* const base = samples.data() + std::size_t(from.first_block) * 64;
        const int stride = from.blocks_w * 8;
        for (int block = 0; block < from.blocks_w * from.blocks_h; ++block) {
            int work[64]     = {};
            const auto entry = blocks[from.first_block + std::uint32_t(block)];
            for (std::uint32_t i = 0; i < (entry & 127); ++i) {
                const auto value = values[(entry >> dx::kJpegCountBits) + i];
                work[value & 63] = int(std::int16_t(value >> 16)) * from.quant[value & 63];
            }
            dx::idct_block(work,
                           base + std::size_t(block / from.blocks_w) * 8 * stride +
                               block % from.blocks_w * 8,
                           stride);
        }
        planes[c] = {base,   stride, from.width,   from.height,
                     from.h, from.v, header.h_max, header.v_max};
    }
    std::vector<std::uint8_t> out;
    for (int y = 0; y < header.height; ++y) {
        for (int x = 0; x < header.width; ++x) {
            const int a = dx::sample_at(planes[0], x, y);
            if (header.components == 1) {
                out.insert(out.end(), 3, std::uint8_t(a));
                continue;
            }
            const int b = dx::sample_at(planes[1], x, y), c = dx::sample_at(planes[2], x, y);
            const auto rgb = header.rgb ? dx::Rgb{std::uint8_t(a), std::uint8_t(b), std::uint8_t(c)}
                                        : dx::ycc_to_rgb(a, b, c);
            out.insert(out.end(), {rgb.r, rgb.g, rgb.b});
        }
    }
    return out;
}

void test_jpeg() {
    for (const auto& jpeg : dexter_vectors::kJpegs) {
        const auto bytes  = base64(jpeg.base64);
        const auto header = dx::read_jpeg_header(bytes);
        report(header.width == jpeg.width && header.height == jpeg.height &&
                   crc32(decode(bytes)) == jpeg.rgb,
               std::string("jpeg ") + jpeg.name);
    }
    const auto bytes = base64(dexter_vectors::kJpegs[0].base64);
    report(refuses([&] { (void)decode(base64(dexter_vectors::kProgressive)); }) &&
               refuses([&] { (void)decode({}); }) &&
               refuses([&] { (void)decode(std::span(bytes).first(100)); }),
           "jpeg refuses a progressive one, no bytes and half a header");
}

void test_resize() {
    for (const auto& to : dexter_vectors::kResizes) {
        const auto in     = dexter_pictures::picture(to.width, to.height);
        const auto across = dx::resize_axis(to.width, to.to_width);
        const auto down   = dx::resize_axis(to.height, to.to_height);
        const auto apply  = [](const dx::ResizeAxis& axis, int output, const auto& input) {
            if (axis.inputs == axis.outputs) { return std::uint8_t(input(output)); }
            int sum = 0;
            for (int tap = 0; tap < axis.taps; ++tap) {
                const int at = axis.first[std::size_t(output)] + tap;
                if (at < axis.inputs) {
                    sum += axis.weights[std::size_t(output) * axis.taps + tap] * input(at);
                }
            }
            return dx::resize_round(sum, axis.precision);
        };
        std::vector<std::uint8_t> rows(std::size_t(to.to_width) * to.height * 3);
        std::vector<std::uint8_t> out(std::size_t(to.to_width) * to.to_height * 3);
        for (int y = 0; y < to.height; ++y) {
            for (int i = 0; i < to.to_width * 3; ++i) {
                rows[std::size_t(y) * to.to_width * 3 + i] = apply(across, i / 3, [&](int x) {
                    return int(in[(std::size_t(y) * to.width + x) * 3 + i % 3]);
                });
            }
        }
        for (int y = 0; y < to.to_height; ++y) {
            for (int i = 0; i < to.to_width * 3; ++i) {
                out[std::size_t(y) * to.to_width * 3 + i] = apply(down, y, [&](int at) {
                    return int(rows[std::size_t(at) * to.to_width * 3 + i]);
                });
            }
        }
        report(crc32(out) == to.rgb,
               "resize " + std::to_string(to.width) + "x" + std::to_string(to.height) + " to " +
                   std::to_string(to.to_width) + "x" + std::to_string(to.to_height));
    }
}

void test_layout() {
    const std::vector<int> prompt(21, 7), stamp(7, 9); // the token counts of the release's texts
    for (const auto& want : dexter_vectors::kPrefixes) {
        constexpr int kRows = 60;
        std::vector<std::array<float, 2>> cursors;
        std::vector<std::span<const int>> stamps;
        for (int i = 0; i < kRows; ++i) {
            cursors.push_back({float(0.02 + 0.016 * i), float(0.97 - 0.0155 * i)});
            stamps.push_back(dx::has_timestamp(i, kRows, 2, 4) ? std::span<const int>(stamp)
                                                               : std::span<const int>());
        }
        dx::LayoutInputs in;
        in.prompt = prompt;
        in.screen = dx::screen_grid(want.width, want.height, 65536, 518400);
        in.fovea  = {21, 21};
        in.fovea_box =
            dx::fovea_box(cursors.back()[0], cursors.back()[1], want.width, want.height, 224);
        in.cursors      = cursors;
        in.timestamps   = stamps;
        in.vision_start = 1;
        in.vision_end   = 2;
        in.head_tokens  = 4;
        const auto out  = dx::build_layout(in);
        std::vector<std::int32_t> tokens;
        std::vector<float> patches;
        for (const auto& token : out.tokens) {
            constexpr std::array<int, 5> kSegments = {0, 5, 2, 1, 4}; // the release's numbers
            tokens.insert(tokens.end(), {kSegments[std::size_t(token.kind)], token.position[0],
                                         token.position[1], token.position[2]});
        }
        for (const auto& patch : out.patches) {
            patches.insert(patches.end(), {patch.x, patch.y, patch.width, patch.height});
        }
        report(in.screen == dx::Grid{want.rows, want.cols} &&
                   int(out.tokens.size()) == want.count && crc32(tokens) == want.tokens &&
                   crc32(patches) == want.patches,
               "layout of a " + std::to_string(want.width) + "x" + std::to_string(want.height) +
                   " screen");
    }
    // "{:.2f}" of a float32: ties round to even on the exact value.
    bool stamps = true;
    for (const auto& [seconds, text] :
         std::initializer_list<std::pair<float, const char*>>{{0, "<0.00 seconds>"},
                                                              {0.125F, "<0.12 seconds>"},
                                                              {0.375F, "<0.38 seconds>"},
                                                              {1.005F, "<1.00 seconds>"},
                                                              {12.07F, "<12.07 seconds>"},
                                                              {1.9666F, "<1.97 seconds>"}}) {
        stamps = stamps && dx::timestamp_text(seconds) == text;
    }
    report(stamps, "timestamps");
    const auto corner = dx::fovea_box(1.0F, 0.0F, 1280, 800, 224);
    const auto small  = dx::fovea_box(0.5F, 0.5F, 200, 800, 224); // narrower than the crop
    report(corner.x0 == 1056 && corner.y0 == 0 && small.x0 == -12 && small.y0 == 288,
           "the fovea stays on the screen");
}

dx::PolicyConfig policy() {
    dx::PolicyConfig out;
    out.chunk_size            = 4;
    out.action_offset         = 2;
    out.control_hz            = 30;
    out.click_hold_ms         = 50;
    out.history               = 60;
    out.input_frame_stride_ms = 200;
    out.pixel_mean            = {650.0169387569567F, 382.25309131441554F};
    out.pixel_scale           = 296.3851072094528F;
    out.complete_threshold = out.impossible_threshold = 0.9;
    return out;
}

void test_history() {
    using Frame      = std::shared_ptr<const dx::FrameImage>;
    const auto frame = [](std::uint64_t id) {
        return std::make_shared<const dx::FrameImage>(id, nullptr, nullptr, nullptr);
    };
    const auto append = [&](dx::ObservationHistory& to, int id, float x, bool left) {
        to.append(frame(std::uint64_t(id)), {x, 0.5F, left ? 1.0F : 0.0F, 0, 0}, id, id / 30.0);
    };
    dx::ObservationHistory history(policy());
    append(history, 0, 0.25F, false);
    auto window = history.window();
    report(window.states.size() == 60 && window.earlier->id() == 0 && window.newest->id() == 0 &&
               window.states.front()[0] == 0.25F,
           "a short history repeats its first row");
    for (int i = 1; i < 100; ++i) { append(history, i, float(i) / 100, i == 80); }
    window             = history.window();
    const auto pressed = [&] {
        std::string rows;
        for (std::size_t i = 0; i < window.states.size(); ++i) {
            if (window.states[i][2] != 0) { rows += std::to_string(i) + " "; }
        }
        return rows;
    };
    // 200 ms are six frames at 30 Hz; row i is frame 40 + i.
    report(window.earlier->id() == 93 && window.newest->id() == 99 &&
               window.newest_frame_id == 99 && window.states[0][0] == 0.4F && pressed() == "40 ",
           "the window's rows and frames: " + std::to_string(window.earlier->id()) + ", pressed " +
               pressed());
    // A held button whose cursor rests takes the newest row's place and keeps the motion before it.
    for (int i = 100; i < 130; ++i) { append(history, i, 0.99F, true); }
    window = history.window();
    report(window.newest_frame_id == 129 && window.states[58][0] == 0.99F &&
               window.states[57][0] == 0.98F,
           "a resting held button fills one row");
    report(refuses([&] { append(history, 129, 0, false); }), "frame ids must grow");
    history.switch_task("first", 0);
    history.switch_task("second", 200);
    report(history.task_at(129) == "first" && history.task_at(200) == "second",
           "an instruction holds from its frame on");
    history.clear();
    report(history.empty() && !history.has_task(), "clear");
}

void test_readout() {
    std::vector<dx::ImagePatch> patches;
    const auto grid = [&](int rows, int cols, std::array<float, 4> box, bool fovea) {
        const float w = box[2] / float(cols), h = box[3] / float(rows);
        for (int i = 0; i < rows * cols; ++i) {
            patches.push_back({i, box[0] + (float(i % cols) + 0.5F) * w,
                               box[1] + (float(i / cols) + 0.5F) * h, w, h, fovea});
        }
    };
    grid(4, 8, {0, 0, 1, 1}, false);
    grid(4, 4, {0.5F, 0.25F, 0.25F, 0.25F}, true);
    const auto read = [&](int peak, dx::Gesture gesture, bool held) {
        std::vector<float> scores(patches.size(), -20.0F);
        // The fovea answers when the best screen token lies in it, as 12 does.
        scores[12]                = -10.0F;
        scores[std::size_t(peak)] = 10.0F;
        dx::HeadOutputs heads;
        heads.scores                        = scores;
        heads.gesture[std::size_t(gesture)] = 5;
        heads.status                        = {0, 6, 0};
        return dx::read_step(heads, patches, held, 1280, 800, policy());
    };
    const auto near   = [](float a, float b) { return std::abs(a - b) < 1e-4F; };
    const auto screen = read(3, dx::Gesture::Up, false); // a screen token outside the fovea
    report(!screen.from_fovea && near(screen.pointer[0], 3.5F / 8) &&
               near(screen.pointer[1], 0.125F) && screen.rows.size() == 4 &&
               near(screen.rows[3][0], 3.5F / 8) && screen.rows[0][2] == 0,
           "the pointer of a screen token");
    const auto fovea = read(32 + 5, dx::Gesture::Click, false);
    report(fovea.from_fovea && near(fovea.pointer[0], 0.5F + 1.5F / 16) &&
               near(fovea.pointer[1], 0.25F + 1.5F / 16),
           "the pointer of a fovea token");
    report(fovea.rows[0][2] == 1 && fovea.rows[3][2] == 0 &&
               read(3, dx::Gesture::ScrollDown, false).rows[0][4] != 0 &&
               read(3, dx::Gesture::RightClick, false).rows[0][3] == 1 &&
               read(3, dx::Gesture::Hold, true).rows[3][2] == 1,
           "the rows of a gesture");
    const double complete = std::exp(6.0) / (std::exp(6.0) + 2);
    report(screen.crossed == dx::TaskStatus::Complete &&
               std::abs(screen.status[1] - complete) < 1e-6,
           "the task status past its threshold");
}

void test_view() {
    using Rect = dx::ScreenRect;

    struct Case {
        Rect display, wanted;
        std::optional<Rect> fitted;
    };

    const Case cases[] = {
        {{0, 0, 1512, 982}, {0, 0, 1512, 982}, Rect{0, 0, 1512, 982}},
        {{0, 0, 1920, 1080}, {0, 0, 1920, 1080}, Rect{0, 0, 1920, 1080}},
        {{0, 0, 2560, 1440}, {300, 200, 900, 900}, Rect{300, 294, 900, 711}},
        {{0, 0, 1512, 982}, {100, 50, 960, 512}, Rect{100, 50, 960, 512}},
        {{-1920, 0, 1920, 1080}, {-1800, 40, 700, 1000}, Rect{-1920, 40, 1266, 1000}},
        {{0, 0, 3440, 1440}, {0, 0, 3440, 1440}, Rect{353, 0, 2733, 1440}},
        {{0, 0, 1512, 982}, {1400, 900, 100, 60}, Rect{727, 389, 785, 593}},
        {{0, 0, 1080, 1920}, {0, 0, 1080, 1920}, Rect{0, 533, 1080, 853}},
        {{0, 0, 100, 100}, {0, 0, 100, 100}, std::nullopt},
    };
    for (const auto& c : cases) {
        const auto got  = dx::fit_view(c.display, c.wanted, 65536, 518400);
        const auto* box = std::get_if<Rect>(&got);
        report(c.fitted ? box != nullptr && *box == *c.fitted : box == nullptr,
               "view " + std::to_string(c.wanted.width) + "x" + std::to_string(c.wanted.height) +
                   " of " + std::to_string(c.display.width) + "x" +
                   std::to_string(c.display.height));
    }
}

} // namespace

int main() {
    test_jpeg();
    test_resize();
    test_layout();
    test_history();
    test_readout();
    test_view();
    std::cout << (failures == 0 ? "PASS\n" : "FAILED\n");
    return failures == 0 ? 0 : 1;
}
