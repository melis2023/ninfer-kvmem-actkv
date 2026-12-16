#include "models/dexter/layout.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace ninfer::models::dexter {
namespace {

constexpr int kTokenPixels = 32; // a 2x2 merge of 16-pixel patches

double round_half_even(double value) {
    const double floor = std::floor(value), rest = value - floor;
    if (rest != 0.5) { return std::floor(value + 0.5); }
    return std::fmod(floor, 2.0) == 0 ? floor : floor + 1;
}

// The grid cell under a point of unit coordinates: {row, column}.
std::array<int, 2> cell_under(float x, float y, Grid grid) {
    const auto at = [](float value, int count) {
        const float unit = std::min(std::max(value, 0.0f), 1.0f);
        return std::min(int(std::floor(unit * float(count))), count - 1);
    };
    return {at(y, grid.rows), at(x, grid.cols)};
}

} // namespace

Grid screen_grid(int width, int height, std::uint32_t min_pixels, std::uint32_t max_pixels) {
    if (width < 1 || height < 1) { throw std::invalid_argument("a screen has no pixels"); }
    if (std::max(width, height) > 200 * std::min(width, height)) {
        throw std::invalid_argument("a screen's sides differ more than 200 times");
    }
    const double f = kTokenPixels, w = width, h = height;
    double rows = round_half_even(h / f), cols = round_half_even(w / f);
    if (rows * cols * f * f > max_pixels) {
        const double beta = std::sqrt(h * w / max_pixels);
        rows              = std::max(1.0, std::floor(h / beta / f));
        cols              = std::max(1.0, std::floor(w / beta / f));
    } else if (rows * cols * f * f < min_pixels) {
        const double beta = std::sqrt(min_pixels / (h * w));
        rows              = std::ceil(h * beta / f);
        cols              = std::ceil(w * beta / f);
    }
    return {int(rows), int(cols)};
}

FoveaBox fovea_box(float cursor_x, float cursor_y, int width, int height, int window) {
    if (!std::isfinite(cursor_x) || !std::isfinite(cursor_y)) {
        throw std::invalid_argument("the cursor position is not finite");
    }
    const auto origin = [window](float at, int size) {
        const int center = int(round_half_even(double(at * float(size)))), slack = size - window;
        return std::clamp(center - window / 2, std::min(slack, 0), std::max(slack, 0));
    };
    FoveaBox out;
    out.x0 = origin(cursor_x, width);
    out.y0 = origin(cursor_y, height);
    // The release multiplies by a reciprocal for the sizes, which rounds twice.
    out.box = {float(out.x0) / float(width), float(out.y0) / float(height),
               1.0f / float(width) * float(window), 1.0f / float(height) * float(window)};
    return out;
}

std::vector<float> row_seconds(std::span<const double> times) {
    if (times.empty()) { throw std::invalid_argument("the history has no rows"); }
    const double newest = double(float(times.back()));
    std::vector<float> out;
    out.reserve(times.size());
    for (const double time : times) { out.push_back(float(double(float(time)) - newest)); }
    const float first = out.front();
    for (float& value : out) { value -= first; }
    return out;
}

std::string timestamp_text(float seconds) {
    // A float32 times 100 is exact in double precision, so this rounds the exact value.
    const auto hundredths = static_cast<long long>(round_half_even(double(seconds) * 100.0));
    char text[48];
    std::snprintf(text, sizeof(text), "<%s%lld.%02lld seconds>", hundredths < 0 ? "-" : "",
                  std::abs(hundredths) / 100, std::abs(hundredths) % 100);
    return text;
}

bool has_timestamp(int row, int rows, int action_offset, int chunk_size) {
    const int before_newest = rows - 1 - row;
    return before_newest != 0 && (before_newest - action_offset) % chunk_size == 0;
}

Layout build_layout(const LayoutInputs& inputs) {
    Layout out;
    std::int32_t position = 0;
    const auto text       = [&](int id) {
        out.tokens.push_back({TokenKind::Text, id, {position, position, position}});
        ++position;
    };
    std::int32_t screen_position = 0;
    const auto image             = [&](TokenKind kind, Grid grid, const std::array<float, 4>& box) {
        const std::int32_t start = position;
        if (kind == TokenKind::Screen) { screen_position = start; }
        const float sx = box[2] / float(grid.cols), sy = box[3] / float(grid.rows);
        for (int row = 0, index = 0; row < grid.rows; ++row) {
            for (int col = 0; col < grid.cols; ++col, ++index) {
                const float x = box[0] + (float(col) + 0.5f) * sx;
                const float y = box[1] + (float(row) + 0.5f) * sy;
                // The fovea shares the screen's positions: a crop token sits where its centre does.
                const auto cell         = kind == TokenKind::Screen ? std::array<int, 2>{row, col}
                                                                                : cell_under(x, y, inputs.screen);
                const std::int32_t base = kind == TokenKind::Screen ? start : screen_position;
                out.patches.push_back({static_cast<std::int32_t>(out.tokens.size()), x, y, sx, sy,
                                       kind == TokenKind::Fovea});
                out.tokens.push_back({kind, index, {base, base + cell[0], base + cell[1]}});
            }
        }
        position += std::max(grid.rows, grid.cols);
    };
    for (const int id : inputs.prompt) { text(id); }
    out.prompt_tokens = int(inputs.prompt.size());
    text(inputs.vision_start);
    out.screen_begin = int(out.tokens.size());
    image(TokenKind::Screen, inputs.screen, {0, 0, 1, 1});
    text(inputs.vision_end);
    text(inputs.vision_start);
    out.fovea_begin = int(out.tokens.size());
    image(TokenKind::Fovea, inputs.fovea, inputs.fovea_box.box);
    text(inputs.vision_end);
    out.history_begin = int(out.tokens.size());
    for (std::size_t row = 0; row < inputs.cursors.size(); ++row) {
        for (const int id : inputs.timestamps[row]) { text(id); }
        const auto cell = cell_under(inputs.cursors[row][0], inputs.cursors[row][1], inputs.screen);
        out.tokens.push_back(
            {TokenKind::State,
             int(row),
             {screen_position, screen_position + cell[0], screen_position + cell[1]}});
    }
    for (int i = 0; i < inputs.head_tokens; ++i) {
        out.tokens.push_back({TokenKind::Head, i, {position, position, position}});
        ++position;
    }
    return out;
}

} // namespace ninfer::models::dexter
