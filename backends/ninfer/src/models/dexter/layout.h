#pragma once

// One step's prefix: the order of its tokens, their three-axis rotary positions, and the screen
// geometry of the image tokens the pointer reads.
//
//   prompt | <vision_start> screen <vision_end> | <vision_start> fovea <vision_end>
//          | the cursor history, a timestamp before every fourth row | the head tokens
//
// Geometry is computed in float32, as the release does: a patch edge on a pixel boundary must fall
// on the same side.

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::dexter {

struct Grid { // merged tokens
    int rows = 0, cols = 0;

    [[nodiscard]] int tokens() const { return rows * cols; }

    friend bool operator==(const Grid&, const Grid&) = default;
};

// The grid a `width` x `height` screen is resized to: sides of whole 32-pixel tokens, between
// min_pixels and max_pixels in all (Qwen's smart_resize).
[[nodiscard]] Grid screen_grid(int width, int height, std::uint32_t min_pixels,
                               std::uint32_t max_pixels);

struct FoveaBox {
    int x0 = 0, y0 = 0;         // the crop's corner in pixels; may lie outside a small screen
    std::array<float, 4> box{}; // corner and size as fractions of the screen

    friend bool operator==(const FoveaBox&, const FoveaBox&) = default;
};

// The `window`-pixel crop centred on the cursor (unit coordinates), kept on the screen.
[[nodiscard]] FoveaBox fovea_box(float cursor_x, float cursor_y, int width, int height, int window);

// Each row's time in seconds since the first, as the release rounds it.
[[nodiscard]] std::vector<float> row_seconds(std::span<const double> times);

// "<1.23 seconds>", rounded half to even on the exact value (Python's "{:.2f}").
[[nodiscard]] std::string timestamp_text(float seconds);

enum class TokenKind : std::uint8_t { Text, Screen, Fovea, State, Head };

struct TokenSlot {
    TokenKind kind     = TokenKind::Text;
    std::int32_t index = 0;                 // text: the token id; else the row of its own table
    std::array<std::int32_t, 3> position{}; // time, height, width

    friend bool operator==(const TokenSlot&, const TokenSlot&) = default;
};

struct ImagePatch {
    std::int32_t token = 0; // its place in the prefix
    float x = 0, y = 0, width = 0, height = 0;
    bool fovea = false;
};

struct Layout {
    std::vector<TokenSlot> tokens;
    std::vector<ImagePatch> patches; // screen, then fovea
    int prompt_tokens = 0;
    int screen_begin = 0, fovea_begin = 0, history_begin = 0; // first token of each block
};

struct LayoutInputs {
    std::span<const int> prompt;
    Grid screen, fovea;
    FoveaBox fovea_box;
    std::span<const std::array<float, 2>> cursors; // one per history row, unit coordinates
    // The token ids of the timestamp before each row; empty where there is none.
    std::span<const std::span<const int>> timestamps;
    int vision_start = 0, vision_end = 0;
    int head_tokens = 0;
};

[[nodiscard]] Layout build_layout(const LayoutInputs& inputs);

// Whether history row `row` of `rows` has a timestamp before it.
[[nodiscard]] bool has_timestamp(int row, int rows, int action_offset, int chunk_size);

} // namespace ninfer::models::dexter
