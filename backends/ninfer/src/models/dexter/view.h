#pragma once

// The screen area a session captures. The release serves the image grids of four screen sizes; a
// wanted area whose own grid is none of them is cropped to the largest area that lands on one, or
// grown to the smallest, around the same centre.

#include "models/dexter/config.h"

#include <string>
#include <variant>

namespace ninfer::models::dexter {

struct ScreenRect {
    int x = 0, y = 0, width = 0, height = 0;
    friend bool operator==(const ScreenRect&, const ScreenRect&) = default;
};

// The capture for `wanted` on `display`, or why there is none.
[[nodiscard]] std::variant<ScreenRect, std::string> fit_view(const ScreenRect& display,
                                                             const ScreenRect& wanted,
                                                             std::uint32_t min_pixels,
                                                             std::uint32_t max_pixels);

} // namespace ninfer::models::dexter
