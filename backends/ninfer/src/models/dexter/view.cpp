#include "models/dexter/view.h"

#include "models/dexter/layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ninfer::models::dexter {
namespace {

constexpr int kFactor = geometry::kPatch * geometry::kMerge;

struct Size {
    int width = 0, height = 0;

    [[nodiscard]] std::int64_t area() const { return std::int64_t(width) * height; }

    friend bool operator==(const Size&, const Size&) = default;
};

constexpr std::array<Size, 4> kServed = {{{1366, 768}, {1280, 800}, {1512, 982}, {1024, 768}}};

struct Budget {
    std::uint32_t min_pixels, max_pixels;

    // The resized size of a capture, or none for a screen too narrow to resize.
    [[nodiscard]] std::optional<Size> grid(int width, int height) const {
        try {
            const Grid grid = screen_grid(width, height, min_pixels, max_pixels);
            return Size{grid.cols * kFactor, grid.rows * kFactor};
        } catch (const std::invalid_argument&) { return std::nullopt; }
    }
};

// The widths at `height` that can land on `grid`.
std::pair<int, int> landing_widths(int height, Size grid) {
    const double slack = double(kFactor) / grid.width + double(kFactor) / grid.height;
    const double exact = double(std::int64_t(height) * grid.width) / grid.height;
    return {std::max(1, int(std::floor(exact * (1 - slack)))), int(std::ceil(exact * (1 + slack)))};
}

std::optional<Size> largest_crop(Size from, Size grid, const Budget& budget) {
    std::optional<Size> best;
    for (int height = from.height; height >= grid.height - kFactor / 2; --height) {
        auto [narrowest, widest] = landing_widths(height, grid);
        widest                   = std::min(from.width, widest);
        if (best && std::int64_t(widest) * height <= best->area()) { break; }
        for (int width = widest; width >= narrowest; --width) {
            if (budget.grid(width, height) != grid) { continue; }
            const Size crop{width, height};
            if (!best || crop.area() > best->area()) { best = crop; }
            break;
        }
    }
    return best;
}

std::optional<Size> smallest_grow(Size from, Size grid, const Budget& budget, Size room) {
    std::optional<Size> best;
    for (int height = from.height; height <= room.height; ++height) {
        auto [narrowest, widest] = landing_widths(height, grid);
        narrowest                = std::max(from.width, narrowest);
        if (best && std::int64_t(narrowest) * height >= best->area()) { break; }
        for (int width = narrowest; width <= std::min(widest, room.width); ++width) {
            if (budget.grid(width, height) != grid) { continue; }
            const Size grow{width, height};
            if (!best || grow.area() < best->area()) { best = grow; }
            break;
        }
    }
    return best;
}

std::string text(Size size) {
    return std::to_string(size.width) + "x" + std::to_string(size.height);
}

} // namespace

std::variant<ScreenRect, std::string> fit_view(const ScreenRect& display, const ScreenRect& wanted,
                                               std::uint32_t min_pixels, std::uint32_t max_pixels) {
    const Budget budget{min_pixels, max_pixels};
    const Size frame{wanted.width, wanted.height};
    std::array<Size, kServed.size()> grids;
    std::ranges::transform(kServed, grids.begin(),
                           [&](Size size) { return budget.grid(size.width, size.height).value(); });
    std::ranges::sort(grids, {}, [](Size size) { return std::pair(size.width, size.height); });
    const auto served = std::ranges::subrange(grids.begin(), std::ranges::unique(grids).begin());

    const auto own = budget.grid(frame.width, frame.height);
    if (own && std::ranges::find(served, *own) != served.end()) { return wanted; }

    const std::int64_t center_x = std::int64_t(wanted.x) + wanted.width / 2;
    const std::int64_t center_y = std::int64_t(wanted.y) + wanted.height / 2;
    const std::int64_t right    = std::int64_t(display.x) + display.width;
    const std::int64_t bottom   = std::int64_t(display.y) + display.height;
    if (center_x < display.x || center_x >= right || center_y < display.y || center_y >= bottom) {
        return "the center of the wanted area is outside the display";
    }

    std::optional<Size> fit;
    for (const Size grid : served) {
        const auto crop = largest_crop(frame, grid, budget);
        if (crop && (!fit || crop->area() > fit->area())) { fit = crop; }
    }
    if (!fit) {
        for (const Size grid : served) {
            const auto grow = smallest_grow(frame, grid, budget, {display.width, display.height});
            if (grow && (!fit || grow->area() < fit->area())) { fit = grow; }
        }
    }
    if (!fit) {
        std::string names;
        for (const Size grid : served) { names += (names.empty() ? "" : ", ") + text(grid); }
        return "a " + text(frame) + " capture fits none of the served grids " + names +
               ", inside a " + text({display.width, display.height}) + " display";
    }
    if (fit->width > display.width || fit->height > display.height) {
        return "a " + text(*fit) + " capture does not fit the " +
               text({display.width, display.height}) + " display";
    }
    const auto centered = [](int at, int size, int fitted, int low, std::int64_t high) {
        const int offset = (size - fitted) >> 1; // rounds down for a grown area too
        return int(std::clamp<std::int64_t>(std::int64_t(at) + offset, low, high - fitted));
    };
    return ScreenRect{centered(wanted.x, wanted.width, fit->width, display.x, right),
                      centered(wanted.y, wanted.height, fit->height, display.y, bottom), fit->width,
                      fit->height};
}

} // namespace ninfer::models::dexter
