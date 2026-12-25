#include "models/qwen3_5/frontend/processor.h"

#include "media/decode/decode.h"
#include "models/qwen3_5/frontend/digest.h"
#include "models/qwen3_5/frontend/media_cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iterator>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5::frontend {
namespace {

[[noreturn]] void throw_decode_error(const media::decode::Error& error) {
    switch (error.kind()) {
    case media::decode::ErrorKind::BudgetExceeded:
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded, error.what());
    case media::decode::ErrorKind::InvalidInput:
        throw ProcessorError(ProcessorErrorKind::InvalidMedia, error.what());
    }
    throw std::logic_error("unknown media decode error kind");
}

using Clock = std::chrono::steady_clock;

constexpr int kPatch                              = 16;
constexpr int kTemporal                           = 2;
constexpr int kMerge                              = 2;
constexpr int kFactor                             = kPatch * kMerge;
constexpr int kPatchFeatures                      = 3 * kTemporal * kPatch * kPatch;
constexpr std::uint64_t kMinimumRawPatchesPerItem = kMerge * kMerge;
constexpr std::string_view kImagePad              = "<|image_pad|>";
constexpr std::string_view kVideoPad              = "<|video_pad|>";
constexpr std::string_view kVisionStart           = "<|vision_start|>";
constexpr std::string_view kVisionEnd             = "<|vision_end|>";

// Gemma 4: an image's soft tokens between <|image> and <image|>; a video frame's after its
// mm:ss time, between the same two.
constexpr std::string_view kGemmaBoi = "<|image>";
constexpr std::string_view kGemmaEoi = "<image|>";

struct Size {
    int h = 0;
    int w = 0;
};

struct Prepared {
    VisionItem item;
    std::shared_ptr<qwen3_5::PreparedMediaPayload> payload;
};

static_assert(kPatchFeatures == static_cast<int>(kPreparedVisionPatchFeatures));

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, std::string_view label) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::invalid_argument(std::string(label) + " overflow");
    }
    return a * b;
}

int round_even(double value) { return static_cast<int>(std::nearbyint(value)); }

Size smart_resize_image(int height, int width, std::uint64_t min_pixels, std::uint64_t max_pixels) {
    constexpr int cell_pixels     = kFactor * kFactor;
    const std::uint64_t max_cells = max_pixels / cell_pixels;
    if (height <= 0 || width <= 0 || min_pixels == 0 || max_pixels < min_pixels || max_cells == 0) {
        throw std::invalid_argument("invalid image resize configuration");
    }
    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
        throw std::invalid_argument("image aspect ratio must be at most 200");
    }
    int rows = round_even(static_cast<double>(height) / kFactor);
    int cols = round_even(static_cast<double>(width) / kFactor);
    if (std::uint64_t(rows) * cols * cell_pixels < min_pixels) {
        const double beta =
            std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * width));
        rows = static_cast<int>(std::ceil(height * beta / kFactor));
        cols = static_cast<int>(std::ceil(width * beta / kFactor));
    }
    // Rounding up to the minimum can also overshoot the ceiling. If the short side
    // needs a full cell, the long side can use at most max_cells on its own.
    if (std::uint64_t(rows) * cols > max_cells) {
        const double beta = std::sqrt(static_cast<double>(height) * width / max_pixels);
        const auto fit    = [&](int pixels) {
            const auto cells = static_cast<std::uint64_t>(pixels / beta / kFactor);
            return static_cast<int>(std::clamp(cells, std::uint64_t{1}, max_cells));
        };
        rows = fit(height);
        cols = fit(width);
    }
    return {rows * kFactor, cols * kFactor};
}

Size smart_resize_video(int frames, int height, int width, std::uint64_t min_pixels,
                        std::uint64_t max_pixels) {
    if (frames <= 0 || height < kFactor || width < kFactor || min_pixels == 0 ||
        max_pixels < min_pixels) {
        throw std::invalid_argument("invalid video resize configuration");
    }
    if (static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
        throw std::invalid_argument("video aspect ratio must be at most 200");
    }
    int h                      = round_even(static_cast<double>(height) / kFactor) * kFactor;
    int w                      = round_even(static_cast<double>(width) / kFactor) * kFactor;
    const int padded_frames    = ((frames + kTemporal - 1) / kTemporal) * kTemporal;
    const std::uint64_t volume = checked_mul(
        static_cast<std::uint64_t>(padded_frames),
        checked_mul(static_cast<std::uint64_t>(h), static_cast<std::uint64_t>(w), "video area"),
        "video pixels");
    if (volume > max_pixels) {
        const double beta = std::sqrt(static_cast<double>(frames) * height * width / max_pixels);
        h = std::max(kFactor, static_cast<int>(std::floor(height / beta / kFactor)) * kFactor);
        w = std::max(kFactor, static_cast<int>(std::floor(width / beta / kFactor)) * kFactor);
    } else if (volume < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                      (static_cast<double>(frames) * height * width));
        h                 = static_cast<int>(std::ceil(height * beta / kFactor)) * kFactor;
        w                 = static_cast<int>(std::ceil(width * beta / kFactor)) * kFactor;
    }
    return {h, w};
}

// Count and prepare use the same whole-token limit as the live-memory reservation.
std::uint64_t video_clip_tokens(const ProcessorOptions& options) {
    constexpr std::uint64_t per_token = kMerge * kMerge;
    constexpr std::uint64_t bytes     = per_token * kPatchFeatures * sizeof(std::uint16_t);
    const auto context                = options.max_vision_tokens;
    return std::min({context / 4 * 3 + context % 4 * 3 / 4, options.max_raw_patches / per_token,
                     options.max_patch_bytes / bytes});
}

Size qwen_video_size(int frames, int height, int width, const ProcessorOptions& options) {
    if (options.video_group_tokens == 0) {
        return smart_resize_video(frames, height, width, options.video_min_pixels,
                                  options.video_max_pixels);
    }
    if (height <= 0 || width <= 0 ||
        static_cast<double>(std::max(height, width)) / std::min(height, width) > 200.0) {
        throw std::invalid_argument("invalid Qwen4 video geometry");
    }
    // Per-clip balanced policy: reserve one quarter of configured context for text,
    // wrappers and output. Stable across conversation growth; aggregate request
    // admission remains authoritative for multiple media items.
    const std::uint64_t groups = (std::uint64_t(std::max(frames, 1)) + kTemporal - 1) / kTemporal;
    const auto clip_tokens     = video_clip_tokens(options);
    const auto group_tokens =
        std::min<std::uint64_t>(options.video_group_tokens, clip_tokens / groups);
    if (!group_tokens) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "video temporal groups exceed available media budget");
    }
    // Scale by area rather than landscape/portrait bounds, retaining the native aspect ratio
    // up to patch alignment.
    const double scale = std::min(
        1.0, std::sqrt(double(group_tokens) * kFactor * kFactor / (double(height) * width)));
    const double ideal_h = height * scale / kFactor;
    const double ideal_w = width * scale / kFactor;
    int h_cells          = std::max(1, std::min(int(std::round(ideal_h)), height / kFactor));
    int w_cells          = std::max(1, std::min(int(std::round(ideal_w)), width / kFactor));
    // When rounding both dimensions exceeds the area budget, shrink the axis
    // that minimizes the resulting change in aspect ratio. No frame tiling.
    while (std::uint64_t(h_cells) * w_cells > group_tokens) {
        const auto error = [&](int h, int w) {
            return std::abs(std::log((double(w) * height) / (double(h) * width)));
        };
        if (height == width && h_cells == w_cells && h_cells > 1) {
            // Keep a square source square rather than stretch it by one patch.
            --h_cells;
            --w_cells;
        } else if (w_cells > 1 &&
                   (h_cells == 1 || error(h_cells, w_cells - 1) < error(h_cells - 1, w_cells) ||
                    (w_cells >= h_cells &&
                     error(h_cells, w_cells - 1) == error(h_cells - 1, w_cells)))) {
            --w_cells;
        } else if (h_cells > 1) {
            --h_cells;
        } else {
            throw std::logic_error("video group exceeds Vision workspace");
        }
    }
    const int h = h_cells * kFactor;
    const int w = w_cells * kFactor;
    return {h, w};
}

double cubic(double x) {
    // Torchvision's antialiased bicubic path uses the Keys/Pillow coefficient.
    constexpr double a = -0.5;
    x                  = std::abs(x);
    if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
    if (x < 2.0) { return (((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a); }
    return 0.0;
}

struct Coefficients {
    std::vector<int> starts;
    std::vector<int> offsets;
    std::vector<float> weights;
};

Coefficients coefficients(int input, int output) {
    Coefficients out;
    out.starts.resize(static_cast<std::size_t>(output));
    out.offsets.resize(static_cast<std::size_t>(output + 1));
    const double scale    = static_cast<double>(input) / output;
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
    const double support  = 2.0 * (scale >= 1.0 ? scale : 1.0);
    for (int dst = 0; dst < output; ++dst) {
        const double center = scale * (dst + 0.5);
        const int begin     = std::max(static_cast<int>(center - support + 0.5), 0);
        const int size      = std::min(static_cast<int>(center + support + 0.5), input) - begin;
        out.starts[static_cast<std::size_t>(dst)]  = begin;
        out.offsets[static_cast<std::size_t>(dst)] = static_cast<int>(out.weights.size());
        double sum                                 = 0.0;
        for (int j = 0; j < size; ++j) {
            const double weight = cubic((j + begin - center + 0.5) * invscale);
            out.weights.push_back(static_cast<float>(weight));
            sum += weight;
        }
        if (sum == 0.0) { throw std::runtime_error("bicubic resize produced zero weights"); }
        const int first = out.offsets[static_cast<std::size_t>(dst)];
        for (std::size_t i = static_cast<std::size_t>(first); i < out.weights.size(); ++i) {
            out.weights[i] = static_cast<float>(out.weights[i] / sum);
        }
    }
    out.offsets[static_cast<std::size_t>(output)] = static_cast<int>(out.weights.size());
    return out;
}

void resize_bicubic(media::decode::Image& input, Size size, const PreparationControl& control) {
    if (input.width == size.w && input.height == size.h) { return; }
    const Coefficients horizontal = coefficients(input.width, size.w);
    const Coefficients vertical   = coefficients(input.height, size.h);
    std::vector<std::uint8_t> temp(static_cast<std::size_t>(input.height) * size.w * 3);
    for (int y = 0; y < input.height; ++y) {
        if (y % 16 == 0) { check_preparation_control(control); }
        for (int x = 0; x < size.w; ++x) {
            const int first        = horizontal.offsets[static_cast<std::size_t>(x)];
            const int last         = horizontal.offsets[static_cast<std::size_t>(x + 1)];
            const int source_begin = horizontal.starts[static_cast<std::size_t>(x)];
            std::array<float, 3> value{};
            const std::uint8_t* source =
                input.rgb.data() + (static_cast<std::size_t>(y) * input.width + source_begin) * 3;
            for (int i = first; i < last; ++i, source += 3) {
                const float weight = horizontal.weights[static_cast<std::size_t>(i)];
                value[0] += weight * source[0];
                value[1] += weight * source[1];
                value[2] += weight * source[2];
            }
            std::uint8_t* destination =
                temp.data() + (static_cast<std::size_t>(y) * size.w + x) * 3;
            for (int c = 0; c < 3; ++c) {
                destination[c] =
                    static_cast<std::uint8_t>(std::clamp(round_even(value[c]), 0, 255));
            }
        }
    }

    media::decode::Image out;
    out.width  = size.w;
    out.height = size.h;
    out.rgb.resize(static_cast<std::size_t>(size.h) * size.w * 3);
    for (int y = 0; y < size.h; ++y) {
        if (y % 16 == 0) { check_preparation_control(control); }
        const int first        = vertical.offsets[static_cast<std::size_t>(y)];
        const int last         = vertical.offsets[static_cast<std::size_t>(y + 1)];
        const int source_begin = vertical.starts[static_cast<std::size_t>(y)];
        for (int x = 0; x < size.w; ++x) {
            std::array<float, 3> value{};
            const std::uint8_t* source =
                temp.data() + (static_cast<std::size_t>(source_begin) * size.w + x) * 3;
            for (int i = first; i < last; ++i, source += static_cast<std::size_t>(size.w) * 3) {
                const float weight = vertical.weights[static_cast<std::size_t>(i)];
                value[0] += weight * source[0];
                value[1] += weight * source[1];
                value[2] += weight * source[2];
            }
            std::uint8_t* destination =
                out.rgb.data() + (static_cast<std::size_t>(y) * size.w + x) * 3;
            for (int c = 0; c < 3; ++c) {
                destination[c] =
                    static_cast<std::uint8_t>(std::clamp(round_even(value[c]), 0, 255));
            }
        }
    }
    input = std::move(out);
}

std::uint16_t to_bf16(float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

const std::array<std::uint16_t, 256>& normalization_lut() {
    static const std::array<std::uint16_t, 256> values = [] {
        std::array<std::uint16_t, 256> out{};
        for (std::size_t value = 0; value < out.size(); ++value) {
            out[value] = to_bf16(static_cast<float>(value) / 127.5f - 1.0f);
        }
        return out;
    }();
    return values;
}

// DeepSeek-V4.1's values (x / 255 - 0.5) / 0.5 in FP32, as image_processor.py computes them.
const std::array<std::uint16_t, 256>& deepseek_lut() {
    static const std::array<std::uint16_t, 256> values = [] {
        std::array<std::uint16_t, 256> out{};
        for (std::size_t value = 0; value < out.size(); ++value) {
            out[value] = to_bf16((static_cast<float>(value) / 255.0f - 0.5f) / 0.5f);
        }
        return out;
    }();
    return values;
}

// Inkling 2's values (x - 127.5) / 127.5 in FP32, the release's fused rescale and normalization
// as llama.cpp computes it; its padding is the raw value -1.
const std::array<std::uint16_t, 256>& inkling_lut() {
    static const std::array<std::uint16_t, 256> values = [] {
        std::array<std::uint16_t, 256> out{};
        for (std::size_t value = 0; value < out.size(); ++value) {
            out[value] = to_bf16((static_cast<float>(value) - 127.5f) / 127.5f);
        }
        return out;
    }();
    return values;
}

std::uint16_t inkling_pad_value() { return to_bf16((-1.0f - 127.5f) / 127.5f); }

// PIL's bicubic (a = -0.5, support 2) and Lanczos (support 3) filters and their fixed-point
// coefficients of one axis: per output sample its first input sample, their count and `ksize`
// coefficients (Resample.c).
constexpr int kPilPrecision = 22;

double pil_bicubic(double x) {
    constexpr double a = -0.5;
    if (x < 0.0) { x = -x; }
    if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1; }
    if (x < 2.0) { return (((x - 5) * x + 8) * x - 4) * a; }
    return 0.0;
}

double pil_sinc(double x) {
    if (x == 0.0) { return 1.0; }
    x = x * 3.1415926535897932384626433832795;
    return std::sin(x) / x;
}

double pil_lanczos(double x) {
    return -3.0 <= x && x < 3.0 ? pil_sinc(x) * pil_sinc(x / 3) : 0.0;
}

struct PilFilter {
    double (*filter)(double);
    double support;
};

constexpr PilFilter kPilBicubic{pil_bicubic, 2.0};
constexpr PilFilter kPilLanczos{pil_lanczos, 3.0};

struct PilAxis {
    int ksize = 0;
    std::vector<int> first, count;
    std::vector<std::int32_t> weights; // [out][ksize]
};

PilAxis pil_axis(int in_size, int out_size, PilFilter filter) {
    const float in0 = 0.0f, in1 = static_cast<float>(in_size);
    const double scale       = static_cast<double>(in1 - in0) / out_size;
    const double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support     = filter.support * filterscale;
    PilAxis axis;
    axis.ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    axis.first.resize(static_cast<std::size_t>(out_size));
    axis.count.resize(static_cast<std::size_t>(out_size));
    axis.weights.assign(static_cast<std::size_t>(out_size) * axis.ksize, 0);
    std::vector<double> k(static_cast<std::size_t>(axis.ksize));
    const double inv = 1.0 / filterscale;
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = in0 + (xx + 0.5) * scale;
        double ww           = 0.0;
        int xmin            = static_cast<int>(center - support + 0.5);
        if (xmin < 0) { xmin = 0; }
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > in_size) { xmax = in_size; }
        xmax -= xmin;
        for (int x = 0; x < xmax; ++x) {
            const double w = filter.filter((x + xmin - center + 0.5) * inv);
            k[static_cast<std::size_t>(x)] = w;
            ww += w;
        }
        if (ww != 0.0) {
            for (int x = 0; x < xmax; ++x) { k[static_cast<std::size_t>(x)] /= ww; }
        }
        for (int x = 0; x < axis.ksize; ++x) {
            const double w = x < xmax ? k[static_cast<std::size_t>(x)] : 0.0;
            axis.weights[static_cast<std::size_t>(xx) * axis.ksize + x] = static_cast<std::int32_t>(
                w < 0 ? -0.5 + w * (1 << kPilPrecision) : 0.5 + w * (1 << kPilPrecision));
        }
        axis.first[static_cast<std::size_t>(xx)] = xmin;
        axis.count[static_cast<std::size_t>(xx)] = xmax;
    }
    return axis;
}

std::uint8_t pil_clip(std::int32_t sum) {
    return static_cast<std::uint8_t>(std::clamp(sum >> kPilPrecision, 0, 255));
}

// One pass: along x (each row of `rows`) or along y (each column), from in_size samples to the
// axis' out_size, RGB.
std::vector<std::uint8_t> pil_pass(std::span<const std::uint8_t> rgb, int width, int height,
                                   int out_size, bool horizontal, PilFilter filter) {
    const int in_size = horizontal ? width : height;
    const PilAxis axis = pil_axis(in_size, out_size, filter);
    const int out_w = horizontal ? out_size : width, out_h = horizontal ? height : out_size;
    std::vector<std::uint8_t> out(static_cast<std::size_t>(out_w) * out_h * 3);
    for (int y = 0; y < out_h; ++y) {
        for (int x = 0; x < out_w; ++x) {
            const int o = horizontal ? x : y;
            const std::int32_t* k = axis.weights.data() + static_cast<std::size_t>(o) * axis.ksize;
            const int first = axis.first[static_cast<std::size_t>(o)];
            const int count = axis.count[static_cast<std::size_t>(o)];
            for (int c = 0; c < 3; ++c) {
                std::int32_t sum = 1 << (kPilPrecision - 1);
                for (int i = 0; i < count; ++i) {
                    const std::size_t at =
                        horizontal ? (static_cast<std::size_t>(y) * width + first + i) * 3 + c
                                   : (static_cast<std::size_t>(first + i) * width + x) * 3 + c;
                    sum += static_cast<std::int32_t>(rgb[at]) * k[i];
                }
                out[(static_cast<std::size_t>(y) * out_w + x) * 3 + c] = pil_clip(sum);
            }
        }
    }
    return out;
}

void append_patch(const std::vector<const media::decode::Image*>& frames, int grid_y, int grid_x,
                  std::span<std::uint16_t> out, std::size_t& cursor) {
    if (cursor > out.size() || out.size() - cursor < kPatchFeatures) {
        throw std::logic_error("Vision patch writer exceeded its allocation");
    }
    const auto& lut            = normalization_lut();
    std::uint16_t* destination = out.data() + cursor;
    std::size_t local          = 0;
    for (int channel = 0; channel < 3; ++channel) {
        for (int temporal = 0; temporal < kTemporal; ++temporal) {
            const media::decode::Image& frame = *frames[static_cast<std::size_t>(temporal)];
            for (int y = 0; y < kPatch; ++y) {
                const std::uint8_t* source =
                    frame.rgb.data() +
                    (static_cast<std::size_t>(grid_y * kPatch + y) * frame.width +
                     grid_x * kPatch) *
                        3 +
                    channel;
                for (int x = 0; x < kPatch; ++x) {
                    destination[local++] = lut[source[static_cast<std::size_t>(x) * 3]];
                }
            }
        }
    }
    cursor += local;
}

void add_budget(PreprocessStats& stats, const VisionItem& item, const ProcessorOptions& options);
void enforce_media_item_resource_limits(const PreprocessStats& stats, bool segmented_video = false);
void enforce_media_resource_limits(const PreprocessStats& stats, const ProcessorOptions& options);

// A request's cache hits, and its miss builders, which run concurrently, claim their extent before
// a miss allocates its retained patch payload, so that a prompt over the budget cannot fill the
// live-byte account and leave a worker waiting for memory that this same request holds.
class ConcurrentMediaBudget {
public:
    explicit ConcurrentMediaBudget(const ProcessorOptions& options) : options_(options) {}

    void claim(const VisionItem& item) {
        std::lock_guard lock(mutex_);
        add_budget(stats_, item, options_);
        enforce_media_resource_limits(stats_, options_);
    }

private:
    const ProcessorOptions& options_;
    std::mutex mutex_;
    PreprocessStats stats_;
};

Prepared prepare_image(std::span<const std::uint8_t> bytes, const ProcessorOptions& options,
                       const media::decode::Policy& policy, MediaPreprocessCache& cache,
                       ConcurrentMediaBudget& request_budget, const PreparationControl& control) {
    media::decode::Image image = media::decode::decode_image(bytes, policy);
    const Size size = smart_resize_image(image.height, image.width, options.image_min_pixels,
                                         options.image_max_pixels);
    const int gh    = size.h / kPatch;
    const int gw    = size.w / kPatch;
    Prepared out;
    out.item.modality = Modality::Image;
    out.item.grid     = {1, gh, gw};
    PreprocessStats item_stats;
    add_budget(item_stats, out.item, options);
    enforce_media_item_resource_limits(item_stats);
    request_budget.claim(out.item);
    const std::size_t elements = static_cast<std::size_t>(gh) * gw * kPatchFeatures;
    out.payload                = cache.allocate_payload(elements, control);
    resize_bicubic(image, size, control);
    std::size_t cursor = 0;
    const std::vector<const media::decode::Image*> frames{&image, &image};
    for (int block_y = 0; block_y < gh / kMerge; ++block_y) {
        check_preparation_control(control);
        for (int block_x = 0; block_x < gw / kMerge; ++block_x) {
            for (int merge_y = 0; merge_y < kMerge; ++merge_y) {
                for (int merge_x = 0; merge_x < kMerge; ++merge_x) {
                    append_patch(frames, block_y * kMerge + merge_y, block_x * kMerge + merge_x,
                                 out.payload->mutable_span(), cursor);
                }
            }
        }
    }
    if (cursor != elements) { throw std::logic_error("Vision patch writer left a short payload"); }
    return out;
}

std::vector<double> video_timestamps(std::span<const int> indices, int temporal_groups,
                                     double fps) {
    std::vector<int> padded(indices.begin(), indices.end());
    if (padded.size() % kTemporal != 0) { padded.push_back(padded.back()); }
    if (temporal_groups < 0 ||
        static_cast<std::size_t>(temporal_groups) > padded.size() / kTemporal) {
        throw std::logic_error("sampled video indices do not cover the temporal grid");
    }
    std::vector<double> timestamps;
    timestamps.reserve(static_cast<std::size_t>(temporal_groups));
    for (int t = 0; t < temporal_groups; ++t) {
        timestamps.push_back(static_cast<double>(padded[2 * t] + padded[2 * t + 1]) / (2.0 * fps));
    }
    return timestamps;
}

Prepared prepare_video(std::span<const std::uint8_t> bytes, const ProcessorOptions& options,
                       const media::decode::Policy& policy, MediaPreprocessCache& cache,
                       ConcurrentMediaBudget& request_budget, const PreparationControl& control) {
    std::optional<Size> frame_size;
    int planned_samples = 0;
    std::function<void(media::decode::Image&)> transform;
    if (options.video_group_tokens != 0) {
        transform = [&](media::decode::Image& frame) {
            if (!frame_size) {
                frame_size = qwen_video_size(planned_samples, frame.height, frame.width, options);
            }
            resize_bicubic(frame, *frame_size, control);
        };
    }
    media::decode::Video video = media::decode::decode_video(
        bytes, policy, options.video_fps, options.video_min_frames, options.video_max_frames,
        media::decode::FrameSpacing::Span, transform,
        options.video_group_tokens != 0 ? &planned_samples : nullptr);
    const Size size         = frame_size ? *frame_size
                                         : qwen_video_size(static_cast<int>(video.frames.size()),
                                                           video.height, video.width, options);
    const bool pad_temporal = video.frames.size() % kTemporal != 0;
    const int gt            = static_cast<int>((video.frames.size() + kTemporal - 1) / kTemporal);
    const int gh            = size.h / kPatch;
    const int gw            = size.w / kPatch;
    Prepared out;
    out.item.modality = Modality::Video;
    out.item.grid     = {gt, gh, gw};
    PreprocessStats item_stats;
    add_budget(item_stats, out.item, options);
    enforce_media_item_resource_limits(item_stats, options.video_group_tokens != 0);
    request_budget.claim(out.item);
    const std::size_t elements = static_cast<std::size_t>(gt) * gh * gw * kPatchFeatures;
    out.payload                = cache.allocate_payload(elements, control);
    if (!transform) {
        for (media::decode::Image& frame : video.frames) { resize_bicubic(frame, size, control); }
    }
    if (pad_temporal) { video.frames.push_back(video.frames.back()); }
    out.item.timestamps = video_timestamps(video.indices, gt, video.fps);
    std::size_t cursor  = 0;
    for (int t = 0; t < gt; ++t) {
        check_preparation_control(control);
        const std::vector<const media::decode::Image*> frames{
            &video.frames[static_cast<std::size_t>(2 * t)],
            &video.frames[static_cast<std::size_t>(2 * t + 1)]};
        for (int block_y = 0; block_y < gh / kMerge; ++block_y) {
            for (int block_x = 0; block_x < gw / kMerge; ++block_x) {
                for (int merge_y = 0; merge_y < kMerge; ++merge_y) {
                    for (int merge_x = 0; merge_x < kMerge; ++merge_x) {
                        append_patch(frames, block_y * kMerge + merge_y, block_x * kMerge + merge_x,
                                     out.payload->mutable_span(), cursor);
                    }
                }
            }
        }
    }
    if (cursor != elements) { throw std::logic_error("Vision patch writer left a short payload"); }
    return out;
}

// ---- Gemma 4 -----------------------------------------------------------------------------------

// transformers' get_aspect_ratio_preserving_size: the largest size, aspect kept, whose sides are
// multiples of pooling * patch and whose patches fit max_patches (a small image grows to it).
Size gemma_size(int height, int width, std::uint64_t max_patches, int patch, int pooling) {
    if (height <= 0 || width <= 0 || max_patches == 0) {
        throw std::invalid_argument("invalid Gemma media resize configuration");
    }
    const double target_px = static_cast<double>(max_patches) * patch * patch;
    const double factor    = std::sqrt(target_px / (static_cast<double>(height) * width));
    const int side         = pooling * patch;
    int h = static_cast<int>(std::floor(factor * height / side)) * side;
    int w = static_cast<int>(std::floor(factor * width / side)) * side;
    if (h == 0 && w == 0) {
        throw ProcessorError(ProcessorErrorKind::InvalidMedia,
                             "Gemma media resizes to a 0 x 0 picture");
    }
    const int max_side = static_cast<int>(max_patches / std::uint64_t(pooling * pooling)) * side;
    if (h == 0) {
        h = side;
        w = std::min(static_cast<int>(std::floor(static_cast<double>(width) / height)) * side,
                     max_side);
    } else if (w == 0) {
        w = side;
        h = std::min(static_cast<int>(std::floor(static_cast<double>(height) / width)) * side,
                     max_side);
    }
    if (static_cast<double>(h) * w > target_px) {
        throw ProcessorError(ProcessorErrorKind::InvalidMedia,
                             "Gemma media resize exceeds its patch budget");
    }
    return {h, w};
}

// A DeepSeek-V4.1 image's span budget: the bound, a quarter of it at low detail.
std::uint32_t deepseek_part_budget(const ChatPart& part, const DeepSeekMediaOptions& d) {
    return part.media.image_detail == ImageDetail::Low ? std::max(d.max_tokens / 4, 5U)
                                                       : d.max_tokens;
}

// An Inkling 2 image's cell budget: the bound, a quarter of it at low detail.
std::uint32_t grid_part_budget(const ChatPart& part, const ImageGridOptions& k) {
    return part.media.image_detail == ImageDetail::Low ? std::max(k.max_tokens / 4, 1U)
                                                       : k.max_tokens;
}

int ceil_div(int a, int b) { return (a + b - 1) / b; }

// ---- Muse Glimmer 1.5 ---------------------------------------------------------------------------

constexpr std::string_view kMuseImageStart     = "<|image_start|>";
constexpr std::string_view kMuseImageEnd       = "<|image_end|>";
constexpr std::string_view kMuseVideoStart     = "<|vid_start|>";
constexpr std::string_view kMuseVideoEnd       = "<|vid_end|>";
constexpr std::string_view kMuseFrameSeparator = "<|vid_frame_separator|>";

// A patch's values: two frames of 3 x patch x patch.
std::size_t muse_patch_features(const MuseMediaOptions& m) {
    return std::size_t(2) * 3 * std::size_t(m.patch) * std::size_t(m.patch);
}

// The patches on a side of one prompt position: merge of an image, merge * pool of a video pair.
int muse_side(const MuseMediaOptions& m, Modality modality) {
    return modality == Modality::Video ? m.merge * m.pool : m.merge;
}

// An image's cell budget: the bound, a quarter of it at low detail.
std::uint32_t muse_image_budget(const ChatPart& part, const MuseMediaOptions& m) {
    return part.media.image_detail == ImageDetail::Low ? std::max(m.image_tokens / 4, 1U)
                                                       : m.image_tokens;
}

// The prompt positions a clip may take: three quarters of the context, and of the raw patches and
// prepared bytes the live-byte account holds.
std::uint64_t muse_clip_tokens(const ProcessorOptions& options) {
    const MuseMediaOptions& m     = *options.muse;
    const std::uint64_t side      = std::uint64_t(muse_side(m, Modality::Video));
    const std::uint64_t per_token = side * side;
    const std::uint64_t bytes     = per_token * muse_patch_features(m) * sizeof(std::uint16_t);
    const std::uint64_t context   = options.max_vision_tokens;
    return std::min({context / 4 * 3 + context % 4 * 3 / 4, options.max_raw_patches / per_token,
                     options.max_patch_bytes / bytes});
}

// A video's cells a pair of frames when it samples `frames` frames: the release's frame budget,
// or the clip's share of muse_clip_tokens when that is smaller.
std::uint32_t muse_group_tokens(int frames, const ProcessorOptions& options) {
    const std::uint64_t groups = (std::uint64_t(std::max(frames, 1)) + 1) / 2;
    const std::uint64_t tokens =
        std::min<std::uint64_t>(options.muse->frame_tokens, muse_clip_tokens(options) / groups);
    if (tokens == 0) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "the video's frame pairs exceed the available media budget");
    }
    return static_cast<std::uint32_t>(tokens);
}

// The time of each pair, the first frame's, as vLLM keeps it (FP32).
std::vector<double> muse_timestamps(std::span<const int> indices, int groups, double fps) {
    std::vector<double> out;
    out.reserve(static_cast<std::size_t>(groups));
    for (int g = 0; g < groups; ++g) {
        const std::size_t at = std::min(std::size_t(2) * g, indices.size() - 1);
        out.push_back(double(float(double(indices[at]) / fps)));
    }
    return out;
}

// The prompt positions of one media run: Gemma's pooled tokens, DeepSeek's span, Inkling's cells,
// Muse's cells of an image or a pair of video frames, Qwen's merged tokens.
std::size_t media_run_tokens(const VisionItem& item, const ProcessorOptions& options) {
    if (options.muse) {
        const int side = muse_side(*options.muse, item.modality);
        return static_cast<std::size_t>(item.grid.h / side) * (item.grid.w / side);
    }
    if (options.image_grid) {
        const int m = options.image_grid->merge;
        return static_cast<std::size_t>(item.grid.h / m) * (item.grid.w / m);
    }
    if (options.deepseek) {
        const int m = options.deepseek->merge;
        return DeepSeekImagePlan{0, 0, ceil_div(item.grid.h, m), ceil_div(item.grid.w, m)}
            .span_tokens();
    }
    const int pooling = options.gemma ? options.gemma->pooling : kMerge;
    return static_cast<std::size_t>(item.grid.h / pooling) * (item.grid.w / pooling);
}

MediaPads media_pads(const ProcessorOptions& options) {
    return options.muse         ? kMuseMediaPads
           : options.image_grid ? (options.image_grid->pixtral ? kMistralMediaPads : kInklingMediaPads)
           : options.deepseek ? kDeepSeekMediaPads
           : options.gemma    ? kGemmaMediaPads
                              : kQwenMediaPads;
}

void refuse_image_only_video(std::span<ChatPart* const> parts, const ProcessorOptions& options) {
    if (!options.deepseek && !options.image_grid) { return; }
    for (const ChatPart* part : parts) {
        if (part->kind != ChatPartKind::Image) {
            throw ProcessorError(ProcessorErrorKind::InvalidMedia,
                                 options.image_grid ? "This model accepts images only"
                                                 : "DeepSeek-V4.1 reads images, not video");
        }
    }
}

// Inkling 2's patches of `rgb` [height][width][3] under `plan` into `destination`: resized first
// when the plan says so, then per patch of the row-major grid its channel, row and column values,
// those past the image the padding.
void write_grid_patches(std::span<const std::uint8_t> rgb, int width, int height,
                           const ImageGridPlan& plan, const ImageGridOptions& k,
                           std::uint16_t* destination, const PreparationControl* control) {
    std::vector<std::uint8_t> resized;
    if (k.pixtral) {
        // OpenCV INTER_CUBIC on float RGB in mistral-common, replicated border.
        constexpr float mean[] = {.48145466f,.45782750f,.40821073f};
        constexpr float stddev[] = {.26862954f,.26130258f,.27577711f};
        const auto cubic=[](float d) {
            d=std::abs(d);
            return d <= 1.f ? (1.25f*d-2.25f)*d*d+1.f
                           : ((-.75f*d+3.75f)*d-6.f)*d+3.f;
        };
        for (int y=0;y<plan.height;++y) {
            if (control && !(y % k.patch)) { check_preparation_control(*control); }
            float fy=float((y+.5)*height/plan.height-.5);
            int iy=int(std::floor(fy));
            for (int x=0;x<plan.width;++x) {
                float fx=float((x+.5)*width/plan.width-.5);
                int ix=int(std::floor(fx));
                float rgbf[3]={};
                for (int dy=-1; dy<=2; ++dy) {
                    int sy=std::clamp(iy+dy,0,height-1);
                    for (int dx=-1; dx<=2; ++dx) {
                        int sx=std::clamp(ix+dx,0,width-1);
                        float weight=cubic(fy-(iy+dy))*cubic(fx-(ix+dx));
                        for (int c=0;c<3;++c) { rgbf[c]+=rgb[(sy*width+sx)*3+c]*weight; }
                    }
                }
                int patch=y/k.patch*plan.grid_w+x/k.patch;
                for (int c=0;c<3;++c) {
                    int pos=((patch*3+c)*k.patch+y%k.patch)*k.patch+x%k.patch;
                    destination[pos]=to_bf16((rgbf[c]/255.f-mean[c])/stddev[c]);
                }
            }
        }
        return;
    }
    if (plan.width != width || plan.height != height) {
        resized = pil_bicubic_resize(rgb, width, height, plan.width, plan.height);
        rgb     = resized;
    }
    const auto& lut           = inkling_lut();
    const std::uint16_t pad   = inkling_pad_value();
    const int p               = k.patch;
    for (int gy = 0; gy < plan.grid_h; ++gy) {
        if (control != nullptr) { check_preparation_control(*control); }
        for (int gx = 0; gx < plan.grid_w; ++gx) {
            for (int c = 0; c < 3; ++c) {
                for (int py = 0; py < p; ++py) {
                    const int y = gy * p + py;
                    for (int px = 0; px < p; ++px) {
                        const int x    = gx * p + px;
                        *destination++ = y < plan.height && x < plan.width
                                             ? lut[rgb[(std::size_t(y) * plan.width + x) * 3 + c]]
                                             : pad;
                    }
                }
            }
        }
    }
}

Prepared prepare_grid_image(std::span<const std::uint8_t> bytes, std::uint32_t budget,
                               const ProcessorOptions& options, const media::decode::Policy& policy,
                               MediaPreprocessCache& cache, ConcurrentMediaBudget& request_budget,
                               const PreparationControl& control) {
    const ImageGridOptions& k     = *options.image_grid;
    const media::decode::Image image = media::decode::decode_image(bytes, policy);
    const ImageGridPlan plan      = image_grid_plan(image.width, image.height, k, budget);
    Prepared out;
    out.item.modality = Modality::Image;
    out.item.grid     = {1, plan.grid_h, plan.grid_w};
    PreprocessStats item_stats;
    add_budget(item_stats, out.item, options);
    enforce_media_item_resource_limits(item_stats);
    request_budget.claim(out.item);
    check_preparation_control(control);
    const std::size_t elements =
        static_cast<std::size_t>(plan.grid_h) * plan.grid_w * 3 * k.patch * k.patch;
    out.payload = cache.allocate_payload(elements, control);
    write_grid_patches(image.rgb, image.width, image.height, plan, k,
                          out.payload->mutable_span().data(), &control);
    return out;
}

VisionItem inspect_grid_item(const ChatPart& part, const ProcessorOptions& options,
                                const media::decode::Policy& policy) {
    const ImageGridOptions& k         = *options.image_grid;
    const media::decode::ImageInfo image = media::decode::inspect_image(part.media.bytes, policy);
    const ImageGridPlan plan =
        image_grid_plan(image.width, image.height, k, grid_part_budget(part, k));
    VisionItem item;
    item.modality = Modality::Image;
    item.grid     = {1, plan.grid_h, plan.grid_w};
    return item;
}

Prepared prepare_deepseek_image(std::span<const std::uint8_t> bytes, std::uint32_t budget,
                                const ProcessorOptions& options, const media::decode::Policy& policy,
                                MediaPreprocessCache& cache, ConcurrentMediaBudget& request_budget,
                                const PreparationControl& control) {
    const DeepSeekMediaOptions& d = *options.deepseek;
    const media::decode::Image image = media::decode::decode_image(bytes, policy);
    const DeepSeekImagePlan plan = deepseek_image_plan(image.width, image.height, d, budget);
    const int gh = plan.height / d.patch, gw = plan.width / d.patch;
    Prepared out;
    out.item.modality = Modality::Image;
    out.item.grid     = {1, gh, gw};
    PreprocessStats item_stats;
    add_budget(item_stats, out.item, options);
    enforce_media_item_resource_limits(item_stats);
    request_budget.claim(out.item);
    check_preparation_control(control);
    const std::vector<std::uint8_t> rgb =
        deepseek_pad(image.rgb, image.width, image.height, plan.width, plan.height);
    const std::size_t features = std::size_t(3) * d.patch * d.patch;
    const std::size_t elements = static_cast<std::size_t>(gh) * gw * features;
    out.payload                = cache.allocate_payload(elements, control);
    const auto& lut            = deepseek_lut();
    std::uint16_t* destination = out.payload->mutable_span().data();
    for (int y = 0; y < gh; ++y) {
        check_preparation_control(control);
        for (int x = 0; x < gw; ++x) {
            for (int c = 0; c < 3; ++c) {
                for (int py = 0; py < d.patch; ++py) {
                    const std::uint8_t* source =
                        rgb.data() +
                        (static_cast<std::size_t>(y * d.patch + py) * plan.width + x * d.patch) * 3 + c;
                    for (int px = 0; px < d.patch; ++px) { *destination++ = lut[source[px * 3]]; }
                }
            }
        }
    }
    return out;
}

VisionItem inspect_deepseek_item(const ChatPart& part, const ProcessorOptions& options,
                                 const media::decode::Policy& policy) {
    const DeepSeekMediaOptions& d        = *options.deepseek;
    const media::decode::ImageInfo image = media::decode::inspect_image(part.media.bytes, policy);
    const DeepSeekImagePlan plan =
        deepseek_image_plan(image.width, image.height, d, deepseek_part_budget(part, d));
    VisionItem item;
    item.modality = Modality::Image;
    item.grid     = {1, plan.height / d.patch, plan.width / d.patch};
    return item;
}

// The soft-token budget of one media part: a video frame's, or an image's by its detail (low the
// smallest, high the server's bound, auto the release's default), never above the bound.
std::uint32_t gemma_part_budget(const ChatPart& part, const GemmaMediaOptions& g) {
    std::uint64_t wanted = g.image_tokens;
    if (part.kind == ChatPartKind::Video) {
        wanted = g.video_tokens;
    } else if (part.media.image_detail == ImageDetail::Low) {
        wanted = kGemmaSoftTokenBudgets.front();
    } else if (part.media.image_detail == ImageDetail::High) {
        wanted = g.max_tokens;
    }
    return gemma_budget_at_most(std::min<std::uint64_t>(wanted, g.max_tokens));
}

std::uint64_t gemma_max_patches(std::uint32_t budget, const GemmaMediaOptions& g) {
    return std::uint64_t(budget) * std::uint64_t(g.pooling) * std::uint64_t(g.pooling);
}

// One patch (channel, y, x) of `frame` at patch (grid_y, grid_x), as 2 p / 255 - 1 in BF16.
void append_gemma_patch(const media::decode::Image& frame, int patch, int grid_y, int grid_x,
                        std::span<std::uint16_t> out, std::size_t& cursor) {
    const std::size_t features = std::size_t(3) * patch * patch;
    if (cursor > out.size() || out.size() - cursor < features) {
        throw std::logic_error("Vision patch writer exceeded its allocation");
    }
    const auto& lut            = normalization_lut();
    std::uint16_t* destination = out.data() + cursor;
    std::size_t local          = 0;
    for (int channel = 0; channel < 3; ++channel) {
        for (int y = 0; y < patch; ++y) {
            const std::uint8_t* source =
                frame.rgb.data() +
                (static_cast<std::size_t>(grid_y * patch + y) * frame.width + grid_x * patch) * 3 +
                channel;
            for (int x = 0; x < patch; ++x) {
                destination[local++] = lut[source[static_cast<std::size_t>(x) * 3]];
            }
        }
    }
    cursor += local;
}

// One frame's patches, row by row of the patch grid.
void append_gemma_frame(const media::decode::Image& frame, int patch, int gh, int gw,
                        std::span<std::uint16_t> out, std::size_t& cursor,
                        const PreparationControl& control) {
    for (int y = 0; y < gh; ++y) {
        check_preparation_control(control);
        for (int x = 0; x < gw; ++x) { append_gemma_patch(frame, patch, y, x, out, cursor); }
    }
}

Prepared prepare_gemma_image(std::span<const std::uint8_t> bytes, std::uint32_t budget,
                             const ProcessorOptions& options, const media::decode::Policy& policy,
                             MediaPreprocessCache& cache, ConcurrentMediaBudget& request_budget,
                             const PreparationControl& control) {
    const GemmaMediaOptions& g = *options.gemma;
    media::decode::Image image = media::decode::decode_image(bytes, policy);
    const Size size =
        gemma_size(image.height, image.width, gemma_max_patches(budget, g), g.patch, g.pooling);
    const int gh = size.h / g.patch;
    const int gw = size.w / g.patch;
    Prepared out;
    out.item.modality = Modality::Image;
    out.item.grid     = {1, gh, gw};
    PreprocessStats item_stats;
    add_budget(item_stats, out.item, options);
    enforce_media_item_resource_limits(item_stats);
    request_budget.claim(out.item);
    const std::size_t elements = static_cast<std::size_t>(gh) * gw * 3 * g.patch * g.patch;
    out.payload                = cache.allocate_payload(elements, control);
    resize_bicubic(image, size, control);
    std::size_t cursor = 0;
    append_gemma_frame(image, g.patch, gh, gw, out.payload->mutable_span(), cursor, control);
    if (cursor != elements) { throw std::logic_error("Vision patch writer left a short payload"); }
    return out;
}

std::vector<double> gemma_timestamps(std::span<const int> indices, double fps) {
    std::vector<double> out;
    out.reserve(indices.size());
    for (const int index : indices) { out.push_back(static_cast<double>(index) / fps); }
    return out;
}

Prepared prepare_gemma_video(std::span<const std::uint8_t> bytes, std::uint32_t budget,
                             const ProcessorOptions& options, const media::decode::Policy& policy,
                             MediaPreprocessCache& cache, ConcurrentMediaBudget& request_budget,
                             const PreparationControl& control) {
    const GemmaMediaOptions& g = *options.gemma;
    media::decode::Video video = media::decode::decode_video(
        bytes, policy, 1.0, 1, g.frames, media::decode::FrameSpacing::Floor);
    const Size size =
        gemma_size(video.height, video.width, gemma_max_patches(budget, g), g.patch, g.pooling);
    const int gt = static_cast<int>(video.frames.size());
    const int gh = size.h / g.patch;
    const int gw = size.w / g.patch;
    Prepared out;
    out.item.modality = Modality::Video;
    out.item.grid     = {gt, gh, gw};
    PreprocessStats item_stats;
    add_budget(item_stats, out.item, options);
    enforce_media_item_resource_limits(item_stats);
    request_budget.claim(out.item);
    const std::size_t elements =
        static_cast<std::size_t>(gt) * gh * gw * 3 * g.patch * g.patch;
    out.payload = cache.allocate_payload(elements, control);
    std::size_t cursor = 0;
    for (media::decode::Image& frame : video.frames) {
        resize_bicubic(frame, size, control);
        append_gemma_frame(frame, g.patch, gh, gw, out.payload->mutable_span(), cursor, control);
    }
    if (cursor != elements) { throw std::logic_error("Vision patch writer left a short payload"); }
    out.item.timestamps = gemma_timestamps(video.indices, video.fps);
    return out;
}

VisionItem inspect_gemma_item(const ChatPart& part, const ProcessorOptions& options,
                              const media::decode::Policy& policy) {
    const GemmaMediaOptions& g  = *options.gemma;
    const std::uint32_t budget  = gemma_part_budget(part, g);
    const std::uint64_t patches = gemma_max_patches(budget, g);
    VisionItem item;
    if (part.kind == ChatPartKind::Image) {
        const media::decode::ImageInfo image = media::decode::inspect_image(part.media.bytes, policy);
        const Size size = gemma_size(image.height, image.width, patches, g.patch, g.pooling);
        item.modality   = Modality::Image;
        item.grid       = {1, size.h / g.patch, size.w / g.patch};
        return item;
    }
    const media::decode::VideoInfo video = media::decode::inspect_video(
        part.media.bytes, policy, 1.0, 1, g.frames, media::decode::FrameSpacing::Floor);
    const Size size = gemma_size(video.height, video.width, patches, g.patch, g.pooling);
    item.modality   = Modality::Video;
    item.grid       = {video.sampled_frames, size.h / g.patch, size.w / g.patch};
    item.timestamps = gemma_timestamps(video.indices, video.fps);
    return item;
}

// mm:ss, as the release's processor prints a frame's time.
std::string gemma_time(double seconds) {
    const auto whole = static_cast<long long>(std::floor(seconds));
    char text[32];
    std::snprintf(text, sizeof(text), "%02lld:%02lld", whole / 60, whole % 60);
    return text;
}

// One Muse Glimmer pair of frames (an image's frame twice): per patch of the row-major grid, each
// frame's channel, row and column values, (x - 127.5) / 127.5.
void write_muse_pair(const media::decode::Image& first, const media::decode::Image& second,
                     int patch, int gh, int gw, std::uint16_t* destination,
                     const PreparationControl& control) {
    const auto& lut = inkling_lut();
    for (int gy = 0; gy < gh; ++gy) {
        check_preparation_control(control);
        for (int gx = 0; gx < gw; ++gx) {
            for (const media::decode::Image* frame : {&first, &second}) {
                for (int c = 0; c < 3; ++c) {
                    for (int py = 0; py < patch; ++py) {
                        const std::uint8_t* source =
                            frame->rgb.data() +
                            (std::size_t(gy * patch + py) * frame->width + std::size_t(gx) * patch) *
                                3 +
                            c;
                        for (int px = 0; px < patch; ++px) {
                            *destination++ = lut[source[std::size_t(px) * 3]];
                        }
                    }
                }
            }
        }
    }
}

Prepared prepare_muse_image(std::span<const std::uint8_t> bytes, std::uint32_t budget,
                            const ProcessorOptions& options, const media::decode::Policy& policy,
                            MediaPreprocessCache& cache, ConcurrentMediaBudget& request_budget,
                            const PreparationControl& control) {
    const MuseMediaOptions& m  = *options.muse;
    media::decode::Image image = media::decode::decode_image(bytes, policy);
    const MuseSize size        = muse_resize(image.height, image.width, m.patch * m.merge, budget);
    const int gh = size.height / m.patch, gw = size.width / m.patch;
    Prepared out;
    out.item.modality = Modality::Image;
    out.item.grid     = {1, gh, gw};
    PreprocessStats item_stats;
    add_budget(item_stats, out.item, options);
    enforce_media_item_resource_limits(item_stats);
    request_budget.claim(out.item);
    const std::size_t elements = std::size_t(gh) * gw * muse_patch_features(m);
    out.payload                = cache.allocate_payload(elements, control);
    resize_bicubic(image, Size{size.height, size.width}, control);
    write_muse_pair(image, image, m.patch, gh, gw, out.payload->mutable_span().data(), control);
    return out;
}

Prepared prepare_muse_video(std::span<const std::uint8_t> bytes, const ProcessorOptions& options,
                            const media::decode::Policy& policy, MediaPreprocessCache& cache,
                            ConcurrentMediaBudget& request_budget,
                            const PreparationControl& control) {
    const MuseMediaOptions& m = *options.muse;
    const int cell            = m.patch * muse_side(m, Modality::Video);
    std::optional<MuseSize> size;
    int planned_samples = 0;
    // Each frame is resized as it is decoded, to the size the first one and the planned count give.
    const auto transform = [&](media::decode::Image& frame) {
        if (!size) {
            size = muse_resize(frame.height, frame.width, cell,
                               muse_group_tokens(planned_samples, options));
        }
        if (frame.width == size->width && frame.height == size->height) { return; }
        frame.rgb    = pil_lanczos_resize(frame.rgb, frame.width, frame.height, size->width,
                                          size->height);
        frame.width  = size->width;
        frame.height = size->height;
    };
    media::decode::Video video = media::decode::decode_video(
        bytes, policy, m.fps, 2, m.frames, media::decode::FrameSpacing::Groups, transform,
        &planned_samples);
    if (!size || video.frames.empty()) {
        throw ProcessorError(ProcessorErrorKind::InvalidMedia, "video contains no decoded frame");
    }
    if (video.frames.size() % 2 != 0) {
        video.frames.push_back(video.frames.back());
        video.indices.push_back(video.indices.back());
    }
    const int gt = static_cast<int>(video.frames.size() / 2);
    const int gh = size->height / m.patch, gw = size->width / m.patch;
    Prepared out;
    out.item.modality = Modality::Video;
    out.item.grid     = {gt, gh, gw};
    PreprocessStats item_stats;
    add_budget(item_stats, out.item, options);
    enforce_media_item_resource_limits(item_stats, true);
    request_budget.claim(out.item);
    const std::size_t pair     = std::size_t(gh) * gw * muse_patch_features(m);
    out.payload                = cache.allocate_payload(pair * std::size_t(gt), control);
    std::uint16_t* destination = out.payload->mutable_span().data();
    for (int t = 0; t < gt; ++t) {
        write_muse_pair(video.frames[std::size_t(2 * t)], video.frames[std::size_t(2 * t + 1)],
                        m.patch, gh, gw, destination + pair * std::size_t(t), control);
    }
    out.item.timestamps = muse_timestamps(video.indices, gt, video.fps);
    return out;
}

VisionItem inspect_muse_item(const ChatPart& part, const ProcessorOptions& options,
                             const media::decode::Policy& policy) {
    const MuseMediaOptions& m = *options.muse;
    VisionItem item;
    if (part.kind == ChatPartKind::Image) {
        const media::decode::ImageInfo image = media::decode::inspect_image(part.media.bytes, policy);
        const MuseSize size = muse_resize(image.height, image.width, m.patch * m.merge,
                                          muse_image_budget(part, m));
        item.modality       = Modality::Image;
        item.grid           = {1, size.height / m.patch, size.width / m.patch};
        return item;
    }
    int planned_samples                  = 0;
    const media::decode::VideoInfo video = media::decode::inspect_video(
        part.media.bytes, policy, m.fps, 2, m.frames, media::decode::FrameSpacing::Groups,
        &planned_samples);
    const MuseSize size =
        muse_resize(video.height, video.width, m.patch * muse_side(m, Modality::Video),
                    muse_group_tokens(planned_samples, options));
    const int gt    = (video.sampled_frames + 1) / 2;
    item.modality   = Modality::Video;
    item.grid       = {gt, size.height / m.patch, size.width / m.patch};
    item.timestamps = muse_timestamps(video.indices, gt, video.fps);
    return item;
}

std::vector<ChatPart*> media_parts(std::vector<ChatMessage>& messages) {
    std::vector<ChatPart*> out;
    for (ChatMessage& message : messages) {
        if (message.role == ChatRole::System || message.role == ChatRole::Developer) {
            if (message.has_media()) {
                throw std::invalid_argument(
                    "system and developer messages cannot contain images or videos");
            }
            continue;
        }
        if (message.role != ChatRole::User && message.role != ChatRole::Assistant &&
            message.role != ChatRole::Tool) {
            throw std::invalid_argument("unsupported chat role value");
        }
        for (ChatPart& part : message.parts) {
            if (part.kind != ChatPartKind::Text) { out.push_back(&part); }
        }
    }
    return out;
}

std::size_t validate_media_inputs(std::span<ChatPart* const> parts,
                                  const ProcessorOptions& options) {
    const std::uint64_t maximum_items_from_extents =
        std::min(options.max_raw_patches / kMinimumRawPatchesPerItem, options.max_vision_tokens);
    if (std::cmp_greater(parts.size(), maximum_items_from_extents)) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "minimum Vision grids exceed processor extent budget");
    }
    std::size_t remaining = options.max_encoded_media_bytes;
    for (const ChatPart* part : parts) {
        if (part->media.bytes.size() > remaining) {
            throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                                 "request media bytes exceed processor budget");
        }
        remaining -= part->media.bytes.size();
    }
    return options.max_encoded_media_bytes - remaining;
}

VisionItem inspect_image_item(std::span<const std::uint8_t> bytes, const ProcessorOptions& options,
                              const media::decode::Policy& policy) {
    const media::decode::ImageInfo image = media::decode::inspect_image(bytes, policy);
    const Size size = smart_resize_image(image.height, image.width, options.image_min_pixels,
                                         options.image_max_pixels);
    VisionItem item;
    item.modality = Modality::Image;
    item.grid     = {1, size.h / kPatch, size.w / kPatch};
    return item;
}

// A low-detail image's bound: the area of a 512 x 512 picture.
constexpr std::uint64_t kLowDetailMergedTokens = 256;

// The options one media part is counted and prepared with: a low-detail image is bounded further.
ProcessorOptions part_options(const ChatPart& part, const ProcessorOptions& options) {
    ProcessorOptions out = options;
    if (part.kind == ChatPartKind::Image && part.media.image_detail == ImageDetail::Low) {
        bound_merged_tokens(out, kLowDetailMergedTokens);
    }
    return out;
}

// The identity of a part's prepared media: its bytes' digest, kept apart for a low-detail image,
// whose Vision tokens differ from the same bytes seen at full detail.
Sha256Digest part_digest(const ChatPart& part, const Sha256Digest& bytes_digest,
                         const ProcessorOptions& options) {
    if (options.muse) {
        // Muse Glimmer's cells depend on an image's budget and on a video's frame budget and the
        // clip bound.
        const MuseMediaOptions& m = *options.muse;
        std::string keyed =
            part.kind == ChatPartKind::Image
                ? "ninfer muse image budget " + std::to_string(muse_image_budget(part, m)) + "\n"
                : "ninfer muse video v1 " + std::to_string(m.frame_tokens) + " " +
                      std::to_string(muse_clip_tokens(options)) + " " +
                      std::to_string(std::bit_cast<std::uint64_t>(m.fps)) + " " +
                      std::to_string(m.frames) + "\n";
        keyed.append(reinterpret_cast<const char*>(bytes_digest.data()), bytes_digest.size());
        return sha256(std::string_view(keyed));
    }
    if (options.image_grid) {
        // Inkling 2's cells depend on the budget the part is seen at.
        std::string keyed = (options.image_grid->pixtral ? "ninfer pixtral budget " : "ninfer inkling budget ") +
                            std::to_string(grid_part_budget(part, *options.image_grid)) + "\n";
        keyed.append(reinterpret_cast<const char*>(bytes_digest.data()), bytes_digest.size());
        return sha256(std::string_view(keyed));
    }
    if (options.deepseek) {
        // DeepSeek-V4.1's span depends on the budget the part is seen at.
        std::string keyed = "ninfer deepseek budget " +
                            std::to_string(deepseek_part_budget(part, *options.deepseek)) + "\n";
        keyed.append(reinterpret_cast<const char*>(bytes_digest.data()), bytes_digest.size());
        return sha256(std::string_view(keyed));
    }
    if (options.gemma) {
        // Gemma 4's soft tokens depend on the budget the part is seen at.
        std::string keyed =
            "ninfer gemma budget " + std::to_string(gemma_part_budget(part, *options.gemma)) + "\n";
        keyed.append(reinterpret_cast<const char*>(bytes_digest.data()), bytes_digest.size());
        return sha256(std::string_view(keyed));
    }
    if (part.kind == ChatPartKind::Video && options.video_group_tokens != 0) {
        // Old fixed-resolution representations must not alias the area-based policy
        // in either the media cache or the persistent prefix cache.
        std::string keyed = "ninfer qwen4 video area v2 " +
                            std::to_string(options.video_group_tokens) + " " +
                            std::to_string(options.max_vision_tokens) + " " +
                            std::to_string(options.max_raw_patches) + " " +
                            std::to_string(options.max_patch_bytes) + " " +
                            std::to_string(std::bit_cast<std::uint64_t>(options.video_fps)) + " " +
                            std::to_string(options.video_min_frames) + " " +
                            std::to_string(options.video_max_frames) + "\n";
        keyed.append(reinterpret_cast<const char*>(bytes_digest.data()), bytes_digest.size());
        return sha256(std::string_view(keyed));
    }
    if (part.kind != ChatPartKind::Image || part.media.image_detail != ImageDetail::Low) {
        return bytes_digest;
    }
    std::string keyed = "ninfer image detail low\n";
    keyed.append(reinterpret_cast<const char*>(bytes_digest.data()), bytes_digest.size());
    return sha256(std::string_view(keyed));
}

void enforce_image_resize_policy(const ChatPart& part, const ProcessorOptions& options,
                                 const media::decode::Policy& policy) {
    if (part.kind != ChatPartKind::Image ||
        part.media.image_resize_policy != ImageResizePolicy::RejectOversized) {
        return;
    }
    const media::decode::ImageInfo image = media::decode::inspect_image(part.media.bytes, policy);
    if (options.muse) {
        const MuseMediaOptions& m = *options.muse;
        const MuseSize natural    = muse_resize(image.height, image.width, m.patch * m.merge,
                                                std::numeric_limits<std::uint32_t>::max());
        const std::uint64_t cells = std::uint64_t(natural.height / (m.patch * m.merge)) *
                                    std::uint64_t(natural.width / (m.patch * m.merge));
        if (cells > muse_image_budget(part, m)) {
            throw ProcessorError(ProcessorErrorKind::InvalidMedia,
                                 "image exceeds its Vision budget and oversized_image is set to "
                                 "'error'");
        }
        return;
    }
    if (options.image_grid) {
        const ImageGridOptions& k = *options.image_grid;
        const ImageGridPlan plan  = image_grid_plan(
            image.width, image.height, k, std::numeric_limits<std::uint32_t>::max());
        if (plan.cells(k.merge) > grid_part_budget(part, k)) {
            throw ProcessorError(ProcessorErrorKind::InvalidMedia,
                                 "image exceeds its Vision budget and oversized_image is set to "
                                 "'error'");
        }
        return;
    }
    if (options.deepseek) {
        const DeepSeekMediaOptions& d = *options.deepseek;
        const std::uint32_t budget    = deepseek_part_budget(part, d);
        if (deepseek_image_plan(image.width, image.height, d,
                                std::numeric_limits<std::uint32_t>::max())
                .span_tokens() > budget) {
            throw ProcessorError(ProcessorErrorKind::InvalidMedia,
                                 "image exceeds its Vision budget and oversized_image is set to "
                                 "'error'");
        }
        return;
    }
    if (options.gemma) {
        const GemmaMediaOptions& g = *options.gemma;
        const double budget_px     = static_cast<double>(gemma_max_patches(
                                     gemma_part_budget(part, g), g)) * g.patch * g.patch;
        if (static_cast<double>(image.height) * image.width > budget_px) {
            throw ProcessorError(ProcessorErrorKind::InvalidMedia,
                                 "image exceeds its Vision budget and oversized_image is set to "
                                 "'error'");
        }
        return;
    }
    const int aligned_h = round_even(static_cast<double>(image.height) / kFactor) * kFactor;
    const int aligned_w = round_even(static_cast<double>(image.width) / kFactor) * kFactor;
    const std::uint64_t area =
        checked_mul(std::max(aligned_h, 0), std::max(aligned_w, 0), "image area");
    if (area > options.image_max_pixels) {
        throw ProcessorError(ProcessorErrorKind::InvalidMedia,
                             "image exceeds the native Vision geometry and oversized_image is "
                             "set to 'error'");
    }
}

VisionItem inspect_video_item(std::span<const std::uint8_t> bytes, const ProcessorOptions& options,
                              const media::decode::Policy& policy) {
    int planned_samples = 0;
    const media::decode::VideoInfo video =
        media::decode::inspect_video(bytes, policy, options.video_fps, options.video_min_frames,
                                     options.video_max_frames, media::decode::FrameSpacing::Span,
                                     options.video_group_tokens != 0 ? &planned_samples : nullptr);
    const Size size =
        qwen_video_size(options.video_group_tokens ? planned_samples : video.sampled_frames,
                        video.height, video.width, options);
    const int gt    = (video.sampled_frames + kTemporal - 1) / kTemporal;
    VisionItem item;
    item.modality   = Modality::Video;
    item.grid       = {gt, size.h / kPatch, size.w / kPatch};
    item.timestamps = video_timestamps(video.indices, gt, video.fps);
    return item;
}

void append_repeated(std::string& out, std::string_view value, std::uint64_t count) {
    if (count > (std::numeric_limits<std::size_t>::max() - out.size()) / value.size()) {
        throw std::invalid_argument("vision placeholder expansion is too large");
    }
    for (std::uint64_t i = 0; i < count; ++i) { out += value; }
}

void append_media_token_run(std::string& out, std::string_view pad, std::uint64_t count,
                            Modality modality, std::size_t item_index, std::size_t frame_index,
                            std::vector<MediaTokenRunByteSpec>& runs) {
    const std::size_t begin = out.size();
    append_repeated(out, pad, count);
    runs.push_back(MediaTokenRunByteSpec{
        .bytes       = text::ByteSpan{begin, out.size()},
        .modality    = modality,
        .item_index  = item_index,
        .frame_index = frame_index,
    });
}

void append_placeholder(std::string& out, const VisionItem& item, std::size_t item_index,
                        std::vector<MediaTokenRunByteSpec>& runs) {
    const std::uint64_t frame_tokens =
        static_cast<std::uint64_t>(item.grid.h / kMerge) * (item.grid.w / kMerge);
    if (item.modality == Modality::Image) {
        append_media_token_run(out, kImagePad, frame_tokens, Modality::Image, item_index, 0, runs);
        return;
    }
    if (item.timestamps.size() != static_cast<std::size_t>(item.grid.t)) {
        throw std::logic_error("video timestamp count does not match grid");
    }
    for (std::size_t frame = 0; frame < item.timestamps.size(); ++frame) {
        std::ostringstream time;
        time << '<' << std::fixed << std::setprecision(1) << item.timestamps[frame] << " seconds>";
        out += time.str();
        out += kVisionStart;
        append_media_token_run(out, kVideoPad, frame_tokens, Modality::Video, item_index, frame,
                               runs);
        out += kVisionEnd;
    }
}

void append_gemma_placeholder(std::string& out, const VisionItem& item, std::size_t item_index,
                              int pooling, std::vector<MediaTokenRunByteSpec>& runs) {
    const std::uint64_t frame_tokens =
        static_cast<std::uint64_t>(item.grid.h / pooling) * (item.grid.w / pooling);
    if (item.modality == Modality::Image) {
        out += kGemmaBoi;
        append_media_token_run(out, kGemmaMediaPads.image, frame_tokens, Modality::Image,
                               item_index, 0, runs);
        out += kGemmaEoi;
        return;
    }
    if (item.timestamps.size() != static_cast<std::size_t>(item.grid.t)) {
        throw std::logic_error("video timestamp count does not match grid");
    }
    for (std::size_t frame = 0; frame < item.timestamps.size(); ++frame) {
        if (frame != 0) { out += ' '; }
        out += gemma_time(item.timestamps[frame]);
        out += ' ';
        out += kGemmaBoi;
        append_media_token_run(out, kGemmaMediaPads.video, frame_tokens, Modality::Video,
                               item_index, frame, runs);
        out += kGemmaEoi;
    }
}

// An image's cells between <|image_start|> and <|image_end|>; a video's pairs after <|vid_start|>,
// each after its time and before <|vid_frame_separator|>, the last before <|vid_end|>.
void append_muse_placeholder(std::string& out, const VisionItem& item, std::size_t item_index,
                             const ProcessorOptions& options,
                             std::vector<MediaTokenRunByteSpec>& runs) {
    const std::uint64_t tokens = media_run_tokens(item, options);
    if (item.modality == Modality::Image) {
        out += kMuseImageStart;
        append_media_token_run(out, kMuseMediaPads.image, tokens, Modality::Image, item_index, 0,
                               runs);
        out += kMuseImageEnd;
        return;
    }
    if (item.timestamps.size() != static_cast<std::size_t>(item.grid.t)) {
        throw std::logic_error("video timestamp count does not match grid");
    }
    out += kMuseVideoStart;
    for (std::size_t pair = 0; pair < item.timestamps.size(); ++pair) {
        char time[64];
        std::snprintf(time, sizeof(time), "Time: %.1fs", item.timestamps[pair]);
        out += time;
        append_media_token_run(out, kMuseMediaPads.video, tokens, Modality::Video, item_index,
                               pair, runs);
        out += pair + 1 == item.timestamps.size() ? kMuseVideoEnd : kMuseFrameSeparator;
    }
}

void append_deepseek_placeholder(std::string& out, const VisionItem& item, std::size_t item_index,
                                 const ProcessorOptions& options,
                                 std::vector<MediaTokenRunByteSpec>& runs) {
    append_media_token_run(out, kDeepSeekMediaPads.image, media_run_tokens(item, options),
                           Modality::Image, item_index, 0, runs);
}

struct PlaceholderExpansion {
    std::size_t source_begin = 0;
    std::size_t source_end   = 0;
    std::size_t rendered_end = 0;
};

std::size_t map_expanded_boundary(std::size_t boundary, std::size_t source_size,
                                  std::span<const PlaceholderExpansion> expansions,
                                  std::string_view kind) {
    if (boundary > source_size) {
        throw std::logic_error(std::string(kind) + " byte offset exceeds rendered chat");
    }
    const auto first_incomplete =
        std::upper_bound(expansions.begin(), expansions.end(), boundary,
                         [](std::size_t value, const PlaceholderExpansion& expansion) {
                             return value < expansion.source_end;
                         });
    if (first_incomplete != expansions.end() && first_incomplete->source_begin < boundary) {
        throw std::logic_error(std::string(kind) + " intersects a media placeholder");
    }
    if (first_incomplete == expansions.begin()) { return boundary; }
    const PlaceholderExpansion& completed = *std::prev(first_incomplete);
    return completed.rendered_end + boundary - completed.source_end;
}

RenderedChat expand_placeholders(RenderedChat rendered, const std::vector<VisionItem>& items,
                                 const ProcessorOptions& options) {
    const MediaPads pads = media_pads(options);
    if (!rendered.media_token_runs.empty()) {
        throw std::logic_error("rendered chat media placeholders were already expanded");
    }
    if (rendered.media_placeholders.size() != items.size()) {
        throw std::invalid_argument("chat media count does not match rendered placeholders");
    }
    std::string source = std::move(rendered.text);
    std::string expanded;
    expanded.reserve(source.size());
    std::vector<PlaceholderExpansion> expansions;
    expansions.reserve(items.size());
    std::size_t source_cursor = 0;
    for (std::size_t index = 0; index < items.size(); ++index) {
        const VisionItem& item                     = items[index];
        const MediaPlaceholderByteSpec placeholder = rendered.media_placeholders[index];
        if (placeholder.item_index != index || placeholder.modality != item.modality) {
            throw std::invalid_argument("chat media order does not match rendered placeholders");
        }
        const std::string_view needle = item.modality == Modality::Image ? pads.image : pads.video;
        if (placeholder.bytes.begin < source_cursor || placeholder.bytes.end > source.size() ||
            placeholder.bytes.end - placeholder.bytes.begin != needle.size() ||
            source.compare(placeholder.bytes.begin, needle.size(), needle) != 0) {
            throw std::logic_error("rendered media placeholder metadata does not match its text");
        }
        expanded.append(source, source_cursor, placeholder.bytes.begin - source_cursor);
        if (options.muse) {
            append_muse_placeholder(expanded, item, index, options, rendered.media_token_runs);
        } else if (options.image_grid && options.image_grid->pixtral) {
            const int rows = item.grid.h / options.image_grid->merge;
            for (int r = 0; r < rows; ++r) {
                append_media_token_run(expanded, pads.image, item.grid.w / options.image_grid->merge,
                                       Modality::Image, index, r, rendered.media_token_runs);
                expanded.append(r+1 == rows ? "[IMG_END]" : "[IMG_BREAK]");
            }
        } else if (options.image_grid) {
            append_media_token_run(expanded, kInklingMediaPads.image,
                                   media_run_tokens(item, options), Modality::Image, index, 0,
                                   rendered.media_token_runs);
        } else if (options.deepseek) {
            append_deepseek_placeholder(expanded, item, index, options, rendered.media_token_runs);
        } else if (options.gemma) {
            append_gemma_placeholder(expanded, item, index, options.gemma->pooling,
                                     rendered.media_token_runs);
        } else {
            append_placeholder(expanded, item, index, rendered.media_token_runs);
        }
        const std::size_t source_end = placeholder.bytes.end;
        expansions.push_back(PlaceholderExpansion{.source_begin = placeholder.bytes.begin,
                                                  .source_end   = source_end,
                                                  .rendered_end = expanded.size()});
        source_cursor = source_end;
    }
    expanded.append(source, source_cursor, source.size() - source_cursor);

    const auto map_boundary = [&](std::size_t boundary, std::string_view kind) {
        return map_expanded_boundary(boundary, source.size(), expansions, kind);
    };
    if (rendered.memory_query) {
        rendered.memory_query->begin = map_boundary(rendered.memory_query->begin, "memory query");
        rendered.memory_query->end = map_boundary(rendered.memory_query->end, "memory query");
    }
    if (rendered.first_user_region) {
        rendered.first_user_region->begin =
            map_boundary(rendered.first_user_region->begin, "first user");
        rendered.first_user_region->end =
            map_boundary(rendered.first_user_region->end, "first user");
    }
    if (rendered.tools_region) {
        rendered.tools_region->begin = map_boundary(rendered.tools_region->begin, "tools");
        rendered.tools_region->end   = map_boundary(rendered.tools_region->end, "tools");
    }
    if (rendered.action_region) {
        rendered.action_region->begin = map_boundary(rendered.action_region->begin, "action");
        rendered.action_region->end   = map_boundary(rendered.action_region->end, "action");
    }
    for (auto& span : rendered.literal_spans) {
        span.begin = map_boundary(span.begin, "literal span");
        span.end   = map_boundary(span.end, "literal span");
    }
    if (rendered.rewrite_checkpoint) {
        rendered.rewrite_checkpoint->offset =
            map_boundary(rendered.rewrite_checkpoint->offset, "rewrite checkpoint");
    }
    for (std::size_t& boundary : rendered.rewrite_execution_boundaries) {
        boundary = map_boundary(boundary, "rewrite execution boundary");
    }
    for (std::optional<std::size_t>& boundary : rendered.message_boundaries) {
        if (boundary) { *boundary = map_boundary(*boundary, "message boundary"); }
    }
    for (std::optional<std::size_t>& boundary : rendered.cache_boundaries) {
        if (boundary) { *boundary = map_boundary(*boundary, "cache boundary"); }
    }
    rendered.media_placeholders.clear();
    rendered.text = std::move(expanded);
    return rendered;
}

void add_budget(PreprocessStats& stats, const VisionItem& item, const ProcessorOptions& options) {
    const std::uint64_t spatial =
        checked_mul(static_cast<std::uint64_t>(item.grid.h), item.grid.w, "vision spatial grid");
    const std::uint64_t patches =
        checked_mul(static_cast<std::uint64_t>(item.grid.t), spatial, "vision raw patches");
    const std::uint64_t per_token =
        options.gemma ? std::uint64_t(options.gemma->pooling) * options.gemma->pooling
                      : std::uint64_t(kMerge * kMerge);
    stats.raw_patches += patches;
    stats.vision_tokens +=
        options.muse ? std::uint64_t(item.grid.t) * media_run_tokens(item, options)
        : options.deepseek || options.image_grid ? media_run_tokens(item, options)
                                                 : patches / per_token;
    stats.attention_pairs += checked_mul(static_cast<std::uint64_t>(item.grid.t),
                                         checked_mul(spatial, spatial, "vision attention pairs"),
                                         "vision attention pairs");
}

// A video whose temporal groups the tower encodes apart: Qwen4's area policy, Muse Glimmer's pairs.
bool segmented_video(const VisionItem& item, const ProcessorOptions& options) {
    return item.modality == Modality::Video &&
           (options.video_group_tokens != 0 || options.muse.has_value());
}

void enforce_media_item_resource_limits(const PreprocessStats& stats, bool segmented_video) {
    if (segmented_video) {
        return;
    } // full clip is bounded by the request; execution splits on native groups.
    if (stats.raw_patches > kMaximumVisionItemRawPatches) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "single media item raw patches exceed Vision execution capacity");
    }
    if (stats.vision_tokens > kMaximumVisionItemTokens) {
        throw ProcessorError(ProcessorErrorKind::BudgetExceeded,
                             "single media item tokens exceed Vision execution capacity");
    }
}

std::size_t prepared_patch_features(const ProcessorOptions& options) {
    return options.muse          ? muse_patch_features(*options.muse)
           : options.image_grid    ? std::size_t(3) * options.image_grid->patch * options.image_grid->patch
           : options.deepseek ? std::size_t(3) * options.deepseek->patch * options.deepseek->patch
           : options.gemma    ? std::size_t(3) * options.gemma->patch * options.gemma->patch
                              : std::size_t(kPatchFeatures);
}

// The most prepared patch bytes a request's media may reference at once: each image at the patches
// of its resize bound, each video at its clip or item limit, together at most max_patch_bytes.
std::size_t request_patch_bytes(std::span<ChatPart* const> parts, const ProcessorOptions& options) {
    if (options.muse) {
        // An image at its budget, a video at its clip bound.
        const MuseMediaOptions& m      = *options.muse;
        const std::uint64_t patch_bytes = muse_patch_features(m) * sizeof(std::uint16_t);
        const std::uint64_t image_side  = std::uint64_t(muse_side(m, Modality::Image));
        const std::uint64_t video_side  = std::uint64_t(muse_side(m, Modality::Video));
        const std::uint64_t pairs       = (std::uint64_t(m.frames) + 1) / 2;
        std::uint64_t total             = 0;
        for (const ChatPart* part : parts) {
            const std::uint64_t patches =
                part->kind == ChatPartKind::Image
                    ? std::min<std::uint64_t>(muse_image_budget(*part, m), kMaximumVisionItemTokens) *
                          image_side * image_side
                    : std::min(muse_clip_tokens(options), std::uint64_t(m.frame_tokens) * pairs) *
                          video_side * video_side;
            total += patches * patch_bytes;
            if (total >= options.max_patch_bytes) { return options.max_patch_bytes; }
        }
        return total;
    }
    const std::uint64_t per_token =
        options.image_grid    ? std::uint64_t(options.image_grid->merge) * options.image_grid->merge
        : options.deepseek ? std::uint64_t(options.deepseek->merge) * options.deepseek->merge
        : options.gemma    ? std::uint64_t(options.gemma->pooling) * options.gemma->pooling
                           : std::uint64_t(kMerge * kMerge);
    const std::uint64_t item_patches = kMaximumVisionItemTokens * per_token;
    const std::uint64_t patch_bytes  = prepared_patch_features(options) * sizeof(std::uint16_t);
    std::uint64_t total              = 0;
    for (const ChatPart* part : parts) {
        std::uint64_t patches = item_patches;
        if (part->kind == ChatPartKind::Video && options.video_group_tokens != 0) {
            const auto groups =
                (std::uint64_t(options.video_max_frames) + kTemporal - 1) / kTemporal;
            patches = std::min(video_clip_tokens(options), options.video_group_tokens * groups) *
                      per_token;
        }
        if (part->kind == ChatPartKind::Image) {
            patches =
                options.image_grid ? grid_part_budget(*part, *options.image_grid) * per_token
                : options.deepseek
                    ? deepseek_part_budget(*part, *options.deepseek) * per_token
                : options.gemma
                    ? gemma_max_patches(gemma_part_budget(*part, *options.gemma), *options.gemma)
                    : part_options(*part, options).image_max_pixels / (kPatch * kPatch);
            patches = std::min(patches, item_patches);
        }
        total += patches * patch_bytes;
        if (total >= options.max_patch_bytes) { return options.max_patch_bytes; }
    }
    return total;
}

void enforce_media_resource_limits(const PreprocessStats& stats, const ProcessorOptions& options) {
    if (stats.raw_patches > options.max_raw_patches ||
        stats.vision_tokens > options.max_vision_tokens) {
        throw ProcessorError(ProcessorErrorKind::ContextLengthExceeded,
                             "the prompt's media take more Vision tokens than its context holds");
    }
    const std::uint64_t bytes = checked_mul(stats.raw_patches, prepared_patch_features(options) *
                                                                   sizeof(std::uint16_t),
                                            "prepared media bytes");
    if (bytes > options.max_patch_bytes) {
        throw ProcessorError(
            ProcessorErrorKind::BudgetExceeded,
            "the prompt's prepared media reach " +
                std::to_string((bytes + (1ULL << 20) - 1) >> 20) +
                " MiB, past the media live-byte capacity (--media-live-mib " +
                std::to_string(options.max_patch_bytes >> 20) + ")");
    }
}

void assign_positions(ProcessedInput& output,
                      std::span<const EncodedChat::MediaTokenRun> media_runs) {
    const std::size_t length = output.input_ids.size();
    output.positions.assign(length * 3, 0);
    output.token_types.assign(length, 0);
    auto set = [&](int axis, std::size_t index, std::int32_t value) {
        output.positions[static_cast<std::size_t>(axis) * length + index] = value;
    };
    std::vector<std::size_t> next_frame(output.vision_items.size(), 0);
    std::int32_t current   = 0;
    std::int32_t maximum   = 0;
    std::size_t cursor     = 0;
    const auto assign_text = [&](std::size_t begin, std::size_t end) {
        for (std::size_t index = begin; index < end; ++index) {
            const std::int32_t position = current + static_cast<std::int32_t>(index - begin);
            for (int axis = 0; axis < 3; ++axis) { set(axis, index, position); }
            maximum = std::max(maximum, position);
        }
        current += static_cast<std::int32_t>(end - begin);
    };

    for (const EncodedChat::MediaTokenRun& run : media_runs) {
        if (run.tokens.begin < cursor || run.tokens.begin > length || run.tokens.count == 0 ||
            run.tokens.count > length - run.tokens.begin) {
            throw std::logic_error("encoded media token runs are not ordered disjoint spans");
        }
        assign_text(cursor, run.tokens.begin);
        if (run.item_index >= output.vision_items.size()) {
            throw std::logic_error("encoded media token run references no Vision item");
        }
        VisionItem& item = output.vision_items[run.item_index];
        if (item.modality != run.modality || run.frame_index != next_frame[run.item_index]) {
            throw std::logic_error("encoded media token run identity is inconsistent");
        }
        const std::size_t expected_frames = item.modality == Modality::Image ? 1 : item.grid.t;
        if (run.frame_index >= expected_frames) {
            throw std::logic_error("encoded media token run exceeds its temporal grid");
        }
        ++next_frame[run.item_index];

        const int gh               = item.grid.h / kMerge;
        const int gw               = item.grid.w / kMerge;
        const std::size_t expected = static_cast<std::size_t>(gh) * gw;
        if (run.tokens.count != expected) {
            throw std::invalid_argument("vision placeholder run does not match media grid");
        }
        item.token_spans.push_back(run.tokens);
        const std::size_t end = run.tokens.begin + run.tokens.count;
        std::fill(output.token_types.begin() + static_cast<std::ptrdiff_t>(run.tokens.begin),
                  output.token_types.begin() + static_cast<std::ptrdiff_t>(end),
                  static_cast<std::uint8_t>(run.modality));
        std::size_t index = run.tokens.begin;
        for (int y = 0; y < gh; ++y) {
            for (int x = 0; x < gw; ++x, ++index) {
                set(0, index, current);
                set(1, index, current + y);
                set(2, index, current + x);
                maximum = std::max({maximum, current, current + y, current + x});
            }
        }
        current += std::max(gh, gw);
        cursor = end;
    }
    assign_text(cursor, length);

    for (std::size_t index = 0; index < output.vision_items.size(); ++index) {
        const VisionItem& item     = output.vision_items[index];
        const std::size_t expected = item.modality == Modality::Image ? 1 : item.grid.t;
        if (next_frame[index] != expected || item.token_spans.size() != expected) {
            throw std::invalid_argument("media grid count does not match placeholder runs");
        }
    }
    output.rope_delta = maximum + 1 - static_cast<std::int32_t>(length);
}

// Gemma 4's positions are the token indices on every axis; media runs set the token types and the
// items' spans.
void assign_gemma_positions(ProcessedInput& output,
                            std::span<const EncodedChat::MediaTokenRun> media_runs,
                            const ProcessorOptions& options) {
    const bool pixtral = options.image_grid && options.image_grid->pixtral;
    const std::size_t length = output.input_ids.size();
    output.positions.assign(length * 3, 0);
    output.token_types.assign(length, 0);
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t index = 0; index < length; ++index) {
            output.positions[static_cast<std::size_t>(axis) * length + index] =
                static_cast<std::int32_t>(index);
        }
    }
    std::vector<std::size_t> next_frame(output.vision_items.size(), 0);
    std::size_t cursor = 0;
    for (const EncodedChat::MediaTokenRun& run : media_runs) {
        if (run.tokens.begin < cursor || run.tokens.begin > length || run.tokens.count == 0 ||
            run.tokens.count > length - run.tokens.begin) {
            throw std::logic_error("encoded media token runs are not ordered disjoint spans");
        }
        if (run.item_index >= output.vision_items.size()) {
            throw std::logic_error("encoded media token run references no Vision item");
        }
        VisionItem& item = output.vision_items[run.item_index];
        if (item.modality != run.modality || run.frame_index != next_frame[run.item_index]) {
            throw std::logic_error("encoded media token run identity is inconsistent");
        }
        const std::size_t expected_frames = pixtral ? item.grid.h / options.image_grid->merge : item.modality == Modality::Image ? 1 : item.grid.t;
        if (run.frame_index >= expected_frames) {
            throw std::logic_error("encoded media token run exceeds its temporal grid");
        }
        ++next_frame[run.item_index];
        const std::size_t expected = pixtral ? item.grid.w / options.image_grid->merge : media_run_tokens(item, options);
        if (run.tokens.count != expected) {
            throw std::invalid_argument("vision placeholder run does not match media grid");
        }
        item.token_spans.push_back(run.tokens);
        const std::size_t end = run.tokens.begin + run.tokens.count;
        std::fill(output.token_types.begin() + static_cast<std::ptrdiff_t>(run.tokens.begin),
                  output.token_types.begin() + static_cast<std::ptrdiff_t>(end),
                  static_cast<std::uint8_t>(run.modality));
        cursor = end;
    }
    for (std::size_t index = 0; index < output.vision_items.size(); ++index) {
        const VisionItem& item     = output.vision_items[index];
        const std::size_t expected = pixtral ? item.grid.h / options.image_grid->merge : item.modality == Modality::Image ? 1 : item.grid.t;
        if (next_frame[index] != expected || item.token_spans.size() != expected) {
            throw std::invalid_argument("media grid count does not match placeholder runs");
        }
    }
    output.rope_delta = 0;
}

int media_token_id(const Tokenizer& tokenizer, std::string_view text) {
    const std::vector<int> ids = tokenizer.encode(text);
    if (ids.size() != 1) {
        throw std::invalid_argument("Vision placeholder must encode to one tokenizer token: " +
                                    std::string(text));
    }
    return ids.front();
}

} // namespace

std::string PreprocessStats::summary() const {
    std::ostringstream out;
    out << "media=" << media_items << " media_bytes=" << media_bytes << " patches=" << raw_patches
        << " vision_tokens=" << vision_tokens << " attention_pairs=" << attention_pairs
        << " prompt_tokens=" << prompt_tokens << " patch_bytes=" << patch_bytes;
    return out.str();
}

std::span<const std::int32_t> ProcessedInput::position_axis(int axis) const {
    if (axis < 0 || axis >= 3 || positions.size() != input_ids.size() * 3) {
        throw std::out_of_range("invalid processed position axis");
    }
    return std::span<const std::int32_t>(positions).subspan(
        static_cast<std::size_t>(axis) * input_ids.size(), input_ids.size());
}

DeepSeekImagePlan deepseek_image_plan(int width, int height, const DeepSeekMediaOptions& options,
                                      std::uint32_t budget) {
    if (width <= 0 || height <= 0 || budget < 4) {
        throw ProcessorError(ProcessorErrorKind::InvalidMedia, "DeepSeek-V4.1 image plan");
    }
    // plan_image_grid, safe_resize and solve_resize_ratio in Python's float arithmetic.
    const int p = options.patch, r = options.merge;
    double w = width, h = height;
    if (w * h < double(options.min_pixels)) {
        const double ratio = std::pow(double(options.min_pixels) / (w * h), 0.5);
        w                  = std::trunc(w * ratio);
        h                  = std::trunc(h * ratio);
    }
    const auto grid = [&](int bh, int bw) {
        return DeepSeekImagePlan{bh, bw, ceil_div(bh / p, r), ceil_div(bw / p, r)};
    };
    DeepSeekImagePlan plan = grid(int(std::ceil(h / p)) * p, int(std::ceil(w / p)) * p);
    if (plan.span_tokens() > budget) {
        const double aspect = h / w;
        const double max_w  = std::sqrt((double(budget) - 2) / aspect + 0.25) - 0.5;
        const double max_h  = max_w * aspect;
        const int cell      = p * r;
        if (max_w < 1.0) {
            plan = grid(int((budget - 2) / 2) * cell, cell);
        } else if (max_h < 1.0) {
            plan = grid(cell, int(budget - 3) * cell);
        } else {
            const double beta = std::min(double(std::int64_t(std::floor(max_w)) * cell) / w,
                                         double(std::int64_t(std::floor(max_h)) * cell) / h);
            plan = grid(int(std::floor(h * beta / p)) * p, int(std::floor(w * beta / p)) * p);
        }
        if (plan.span_tokens() > budget || plan.height <= 0 || plan.width <= 0) {
            throw ProcessorError(ProcessorErrorKind::InvalidMedia,
                                 "DeepSeek-V4.1 image does not fit its token budget");
        }
    }
    return plan;
}

ImageGridPlan image_grid_plan(int width, int height, const ImageGridOptions& options,
                                    std::uint32_t budget) {
    if (width <= 0 || height <= 0 || budget == 0) {
        throw ProcessorError(ProcessorErrorKind::InvalidMedia, "Inkling 2 image plan");
    }
    const int m = options.merge, align = options.patch * m;
    if (options.pixtral) {
        const double ratio = std::max(1.,std::max(width,height)/1540.);
        int w = ceil_div(std::max(1,int(std::nearbyint(width/ratio))),align);
        int h = ceil_div(std::max(1,int(std::nearbyint(height/ratio))),align);
        while (std::uint32_t(w*h) > budget) {
            if (h == 1 || (w > 1 && double(w)*height >= double(h)*width)) { --w; }
            else { --h; }
        }
        return {align*w,align*h,m*w,m*h};
    }
    ImageGridPlan plan{width, height, ceil_div(width, align) * m, ceil_div(height, align) * m};
    if (plan.cells(m) <= budget) { return plan; }
    // llama.cpp's calc_size_preserved_ratio at this alignment and budget, in its FP32 arithmetic:
    // the sides rounded to whole cells, and past the budget each scaled down by the same factor to
    // whole cells below it.
    const auto round_cells = [&](int side) {
        return std::max(align, int(std::round(float(side) / float(align))) * align);
    };
    const auto floor_cells = [&](float side) {
        return std::max(align, int(std::floor(side / float(align))) * align);
    };
    const std::int64_t max_pixels = std::int64_t(budget) * align * align;
    int w = round_cells(width), h = round_cells(height);
    if (std::int64_t(w) * h > max_pixels) {
        const float beta = std::sqrt(float(height) * float(width) / float(max_pixels));
        h                = floor_cells(float(height) / beta);
        w                = floor_cells(float(width) / beta);
    }
    plan = {w, h, w / options.patch, h / options.patch};
    if (plan.cells(m) > budget) {
        throw ProcessorError(ProcessorErrorKind::InvalidMedia,
                             "Inkling 2 image does not fit its token budget");
    }
    return plan;
}

std::vector<std::uint16_t> inkling_patches(std::span<const std::uint8_t> rgb, int width,
                                           int height, const ImageGridPlan& plan,
                                           const ImageGridOptions& options) {
    if (rgb.size() != std::size_t(width) * height * 3) {
        throw std::invalid_argument("inkling_patches: invalid sizes");
    }
    std::vector<std::uint16_t> out(std::size_t(plan.grid_h) * plan.grid_w * 3 * options.patch *
                                   options.patch);
    write_grid_patches(rgb, width, height, plan, options, out.data(), nullptr);
    return out;
}

namespace {

std::vector<std::uint8_t> pil_resize(std::span<const std::uint8_t> rgb, int width, int height,
                                     int out_width, int out_height, PilFilter filter) {
    if (rgb.size() != std::size_t(width) * height * 3 || out_width <= 0 || out_height <= 0) {
        throw std::invalid_argument("PIL resize: invalid sizes");
    }
    const bool horizontal = out_width != width, vertical = out_height != height;
    // Resample.c runs the vertical pass first only when the height shrinks more than twice as
    // much as the width; each pass rounds to 8 bits.
    const bool horizontal_first =
        !((height - out_height) > 0 && (height - out_height) > (width - out_width) * 2);
    std::vector<std::uint8_t> out(rgb.begin(), rgb.end());
    if (horizontal && horizontal_first) {
        out = pil_pass(out, width, height, out_width, true, filter);
    }
    if (vertical) {
        out = pil_pass(out, horizontal && horizontal_first ? out_width : width, height, out_height,
                       false, filter);
    }
    if (horizontal && !horizontal_first) {
        out = pil_pass(out, width, out_height, out_width, true, filter);
    }
    return out;
}

} // namespace

std::vector<std::uint8_t> pil_bicubic_resize(std::span<const std::uint8_t> rgb, int width,
                                             int height, int out_width, int out_height) {
    return pil_resize(rgb, width, height, out_width, out_height, kPilBicubic);
}

std::vector<std::uint8_t> pil_lanczos_resize(std::span<const std::uint8_t> rgb, int width,
                                             int height, int out_width, int out_height) {
    return pil_resize(rgb, width, height, out_width, out_height, kPilLanczos);
}

MuseSize muse_resize(int height, int width, int cell, std::uint64_t max_tokens) {
    if (height <= 0 || width <= 0 || cell <= 0 || max_tokens == 0) {
        throw ProcessorError(ProcessorErrorKind::InvalidMedia, "Muse Glimmer media resize");
    }
    // smart_resize in Python's float arithmetic.
    double ideal_h     = double(height) / cell;
    double ideal_w     = double(width) / cell;
    const double ratio = ideal_h > 0 ? ideal_w / ideal_h : 1.0;
    if (ideal_h * ideal_w > double(max_tokens)) {
        ideal_h = std::pow(double(max_tokens) / ratio, 0.5);
        ideal_w = ideal_h * ratio;
    }
    using Grid = std::pair<std::int64_t, std::int64_t>;
    const auto fh = std::int64_t(std::floor(ideal_h)), ch = std::int64_t(std::ceil(ideal_h));
    const auto fw = std::int64_t(std::floor(ideal_w)), cw = std::int64_t(std::ceil(ideal_w));
    // set(itertools.product(...)) iterates its at most four tuples in the order of the slots
    // CPython's 8-slot table puts them in: the tuple's xxHash, then the table's probe sequence.
    const auto tuple_hash = [](const Grid& g) {
        constexpr std::uint64_t p1 = 11400714785074694791ULL, p2 = 14029467366897019727ULL,
                                p5 = 2870177450012600261ULL;
        std::uint64_t acc = p5;
        for (const std::uint64_t lane : {std::uint64_t(g.first), std::uint64_t(g.second)}) {
            acc += lane * p2;
            acc = (acc << 31) | (acc >> 33);
            acc *= p1;
        }
        acc += 2 ^ (p5 ^ 3527539ULL);
        return acc == ~std::uint64_t{0} ? std::uint64_t{1546275796} : acc;
    };
    std::array<std::optional<Grid>, 8> table;
    for (const Grid& g : {Grid{fh, fw}, Grid{fh, cw}, Grid{ch, fw}, Grid{ch, cw}}) {
        const std::uint64_t hash = tuple_hash(g);
        std::uint64_t perturb    = hash;
        std::size_t i            = hash & 7;
        while (table[i] && *table[i] != g) {
            perturb >>= 5;
            i = (i * 5 + 1 + perturb) & 7;
        }
        table[i] = g;
    }
    std::vector<Grid> candidates;
    for (const auto& slot : table) {
        if (slot && slot->first >= 1 && slot->second >= 1 &&
            std::uint64_t(slot->first) * std::uint64_t(slot->second) <= max_tokens) {
            candidates.push_back(*slot);
        }
    }
    if (candidates.empty()) {
        candidates.push_back({std::max<std::int64_t>(1, std::int64_t(std::nearbyint(ideal_h))),
                              std::max<std::int64_t>(1, std::int64_t(std::nearbyint(ideal_w)))});
    }
    const double aspect = double(height) / double(width);
    Grid best           = candidates.front();
    double error        = std::abs(double(best.first) / double(best.second) - aspect);
    for (const Grid& g : candidates) {
        const double e = std::abs(double(g.first) / double(g.second) - aspect);
        if (e < error) {
            best  = g;
            error = e;
        }
    }
    if (best.first * cell > std::numeric_limits<int>::max() ||
        best.second * cell > std::numeric_limits<int>::max()) {
        throw ProcessorError(ProcessorErrorKind::InvalidMedia, "Muse Glimmer media resize");
    }
    return {int(best.first * cell), int(best.second * cell)};
}

std::vector<std::uint8_t> deepseek_pad(std::span<const std::uint8_t> rgb, int width, int height,
                                       int out_width, int out_height) {
    // ImageOps.contain: the size within (out_width, out_height) of the image's aspect, Python's
    // round() halves to even.
    int w = out_width, h = out_height;
    const double image_ratio = double(width) / height, box_ratio = double(out_width) / out_height;
    if (image_ratio != box_ratio) {
        if (image_ratio > box_ratio) {
            h = int(std::nearbyint(double(height) / width * out_width));
        } else {
            w = int(std::nearbyint(double(width) / height * out_height));
        }
    }
    std::vector<std::uint8_t> resized =
        std::min(w, h) == 0 ? std::vector<std::uint8_t>{}
                            : pil_bicubic_resize(rgb, width, height, w, h);
    if (w == out_width && h == out_height) { return resized; }
    std::vector<std::uint8_t> out(std::size_t(out_width) * out_height * 3, 127);
    const int x0 = w != out_width ? int(std::nearbyint((out_width - w) * 0.5)) : 0;
    const int y0 = w != out_width ? 0 : int(std::nearbyint((out_height - h) * 0.5));
    for (int y = 0; y < h; ++y) {
        std::copy_n(resized.begin() + std::ptrdiff_t(y) * w * 3, std::size_t(w) * 3,
                    out.begin() + (std::ptrdiff_t(y + y0) * out_width + x0) * 3);
    }
    return out;
}

std::uint32_t gemma_budget_at_most(std::uint64_t bound) {
    std::uint32_t out = 0;
    for (const std::uint32_t budget : kGemmaSoftTokenBudgets) {
        if (budget <= bound) { out = budget; }
    }
    if (out == 0) {
        throw std::invalid_argument("a Gemma 4 media budget is at least " +
                                    std::to_string(kGemmaSoftTokenBudgets.front()) +
                                    " soft tokens");
    }
    return out;
}

EncodedChat encode_rendered_chat(const Tokenizer& tokenizer, const RenderedChat& rendered,
                                 std::size_t maximum_tokens, MediaPads pads,
                                 SampledRuns* sampled) {
    if (!rendered.media_placeholders.empty()) {
        throw std::logic_error("rendered chat contains unexpanded media placeholders");
    }
    EncodedChat encoded;
    std::vector<std::size_t> byte_boundaries;
    byte_boundaries.reserve((rendered.rewrite_checkpoint ? 1U : 0U) +
                            rendered.rewrite_execution_boundaries.size() +
                            rendered.message_boundaries.size() + rendered.cache_boundaries.size() +
                            rendered.media_token_runs.size() * 2U);
    if (rendered.rewrite_checkpoint) {
        byte_boundaries.push_back(rendered.rewrite_checkpoint->offset);
    }
    byte_boundaries.insert(byte_boundaries.end(), rendered.rewrite_execution_boundaries.begin(),
                           rendered.rewrite_execution_boundaries.end());
    for (const std::optional<std::size_t> boundary : rendered.message_boundaries) {
        if (boundary) { byte_boundaries.push_back(*boundary); }
    }
    for (const std::optional<std::size_t> boundary : rendered.cache_boundaries) {
        if (boundary) { byte_boundaries.push_back(*boundary); }
    }
    for (const MediaTokenRunByteSpec& run : rendered.media_token_runs) {
        byte_boundaries.push_back(run.bytes.begin);
        byte_boundaries.push_back(run.bytes.end);
    }
    if (rendered.memory_query) {
        byte_boundaries.push_back(rendered.memory_query->begin);
        byte_boundaries.push_back(rendered.memory_query->end);
    }
    if (rendered.first_user_region) {
        byte_boundaries.push_back(rendered.first_user_region->begin);
        byte_boundaries.push_back(rendered.first_user_region->end);
    }
    if (rendered.tools_region) {
        byte_boundaries.push_back(rendered.tools_region->begin);
        byte_boundaries.push_back(rendered.tools_region->end);
    }
    if (rendered.action_region) {
        byte_boundaries.push_back(rendered.action_region->begin);
        byte_boundaries.push_back(rendered.action_region->end);
    }

    const auto encode = [&](SampledRuns* runs) {
        return tokenizer.encode_with_boundaries(
            rendered.text, byte_boundaries,
            EncodeOptions{.max_tokens = maximum_tokens, .sampled = runs}, rendered.literal_spans);
    };
    BoundaryEncodedText tokenized = encode(sampled);
    if (tokenized.sampled_tokens != 0 && tokenized.input_ids.size() >= maximum_tokens) {
        // The replies' own tokens can be more than the tokenizer's: never refuse a prompt for them.
        SampledRuns none;
        tokenized = encode(&none);
    }
    encoded.input_ids      = std::move(tokenized.input_ids);
    encoded.open_run       = tokenized.open_run;
    encoded.sampled_tokens = tokenized.sampled_tokens;
    if (encoded.input_ids.size() == maximum_tokens) { return encoded; }
    const auto encoded_span = [&](std::size_t begin_index, std::size_t end_index)
        -> std::optional<TokenSpan> {
        const auto& begin = tokenized.boundaries.at(begin_index);
        const auto& end   = tokenized.boundaries.at(end_index);
        if (!begin.exact_frontier || !end.exact_frontier ||
            *begin.exact_frontier >= *end.exact_frontier) {
            return std::nullopt;
        }
        return TokenSpan{*begin.exact_frontier, *end.exact_frontier - *begin.exact_frontier};
    };
    std::size_t boundary_cursor = tokenized.boundaries.size();
    if (rendered.action_region) {
        boundary_cursor -= 2;
        encoded.action_region = encoded_span(boundary_cursor, boundary_cursor + 1);
    }
    if (rendered.tools_region) {
        boundary_cursor -= 2;
        encoded.tools_region = encoded_span(boundary_cursor, boundary_cursor + 1);
    }
    if (rendered.first_user_region) {
        boundary_cursor -= 2;
        encoded.first_user_region = encoded_span(boundary_cursor, boundary_cursor + 1);
    }
    if (rendered.memory_query) {
        boundary_cursor -= 2;
        encoded.memory_query = encoded_span(boundary_cursor, boundary_cursor + 1);
    }
    std::size_t boundary_index = 0;
    const auto to_frontier     = [](std::size_t frontier, std::string_view kind) {
        if (frontier > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error(std::string(kind) + " token frontier exceeds uint32");
        }
        return static_cast<std::uint32_t>(frontier);
    };
    if (rendered.rewrite_checkpoint) {
        const TokenBoundaryResult& boundary = tokenized.boundaries.at(boundary_index++);
        if (boundary.exact_frontier && *boundary.exact_frontier > 0) {
            encoded.rewrite_checkpoint = RewriteCheckpointSpec{
                .kind     = rendered.rewrite_checkpoint->kind,
                .frontier = to_frontier(*boundary.exact_frontier, "rewrite checkpoint")};
        }
    }
    encoded.rewrite_execution_frontiers.reserve(rendered.rewrite_execution_boundaries.size());
    for (std::size_t remaining = rendered.rewrite_execution_boundaries.size(); remaining != 0;
         --remaining) {
        const TokenBoundaryResult& result = tokenized.boundaries.at(boundary_index++);
        const std::optional<std::uint32_t> frontier =
            result.exact_frontier ? std::optional<std::uint32_t>(to_frontier(
                                        *result.exact_frontier, "rewrite execution boundary"))
                                  : std::nullopt;
        if (frontier && *frontier != 0 &&
            (encoded.rewrite_execution_frontiers.empty() ||
             encoded.rewrite_execution_frontiers.back() != *frontier)) {
            encoded.rewrite_execution_frontiers.push_back(*frontier);
        }
    }
    encoded.message_boundaries.resize(rendered.message_boundaries.size());
    for (std::size_t index = 0; index < rendered.message_boundaries.size(); ++index) {
        if (rendered.message_boundaries[index]) {
            const TokenBoundaryResult& boundary = tokenized.boundaries.at(boundary_index++);
            if (boundary.exact_frontier) {
                encoded.message_boundaries[index] =
                    to_frontier(*boundary.exact_frontier, "message boundary");
            }
        }
    }
    encoded.cache_boundaries.resize(rendered.cache_boundaries.size());
    for (std::size_t index = 0; index < rendered.cache_boundaries.size(); ++index) {
        if (rendered.cache_boundaries[index]) {
            const TokenBoundaryResult& boundary = tokenized.boundaries.at(boundary_index++);
            if (boundary.exact_frontier)
                encoded.cache_boundaries[index] =
                    to_frontier(*boundary.exact_frontier, "cache boundary");
        }
    }
    encoded.media_token_runs.reserve(rendered.media_token_runs.size());
    for (const MediaTokenRunByteSpec& run : rendered.media_token_runs) {
        const TokenBoundaryResult& begin = tokenized.boundaries.at(boundary_index++);
        const TokenBoundaryResult& end   = tokenized.boundaries.at(boundary_index++);
        if (!begin.exact_frontier || !end.exact_frontier ||
            *begin.exact_frontier >= *end.exact_frontier) {
            throw std::logic_error("media token run is not an exact nonempty token span");
        }
        const std::size_t token_begin = *begin.exact_frontier;
        const std::size_t token_end   = *end.exact_frontier;
        const int expected_token =
            media_token_id(tokenizer, run.modality == Modality::Image ? pads.image : pads.video);
        if (!std::all_of(encoded.input_ids.begin() + static_cast<std::ptrdiff_t>(token_begin),
                         encoded.input_ids.begin() + static_cast<std::ptrdiff_t>(token_end),
                         [expected_token](int token) { return token == expected_token; })) {
            throw std::logic_error("media token run contains a non-media token");
        }
        encoded.media_token_runs.push_back(EncodedChat::MediaTokenRun{
            .tokens      = TokenSpan{.begin = token_begin, .count = token_end - token_begin},
            .modality    = run.modality,
            .item_index  = run.item_index,
            .frame_index = run.frame_index,
        });
    }
    if (rendered.memory_query) { boundary_index += 2; }
    if (rendered.first_user_region) { boundary_index += 2; }
    if (rendered.tools_region) { boundary_index += 2; }
    if (rendered.action_region) { boundary_index += 2; }
    if (boundary_index != tokenized.boundaries.size()) {
        throw std::logic_error("rendered token boundary result count changed during encoding");
    }
    return encoded;
}

Processor::Processor(const Tokenizer& tokenizer, const CompiledChatTemplate& chat_template,
                     ProcessorOptions options, std::shared_ptr<MediaPreprocessCache> media_cache)
    : tokenizer_(tokenizer), chat_template_(chat_template), options_(std::move(options)),
      media_cache_(std::move(media_cache)) {
    if (options_.max_encoded_media_bytes == 0 || options_.max_decoded_pixels == 0 ||
        options_.max_decoded_video_pixels == 0 || options_.max_raw_patches == 0 ||
        options_.max_vision_tokens == 0 || options_.max_patch_bytes == 0 ||
        options_.image_min_pixels == 0 ||
        options_.image_max_pixels < options_.image_min_pixels || options_.video_min_pixels == 0 ||
        options_.video_max_pixels < options_.video_min_pixels || !(options_.video_fps > 0.0) ||
        options_.video_min_frames <= 0 || options_.video_max_frames < options_.video_min_frames ||
        options_.max_video_source_frames < options_.video_max_frames ||
        !(options_.max_video_duration_seconds > 0.0)) {
        throw std::invalid_argument("processor budgets must be positive");
    }
    if (!media_cache_) { throw std::invalid_argument("processor media cache must not be null"); }
    if (options_.muse) {
        const MuseMediaOptions& m = *options_.muse;
        if (m.patch <= 0 || m.merge <= 0 || m.pool <= 0 || m.image_tokens == 0 ||
            m.frame_tokens == 0 || !(m.fps > 0.0) || m.frames < 2) {
            throw std::invalid_argument("Muse Glimmer media geometry must be positive");
        }
        for (const std::string_view token :
             {kMuseMediaPads.image, kMuseMediaPads.video, kMuseImageStart, kMuseImageEnd,
              kMuseVideoStart, kMuseVideoEnd, kMuseFrameSeparator}) {
            (void)media_token_id(tokenizer_, token);
        }
        return;
    }
    if (options_.image_grid) {
        (void)media_token_id(tokenizer_, media_pads(options_).image);
        return;
    }
    if (options_.deepseek) {
        (void)media_token_id(tokenizer_, kDeepSeekMediaPads.image);
        return;
    }
    if (options_.gemma) {
        for (const std::string_view token :
             {kGemmaMediaPads.image, kGemmaMediaPads.video, kGemmaBoi, kGemmaEoi}) {
            (void)media_token_id(tokenizer_, token);
        }
        return;
    }
    (void)media_token_id(tokenizer_, kImagePad);
    (void)media_token_id(tokenizer_, kVideoPad);
}

std::size_t count_rendered_chat(const Tokenizer& tokenizer, const RenderedChat& rendered,
                                std::size_t maximum_prompt_tokens, MediaPads pads,
                                SampledRuns* sampled) {
    constexpr std::size_t unlimited = std::numeric_limits<std::size_t>::max();
    if (sampled != nullptr && maximum_prompt_tokens < unlimited) {
        const std::size_t count =
            encode_rendered_chat(tokenizer, rendered, maximum_prompt_tokens + 1U, pads, sampled)
                .input_ids.size();
        if (count <= maximum_prompt_tokens) { return count; }
    }
    return encode_rendered_chat(tokenizer, rendered, unlimited, pads).input_ids.size();
}

std::size_t Processor::count_tokens(std::vector<ChatMessage> messages,
                                    ChatRenderOptions render_options,
                                    const PreparationControl& control,
                                    std::size_t maximum_prompt_tokens,
                                    SampledRuns* sampled) const {
    check_preparation_control(control);
    const std::vector<ChatPart*> parts = media_parts(messages);
    refuse_image_only_video(parts, options_);
    (void)validate_media_inputs(parts, options_);
    RenderedChat rendered = chat_template_.render(messages, std::move(render_options), control);
    MediaPreparationPermit request_permit =
        media_cache_->acquire_request(control, request_patch_bytes(parts, options_));
    const media::decode::Policy policy{
        .max_bytes                  = options_.max_encoded_media_bytes,
        .max_decoded_pixels         = options_.max_decoded_pixels,
        .max_decoded_video_pixels   = options_.max_decoded_video_pixels,
        .max_video_source_frames    = options_.max_video_source_frames,
        .max_video_duration_seconds = options_.max_video_duration_seconds,
        .checkpoint                 = [&control] { check_preparation_control(control); },
    };
    std::vector<VisionItem> items;
    items.reserve(parts.size());
    PreprocessStats stats;
    try {
        for (const ChatPart* part : parts) {
            check_preparation_control(control);
            const ProcessorOptions options = part_options(*part, options_);
            enforce_image_resize_policy(*part, options, policy);
            VisionItem item = options_.muse         ? inspect_muse_item(*part, options_, policy)
                              : options_.image_grid ? inspect_grid_item(*part, options_, policy)
                              : options_.deepseek ? inspect_deepseek_item(*part, options_, policy)
                              : options_.gemma  ? inspect_gemma_item(*part, options_, policy)
                              : part->kind == ChatPartKind::Image
                                  ? inspect_image_item(part->media.bytes, options, policy)
                                  : inspect_video_item(part->media.bytes, options, policy);
            PreprocessStats item_stats;
            add_budget(item_stats, item, options_);
            enforce_media_item_resource_limits(item_stats, segmented_video(item, options_));
            add_budget(stats, item, options_);
            enforce_media_resource_limits(stats, options_);
            items.push_back(std::move(item));
        }
    } catch (const media::decode::Error& error) { throw_decode_error(error); }
    rendered = expand_placeholders(std::move(rendered), items, options_);
    const std::size_t count =
        count_rendered_chat(tokenizer_, rendered, maximum_prompt_tokens,
                               media_pads(options_), sampled);
    check_preparation_control(control, "tokenization");
    return count;
}

void bound_merged_tokens(ProcessorOptions& options, std::uint64_t merged_tokens) {
    if (merged_tokens == 0) { return; }
    const auto factor_pixels =
        static_cast<std::uint64_t>(kFactor) * static_cast<std::uint64_t>(kFactor);
    if (merged_tokens > std::numeric_limits<std::uint64_t>::max() / (factor_pixels * kTemporal)) {
        return;
    }
    const std::uint64_t image_pixels = merged_tokens * factor_pixels;
    const std::uint64_t video_pixels = image_pixels * static_cast<std::uint64_t>(kTemporal);
    options.image_max_pixels         = std::min(options.image_max_pixels, image_pixels);
    options.video_max_pixels         = std::min(options.video_max_pixels, video_pixels);
    options.image_min_pixels         = std::min(options.image_min_pixels, options.image_max_pixels);
    options.video_min_pixels         = std::min(options.video_min_pixels, options.video_max_pixels);
}

ProcessedInput Processor::process(std::vector<ChatMessage> messages,
                                  ChatRenderOptions render_options,
                                  const PreparationControl& control,
                                  std::size_t maximum_prompt_tokens, SampledRuns* sampled) const {
    check_preparation_control(control);
    const std::vector<ChatPart*> parts = media_parts(messages);
    refuse_image_only_video(parts, options_);
    const std::size_t media_bytes      = validate_media_inputs(parts, options_);
    RenderedChat rendered = chat_template_.render(messages, std::move(render_options), control);
    const std::size_t encode_limit =
        maximum_prompt_tokens == std::numeric_limits<std::size_t>::max()
            ? maximum_prompt_tokens
            : maximum_prompt_tokens + 1U;
    double preliminary_tokenize_seconds = 0.0;
    if (maximum_prompt_tokens != std::numeric_limits<std::size_t>::max()) {
        const auto preliminary_started = Clock::now();
        const std::size_t preliminary_tokens =
            tokenizer_
                .encode_with_boundaries(rendered.text, {},
                                        EncodeOptions{.max_tokens = encode_limit},
                                        rendered.literal_spans)
                .input_ids.size();
        preliminary_tokenize_seconds =
            std::chrono::duration<double>(Clock::now() - preliminary_started).count();
        check_preparation_control(control, "tokenization");
        if (preliminary_tokens > maximum_prompt_tokens) {
            throw ProcessorError(ProcessorErrorKind::ContextLengthExceeded,
                                 "prepared prompt exceeds Engine max_context " +
                                     std::to_string(maximum_prompt_tokens));
        }
    }
    MediaPreparationPermit request_permit =
        media_cache_->acquire_request(control, request_patch_bytes(parts, options_));
    std::atomic<bool> stop_preparation{false};
    const PreparationControl worker_control{
        .deadline     = control.deadline,
        .cancellation = CancellationView(
            [&stop_preparation] { return stop_preparation.load(std::memory_order_relaxed); }),
    };
    const media::decode::Policy policy{
        .max_bytes                  = options_.max_encoded_media_bytes,
        .max_decoded_pixels         = options_.max_decoded_pixels,
        .max_decoded_video_pixels   = options_.max_decoded_video_pixels,
        .max_video_source_frames    = options_.max_video_source_frames,
        .max_video_duration_seconds = options_.max_video_duration_seconds,
        .checkpoint = [&worker_control] { check_preparation_control(worker_control); },
    };
    try {
        for (const ChatPart* part : parts) {
            enforce_image_resize_policy(*part, part_options(*part, options_), policy);
        }
    } catch (const media::decode::Error& error) { throw_decode_error(error); }
    ProcessedInput output;
    std::vector<VisionItem> items;
    items.reserve(parts.size());
    PreprocessStats stats;
    stats.media_items      = parts.size();
    stats.media_bytes      = media_bytes;
    stats.tokenize_seconds = preliminary_tokenize_seconds;

    std::vector<PendingMedia> pending_items;
    pending_items.reserve(parts.size());
    ConcurrentMediaBudget request_budget(options_);
    std::exception_ptr preparation_error;
    const auto media_phase_started = Clock::now();
    for (ChatPart* part : parts) {
        try {
            check_preparation_control(control);
            const auto digest = part_digest(
                *part,
                sha256(part->media.bytes, [&control] { check_preparation_control(control); }),
                options_);
            const ChatPartKind kind = part->kind;
            const MediaCacheKey key{
                .digest   = digest,
                .modality = kind == ChatPartKind::Image ? Modality::Image : Modality::Video,
            };
            PendingMedia pending = media_cache_->begin_prepare(
                key, worker_control,
                [this, part, kind, digest, options = part_options(*part, options_), &policy,
                 &request_budget, &worker_control]() {
                    Prepared built;
                    if (options.muse) {
                        built = kind == ChatPartKind::Image
                                    ? prepare_muse_image(part->media.bytes,
                                                         muse_image_budget(*part, *options.muse),
                                                         options, policy, *media_cache_,
                                                         request_budget, worker_control)
                                    : prepare_muse_video(part->media.bytes, options, policy,
                                                         *media_cache_, request_budget,
                                                         worker_control);
                    } else if (options.image_grid) {
                        built = prepare_grid_image(
                            part->media.bytes, grid_part_budget(*part, *options.image_grid),
                            options, policy, *media_cache_, request_budget, worker_control);
                    } else if (options.deepseek) {
                        built = prepare_deepseek_image(
                            part->media.bytes, deepseek_part_budget(*part, *options.deepseek),
                            options, policy, *media_cache_, request_budget, worker_control);
                    } else if (options.gemma) {
                        const std::uint32_t budget = gemma_part_budget(*part, *options.gemma);
                        built = kind == ChatPartKind::Image
                                    ? prepare_gemma_image(part->media.bytes, budget, options,
                                                          policy, *media_cache_, request_budget,
                                                          worker_control)
                                    : prepare_gemma_video(part->media.bytes, budget, options,
                                                          policy, *media_cache_, request_budget,
                                                          worker_control);
                    } else {
                        built = kind == ChatPartKind::Image
                                    ? prepare_image(part->media.bytes, options, policy,
                                                    *media_cache_, request_budget, worker_control)
                                    : prepare_video(part->media.bytes, options, policy,
                                                    *media_cache_, request_budget, worker_control);
                    }
                    built.item.content_digest = digest;
                    return PreparedMedia{std::move(built.item), std::move(built.payload)};
                });
            if (pending.disposition == MediaCacheDisposition::Hit) {
                request_budget.claim(pending.ready.item);
            }
            pending_items.push_back(std::move(pending));
        } catch (...) {
            preparation_error = std::current_exception();
            stop_preparation.store(true, std::memory_order_relaxed);
            break;
        }
    }
    MediaCacheRequestStats cache_stats;
    std::size_t patch_cursor           = 0;
    const std::size_t patch_features = prepared_patch_features(options_);
    for (PendingMedia& pending : pending_items) {
        PreparedMedia media;
        try {
            media = media_cache_->await(pending, preparation_error ? PreparationControl{} : control,
                                        cache_stats);
        } catch (...) {
            if (!preparation_error) {
                preparation_error = std::current_exception();
                stop_preparation.store(true, std::memory_order_relaxed);
            }
            MediaCacheRequestStats discarded;
            try {
                (void)media_cache_->await(pending, {}, discarded);
            } catch (...) {}
            continue;
        }
        if (preparation_error) { continue; }
        if (!media.payload || media.payload->patch_elements % patch_features != 0) {
            preparation_error = std::make_exception_ptr(
                std::logic_error("preprocessed patch buffer is not row aligned"));
            stop_preparation.store(true, std::memory_order_relaxed);
            continue;
        }
        VisionItem item  = media.item;
        item.patch_begin = patch_cursor;
        item.patch_count = media.payload->patch_elements / patch_features;
        patch_cursor += item.patch_count;
        try {
            PreprocessStats item_stats;
            add_budget(item_stats, item, options_);
            enforce_media_item_resource_limits(item_stats, segmented_video(item, options_));
            add_budget(stats, item, options_);
            enforce_media_resource_limits(stats, options_);
        } catch (...) {
            preparation_error = std::current_exception();
            stop_preparation.store(true, std::memory_order_relaxed);
            continue;
        }
        stats.patch_bytes += media.payload->patch_elements * sizeof(std::uint16_t);
        items.push_back(std::move(item));
        output.media_payloads.push_back(std::move(media.payload));
    }
    for (ChatPart* part : parts) { std::vector<std::uint8_t>().swap(part->media.bytes); }
    if (preparation_error) {
        try {
            std::rethrow_exception(preparation_error);
        } catch (const media::decode::Error& error) { throw_decode_error(error); }
    }
    if (patch_cursor != stats.raw_patches || output.media_payloads.size() != items.size()) {
        throw std::logic_error("preprocessed patch count does not match processor budget");
    }
    const double media_preprocess_seconds =
        std::chrono::duration<double>(Clock::now() - media_phase_started).count();
    request_permit.reset();

    check_preparation_control(control);
    rendered                    = expand_placeholders(std::move(rendered), items, options_);
    const auto tokenize_started = Clock::now();
    EncodedChat encoded         = encode_rendered_chat(
        tokenizer_, rendered, encode_limit, media_pads(options_), sampled);
    stats.tokenize_seconds +=
        std::chrono::duration<double>(Clock::now() - tokenize_started).count();
    check_preparation_control(control, "tokenization");
    if (encoded.input_ids.size() > maximum_prompt_tokens) {
        throw ProcessorError(ProcessorErrorKind::ContextLengthExceeded,
                             "prepared prompt exceeds Engine max_context " +
                                 std::to_string(maximum_prompt_tokens));
    }
    output.starts_in_reasoning         = rendered.starts_in_reasoning;
    output.model_opens_reasoning       = rendered.model_opens_reasoning;
    output.input_ids                   = std::move(encoded.input_ids);
    output.rewrite_checkpoint          = encoded.rewrite_checkpoint;
    output.rewrite_execution_frontiers = std::move(encoded.rewrite_execution_frontiers);
    output.memory_query                = encoded.memory_query;
    output.first_user_region           = encoded.first_user_region;
    output.tools_region                = encoded.tools_region;
    output.action_region               = encoded.action_region;
    output.message_boundaries          = std::move(encoded.message_boundaries);
    output.cache_boundaries            = std::move(encoded.cache_boundaries);
    output.open_run                    = encoded.open_run;
    output.sampled_tokens              = encoded.sampled_tokens;
    stats.prompt_tokens                = output.input_ids.size();
    enforce_media_resource_limits(stats, options_);

    stats.media_cache_hits              = cache_stats.hits;
    stats.media_cache_misses            = cache_stats.misses;
    stats.media_singleflight_waits      = cache_stats.singleflight_waits;
    stats.built_patch_bytes             = cache_stats.built_patch_bytes;
    stats.reused_patch_bytes            = cache_stats.reused_patch_bytes;
    stats.media_preprocess_seconds      = media_preprocess_seconds;
    stats.media_preprocess_work_seconds = cache_stats.build_seconds;
    output.vision_items                 = std::move(items);
    if (options_.gemma || options_.deepseek || options_.image_grid || options_.muse) {
        assign_gemma_positions(output, encoded.media_token_runs, options_);
    } else {
        assign_positions(output, encoded.media_token_runs);
    }
    check_preparation_control(control);
    output.stats = stats;
    return output;
}

} // namespace ninfer::models::qwen3_5::frontend
