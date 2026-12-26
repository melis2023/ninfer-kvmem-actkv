#include "media/decode/decode.h"

#ifdef NINFER_MEDIA_NATIVE_PNG
#include "media/decode/png_decode.h"
#include "png_fixtures_generated.h"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// Neroued/ninfer#20: this 300x200 yuvj420p JPEG selected an swscale SIMD path that overwrote a
// width-tight RGB24 destination. Keep the exact public reproducer so the test does not depend on
// an encoder or external files.
constexpr std::string_view issue_20_jpeg_base64 = R"jpeg(
/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAx
NDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy
MjIyMjIyMjL/wAARCADIASwDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUF
BAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVW
V1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi
4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAEC
AxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVm
Z2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq
8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDFooor7E+RCiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAK
KKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKA
CiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiii
gAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA7TQtC0290W3uLi23yvu3NvYZwxHY+1aP/AAjGj/8APn/5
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
z/nP/IyxH+Of/pTP0rAf7rS/wx/JBRRRXmnWFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABXDeM/+QxD/
ANe6/wDoTV3NcN4z/wCQxD/17r/6E1fXcE/8jZf4ZHicQf7k/VHOUUUV+yHwoUUUUAFFFFABRRRQAUUUUAFFFFAHeeHdQsoNBto5
ry3jcbsq8oBHzHsTWr/aunf8/wDa/wDf5f8AGvLqK+HxfA+HxOIqV3Vac23surufQUeIatKlGmoLRJfceo/2rp3/AD/2v/f5f8aP
7V07/n/tf+/y/wCNeXUVz/8AEP8ADf8AP6X3I1/1lq/8+197PUf7V07/AJ/7X/v8v+NH9q6d/wA/9r/3+X/GvLqKP+If4b/n9L7k
H+stX/n2vvZ6j/aunf8AP/a/9/l/xo/tXTv+f+1/7/L/AI15dRR/xD/Df8/pfcg/1lq/8+197PUf7V07/n/tf+/y/wCNH9q6d/z/
ANr/AN/l/wAa8uoo/wCIf4b/AJ/S+5B/rLV/59r72eo/2rp3/P8A2v8A3+X/ABo/tXTv+f8Atf8Av8v+NeXUUf8AEP8ADf8AP6X3
IP8AWWr/AM+197PUf7V07/n/ALX/AL/L/jR/aunf8/8Aa/8Af5f8a8uoo/4h/hv+f0vuQf6y1f8An2vvZ6j/AGrp3/P/AGv/AH+X
/Gj+1dO/5/7X/v8AL/jXl1FH/EP8N/z+l9yD/WWr/wA+197PUf7V07/n/tf+/wAv+NH9q6d/z/2v/f5f8a8uoo/4h/hv+f0vuQf6
y1f+fa+9nqP9q6d/z/2v/f5f8aP7V07/AJ/7X/v8v+NeXUUf8Q/w3/P6X3IP9Zav/Ptfez1H+1dO/wCf+1/7/L/jR/aunf8AP/a/
9/l/xry6ij/iH+G/5/S+5B/rLV/59r72eo/2rp3/AD/2v/f5f8aP7V07/n/tf+/y/wCNeXUUf8Q/w3/P6X3IP9Zav/Ptfez1H+1d
O/5/7X/v8v8AjXGeLbiG51WJ4Jo5VEABaNgwzubjisGivUyfhOjlmJWJhUcnZqzS6nHjs6qYuj7KUUgooor6w8YKKKKACiiigAoo
ooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAK
KKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKA
CiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiii
gD//2Q==
)jpeg";

std::vector<std::uint8_t> decode_base64(std::string_view encoded) {
    std::array<int, 256> values;
    values.fill(-1);
    constexpr std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (std::size_t i = 0; i < alphabet.size(); ++i) {
        values[static_cast<unsigned char>(alphabet[i])] = static_cast<int>(i);
    }

    std::vector<std::uint8_t> out;
    out.reserve(encoded.size() * 3 / 4);
    unsigned accumulator = 0;
    int bits             = 0;
    for (const unsigned char byte : encoded) {
        if (std::isspace(byte)) { continue; }
        if (byte == '=') { break; }
        const int value = values[byte];
        if (value < 0) { throw std::runtime_error("invalid base64 fixture"); }
        accumulator = (accumulator << 6U) | static_cast<unsigned>(value);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<std::uint8_t>(accumulator >> bits));
            accumulator &= (1U << bits) - 1U;
        }
    }
    return out;
}

void expect_pixel(const ninfer::media::decode::Image& image, int x, int y,
                  std::array<int, 3> expected, int tolerance, std::string_view what = "JPEG") {
    const std::size_t offset = (static_cast<std::size_t>(y) * image.width + x) * 3;
    for (int channel = 0; channel < 3; ++channel) {
        const int actual = image.rgb[offset + static_cast<std::size_t>(channel)];
        if (actual < expected[static_cast<std::size_t>(channel)] - tolerance ||
            actual > expected[static_cast<std::size_t>(channel)] + tolerance) {
            throw std::runtime_error("decoded " + std::string(what) + " pixel mismatch at " +
                                     std::to_string(x) + "," + std::to_string(y));
        }
    }
}

void test_issue_20_unaligned_jpeg() {
    const std::vector<std::uint8_t> encoded     = decode_base64(issue_20_jpeg_base64);
    const ninfer::media::decode::ImageInfo info = ninfer::media::decode::inspect_image(encoded, {});
    const ninfer::media::decode::Image image    = ninfer::media::decode::decode_image(encoded, {});
    if (info.width != image.width || info.height != image.height || image.width != 300 ||
        image.height != 200 || image.rgb.size() != 300U * 200U * 3U) {
        throw std::runtime_error("decoded JPEG dimensions mismatch");
    }

    constexpr std::array<int, 3> blue   = {29, 120, 199};
    constexpr std::array<int, 3> yellow = {255, 200, 1};
    expect_pixel(image, 0, 0, blue, 3);
    expect_pixel(image, 299, 0, blue, 3);
    expect_pixel(image, 0, 199, blue, 3);
    expect_pixel(image, 299, 199, blue, 3);
    expect_pixel(image, 150, 100, yellow, 4);

    const ninfer::media::decode::VideoInfo video_info =
        ninfer::media::decode::inspect_video(encoded, {}, 2.0, 4, 16);
    const ninfer::media::decode::Video video =
        ninfer::media::decode::decode_video(encoded, {}, 2.0, 4, 16);
    if (video_info.width != video.width || video_info.height != video.height ||
        video_info.sampled_frames != static_cast<int>(video.frames.size()) ||
        video_info.indices != video.indices) {
        throw std::runtime_error("inspected video geometry differs from decoded video");
    }
}

// FFmpeg's swscaler reports the yuvj420p input of every such JPEG. With a handler installed the
// line reaches it whole, without FFmpeg's "[name @ address]" prefix or line break, instead of
// stderr; clearing the handler hands back the one installed.
void test_library_log_routing() {
    namespace decode = ninfer::media::decode;

    struct CapturedLine {
        decode::LibraryLogSeverity severity;
        std::string source;
        std::string message;
    };

    std::vector<CapturedLine> lines;
    const decode::LibraryLogHandler previous =
        decode::set_library_log_handler([&](const decode::LibraryLogLine& line) {
            lines.push_back({line.severity, std::string(line.source), std::string(line.message)});
        });
    if (previous) {
        throw std::runtime_error("an FFmpeg log handler was installed before the test");
    }
    try {
        (void)decode::decode_image(decode_base64(issue_20_jpeg_base64), {});
    } catch (...) {
        (void)decode::set_library_log_handler({});
        throw;
    }
    if (!decode::set_library_log_handler({})) {
        throw std::runtime_error(
            "clearing the FFmpeg log handler did not return the installed one");
    }

    bool deprecated_format = false;
    for (const CapturedLine& line : lines) {
        if (line.message.empty() || line.message.find_first_of("\r\n") != std::string::npos ||
            line.message.front() == '[') {
            throw std::runtime_error("FFmpeg log line is not one bare line: " + line.message);
        }
        deprecated_format =
            deprecated_format ||
            (line.severity == decode::LibraryLogSeverity::Warning && line.source == "swscaler" &&
             line.message == "deprecated pixel format used, make sure you did set range "
                             "correctly");
    }
    if (!deprecated_format) {
        throw std::runtime_error(
            "the swscaler deprecated-format warning did not reach the handler");
    }
}

#ifndef _WIN32

// Linux builds link the FFmpeg that cmake/NinferFFmpeg.cmake configures with exactly the formats of
// docs/serving.md#media-formats; Windows decodes through vcpkg's FFmpeg DLLs instead.
// tests/fixtures/media/generate.sh writes these colors into the fixtures.
constexpr std::array<std::array<int, 3>, 6> clip_colors = {{
    {200, 40, 40}, {40, 200, 40}, {40, 40, 200}, {200, 200, 40}, {40, 200, 200}, {200, 40, 200},
}};
constexpr std::array<std::array<int, 3>, 8> pixel_colors = {{
    {255, 0, 0}, {0, 255, 0}, {0, 0, 255}, {128, 128, 128},
    {1, 2, 3}, {250, 251, 252}, {7, 8, 9}, {200, 150, 100},
}};
constexpr std::array<std::array<int, 3>, 4> quadrant_colors = {{
    {200, 40, 40}, {40, 200, 40}, {40, 40, 200}, {200, 200, 40},
}};
// The lossy codecs and the 4:2:0 round trip move a solid color by a few values. The GIF encoder's
// palette moves one value of the fixtures by one; the other lossless formats decode exactly.
constexpr int lossy_tolerance = 12;

std::vector<std::uint8_t> read_fixture(std::string_view name) {
    const std::string path =
        std::string(NINFER_SOURCE_DIR) + "/tests/fixtures/media/" + std::string(name);
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("cannot read media fixture " + path); }
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void expect_invalid_media(const std::function<void()>& decode, std::string_view what) {
    try {
        decode();
    } catch (const ninfer::media::decode::Error& error) {
        if (error.kind() == ninfer::media::decode::ErrorKind::InvalidInput) { return; }
        throw std::runtime_error(std::string(what) + ": expected invalid input, got " +
                                 error.what());
    }
    throw std::runtime_error(std::string(what) + " decoded, but its format is not listed");
}

// Every listed container and video codec, two of them beside an audio track that no decoder
// reads, yields the six solid frames of the clip.
void test_listed_video_formats() {
    namespace decode = ninfer::media::decode;
    for (const std::string_view name : {"h264-aac.mp4", "hevc.mov", "mpeg4.mp4", "av1-opus.webm",
                                        "vp8.webm", "vp9.mkv", "animation.gif"}) {
        const std::vector<std::uint8_t> bytes = read_fixture(name);
        const decode::VideoInfo info =
            decode::inspect_video(bytes, {}, 6.0, 1, 64, decode::FrameSpacing::Floor);
        const decode::Video video =
            decode::decode_video(bytes, {}, 6.0, 1, 64, decode::FrameSpacing::Floor);
        if (video.width != 64 || video.height != 48 || video.frames.size() != clip_colors.size() ||
            info.width != video.width || info.height != video.height ||
            info.sampled_frames != static_cast<int>(video.frames.size())) {
            throw std::runtime_error(std::string(name) + ": decoded " + std::to_string(video.width) +
                                     "x" + std::to_string(video.height) + " with " +
                                     std::to_string(video.frames.size()) + " frames");
        }
        const int tolerance = name.ends_with(".gif") ? 1 : lossy_tolerance;
        for (std::size_t frame = 0; frame < video.frames.size(); ++frame) {
            for (const auto [x, y] : {std::pair{0, 0}, std::pair{32, 24}, std::pair{63, 47}}) {
                expect_pixel(video.frames[frame], x, y, clip_colors[frame], tolerance,
                             std::string(name) + " frame " + std::to_string(frame));
            }
        }
    }
}

void test_listed_image_formats() {
    namespace decode = ninfer::media::decode;
    for (const std::string_view name : {"pixels.png", "pixels.bmp", "pixels.webp", "pixels.gif"}) {
        const std::vector<std::uint8_t> bytes = read_fixture(name);
        const decode::ImageInfo info = decode::inspect_image(bytes, {});
        const decode::Image image    = decode::decode_image(bytes, {});
        if (info.width != 4 || info.height != 2 || image.width != 4 || image.height != 2) {
            throw std::runtime_error(std::string(name) + ": decoded dimensions mismatch");
        }
        const int tolerance = name.ends_with(".gif") ? 1 : 0;
        for (int y = 0; y < 2; ++y) {
            for (int x = 0; x < 4; ++x) {
                expect_pixel(image, x, y, pixel_colors[static_cast<std::size_t>(y * 4 + x)],
                             tolerance, name);
            }
        }
    }
    const decode::Image lossy = decode::decode_image(read_fixture("quadrants.webp"), {});
    if (lossy.width != 64 || lossy.height != 48) {
        throw std::runtime_error("quadrants.webp: decoded dimensions mismatch");
    }
    for (int quadrant = 0; quadrant < 4; ++quadrant) {
        expect_pixel(lossy, quadrant % 2 == 0 ? 16 : 48, quadrant < 2 ? 12 : 36,
                     quadrant_colors[static_cast<std::size_t>(quadrant)], lossy_tolerance,
                     "lossy WebP");
    }
}

// Netpbm files are a text header and raw samples, so the test writes them itself: the eight colors
// as a pixmap, their red channels as a graymap and red below 128 as the black pixels of a bitmap.
void test_listed_netpbm_formats() {
    namespace decode = ninfer::media::decode;
    using Colors     = std::array<std::array<int, 3>, 8>;
    const auto bytes = [](std::string_view header) {
        return std::vector<std::uint8_t>(header.begin(), header.end());
    };
    std::vector<std::uint8_t> ppm = bytes("P6\n4 2\n255\n");
    std::vector<std::uint8_t> pgm = bytes("P5\n4 2\n255\n");
    std::vector<std::uint8_t> pbm = bytes("P4\n4 2\n");
    Colors gray{};
    Colors mono{};
    for (std::size_t index = 0; index < pixel_colors.size(); ++index) {
        const std::array<int, 3>& color = pixel_colors[index];
        for (const int channel : color) { ppm.push_back(static_cast<std::uint8_t>(channel)); }
        pgm.push_back(static_cast<std::uint8_t>(color[0]));
        gray[index]     = {color[0], color[0], color[0]};
        const int level = color[0] < 128 ? 0 : 255;
        mono[index]     = {level, level, level};
        if (index % 4 == 0) { pbm.push_back(0); }
        if (level == 0) {
            pbm.back() = static_cast<std::uint8_t>(pbm.back() | (0x80U >> (index % 4)));
        }
    }
    struct Case {
        std::string_view name;
        const std::vector<std::uint8_t>* bytes;
        const Colors* colors;
    };
    for (const Case& netpbm : {Case{"PPM", &ppm, &pixel_colors}, Case{"PGM", &pgm, &gray},
                               Case{"PBM", &pbm, &mono}}) {
        const decode::ImageInfo info = decode::inspect_image(*netpbm.bytes, {});
        const decode::Image image    = decode::decode_image(*netpbm.bytes, {});
        if (info.width != 4 || info.height != 2 || image.width != 4 || image.height != 2) {
            throw std::runtime_error(std::string(netpbm.name) + ": decoded dimensions mismatch");
        }
        for (std::size_t index = 0; index < netpbm.colors->size(); ++index) {
            expect_pixel(image, static_cast<int>(index % 4), static_cast<int>(index / 4),
                         (*netpbm.colors)[index], 0, netpbm.name);
        }
    }
}

// A clip cut without encoding it again stores the frames from the key frame before the cut and
// hides them by its edit list: the displayed frames alone are counted and sampled.
void test_trimmed_video() {
    namespace decode                      = ninfer::media::decode;
    const std::vector<std::uint8_t> bytes = read_fixture("trimmed.mp4");
    for (const int wanted : {2, 64}) {
        const decode::VideoInfo info =
            decode::inspect_video(bytes, {}, 6.0, 1, wanted, decode::FrameSpacing::Floor);
        const decode::Video video =
            decode::decode_video(bytes, {}, 6.0, 1, wanted, decode::FrameSpacing::Floor);
        const std::size_t count = wanted == 2 ? 2 : 3;
        if (info.total_frames != 3 || video.total_frames != 3 || video.frames.size() != count ||
            video.indices != info.indices || video.indices.size() != count) {
            throw std::runtime_error("trimmed.mp4: decoded " + std::to_string(video.frames.size()) +
                                     " of " + std::to_string(video.total_frames) + " frames");
        }
        for (std::size_t frame = 0; frame < count; ++frame) {
            expect_pixel(video.frames[frame], 32, 24, clip_colors[3 + frame], lossy_tolerance,
                         "trimmed.mp4 frame " + std::to_string(frame));
        }
    }
    // Four frames are asked for at least and three are there.
    if (decode::decode_video(bytes, {}, 2.0, 4, 16).frames.size() != 3) {
        throw std::runtime_error("trimmed.mp4: a short clip must give every frame");
    }
}

// The display matrix of an MP4 track turns and mirrors its frames as an Exif orientation does.
void test_display_matrix() {
    namespace decode                = ninfer::media::decode;
    std::vector<std::uint8_t> bytes = read_fixture("quadrants.mp4");
    constexpr std::array<std::uint8_t, 4> header{'t', 'k', 'h', 'd'};
    const auto box = std::search(bytes.begin(), bytes.end(), header.begin(), header.end());
    if (bytes.end() - box < 80) { throw std::runtime_error("quadrants.mp4 has no track header"); }
    // {a, b, c, d}: a pixel at (x, y) is displayed at (x * a + y * c, x * b + y * d).
    constexpr std::array<std::array<int, 4>, 8> matrices{{{1, 0, 0, 1},
                                                          {-1, 0, 0, 1},
                                                          {-1, 0, 0, -1},
                                                          {1, 0, 0, -1},
                                                          {0, 1, 1, 0},
                                                          {0, 1, -1, 0},
                                                          {0, -1, -1, 0},
                                                          {0, -1, 1, 0}}};
    for (std::size_t orientation = 1; orientation <= matrices.size(); ++orientation) {
        const auto [a, b, c, d] = matrices[orientation - 1];
        const std::array<std::int32_t, 9> matrix{a * 65536, b * 65536, 0, c * 65536, d * 65536,
                                                 0,         0,         0, 1 << 30};
        for (std::size_t i = 0; i < matrix.size(); ++i) {
            for (std::size_t byte = 0; byte < 4; ++byte) {
                box[static_cast<std::ptrdiff_t>(44 + 4 * i + byte)] = static_cast<std::uint8_t>(
                    static_cast<std::uint32_t>(matrix[i]) >> (24 - 8 * byte));
            }
        }
        const std::string what       = "matrix of orientation " + std::to_string(orientation);
        const decode::Image image    = decode::decode_image(bytes, {});
        const decode::ImageInfo info = decode::inspect_image(bytes, {});
        const decode::Video video =
            decode::decode_video(bytes, {}, 1.0, 1, 1, decode::FrameSpacing::Floor);
        const bool swap = orientation >= 5;
        if (image.width != (swap ? 48 : 64) || image.height != (swap ? 64 : 48) ||
            info.width != image.width || info.height != image.height || video.frames.size() != 1 ||
            video.frames[0].rgb != image.rgb) {
            throw std::runtime_error(what + ": dimensions mismatch");
        }
        for (int quadrant = 0; quadrant < 4; ++quadrant) {
            const int x = quadrant % 2 == 0 ? -1 : 1;
            const int y = quadrant < 2 ? -1 : 1;
            expect_pixel(image, image.width / 2 + (x * a + y * c) * image.width / 4,
                         image.height / 2 + (x * b + y * d) * image.height / 4,
                         quadrant_colors[static_cast<std::size_t>(quadrant)], lossy_tolerance,
                         what);
        }
    }
}

// A container, a codec inside a listed container and an image format outside the list.
void test_unlisted_formats_are_refused() {
    namespace decode = ninfer::media::decode;
    for (const std::string_view name : {"mjpeg.avi", "ffv1.mkv"}) {
        const std::vector<std::uint8_t> bytes = read_fixture(name);
        expect_invalid_media([&] { (void)decode::decode_video(bytes, {}, 6.0, 1, 64); }, name);
    }
    const std::vector<std::uint8_t> tiff = read_fixture("pixels.tiff");
    expect_invalid_media([&] { (void)decode::decode_image(tiff, {}); }, "pixels.tiff");
}

// A text that names other files is no media: an FFmpeg that knows playlists would open the picture
// it names in the working directory.
void test_playlists_are_refused() {
    namespace decode                      = ninfer::media::decode;
    const std::vector<std::uint8_t> image = read_fixture("pixels.png");
    {
        std::ofstream file("playlist-picture.png", std::ios::binary);
        file.write(reinterpret_cast<const char*>(image.data()), std::streamsize(image.size()));
    }
    for (const std::string_view text :
         {"ffconcat version 1.0\nfile playlist-picture.png\n",
          "#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\nplaylist-picture.png\n#EXT-X-ENDLIST\n",
          "v=0\no=- 0 0 IN IP4 127.0.0.1\ns=x\nc=IN IP4 127.0.0.1\nt=0 0\n"
          "m=video 50000 RTP/AVP 96\na=rtpmap:96 H264/90000\n"}) {
        const std::vector<std::uint8_t> bytes(text.begin(), text.end());
        expect_invalid_media([&] { (void)decode::decode_image(bytes, {}); }, text.substr(0, 8));
        expect_invalid_media([&] { (void)decode::decode_video(bytes, {}, 6.0, 1, 64); },
                             text.substr(0, 8));
    }
    std::remove("playlist-picture.png");
}

#endif // _WIN32

#ifndef _WIN32

// A transparent picture lies over white, as a page shows it: the color that a file stores under its
// clear pixels, mostly black, is none of the picture.
void test_transparent_pictures() {
    // Black clear and half clear, one opaque color, and that color a quarter opaque; twice.
    constexpr std::string_view rgba = "iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAYAAAB/"
                                      "qH1jAAAAGElEQVR42mNkgICGExoB9QwMDI5MDGgAADtaAoTzmfwg"
                                      "AAAAAElFTkSuQmCC";
    constexpr std::string_view gray = "iVBORw0KGgoAAAANSUhEUgAAAAQAAAACCAQAAADVobXoAAAAFElEQVR42mNg"
                                      "YGBoiPkf48DEAAUAHjgCej4VXlcAAAAA"
                                      "SUVORK5CYII=";
    constexpr std::string_view webp =
        "UklGRiYAAABXRUJQVlA4TBkAAAAvA0AAEB8wKIM8UAIBQroz0gLAj1DaiP4HAA==";
    // The clear color of a palette and the opaque one, four times.
    constexpr std::string_view gif =
        "R0lGODlhBAACAIEAAAAAAMgoUAAAAAAAACH5BAEAAAAALAAAAAAEAAIAAAgIAAEEEEgwQEAAOw==";
    using Pixels = std::array<std::array<int, 3>, 4>;
    const Pixels color{{{255, 255, 255}, {127, 127, 127}, {200, 40, 80}, {241, 201, 211}}};
    const auto check = [](std::string_view encoded, const Pixels& pixels, std::string_view what) {
        const auto image = ninfer::media::decode::decode_image(decode_base64(encoded), {});
        if (image.width != 4 || image.height != 2) {
            throw std::runtime_error(std::string(what) + ": dimensions mismatch");
        }
        for (int y = 0; y < 2; ++y) {
            for (int x = 0; x < 4; ++x) { expect_pixel(image, x, y, pixels[x], 0, what); }
        }
    };
    check(rgba, color, "transparent PNG");
    check(webp, color, "transparent WebP");
    check(gray, {{{255, 255, 255}, {127, 127, 127}, {92, 92, 92}, {214, 214, 214}}},
          "transparent gray PNG");
    check(gif, {{{255, 255, 255}, {200, 40, 80}, {255, 255, 255}, {200, 40, 80}}},
          "transparent GIF");
}

#endif

#if !defined(_WIN32) || defined(NINFER_MEDIA_NATIVE_PNG)
// A TIFF block of one orientation entry, in either byte order.
std::vector<std::uint8_t> exif_tiff(std::uint8_t orientation, bool little) {
    if (little) {
        return {'I', 'I', 42, 0, 8, 0,           0, 0, 1, 0, 0x12, 0x01, 3,
                0,   1,   0,  0, 0, orientation, 0, 0, 0, 0, 0,    0,    0};
    }
    return {'M', 'M', 0, 42, 0, 0, 0,           8, 0, 1, 0x01, 0x12, 0,
            3,   0,   0, 0,  1, 0, orientation, 0, 0, 0, 0,    0,    0};
}

void append_text(std::vector<std::uint8_t>& bytes, std::string_view text) {
    bytes.insert(bytes.end(), text.begin(), text.end());
}

// `png` with an eXIf chunk before its first image data chunk, or before IEND.
std::vector<std::uint8_t> png_with_exif(std::span<const std::uint8_t> png,
                                        const std::vector<std::uint8_t>& tiff,
                                        std::string_view before) {
    const auto big = [](std::vector<std::uint8_t>& out, std::uint32_t value) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            out.push_back(static_cast<std::uint8_t>(value >> shift));
        }
    };
    std::vector<std::uint8_t> chunk;
    append_text(chunk, "eXIf");
    chunk.insert(chunk.end(), tiff.begin(), tiff.end());
    std::uint32_t crc = 0xffffffffU;
    for (const std::uint8_t byte : chunk) {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit) { crc = crc >> 1U ^ (0xedb88320U & (0U - (crc & 1U))); }
    }
    std::vector<std::uint8_t> out(png.begin(), png.begin() + 8);
    for (std::size_t at = 8; at + 12 <= png.size();) {
        const std::size_t length = std::size_t{png[at]} << 24U | std::size_t{png[at + 1]} << 16U |
                                   std::size_t{png[at + 2]} << 8U | std::size_t{png[at + 3]};
        if (std::string_view(reinterpret_cast<const char*>(png.data()) + at + 4, 4) == before) {
            big(out, static_cast<std::uint32_t>(tiff.size()));
            out.insert(out.end(), chunk.begin(), chunk.end());
            big(out, ~crc);
            before = {};
        }
        out.insert(out.end(), png.begin() + static_cast<std::ptrdiff_t>(at),
                   png.begin() + static_cast<std::ptrdiff_t>(at + 12 + length));
        at += 12 + length;
    }
    return out;
}

// A lossless WebP file in the extended form with an EXIF chunk.
std::vector<std::uint8_t> webp_with_exif(std::span<const std::uint8_t> webp,
                                         const std::vector<std::uint8_t>& payload) {
    std::vector<std::uint8_t> out(webp.begin(), webp.begin() + 12);
    append_text(out, "VP8X");
    // Flags (Exif metadata), then the canvas 4x2, each side less one.
    out.insert(out.end(), {10, 0, 0, 0, 8, 0, 0, 0, 3, 0, 0, 1, 0, 0});
    out.insert(out.end(), webp.begin() + 12, webp.end());
    append_text(out, "EXIF");
    const auto size = static_cast<std::uint8_t>(payload.size());
    out.insert(out.end(), {size, 0, 0, 0});
    out.insert(out.end(), payload.begin(), payload.end());
    const std::size_t riff = out.size() - 8;
    for (int byte = 0; byte < 4; ++byte) {
        out[static_cast<std::size_t>(4 + byte)] = static_cast<std::uint8_t>(riff >> (8 * byte));
    }
    return out;
}

// PNG's eXIf and WebP's EXIF orientation turn the 4x2 fixture as a JPEG's does.
void test_exif_orientation(std::span<const std::uint8_t> png) {
    namespace decode    = ninfer::media::decode;
    decode::Image plain = decode::decode_image(png, {});
    const auto expect   = [&](const std::vector<std::uint8_t>& bytes, int orientation,
                            std::string_view what) {
        const bool swap              = orientation >= 5;
        const int width              = swap ? 2 : 4;
        const int height             = swap ? 4 : 2;
        const decode::ImageInfo info = decode::inspect_image(bytes, {});
        const decode::Image image    = decode::decode_image(bytes, {});
        if (info.width != width || info.height != height || image.width != width ||
            image.height != height) {
            throw std::runtime_error(std::string(what) + ": oriented dimensions mismatch");
        }
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int sx = swap ? y : x;
                int sy = swap ? x : y;
                if (orientation == 2 || orientation == 3 || orientation == 7 || orientation == 8) {
                    sx = 3 - sx;
                }
                if (orientation == 3 || orientation == 4 || orientation == 6 || orientation == 7) {
                    sy = 1 - sy;
                }
                const auto* const from = &plain.rgb[static_cast<std::size_t>((sy * 4 + sx) * 3)];
                expect_pixel(image, x, y, {from[0], from[1], from[2]}, 0, what);
            }
        }
    };
    for (std::uint8_t orientation = 1; orientation <= 8; ++orientation) {
        expect(png_with_exif(png, exif_tiff(orientation, true), "IDAT"), orientation, "PNG eXIf");
        expect(png_with_exif(png, exif_tiff(orientation, false), "IEND"), orientation,
               "PNG eXIf after the image data");
    }
    expect(png_with_exif(png, exif_tiff(9, true), "IDAT"), 1, "PNG eXIf out of range");
#    ifdef NINFER_MEDIA_NATIVE_PNG
    expect(png_with_exif(png, {'I', 'I', 42, 0}, "IDAT"), 1, "truncated PNG eXIf");
#    endif
#    ifndef _WIN32
    const std::vector<std::uint8_t> webp = read_fixture("pixels.webp");
    plain                                = decode::decode_image(webp, {});
    for (std::uint8_t orientation = 1; orientation <= 8; ++orientation) {
        const std::vector<std::uint8_t> tiff = exif_tiff(orientation, false);
        expect(webp_with_exif(webp, tiff), orientation, "WebP EXIF");
        std::vector<std::uint8_t> prefixed{'E', 'x', 'i', 'f', 0, 0};
        prefixed.insert(prefixed.end(), tiff.begin(), tiff.end());
        expect(webp_with_exif(webp, prefixed), orientation, "WebP EXIF with a JPEG's header");
    }
#    endif
}
#endif

#ifdef NINFER_MEDIA_NATIVE_PNG

// span over a generated C array fixture.
std::span<const std::uint8_t> sp(const std::uint8_t* arr, std::size_t n) {
    return std::span<const std::uint8_t>(arr, n);
}

// Exact RGB check (tolerance 0) against a decoded image.
void expect_exact(const ninfer::media::decode::Image& image, int x, int y,
                  std::array<int, 3> expected) {
    expect_pixel(image, x, y, expected, 0);
}

void expect_throws_invalid(std::function<void()> fn, const char* what) {
    try {
        fn();
        throw std::runtime_error(std::string("expected invalid_argument, got success: ") + what);
    } catch (const std::invalid_argument&) {
        // expected
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("expected invalid_argument, got: ") + e.what());
    }
}

void test_png_decoders() {
    using namespace ninfer::media::decode;

    // 8-bit RGB, 4x2.
    {
        auto s = sp(png_rgb8, std::size(png_rgb8));
        const ImageInfo info = inspect_image(s, {});
        if (info.width != 4 || info.height != 2) { throw std::runtime_error("png rgb8 dims"); }
        const Image image = decode_image(s, {});
        expect_exact(image, 0, 0, {255, 0, 0});
        expect_exact(image, 1, 0, {0, 255, 0});
        expect_exact(image, 2, 0, {0, 0, 255});
        expect_exact(image, 3, 0, {128, 128, 128});
        expect_exact(image, 0, 1, {1, 2, 3});
        expect_exact(image, 2, 1, {7, 8, 9});
        expect_exact(image, 3, 1, {200, 150, 100});
    }

    // 8-bit gray, 3x2 (triples share the value).
    {
        auto s = sp(png_gray8, std::size(png_gray8));
        const Image image = decode_image(s, {});
        expect_exact(image, 0, 0, {0, 0, 0});
        expect_exact(image, 1, 0, {120, 120, 120});
        expect_exact(image, 2, 0, {255, 255, 255});
        expect_exact(image, 1, 1, {64, 64, 64});
    }

    // 8-bit palette, 3x1 (indices 0,2,1 into PLTE).
    {
        auto s = sp(png_palette, std::size(png_palette));
        const Image image = decode_image(s, {});
        expect_exact(image, 0, 0, {10, 20, 30});
        expect_exact(image, 1, 0, {70, 80, 90});
        expect_exact(image, 2, 0, {40, 50, 60});
    }

    // 16-bit gray, 2x1 (0 and 65535 -> 0 and 255).
    {
        auto s = sp(png_gray16, std::size(png_gray16));
        const Image image = decode_image(s, {});
        expect_exact(image, 0, 0, {0, 0, 0});
        expect_exact(image, 1, 0, {255, 255, 255});
    }

    // 1-bit gray, 2x2 (1,1 / 0,0 -> 255,255 / 0,0).
    {
        auto s = sp(png_gray1, std::size(png_gray1));
        const Image image = decode_image(s, {});
        expect_exact(image, 0, 0, {255, 255, 255});
        expect_exact(image, 1, 0, {255, 255, 255});
        expect_exact(image, 0, 1, {0, 0, 0});
        expect_exact(image, 1, 1, {0, 0, 0});
    }

    // 8-bit RGB, 4x4, one of each filter (1,2,3,4) per row.
    {
        auto s = sp(png_filters, std::size(png_filters));
        const Image image = decode_image(s, {});
        const std::array<std::array<int, 3>, 16> rows = {{
            {10, 20, 30}, {40, 50, 60}, {70, 80, 90}, {1, 2, 3},
            {100, 110, 120}, {130, 140, 150}, {160, 170, 180}, {200, 210, 220},
            {200, 210, 220}, {230, 240, 250}, {0, 1, 2}, {100, 101, 102},
            {5, 6, 7}, {8, 9, 10}, {11, 12, 13}, {14, 15, 16},
        }};
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) { expect_exact(image, x, y, rows[y * 4 + x]); }
        }
    }

    // 8-bit RGBA, 2x1. Pixel 0 alpha 128 composited over white; pixel 1 opaque.
    {
        auto s = sp(png_rgba8, std::size(png_rgba8));
        const Image image = decode_image(s, {});
        expect_exact(image, 0, 0, {255, 127, 127});
        expect_exact(image, 1, 0, {0, 255, 0});
    }

    // palette + tRNS, 3x1. Middle entry alpha 128 composited over white.
    {
        auto s = sp(png_palette_trns, std::size(png_palette_trns));
        const Image image = decode_image(s, {});
        expect_exact(image, 0, 0, {10, 20, 30});
        expect_exact(image, 1, 0, {147, 152, 157});
        expect_exact(image, 2, 0, {70, 80, 90});
    }

    // Pixel budget is enforced before decode (throws Error, a runtime_error).
    {
        auto s = sp(png_rgb8, std::size(png_rgb8));
        Policy small;
        small.max_decoded_pixels = 7; // < 4*2
        try {
            inspect_image(s, small);
            throw std::runtime_error("expected budget error for png rgb8, got success");
        } catch (const Error&) {
            // expected
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("expected budget error, got: ") + e.what());
        }
    }

    // Non-PNG bytes are rejected by the PNG path (and routed to FFmpeg normally).
    {
        std::vector<std::uint8_t> jpeg{0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10};
        expect_throws_invalid([&] { decode_png(jpeg, 64); }, "non-png png_decode");
        if (is_png(jpeg)) { throw std::runtime_error("is_png misdetected jpeg"); }
    }

    // Truncated PNG (cut into IDAT) is rejected.
    {
        const std::size_t keep = 30; // < full; cuts the IDAT stream short
        if (keep >= std::size(png_rgb8)) {
            throw std::runtime_error("png truncation fixture unexpectedly too short");
        }
        const auto it = std::span<const std::uint8_t>(png_rgb8, std::size(png_rgb8)).first(keep);
        expect_throws_invalid([&] { decode_png(it, 64); }, "truncated png");
    }

    // Filtered low-bit-depth scanlines decode correctly (byte-aligned predictors).
    // 4-bit gray, 2x1, samples [1, 15] (Sub-filtered): 1 -> 17, 15 -> 255 in 8-bit.
    {
        auto s = sp(png_lowbit_filtered, std::size(png_lowbit_filtered));
        const Image image = decode_png(s, 64);
        expect_exact(image, 0, 0, {17, 17, 17});
        expect_exact(image, 1, 0, {255, 255, 255});
    }

    // Overlong IDAT (stream decompresses past the image size) is rejected.
    {
        auto s = sp(png_overlong, std::size(png_overlong));
        expect_throws_invalid([&] { decode_png(s, 64); }, "overlong idat png");
    }
}

// Row-width guard regression: a crafted image whose pixel count is within budget
// but whose per-row bit width overflows the 32-bit `row_bytes` arithmetic must be
// rejected with a BudgetExceeded Error, not a wrapped-negative allocation. A
// 33,554,432 x 2 RGBA-16 image has pixels = 67,108,864 (within a generous pixel
// budget) but row_bits = 2^31, which would wrap `row_bytes` negative before the
// 64-bit guard. CRCs are not validated by parse_chunks and the guard fires before
// inflate, so the IDAT payload is irrelevant.
void test_png_row_width_guard() {
    using namespace ninfer::media::decode;
    std::vector<std::uint8_t> png = {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, // signature
        0x00, 0x00, 0x00, 0x0d, // IHDR length = 13
        0x49, 0x48, 0x44, 0x52, // "IHDR"
        0x02, 0x00, 0x00, 0x00, // width  = 33,554,432 (2^25)
        0x00, 0x00, 0x00, 0x02, // height = 2
        0x10, // bit depth = 16
        0x06, // color type = 6 (RGBA)
        0x00, 0x00, 0x00, // compression, filter, interlace
        0x00, 0x00, 0x00, 0x00, // IHDR CRC (not validated)
        0x00, 0x00, 0x00, 0x00, // IDAT length = 0
        0x49, 0x44, 0x41, 0x54, // "IDAT"
        0x00, 0x00, 0x00, 0x00, // IDAT CRC (not validated)
        0x00, 0x00, 0x00, 0x00, // IEND length = 0
        0x49, 0x45, 0x4e, 0x44, // "IEND"
        0x00, 0x00, 0x00, 0x00, // IEND CRC (not validated)
    };
    const std::uint64_t generous_pixel_budget = 128ULL * 1024ULL * 1024ULL;
    try {
        decode_png(png, generous_pixel_budget);
        throw std::runtime_error("expected BudgetExceeded for oversized png row, got success");
    } catch (const Error& e) {
        if (e.kind() != ErrorKind::BudgetExceeded) {
            throw std::runtime_error(std::string("expected BudgetExceeded, got: ") + e.what());
        }
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("expected BudgetExceeded Error, got: ") + e.what());
    }
}

#endif // NINFER_MEDIA_NATIVE_PNG

} // namespace

int main() {
    try {
        test_issue_20_unaligned_jpeg();
        test_library_log_routing();
#ifndef _WIN32
        test_listed_video_formats();
        test_trimmed_video();
        test_display_matrix();
        test_listed_image_formats();
        test_listed_netpbm_formats();
        test_transparent_pictures();
        test_exif_orientation(read_fixture("pixels.png"));
        test_unlisted_formats_are_refused();
        test_playlists_are_refused();
#endif
#ifdef NINFER_MEDIA_NATIVE_PNG
        test_png_decoders();
        test_png_row_width_guard();
        test_exif_orientation({png_rgb8, std::size(png_rgb8)});
#endif
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
