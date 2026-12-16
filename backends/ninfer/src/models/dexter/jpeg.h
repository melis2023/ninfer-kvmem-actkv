#pragma once

// The sequential half of a baseline JPEG decode: markers and Huffman codes, on the host. What
// remains (the inverse transform, the chroma upsampling, the colours) is the same arithmetic on
// every block or pixel and runs on the device (models/dexter/pixels.h).

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::dexter {

class JpegError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct JpegComponent {
    int h = 1, v = 1;               // sampling factors
    int width = 0, height = 0;      // real samples
    int blocks_w = 0, blocks_h = 0; // blocks stored, whole MCUs
    std::uint32_t first_block = 0;
    std::array<std::uint16_t, 64> quant{}; // row-major
};

struct JpegHeader {
    int width = 0, height = 0;
    int components = 0;     // 1 (gray) or 3
    bool rgb       = false; // three components stored as R, G, B
    int h_max = 1, v_max = 1;
    std::uint32_t blocks = 0;
    std::array<JpegComponent, 3> component{};
    std::size_t scan_begin = 0; // offset of the first scan's marker segment
};

// A coefficient that is not zero: its value in the high half, its row-major place in the low.
using JpegCoefficient = std::uint32_t;

// The bits of a block entry that count the block's coefficients; the rest is the index of its
// first.
inline constexpr int kJpegCountBits = 7;

// Reads the headers; the size comes from the frame header. Throws JpegError for anything but a
// baseline 8-bit JPEG of one or three components.
[[nodiscard]] JpegHeader read_jpeg_header(std::span<const std::uint8_t> bytes);

// Decodes every scan: `blocks[i]` (header.blocks entries) holds block i's first coefficient index
// shifted by kJpegCountBits, plus its count. Returns the number of coefficients written;
// `coefficients` holds header.blocks * 64.
std::uint32_t decode_jpeg_coefficients(std::span<const std::uint8_t> bytes,
                                       const JpegHeader& header, std::span<std::uint32_t> blocks,
                                       std::span<JpegCoefficient> coefficients);

} // namespace ninfer::models::dexter
