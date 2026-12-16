#pragma once

// Inputs the Dexter tests share with the code that made vectors.h.

#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace dexter_pictures {

// Hard edges over a gradient, so a JPEG of it holds coefficients of every kind.
inline std::vector<std::uint8_t> picture(int width, int height) {
    std::vector<std::uint8_t> out;
    out.reserve(std::size_t(width) * height * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            std::array<int, 3> rgb = {x * 255 / (width > 1 ? width - 1 : 1),
                                      y * 255 / (height > 1 ? height - 1 : 1),
                                      (x * 7 + y * 13) % 256};
            if ((x / 5 + y / 7) % 3 == 0) { rgb = {250, 40, 10}; }
            if ((x + y) % 11 == 0) { rgb = {0, 0, 255}; }
            for (const int value : rgb) { out.push_back(std::uint8_t(value)); }
        }
    }
    return out;
}

inline std::vector<std::uint8_t> base64(std::string_view text) {
    std::vector<std::uint8_t> out;
    std::uint32_t bits = 0;
    int held           = 0;
    for (const char c : text) {
        const int value = c >= 'A' && c <= 'Z'   ? c - 'A'
                          : c >= 'a' && c <= 'z' ? c - 'a' + 26
                          : c >= '0' && c <= '9' ? c - '0' + 52
                          : c == '+'             ? 62
                          : c == '/'             ? 63
                                                 : -1;
        if (value < 0) { break; }
        bits = bits << 6 | std::uint32_t(value);
        if ((held += 6) >= 8) { out.push_back(std::uint8_t(bits >> (held -= 8))); }
    }
    return out;
}

// zlib's CRC-32 of the elements' bytes.
template <class T>
std::uint32_t crc32(const std::vector<T>& values) {
    std::uint32_t crc = ~0U;
    for (const std::byte byte : std::as_bytes(std::span(values))) {
        crc ^= std::uint32_t(byte);
        for (int bit = 0; bit < 8; ++bit) { crc = crc >> 1 ^ (crc & 1 ? 0xEDB88320U : 0U); }
    }
    return ~crc;
}

} // namespace dexter_pictures
