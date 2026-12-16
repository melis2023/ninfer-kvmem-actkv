#include "models/dexter/jpeg.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>

namespace ninfer::models::dexter {
namespace {

constexpr std::array<std::uint8_t, 64> kNaturalOrder = {
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,  12, 19, 26, 33, 40, 48,
    41, 34, 27, 20, 13, 6,  7,  14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23,
    30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

constexpr int kLookBits = 11;

// A decoded code: value << 16 | places to advance << 8 | kWrites | bits. An end of block advances
// past every place, so one test ends a block however it ends.
using Code                 = std::uint32_t;
constexpr Code kWrites     = 1 << 7;
constexpr int kEndOfBlock  = 128;
constexpr int kPlaces      = 64 + kEndOfBlock;
constexpr auto kPlaceAfter = [] { // by the place after a coefficient
    std::array<std::uint8_t, kPlaces> out{};
    for (int i = 0; i < 64; ++i) { out[i + 1] = kNaturalOrder[i]; }
    return out;
}();

Code make_code(int value, int advance, bool writes, int bits) {
    return Code(value) << 16 | Code(advance) << 8 | (writes ? kWrites : 0) | Code(bits);
}

struct HuffmanTable {
    bool present = false;
    std::array<std::int32_t, 18> max_code{}; // left-aligned to 16 bits; 17 ends the search
    std::array<std::int32_t, 17> offset{};
    std::array<std::uint8_t, 256> symbols{};
    // By the next kLookBits bits, when they hold a code with its extra bits; otherwise 0.
    std::array<Code, 1 << kLookBits> look{};
};

int extend(int bits, int size) { return bits < (1 << (size - 1)) ? bits - (1 << size) + 1 : bits; }

// What a symbol of `length` bits means; `extra(size)` returns the size bits after it.
template <class Extra>
Code interpret(int symbol, int length, bool ac, Extra&& extra) {
    const int run = ac ? symbol >> 4 : 0, size = ac ? symbol & 15 : symbol;
    if (size) { return make_code(extend(extra(size), size), run + 1, true, length + size); }
    if (!ac) { return make_code(0, 0, false, length); }
    return make_code(0, run == 15 ? 16 : kEndOfBlock, false, length);
}

void build(HuffmanTable& table, std::span<const std::uint8_t, 16> counts,
           std::span<const std::uint8_t> symbols, bool ac) {
    table = {};
    std::copy(symbols.begin(), symbols.end(), table.symbols.begin());
    int code = 0, index = 0;
    for (int length = 1; length <= 16; ++length) {
        table.offset[length] = index - code;
        for (int i = 0; i < counts[length - 1]; ++i, ++code, ++index) {
            if (code >= (1 << length)) {
                throw JpegError("a JPEG Huffman table is not a prefix code");
            }
            const int symbol = symbols[index];
            const int free   = kLookBits - length - (ac ? symbol & 15 : symbol);
            if (free < 0) { continue; }
            const int first = code << (kLookBits - length), span = 1 << (kLookBits - length);
            for (int k = first; k < first + span; ++k) {
                table.look[k] = interpret(
                    symbol, length, ac, [&](int size) { return (k >> free) & ((1 << size) - 1); });
            }
        }
        table.max_code[length] = code << (16 - length);
        code <<= 1;
    }
    table.max_code[17] = 1 << 30;
    table.present      = true;
}

// A scan's entropy-coded bytes without the zeros stuffed after each 0xFF, one segment at a time:
// a restart marker ends a segment.
class ScanBytes {
public:
    ScanBytes(const std::uint8_t* at, const std::uint8_t* end)
        : at_(at), end_(end),
          bytes_(std::make_unique_for_overwrite<std::uint8_t[]>(std::size_t(end - at) + kZeros)) {}

    static constexpr std::size_t kZeros = 8; // after a segment's last byte

    [[nodiscard]] std::span<const std::uint8_t> next_segment() {
        if (finished_) { throw JpegError("a JPEG restart marker is missing"); }
        std::uint8_t* out = bytes_.get();
        const auto copy   = [&](const std::uint8_t* to) {
            std::memcpy(out, at_, std::size_t(to - at_));
            out += to - at_;
        };
        for (;;) {
            const auto* mark =
                static_cast<const std::uint8_t*>(std::memchr(at_, 0xFF, std::size_t(end_ - at_)));
            if (!mark || mark + 1 == end_) {
                copy(mark ? mark : end_);
                at_       = end_;
                finished_ = true;
                break;
            }
            if (mark[1] == 0) {
                copy(mark + 1);
                at_ = mark + 2;
                continue;
            }
            copy(mark);
            at_ = mark;
            if (mark[1] == 0xFF) {
                ++at_; // a fill byte
                continue;
            }
            if (mark[1] >= 0xD0 && mark[1] <= 0xD7) {
                at_ += 2;
            } else {
                finished_ = true;
            }
            break;
        }
        std::memset(out, 0, kZeros);
        return {bytes_.get(), out};
    }

    // The marker after the scan, or the end of the data.
    [[nodiscard]] const std::uint8_t* marker() {
        while (!finished_) { (void)next_segment(); }
        return at_;
    }

private:
    const std::uint8_t* at_;
    const std::uint8_t* end_;
    std::unique_ptr<std::uint8_t[]> bytes_;
    bool finished_ = false;
};

// Reads a segment's bits, then zeros.
class BitReader {
public:
    explicit BitReader(std::span<const std::uint8_t> bytes)
        : at_(bytes.data()), end_(bytes.data() + bytes.size()) {
        fill();
    }

    // At least 56 bits afterwards.
    void fill() {
        std::uint64_t next = 0;
        for (int i = 0; i < 8; ++i) { next = next << 8 | at_[i]; }
        bits_ |= next >> count_;
        at_ += (63 - count_) >> 3;
        count_ |= 56;
        if (at_ > end_) [[unlikely]] {
            past_ += at_ - end_;
            at_ = end_;
        }
    }

    [[nodiscard]] int peek(int n) const { return static_cast<int>(bits_ >> (64 - n)); }

    void skip(int n) {
        bits_ <<= n;
        count_ -= n;
    }

    // Whether the decoded codes used bits past the data.
    [[nodiscard]] bool overrun() const { return past_ * 8 > count_; }

private:
    const std::uint8_t* at_;
    const std::uint8_t* end_;
    std::uint64_t bits_  = 0;
    std::ptrdiff_t past_ = 0;
    int count_           = 0;
};

// A code that the table of kLookBits does not hold.
[[gnu::noinline]] Code long_code(const BitReader& bits, const HuffmanTable& table, bool ac) {
    const int next = bits.peek(16);
    int length     = 1;
    while (next >= table.max_code[length]) { ++length; }
    if (length > 16) { throw JpegError("a JPEG Huffman code is invalid"); }
    const int symbol = table.symbols[((next >> (16 - length)) + table.offset[length]) & 255];
    if ((ac ? symbol & 15 : symbol) > (ac ? 10 : 11)) {
        throw JpegError("a JPEG coefficient is invalid");
    }
    return interpret(symbol, length, ac,
                     [&](int size) { return bits.peek(length + size) & ((1 << size) - 1); });
}

Code next_code(BitReader& bits, const HuffmanTable& table, bool ac) {
    Code code = table.look[bits.peek(kLookBits)];
    if (!code) [[unlikely]] { code = long_code(bits, table, ac); }
    bits.skip(code & (kWrites - 1));
    return code;
}

// Walks the marker segments from `at`: `visit(marker, payload)` returns false to stop.
template <class Visit>
std::size_t walk(std::span<const std::uint8_t> bytes, std::size_t at, Visit&& visit) {
    for (;;) {
        while (at < bytes.size() && bytes[at] != 0xFF) { ++at; }
        while (at + 1 < bytes.size() && bytes[at + 1] == 0xFF) { ++at; }
        if (at + 1 >= bytes.size()) { throw JpegError("a JPEG ends inside its headers"); }
        const int marker        = bytes[at + 1];
        const std::size_t start = at;
        if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7) || marker == 0) {
            at += 2;
            continue;
        }
        if (marker == 0xD9) {
            visit(marker, std::span<const std::uint8_t>{});
            return start;
        }
        if (at + 4 > bytes.size()) { throw JpegError("a JPEG ends inside its headers"); }
        const std::size_t length = std::size_t(bytes[at + 2]) << 8 | bytes[at + 3];
        if (length < 2 || at + 2 + length > bytes.size()) {
            throw JpegError("a JPEG marker segment is truncated");
        }
        if (!visit(marker, bytes.subspan(at + 4, length - 2))) { return start; }
        at += 2 + length;
    }
}

struct Tables {
    std::array<HuffmanTable, 4> dc, ac;
    int restart_interval = 0;
};

void read_huffman(Tables& tables, std::span<const std::uint8_t> data) {
    while (!data.empty()) {
        if (data.size() < 17) { throw JpegError("a JPEG Huffman table is truncated"); }
        const int kind = data[0] >> 4, id = data[0] & 15;
        int total = 0;
        for (int i = 1; i <= 16; ++i) { total += data[i]; }
        if (kind > 1 || id > 3 || total > 256 || data.size() < std::size_t(17 + total)) {
            throw JpegError("a JPEG Huffman table is invalid");
        }
        build(kind ? tables.ac[id] : tables.dc[id], data.subspan(1).first<16>(),
              data.subspan(17, total), kind == 1);
        data = data.subspan(17 + total);
    }
}

int div_up(int value, int by) { return (value + by - 1) / by; }

} // namespace

JpegHeader read_jpeg_header(std::span<const std::uint8_t> bytes) {
    if (bytes.size() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8) {
        throw JpegError("a frame is no JPEG");
    }
    JpegHeader out;
    std::array<std::array<std::uint16_t, 64>, 4> quant{};
    std::array<bool, 4> has_quant{};
    std::array<int, 3> quant_id{}, ids{};
    bool jfif = false, frame = false;
    int adobe      = -1;
    out.scan_begin = walk(bytes, 2, [&](int marker, std::span<const std::uint8_t> data) {
        if (marker == 0xDA) { return false; }
        if (marker == 0xD9) { throw JpegError("a JPEG has no scan"); }
        if (marker == 0xE0 && data.size() >= 5 && std::memcmp(data.data(), "JFIF", 5) == 0) {
            jfif = true;
        } else if (marker == 0xEE && data.size() >= 12 &&
                   std::memcmp(data.data(), "Adobe", 5) == 0) {
            adobe = data[11];
        } else if (marker == 0xDB) {
            while (!data.empty()) {
                const int wide = data[0] >> 4, id = data[0] & 15;
                const std::size_t size = wide ? 128 : 64;
                if (wide > 1 || id > 3 || data.size() < 1 + size) {
                    throw JpegError("a JPEG quantization table is invalid");
                }
                for (int i = 0; i < 64; ++i) {
                    quant[id][kNaturalOrder[i]] = static_cast<std::uint16_t>(
                        wide ? data[1 + 2 * i] << 8 | data[2 + 2 * i] : data[1 + i]);
                }
                has_quant[id] = true;
                data          = data.subspan(1 + size);
            }
        } else if (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 &&
                   marker != 0xCC) {
            if (marker > 0xC1) {
                throw JpegError("a frame is not a baseline JPEG (progressive, lossless and "
                                "arithmetic-coded JPEGs are not supported)");
            }
            if (frame || data.size() < 6 || data[0] != 8) {
                throw JpegError("a JPEG frame header is invalid");
            }
            out.height     = data[1] << 8 | data[2];
            out.width      = data[3] << 8 | data[4];
            out.components = data[5];
            if (!out.width || !out.height) { throw JpegError("a JPEG has no size"); }
            if ((out.components != 1 && out.components != 3) ||
                data.size() < std::size_t(6 + 3 * out.components)) {
                throw JpegError("a JPEG must have one or three components");
            }
            for (int i = 0; i < out.components; ++i) {
                auto& component = out.component[i];
                ids[i]          = data[6 + 3 * i];
                component.h     = data[7 + 3 * i] >> 4;
                component.v     = data[7 + 3 * i] & 15;
                quant_id[i]     = data[8 + 3 * i];
                if (component.h < 1 || component.h > 4 || component.v < 1 || component.v > 4 ||
                    quant_id[i] > 3) {
                    throw JpegError("a JPEG component is invalid");
                }
                out.h_max = std::max(out.h_max, component.h);
                out.v_max = std::max(out.v_max, component.v);
            }
            frame = true;
        }
        return true;
    });
    if (!frame) { throw JpegError("a JPEG has no frame header"); }
    // libjpeg's reading of the colour space.
    if (out.components == 3 && !jfif) {
        out.rgb = adobe >= 0 ? adobe == 0 : (ids[0] == 'R' && ids[1] == 'G' && ids[2] == 'B');
    }
    if (out.components == 1) {
        // A single component's sampling factors mean nothing: its scan is block by block.
        out.component[0].h = out.component[0].v = out.h_max = out.v_max = 1;
    }
    const int mcus_w = div_up(out.width, 8 * out.h_max), mcus_h = div_up(out.height, 8 * out.v_max);
    std::uint64_t blocks = 0;
    for (int i = 0; i < out.components; ++i) {
        auto& component = out.component[i];
        if (!has_quant[quant_id[i]]) { throw JpegError("a JPEG quantization table is missing"); }
        component.quant       = quant[quant_id[i]];
        component.width       = div_up(out.width * component.h, out.h_max);
        component.height      = div_up(out.height * component.v, out.v_max);
        component.blocks_w    = mcus_w * component.h;
        component.blocks_h    = mcus_h * component.v;
        component.first_block = static_cast<std::uint32_t>(blocks);
        blocks += std::uint64_t(component.blocks_w) * component.blocks_h;
    }
    if (blocks * 64 > (std::uint64_t{1} << (32 - kJpegCountBits))) {
        throw JpegError("a frame of " + std::to_string(out.width) + "x" +
                        std::to_string(out.height) + " pixels is too large");
    }
    out.blocks = static_cast<std::uint32_t>(blocks);
    return out;
}

std::uint32_t decode_jpeg_coefficients(std::span<const std::uint8_t> bytes,
                                       const JpegHeader& header, std::span<std::uint32_t> blocks,
                                       std::span<JpegCoefficient> coefficients) {
    if (blocks.size() < header.blocks || coefficients.size() < std::size_t(header.blocks) * 64) {
        throw std::invalid_argument("JPEG coefficient buffers are too small");
    }
    std::fill_n(blocks.begin(), header.blocks, 0u);
    Tables tables;
    std::array<int, 3> ids{};
    std::array<bool, 3> seen{};
    JpegCoefficient* out = coefficients.data();

    // Returns the place after the block's last coefficient. A block's two longest codes fit the
    // 56 bits of one fill.
    const auto decode_block = [](BitReader& bits, const HuffmanTable& dc, const HuffmanTable& ac,
                                 int& previous, JpegCoefficient* out) {
        bits.fill();
        previous += static_cast<std::int32_t>(next_code(bits, dc, false)) >> 16;
        // Coefficients keep 16 bits, as libjpeg's.
        *out = std::uint32_t(previous) << 16;
        out += *out != 0;
        for (int k = 1;;) {
            const Code code = next_code(bits, ac, true);
            k += int(code >> 8 & 255);
            *out = (code & 0xFFFF0000u) | kPlaceAfter[k];
            out += (code & kWrites) != 0;
            if (k >= 64) {
                if (k > 64 && k <= kEndOfBlock) {
                    throw JpegError("a JPEG block has too many coefficients");
                }
                return out;
            }
            bits.fill();
        }
    };

    const auto decode_scan = [&](std::span<const std::uint8_t> data,
                                 const std::uint8_t* begin) -> const std::uint8_t* {
        const int count = data.empty() ? 0 : data[0];
        if (count < 1 || count > header.components || data.size() < std::size_t(4 + 2 * count)) {
            throw JpegError("a JPEG scan header is invalid");
        }
        struct Part {
            int component;
            const HuffmanTable *dc, *ac;
            int previous = 0;
        };
        std::array<Part, 3> parts{};
        for (int i = 0; i < count; ++i) {
            int index = 0;
            while (index < header.components && ids[index] != data[1 + 2 * i]) { ++index; }
            const int dc = data[2 + 2 * i] >> 4, ac = data[2 + 2 * i] & 15;
            if (index == header.components || seen[index] || dc > 3 || ac > 3 ||
                !tables.dc[dc].present || !tables.ac[ac].present) {
                throw JpegError("a JPEG scan header is invalid");
            }
            seen[index] = true;
            parts[i]    = {index, &tables.dc[dc], &tables.ac[ac]};
        }
        ScanBytes segments(begin, bytes.data() + bytes.size());
        BitReader bits(segments.next_segment());
        JpegCoefficient* write = out;
        const bool single      = count == 1;
        const auto& only       = header.component[parts[0].component];
        const int mcus_w = single ? div_up(only.width, 8) : div_up(header.width, 8 * header.h_max);
        const int mcus_h =
            single ? div_up(only.height, 8) : div_up(header.height, 8 * header.v_max);
        int until_restart = tables.restart_interval;
        for (int my = 0; my < mcus_h; ++my) {
            for (int mx = 0; mx < mcus_w; ++mx) {
                if (tables.restart_interval && until_restart-- == 0) {
                    bits = BitReader(segments.next_segment());
                    for (auto& part : parts) { part.previous = 0; }
                    until_restart = tables.restart_interval - 1;
                }
                for (int i = 0; i < count; ++i) {
                    auto& part    = parts[i];
                    const auto& c = header.component[part.component];
                    const int h = single ? 1 : c.h, v = single ? 1 : c.v;
                    std::uint32_t at = c.first_block + std::uint32_t(my * v * c.blocks_w + mx * h);
                    for (int y = 0; y < v; ++y, at += c.blocks_w) {
                        for (int x = 0; x < h; ++x) {
                            JpegCoefficient* const first = write;
                            write = decode_block(bits, *part.dc, *part.ac, part.previous, first);
                            blocks[at + x] = std::uint32_t(first - coefficients.data())
                                                 << kJpegCountBits |
                                             std::uint32_t(write - first);
                        }
                    }
                }
            }
            if (bits.overrun()) { throw JpegError("a JPEG ends inside its scan"); }
        }
        out = write;
        return segments.marker();
    };

    std::size_t at = 2;
    for (bool done = false; !done;) {
        std::span<const std::uint8_t> scan;
        walk(bytes, at, [&](int marker, std::span<const std::uint8_t> data) {
            if (marker == 0xC4) {
                read_huffman(tables, data);
            } else if (marker == 0xDD && data.size() >= 2) {
                tables.restart_interval = data[0] << 8 | data[1];
            } else if (marker == 0xC0 || marker == 0xC1) {
                for (int i = 0; i < header.components; ++i) { ids[i] = data[6 + 3 * i]; }
            } else if (marker == 0xDA) {
                scan = data;
                return false;
            } else if (marker == 0xD9) {
                return false;
            }
            return true;
        });
        if (scan.data() == nullptr) { break; }
        const std::uint8_t* next = decode_scan(scan, scan.data() + scan.size());
        done =
            std::all_of(seen.begin(), seen.begin() + header.components, [](bool b) { return b; });
        at = std::size_t(next - bytes.data());
    }
    if (!std::all_of(seen.begin(), seen.begin() + header.components, [](bool b) { return b; })) {
        throw JpegError("a JPEG misses a component's scan");
    }
    return std::uint32_t(out - coefficients.data());
}

} // namespace ninfer::models::dexter
