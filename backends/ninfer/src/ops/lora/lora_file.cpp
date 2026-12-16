// The runtime LoRA file (tools/convert/solospec.py writes it): a header, then
// one record a module.

#include "ninfer/ops/lora.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr std::uint32_t kVersion = 1;

std::uint32_t word_at(const std::vector<std::uint8_t>& data, std::size_t at) {
    std::uint32_t value = 0;
    std::memcpy(&value, data.data() + at, sizeof(value));
    return value;
}

float float_at(const std::vector<std::uint8_t>& data, std::size_t at) {
    float value = 0.0F;
    std::memcpy(&value, data.data() + at, sizeof(value));
    return value;
}

} // namespace

std::vector<LoraFileEntry> read_lora_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open LoRA file: " + path.string()); }
    const std::vector<std::uint8_t> data{std::istreambuf_iterator<char>(file),
                                        std::istreambuf_iterator<char>()};
    if (data.size() < 12 || std::memcmp(data.data(), "SLSP", 4) != 0) {
        throw std::runtime_error("not a SoloSpec LoRA file: " + path.string());
    }
    if (word_at(data, 4) != kVersion) {
        throw std::runtime_error("unsupported LoRA file version in " + path.string());
    }
    const std::uint32_t count = word_at(data, 8);
    std::size_t at            = 12;
    std::vector<LoraFileEntry> out;
    out.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        if (at + 24 > data.size()) { throw std::runtime_error("truncated LoRA file: " + path.string()); }
        LoraFileEntry entry;
        entry.layer       = word_at(data, at);
        entry.module      = static_cast<LoraModule>(word_at(data, at + 4));
        entry.rank        = static_cast<std::int32_t>(word_at(data, at + 8));
        entry.input_size  = static_cast<std::int32_t>(word_at(data, at + 12));
        entry.output_size = static_cast<std::int32_t>(word_at(data, at + 16));
        entry.scale       = float_at(data, at + 20);
        at += 24;
        if (entry.rank <= 0 || entry.input_size <= 0 || entry.output_size <= 0) {
            throw std::runtime_error("invalid LoRA geometry in " + path.string());
        }
        const std::size_t a_values = std::size_t(entry.rank) * std::size_t(entry.input_size);
        const std::size_t b_values = std::size_t(entry.rank) * std::size_t(entry.output_size);
        if (at + (a_values + b_values) * 4 > data.size()) {
            throw std::runtime_error("truncated LoRA weights: " + path.string());
        }
        entry.a.resize(a_values);
        entry.b.resize(b_values);
        std::memcpy(entry.a.data(), data.data() + at, a_values * 4);
        at += a_values * 4;
        std::memcpy(entry.b.data(), data.data() + at, b_values * 4);
        at += b_values * 4;
        out.push_back(std::move(entry));
    }
    if (at != data.size()) { throw std::runtime_error("trailing bytes in LoRA file: " + path.string()); }
    return out;
}

} // namespace ninfer::ops
