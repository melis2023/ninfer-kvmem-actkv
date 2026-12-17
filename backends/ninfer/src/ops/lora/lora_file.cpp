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

std::vector<TreeTensor> read_tree_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open LiteTree file: " + path.string()); }
    const std::vector<std::uint8_t> data{std::istreambuf_iterator<char>(file),
                                        std::istreambuf_iterator<char>()};
    if (data.size() < 12 || std::memcmp(data.data(), "SLTR", 4) != 0) {
        throw std::runtime_error("not a LiteTree file: " + path.string());
    }
    if (word_at(data, 4) != kVersion) {
        throw std::runtime_error("unsupported LiteTree file version in " + path.string());
    }
    const std::uint32_t count = word_at(data, 8);
    std::size_t at            = 12;
    std::vector<TreeTensor> out;
    out.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        if (at + 4 > data.size()) { throw std::runtime_error("truncated LiteTree file: " + path.string()); }
        const std::uint32_t name_length = word_at(data, at);
        at += 4;
        if (at + name_length + 4 > data.size()) {
            throw std::runtime_error("truncated LiteTree name: " + path.string());
        }
        TreeTensor tensor;
        tensor.name.assign(reinterpret_cast<const char*>(data.data() + at), name_length);
        at += name_length;
        const std::uint32_t ndim = word_at(data, at);
        at += 4;
        if (ndim == 0 || ndim > 4 || at + std::size_t(ndim) * 4 > data.size()) {
            throw std::runtime_error("invalid LiteTree shape: " + path.string());
        }
        std::size_t count_values = 1;
        for (std::uint32_t d = 0; d < ndim; ++d) {
            const auto extent = static_cast<std::int32_t>(word_at(data, at));
            at += 4;
            if (extent <= 0) { throw std::runtime_error("invalid LiteTree extent: " + path.string()); }
            tensor.shape.push_back(extent);
            count_values *= static_cast<std::size_t>(extent);
        }
        if (at + count_values * 4 > data.size()) {
            throw std::runtime_error("truncated LiteTree values: " + path.string());
        }
        tensor.values.resize(count_values);
        std::memcpy(tensor.values.data(), data.data() + at, count_values * 4);
        at += count_values * 4;
        out.push_back(std::move(tensor));
    }
    if (at != data.size()) {
        throw std::runtime_error("trailing bytes in LiteTree file: " + path.string());
    }
    return out;
}

} // namespace ninfer::ops
