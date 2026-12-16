#pragma once

#include <string_view>

namespace ninfer::ops::gguf {

struct ProjectionShape {
    int rows;
    int k;
    std::string_view key;
};

inline constexpr ProjectionShape kQ8Projections[] = {
    {256, 2048, "gguf_projection/q8_0/256x2048"},
    {512, 2048, "gguf_projection/q8_0/512x2048"},
    {1024, 2048, "gguf_projection/q8_0/1024x2048"},
    {2048, 2048, "gguf_projection/q8_0/2048x2048"},
    {6144, 2048, "gguf_projection/q8_0/6144x2048"},
    {2048, 4096, "gguf_projection/q8_0/2048x4096"},
    {2048, 6144, "gguf_projection/q8_0/2048x6144"},
    {2048, 10240, "gguf_projection/q8_0/2048x10240"},
};

} // namespace ninfer::ops::gguf
