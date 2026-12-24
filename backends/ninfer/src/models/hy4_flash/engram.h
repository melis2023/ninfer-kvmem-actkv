#pragma once

// The Engram table and n-gram hasher of Tencent Hy4-Flash. Reuses qwen4_exp::NgramTableReader
// for SSD/RAM/hot-row reads; ops::ngram_embed_rows decodes the rows in any format it supports.

#include "artifact/reader.h"
#include "core/qtype.h"
#include "models/hy4_flash/config.h"
#include "models/qwen4_exp/ngram_profile.h"
#include "models/qwen4_exp/ngram_table.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::hy4_flash {

struct EngramTableSource {
    qwen4_exp::NgramTableLayout layout;
    QType row_format = QType::GGUF_Q4_0;
    std::optional<qwen4_exp::NgramProfile> hot_profile;
};

[[nodiscard]] bool is_engram_table_artifact(const artifact::Reader& reader);

[[nodiscard]] EngramTableSource engram_table_source(const artifact::Reader& reader,
                                                    const std::filesystem::path& artifact,
                                                    const TextConfig& config,
                                                    const std::filesystem::path& table = {},
                                                    bool read_hot_profile = false);

[[nodiscard]] std::vector<std::int32_t> engram_token_map(const artifact::Reader& reader,
                                                         const TextConfig& config);

class EngramHasher {
public:
    static constexpr std::int32_t kDead = -1;

    EngramHasher(const EngramHash& hash, std::vector<std::int32_t> token_map);

    [[nodiscard]] const EngramHash& hash() const noexcept { return hash_; }
    [[nodiscard]] std::uint32_t columns() const noexcept { return hash_.columns(); }
    [[nodiscard]] std::uint32_t rows_per_token() const noexcept {
        return std::uint32_t(hash_.layers.size()) * hash_.columns();
    }
    [[nodiscard]] std::int32_t compressed(std::int32_t token) const noexcept;

    struct History {
        std::int32_t ids[8] = {};
        std::uint32_t count = 0;
        void push(std::int32_t compressed_id, std::uint32_t keep) noexcept;
    };

    // Writes out[t * blocks * columns + block * columns + col] and valid[t] (1 if token t is
    // valid, 0 if dead). Advances `history` when `advance` is true.
    void rows(History& history, std::span<const std::int32_t> tokens, std::uint64_t* out,
              std::uint8_t* valid, bool advance = true) const;

private:
    EngramHash hash_;
    std::vector<std::int32_t> token_map_;
};

} // namespace ninfer::models::hy4_flash
