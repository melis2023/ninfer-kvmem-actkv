#include "models/qwen3_5/frontend/tokenizer.h"

#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {

// Only a model with ignore_merges needs to look up ordinary words. Index the raw
// bytes once at load time. Keep the keys in one buffer, including embedded zeros,
// so a lookup needs neither the byte-level alphabet nor an allocated string.
class WholeWords {
public:
    explicit WholeWords(std::size_t count) {
        std::size_t size = 1;
        while (size < 2 * count) { size *= 2; }
        slots_.resize(size, -1);
        ids_.reserve(count);
        offsets_.reserve(count + 1);
    }

    void insert(int id, std::string_view word) {
        if (word.size() < 2) { return; }
        auto i = bucket(word);
        while (slots_[i] >= 0) { i = (i + 1) & (slots_.size() - 1); }
        slots_[i] = static_cast<int>(ids_.size());
        ids_.push_back(id);
        bytes_.append(word);
        offsets_.push_back(bytes_.size());
    }

    [[nodiscard]] int find(std::string_view word) const noexcept {
        for (auto i = bucket(word); slots_[i] >= 0; i = (i + 1) & (slots_.size() - 1)) {
            const auto key   = static_cast<std::size_t>(slots_[i]);
            const auto start = offsets_[key];
            if (std::string_view(bytes_.data() + start, offsets_[key + 1] - start) == word) {
                return ids_[key];
            }
        }
        return -1;
    }

private:
    std::size_t bucket(std::string_view word) const noexcept {
        return std::hash<std::string_view>{}(word) & (slots_.size() - 1);
    }

    std::vector<int> slots_;
    std::vector<int> ids_;
    std::vector<std::size_t> offsets_{0};
    std::string bytes_;
};

// Only single code points start a SentencePiece merge. Store one page per
// occupied group of 256 code points. Page zero supplies the byte-fallback
// sentinel for every group the vocabulary omits.
class SentencePieceSymbols {
public:
    explicit SentencePieceSymbols(const std::vector<std::string>& tokens) {
        pages_.emplace_back().fill(-1);
        for (std::size_t id = 0; id < tokens.size(); ++id) {
            const auto& token = tokens[id];
            if (token.empty() || token.size() > 4) { continue; }
            const auto cp =
                text::unicode_internal::utf8_codepoint_at(token, 0, "SentencePiece symbol");
            if (cp.length != token.size()) { continue; }
            const auto value = static_cast<std::size_t>(cp.value);
            auto& page       = index_.at(value >> 8);
            if (page == 0) {
                page = static_cast<std::uint16_t>(pages_.size());
                pages_.emplace_back().fill(-1);
            }
            pages_[page][value & 255] = static_cast<int>(id);
        }
    }

    [[nodiscard]] int find(std::int32_t codepoint) const noexcept {
        const auto value = static_cast<std::size_t>(codepoint == ' ' ? 0x2581 : codepoint);
        return pages_[index_[value >> 8]][value & 255];
    }

    // A merge concatenates its operands' vocabulary spellings. The first
    // merge across a cut must therefore join these same two edge bytes,
    // even if either side has grown. False positives only enlarge a piece.
    void index_merge(std::string_view left, std::string_view right) {
        if (left.empty() || right.empty()) { return; } // Empty symbols cannot be initial nodes.
        const auto a = static_cast<unsigned char>(left.back());
        const auto b = static_cast<unsigned char>(right.front());
        edges_[a][b / 64] |= std::uint64_t{1} << (b % 64);
    }

    [[nodiscard]] bool may_join(unsigned char a, unsigned char b) const noexcept {
        return (edges_[a][b / 64] >> (b % 64)) & 1;
    }

private:
    std::array<std::array<std::uint64_t, 4>, 256> edges_{};
    std::array<std::uint16_t, 0x1100> index_{};
    std::vector<std::array<int, 256>> pages_;
};

namespace {

using Json    = nlohmann::json;
namespace uni = ninfer::text::unicode_internal;

constexpr std::int64_t kMaxTokenId = 1'000'000;

constexpr std::string_view kQwenSplitPattern =
    R"qwen((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)qwen";

// Flint's three splits, applied in turn to the pieces of the one before: digits in groups of up to
// three, runs of CJK ideographs and kana, then o200k's words.
constexpr std::string_view kFlintSplitPatterns[] = {
    R"flint(\p{N}{1,3})flint",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    R"flint([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)flint",
};

// DeepSeek's three: the same digits and CJK runs, then its own words.
constexpr std::string_view kDeepSeekSplitPatterns[] = {
    kFlintSplitPatterns[0],
    kFlintSplitPatterns[1],
    // Its tokenizer.json writes the line breaks of the classes as the characters themselves.
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+"
    "|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+"
    "| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
};

// o200k_base's one split (Inkling 2): Flint's words, then digits in groups of up to three, then
// runs of anything but whitespace, letters and numbers.
constexpr std::string_view kO200kSplitPattern =
    R"o200k([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)o200k";

// Tekken v15 has no contraction suffix and groups numbers from the right.
constexpr std::string_view kTekkenSplitPattern =
    R"o200k([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)o200k";

// What a byte-level tokenizer.json describes: NFC or no normalization, its pre-tokenizer, and
// whether a word the vocabulary holds whole skips the merges (model.ignore_merges).
struct ByteLevelPipeline {
    bool nfc             = true;
    ByteLevelSplit split = ByteLevelSplit::Qwen;
    bool whole_words     = false;
};

ByteLevelPipeline validate_pipeline(const Json& root, const Json& model) {
    const auto require = [](bool valid, const char* field) {
        if (!valid) {
            throw std::invalid_argument(std::string("tokenizer.json ") + field +
                                        " is not supported by the Qwen tokenizer");
        }
    };
    const auto type = [](const Json& value, const char* name) {
        return value.is_object() && value.contains("type") && value["type"] == name;
    };
    const auto isolates = [&](const Json& split, std::string_view pattern) {
        return type(split, "Split") && split.contains("pattern") && split["pattern"].is_object() &&
               split["pattern"].value("Regex", std::string{}) == pattern &&
               split.value("behavior", std::string{}) == "Isolated" &&
               split.value("invert", Json(false)) == false;
    };
    // Omitted pipeline descriptions use the architecture's fixed tokenizer semantics.
    // An explicit description must agree with the implemented transformations.
    ByteLevelPipeline pipeline;
    if (root.contains("normalizer")) {
        const Json& normalizer = root["normalizer"];
        // An empty Sequence normalizes nothing either.
        pipeline.nfc = !normalizer.is_null() &&
                       !(type(normalizer, "Sequence") && normalizer.contains("normalizers") &&
                         normalizer["normalizers"].is_array() && normalizer["normalizers"].empty());
        if (pipeline.nfc) { require(type(normalizer, "NFC"), "normalizer"); }
    }
    if (root.contains("pre_tokenizer")) {
        const auto& pre = root["pre_tokenizer"];
        require(type(pre, "Sequence") && pre.contains("pretokenizers") &&
                    pre["pretokenizers"].is_array() && pre["pretokenizers"].size() >= 2,
                "pre_tokenizer");
        const auto& splits = pre["pretokenizers"];
        const auto& bytes  = splits.back();
        if (splits.size() == 2) {
            const bool o200k = isolates(splits[0], kO200kSplitPattern);
            const bool tekken = isolates(splits[0], kTekkenSplitPattern);
            if (tekken) { pipeline.split = ByteLevelSplit::Tekken; }
            require(tekken || o200k || isolates(splits[0], kQwenSplitPattern), "pre_tokenizer.Split");
            if (o200k) { pipeline.split = ByteLevelSplit::O200k; }
        } else {
            require(splits.size() == std::size(kFlintSplitPatterns) + 1, "pre_tokenizer");
            const auto all = [&](std::span<const std::string_view> patterns) {
                for (std::size_t i = 0; i < patterns.size(); ++i) {
                    if (!isolates(splits[i], patterns[i])) { return false; }
                }
                return true;
            };
            const bool deepseek = all(kDeepSeekSplitPatterns);
            require(deepseek || all(kFlintSplitPatterns), "pre_tokenizer.Split");
            pipeline.split = deepseek ? ByteLevelSplit::DeepSeek : ByteLevelSplit::Flint;
        }
        require(type(bytes, "ByteLevel") && bytes.value("add_prefix_space", Json(true)) == false &&
                    bytes.value("use_regex", Json(true)) == false,
                "pre_tokenizer.ByteLevel");
    }
    if (root.contains("decoder")) { require(type(root["decoder"], "ByteLevel"), "decoder"); }
    // A template of special tokens before the text (Muse Glimmer's begin-of-text) applies only
    // where a caller asks for special tokens. This encoder never does: the chat templates write
    // their own.
    const auto prefix_template = [&](const Json& post) {
        if (!type(post, "TemplateProcessing") || !post.contains("single") ||
            !post["single"].is_array() || post["single"].empty()) {
            return false;
        }
        const Json& single = post["single"];
        for (std::size_t i = 0; i + 1 < single.size(); ++i) {
            if (!single[i].is_object() || !single[i].contains("SpecialToken")) { return false; }
        }
        const Json& last = single.back();
        return last.is_object() && last.contains("Sequence") && last["Sequence"].is_object() &&
               last["Sequence"].value("id", std::string{}) == "A";
    };
    if (root.contains("post_processor") && !root["post_processor"].is_null()) {
        const Json& post = root["post_processor"];
        require(type(post, "ByteLevel") || prefix_template(post), "post_processor");
    }
    if (model.contains("dropout") && !model["dropout"].is_null()) {
        require(model["dropout"].is_number() && model["dropout"] == 0, "model.dropout");
    }
    for (const char* field : {"continuing_subword_prefix", "end_of_word_suffix"}) {
        require(!model.contains(field) || model[field].is_null() || model[field] == "", field);
    }
    const Json whole_words = model.value("ignore_merges", Json(false));
    require(whole_words.is_boolean() || whole_words.is_null(), "model.ignore_merges");
    pipeline.whole_words = whole_words.is_boolean() && whole_words.get<bool>();
    return pipeline;
}

struct VocabMetadata {
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> token_to_id;
    std::vector<bool> occupied_ids;

    // Added tokens can fill gaps or extend id_to_token without entering the BPE vocabulary.
    [[nodiscard]] bool has_id(int id) const noexcept {
        const auto index = static_cast<std::size_t>(id);
        return index < occupied_ids.size() && occupied_ids[index];
    }
};

Json read_json_asset(std::string_view contents, std::string_view label) {
    try {
        return Json::parse(contents);
    } catch (const nlohmann::json::exception& ex) {
        throw std::invalid_argument("malformed " + std::string(label) + ": " + ex.what());
    }
}

const Json& require_object_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_object()) {
        throw std::invalid_argument("field " + std::string(field) + " must be object in " +
                                    std::string(label));
    }
    return value;
}

const Json& require_array_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_array()) {
        throw std::invalid_argument("field " + std::string(field) + " must be array in " +
                                    std::string(label));
    }
    return value;
}

int parse_token_id(const Json& value, const char* field, std::string_view label) {
    if (!value.is_number_integer()) {
        throw std::invalid_argument("field " + std::string(field) + " must be integer in " +
                                    std::string(label));
    }
    if (value.is_number_unsigned()) {
        const std::uint64_t id = value.get<std::uint64_t>();
        if (id > static_cast<std::uint64_t>(kMaxTokenId)) {
            throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                        std::string(label));
        }
        return static_cast<int>(id);
    }

    const std::int64_t id = value.get<std::int64_t>();
    if (id < 0) {
        throw std::invalid_argument("field " + std::string(field) + " has negative id in " +
                                    std::string(label));
    }
    if (id > kMaxTokenId) {
        throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                    std::string(label));
    }
    return static_cast<int>(id);
}

std::string require_string_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_string()) {
        throw std::invalid_argument("field " + std::string(field) + " must be string in " +
                                    std::string(label));
    }
    return object.at(field).get<std::string>();
}

bool require_bool_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_boolean()) {
        throw std::invalid_argument("field " + std::string(field) + " must be boolean in " +
                                    std::string(label));
    }
    return object.at(field).get<bool>();
}

VocabMetadata load_vocab(const Json& model, std::string_view label) {
    if (!model.contains("type") || !model.at("type").is_string() ||
        model.at("type").get<std::string>() != "BPE") {
        throw std::invalid_argument("field model.type must be BPE in " + std::string(label));
    }
    const Json& vocab = require_object_field(model, "vocab", label);
    if (vocab.empty()) {
        throw std::invalid_argument("field model.vocab must not be empty in " + std::string(label));
    }

    VocabMetadata metadata;
    // Distinct nonnegative IDs require at least vocab.size() slots. Sparse IDs can need more.
    std::vector<const std::string*> by_id(vocab.size());
    metadata.token_to_id.reserve(vocab.size());

    for (const auto& item : vocab.items()) {
        const int id     = parse_token_id(item.value(), "model.vocab", label);
        const auto index = static_cast<std::size_t>(id);
        if (index >= by_id.size()) { by_id.resize(index + 1); }
        if (by_id[index]) {
            throw std::invalid_argument("field model.vocab has duplicate id in " +
                                        std::string(label));
        }
        by_id[index] = &item.key();
        metadata.token_to_id.emplace(item.key(), id);
    }

    // The JSON object owns its keys until both indexes are complete. A null slot is a gap,
    // distinct from a token whose spelling is empty.
    metadata.id_to_token.resize(by_id.size());
    metadata.occupied_ids.resize(by_id.size());
    for (std::size_t id = 0; id < by_id.size(); ++id) {
        if (by_id[id]) {
            metadata.id_to_token[id]  = *by_id[id];
            metadata.occupied_ids[id] = true;
        }
    }
    return metadata;
}

AddedToken parse_added_token(const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    if (!item.contains("id")) {
        throw std::invalid_argument("missing field added_tokens.id in " + std::string(label));
    }
    token.id          = parse_token_id(item.at("id"), "added_tokens.id", label);
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

AddedToken parse_added_token_decoder_entry(int id, const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens_decoder item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    token.id          = id;
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

// `normalizing`: the pipeline normalizes its input. Without a normalizer, a token matched in the
// normalized text (normalized=true) is matched in the text itself.
void validate_supported_added_token(const AddedToken& token, std::string_view label,
                                    bool normalizing) {
    if (token.content.empty()) {
        throw std::invalid_argument("added token content must not be empty in " +
                                    std::string(label));
    }
    if (token.single_word || token.lstrip || token.rstrip || (token.normalized && normalizing)) {
        throw std::invalid_argument("Tokenizer only supports added tokens with single_word=false, "
                                    "lstrip=false, rstrip=false, and normalized=false in " +
                                    std::string(label));
    }
}

bool same_added_token(const AddedToken& lhs, const AddedToken& rhs) noexcept {
    return lhs.id == rhs.id && lhs.content == rhs.content && lhs.single_word == rhs.single_word &&
           lhs.lstrip == rhs.lstrip && lhs.rstrip == rhs.rstrip &&
           lhs.normalized == rhs.normalized && lhs.special == rhs.special;
}

int parse_added_token_decoder_id(std::string_view key, std::string_view label) {
    std::int64_t parsed     = -1;
    const auto [end, error] = std::from_chars(key.data(), key.data() + key.size(), parsed);
    if (error != std::errc{} || end != key.data() + key.size() || parsed < 0 ||
        parsed > kMaxTokenId || std::to_string(parsed) != key) {
        throw std::invalid_argument("added_tokens_decoder key must be a nonnegative token id in " +
                                    std::string(label));
    }
    return static_cast<int>(parsed);
}

std::vector<AddedToken> load_added_tokens(const Json& root, std::string_view label,
                                          VocabMetadata& vocab, bool normalizing) {
    auto& id_to_token = vocab.id_to_token;
    const Json& added = require_array_field(root, "added_tokens", label);
    std::vector<AddedToken> tokens;
    tokens.reserve(added.size());
    std::unordered_set<int> seen_added_ids;
    std::unordered_map<std::string, int> seen_added_contents;
    for (const Json& item : added) {
        AddedToken token = parse_added_token(item, label);
        validate_supported_added_token(token, label, normalizing);
        const auto index = static_cast<std::size_t>(token.id);
        // An added token may repeat its own vocabulary entry (DeepSeek's BOS, EOS and pad are in
        // both); it then matches in the text as any added token does.
        const auto entry   = vocab.token_to_id.find(token.content);
        const bool repeats = entry != vocab.token_to_id.end() && entry->second == token.id;
        if (vocab.has_id(token.id) && !repeats) {
            throw std::invalid_argument("field added_tokens overlaps existing id in " +
                                        std::string(label));
        }
        if (!seen_added_ids.insert(token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate id in " +
                                        std::string(label));
        }
        if ((entry != vocab.token_to_id.end() && !repeats) ||
            !seen_added_contents.emplace(token.content, token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate content mapping in " +
                                        std::string(label));
        }
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        id_to_token.at(static_cast<std::size_t>(token.id)) = token.content;
        tokens.push_back(std::move(token));
    }
    return tokens;
}

void merge_added_tokens_decoder(const Json& root, std::string_view label, VocabMetadata& vocab,
                                std::vector<AddedToken>& tokens, bool normalizing) {
    // transformers 5 writes no decoder (`TokenizersBackend`, Muse Glimmer's): tokenizer.json's
    // added tokens are then the only ones.
    if (!root.contains("added_tokens_decoder")) { return; }
    auto& id_to_token   = vocab.id_to_token;
    const Json& decoder = require_object_field(root, "added_tokens_decoder", label);
    std::unordered_map<int, std::size_t> token_by_id;
    std::unordered_map<std::string, int> token_by_content;
    std::unordered_set<int> decoder_ids;
    token_by_id.reserve(tokens.size() + decoder.size());
    token_by_content.reserve(tokens.size() + decoder.size());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        token_by_id.emplace(tokens[index].id, index);
        token_by_content.emplace(tokens[index].content, tokens[index].id);
    }

    for (const auto& item : decoder.items()) {
        const int id = parse_added_token_decoder_id(item.key(), label);
        if (!decoder_ids.insert(id).second) {
            throw std::invalid_argument("added_tokens_decoder has duplicate id mapping in " +
                                        std::string(label));
        }
        AddedToken token = parse_added_token_decoder_entry(id, item.value(), label);
        validate_supported_added_token(token, label, normalizing);

        const auto existing_id = token_by_id.find(id);
        if (existing_id != token_by_id.end()) {
            if (!same_added_token(tokens.at(existing_id->second), token)) {
                throw std::invalid_argument("conflicting added-token definition for id " +
                                            std::to_string(id) +
                                            " between tokenizer.json and tokenizer_config.json");
            }
            continue;
        }
        if (vocab.has_id(id)) {
            throw std::invalid_argument("added_tokens_decoder overlaps vocabulary id " +
                                        std::to_string(id));
        }
        if (token_by_content.contains(token.content) || vocab.token_to_id.contains(token.content)) {
            throw std::invalid_argument("conflicting added-token content mapping for " +
                                        token.content);
        }

        const auto index = static_cast<std::size_t>(id);
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        if (!id_to_token[index].empty()) {
            throw std::invalid_argument("duplicate tokenizer mapping for id " + std::to_string(id));
        }
        id_to_token[index] = token.content;
        token_by_id.emplace(id, tokens.size());
        token_by_content.emplace(token.content, id);
        tokens.push_back(std::move(token));
    }
    std::sort(tokens.begin(), tokens.end(),
              [](const AddedToken& lhs, const AddedToken& rhs) { return lhs.id < rhs.id; });
}

std::vector<int> load_default_stop_token_ids(std::string_view contents) {
    constexpr std::string_view label = "generation_config.json";
    const Json root                  = read_json_asset(contents, label);
    if (!root.is_object() || !root.contains("eos_token_id")) {
        throw std::invalid_argument("missing field eos_token_id in generation_config.json");
    }

    const Json& eos = root.at("eos_token_id");
    if (eos.is_number_integer()) { return {parse_token_id(eos, "eos_token_id", label)}; }
    if (eos.is_array()) {
        if (eos.empty()) {
            throw std::invalid_argument(
                "field eos_token_id must not be empty in generation_config.json");
        }
        std::vector<int> ids;
        ids.reserve(eos.size());
        for (const Json& item : eos) { ids.push_back(parse_token_id(item, "eos_token_id", label)); }
        return ids;
    }
    throw std::invalid_argument(
        "field eos_token_id must be integer or array in generation_config.json");
}

std::uint64_t merge_pair_key(int left, int right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

BpeMergeTable load_bpe_merge_rules(const Json& model, std::string_view label,
                                   const std::unordered_map<std::string, int>& token_to_id,
                                   SentencePieceSymbols* sentencepiece = nullptr) {
    const Json& merges = require_array_field(model, "merges", label);
    BpeMergeTable rules;
    rules.reset(merges.size());
    // Rank order matters here and is not incidental: linear probing lets the first claimant keep
    // a slot, and a low rank is a merge the encoder performs often, so walking model.merges in
    // order hands the frequent rules their home slot. Filling the table out of an unordered
    // container instead is measurably slower.
    int rank = 0;
    for (const Json& item : merges) {
        std::string left;
        std::string right;
        if (item.is_array() && item.size() == 2 && item[0].is_string() && item[1].is_string()) {
            left  = item[0].get<std::string>();
            right = item[1].get<std::string>();
        } else if (item.is_string()) {
            const std::string pair  = item.get<std::string>();
            const std::size_t space = pair.find(' ');
            if (space == std::string::npos || space == 0 || space + 1 >= pair.size() ||
                pair.find(' ', space + 1) != std::string::npos) {
                throw std::invalid_argument("malformed model.merges entry in " +
                                            std::string(label));
            }
            left  = pair.substr(0, space);
            right = pair.substr(space + 1);
        } else {
            throw std::invalid_argument("field model.merges must contain symbol pairs in " +
                                        std::string(label));
        }
        const auto left_id   = token_to_id.find(left);
        const auto right_id  = token_to_id.find(right);
        const auto result_id = token_to_id.find(left + right);
        if (left_id == token_to_id.end() || right_id == token_to_id.end() ||
            result_id == token_to_id.end()) {
            if (sentencepiece) {
                ++rank;
                continue;
            }
            throw std::invalid_argument("model.merges references a symbol outside model.vocab in " +
                                        std::string(label));
        }
        if (sentencepiece) { sentencepiece->index_merge(left, right); }
        const bool inserted =
            rules.insert(merge_pair_key(left_id->second, right_id->second),
                         BpeMergeRule{.rank = rank++, .result = result_id->second});
        if (!inserted) { throw std::invalid_argument("duplicate merge pair in model.merges"); }
    }
    return rules;
}

std::array<std::string, 256> build_byte_level_encoder() {
    std::array<std::string, 256> encoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        encoder[static_cast<unsigned char>(byte)] =
            uni::codepoint_to_utf8(static_cast<std::int32_t>(codepoint));
    }
    return encoder;
}

// Invert the byte alphabet once. Each byte is represented by one code point,
// including the visible stand-ins for whitespace and control bytes.
std::string decode_byte_level_token(std::string_view token, int id, bool added = false) {
    static const auto decoder = [] {
        std::array<int, 512> bytes;
        bytes.fill(-1);
        const auto symbols = build_byte_level_encoder();
        for (std::size_t byte = 0; byte < symbols.size(); ++byte) {
            const auto cp = uni::utf8_codepoint_at(symbols[byte], 0, "byte alphabet");
            bytes.at(static_cast<std::size_t>(cp.value)) = static_cast<int>(byte);
        }
        return bytes;
    }();
    std::string bytes;
    bytes.reserve(token.size());
    for (std::size_t i = 0; i < token.size();) {
        const auto cp    = uni::utf8_codepoint_at(token, i, "Tokenizer::decode token");
        const auto index = static_cast<std::size_t>(cp.value);
        if (index >= decoder.size() || decoder[index] < 0) {
            // Some added tokens repeat a vocabulary entry that no byte string can spell.
            if (added) { return {}; }
            throw std::invalid_argument("Tokenizer::decode token id " + std::to_string(id) +
                                        " contains a character outside the byte-level alphabet");
        }
        bytes.push_back(static_cast<char>(static_cast<unsigned char>(decoder[index])));
        i += cp.length;
    }
    return bytes;
}

bool is_newline(std::int32_t codepoint) noexcept { return codepoint == '\r' || codepoint == '\n'; }

bool is_letter_or_mark(std::int32_t codepoint) noexcept {
    if (codepoint < 128) {
        return (codepoint >= 'a' && codepoint <= 'z') || (codepoint >= 'A' && codepoint <= 'Z');
    }
    return uni::is_letter(codepoint) || uni::is_mark(codepoint);
}

bool is_non_newline_non_letter_non_number(std::int32_t codepoint) noexcept {
    return !is_newline(codepoint) && !uni::is_letter(codepoint) && !uni::is_number(codepoint);
}

bool is_non_space_non_letter_mark_number(std::int32_t codepoint) noexcept {
    return !uni::is_whitespace(codepoint) && !uni::is_letter(codepoint) &&
           !uni::is_mark(codepoint) && !uni::is_number(codepoint);
}

// The end of (?i:'s|'t|'re|'ve|'m|'ll|'d) at `at` (an apostrophe) within `end`, or npos. The
// regex engine folds case as Unicode does, where only U+017F (long s) folds to one of these
// letters beside their ASCII capitals.
std::size_t contraction_end(std::string_view text, std::size_t at, std::size_t end) {
    if (at >= end || text[at] != '\'') { return std::string_view::npos; }
    constexpr std::string_view suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    for (const std::string_view suffix : suffixes) {
        const std::size_t from = at + 1;
        if (suffix == "s" && from + 2 <= end && text.compare(from, 2, "\xc5\xbf") == 0) {
            return from + 2;
        }
        if (from + suffix.size() > end) { continue; }
        bool same = true;
        for (std::size_t i = 0; i < suffix.size() && same; ++i) {
            same = std::tolower(static_cast<unsigned char>(text[from + i])) == suffix[i];
        }
        if (same) { return from + suffix.size(); }
    }
    return std::string_view::npos;
}

uni::CodepointSpan input_codepoint_at(std::string_view text, std::size_t offset) {
    if (offset < text.size()) {
        const auto byte = static_cast<unsigned char>(text[offset]);
        if (byte < 128) { return {.value = byte, .offset = offset, .length = 1}; }
    }
    return uni::utf8_codepoint_at(text, offset, "Tokenizer::encode input");
}

std::size_t qwen_word_end(std::string_view text, std::size_t begin) {
    const uni::CodepointSpan first = input_codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;

    if (const std::size_t contraction = contraction_end(text, begin, text.size());
        contraction != std::string_view::npos) {
        return contraction;
    }

    const bool has_next     = after_first < text.size();
    const std::int32_t next = has_next ? input_codepoint_at(text, after_first).value : 0;
    if (is_letter_or_mark(cp) ||
        (is_non_newline_non_letter_non_number(cp) && has_next && is_letter_or_mark(next))) {
        std::size_t end = is_letter_or_mark(cp) ? begin : after_first;
        while (end < text.size()) {
            const uni::CodepointSpan value = input_codepoint_at(text, end);
            if (!is_letter_or_mark(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_number(cp)) { return after_first; }

    if ((cp == ' ' && has_next && is_non_space_non_letter_mark_number(next)) ||
        is_non_space_non_letter_mark_number(cp)) {
        std::size_t end = cp == ' ' ? after_first : begin;
        while (end < text.size()) {
            const uni::CodepointSpan value = input_codepoint_at(text, end);
            if (!is_non_space_non_letter_mark_number(value.value)) { break; }
            end += value.length;
        }
        while (end < text.size()) {
            const uni::CodepointSpan value = input_codepoint_at(text, end);
            if (!is_newline(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_whitespace(cp)) {
        std::size_t end              = begin;
        std::size_t last_begin       = begin;
        std::size_t last_newline_end = std::string_view::npos;
        std::size_t count            = 0;
        while (end < text.size()) {
            const uni::CodepointSpan value = input_codepoint_at(text, end);
            if (!uni::is_whitespace(value.value)) { break; }
            last_begin = end;
            end += value.length;
            ++count;
            if (is_newline(value.value)) { last_newline_end = end; }
        }
        if (last_newline_end != std::string_view::npos) { return last_newline_end; }
        if (end == text.size()) { return end; }
        return count >= 2 ? last_begin : end;
    }

    return after_first;
}

// Flint's o200k word pattern over the letters: the "upper" class (Lu, Lt, Lm, Lo, M), which a word
// may start with, and the "lower" class (Ll, Lm, Lo, M), which a word that does not end in capitals
// ends with.
bool is_flint_upper(std::int32_t cp) noexcept {
    return uni::is_upper_or_title_letter(cp) || uni::is_modifier_or_other_letter(cp) ||
           uni::is_mark(cp);
}

bool is_flint_lower(std::int32_t cp) noexcept {
    return uni::is_lower_letter(cp) || uni::is_modifier_or_other_letter(cp) || uni::is_mark(cp);
}

bool is_flint_cjk(std::int32_t cp) noexcept {
    return (cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x30FF);
}

// The piece of Flint's first two splits that holds `begin`, which starts a word: up to three
// numbers, a run of CJK ideographs and kana, or a run of anything else.
std::size_t flint_piece_end(std::string_view text, std::size_t begin) {
    const std::int32_t first = input_codepoint_at(text, begin).value;
    std::size_t end          = begin;
    if (uni::is_number(first)) {
        for (int count = 0; count < 3 && end < text.size(); ++count) {
            const uni::CodepointSpan value = input_codepoint_at(text, end);
            if (!uni::is_number(value.value)) { break; }
            end += value.length;
        }
        return end;
    }
    const bool cjk = is_flint_cjk(first);
    while (end < text.size()) {
        const uni::CodepointSpan value = input_codepoint_at(text, end);
        if (uni::is_number(value.value) || is_flint_cjk(value.value) != cjk) { break; }
        end += value.length;
    }
    return end;
}

// The end of the o200k word forms' match at `at` within a piece ending at `end` (an optional
// prefix of anything but a line break, a letter or a number, then [upper]*[lower]+ or
// [upper]+[lower]*, then an English contraction), as a backtracking engine takes them in order;
// npos where neither matches.
std::size_t o200k_word_match(std::string_view text, std::size_t at, std::size_t end,
                            bool contractions = true) {
    constexpr std::size_t none = std::string_view::npos;
    const auto cp = [&](std::size_t offset) { return input_codepoint_at(text, offset); };
    // An English contraction after a word.
    const auto contraction = [&](std::size_t word_end) {
        if (!contractions) { return word_end; }
        const std::size_t after = contraction_end(text, word_end, end);
        return after == none ? word_end : after;
    };
    // [upper]*[lower]+: the longest run of upper letters that lower ones can follow.
    const auto mixed_word = [&](std::size_t from) {
        std::size_t upper_end = from, last_lower_end = none;
        while (upper_end < end) {
            const uni::CodepointSpan value = cp(upper_end);
            if (!is_flint_upper(value.value)) { break; }
            upper_end += value.length;
            if (is_flint_lower(value.value)) { last_lower_end = upper_end; }
        }
        if (upper_end < end && is_flint_lower(cp(upper_end).value)) {
            std::size_t word_end = upper_end;
            while (word_end < end) {
                const uni::CodepointSpan value = cp(word_end);
                if (!is_flint_lower(value.value)) { break; }
                word_end += value.length;
            }
            return contraction(word_end);
        }
        return last_lower_end == none ? none : contraction(last_lower_end);
    };
    // [upper]+[lower]*
    const auto upper_word = [&](std::size_t from) {
        std::size_t word_end = from;
        while (word_end < end) {
            const uni::CodepointSpan value = cp(word_end);
            if (!is_flint_upper(value.value)) { break; }
            word_end += value.length;
        }
        if (word_end == from) { return none; }
        while (word_end < end) {
            const uni::CodepointSpan value = cp(word_end);
            if (!is_flint_lower(value.value)) { break; }
            word_end += value.length;
        }
        return contraction(word_end);
    };
    const uni::CodepointSpan first = cp(at);
    const std::int32_t c           = first.value;
    // [^\r\n\p{L}\p{N}]? before either word form, tried with the prefix first.
    const std::size_t after = at + first.length;
    const bool prefix = !is_newline(c) && !uni::is_letter(c) && !uni::is_number(c) && after < end;
    std::size_t matched = prefix ? mixed_word(after) : none;
    if (matched == none) { matched = mixed_word(at); }
    if (matched == none && prefix) { matched = upper_word(after); }
    if (matched == none) { matched = upper_word(at); }
    return matched;
}

// \s*[\r\n]+ | \s+(?!\S) | \s+ at `at` within a piece ending at `end`, the piece's end ending the
// text; npos where `at` is not whitespace.
std::size_t whitespace_match(std::string_view text, std::size_t at, std::size_t end) {
    constexpr std::size_t none = std::string_view::npos;
    if (!uni::is_whitespace(input_codepoint_at(text, at).value)) { return none; }
    std::size_t run_end = at, last_begin = at, last_newline_end = none, count = 0;
    while (run_end < end) {
        const uni::CodepointSpan value = input_codepoint_at(text, run_end);
        if (!uni::is_whitespace(value.value)) { break; }
        last_begin = run_end;
        run_end += value.length;
        ++count;
        if (is_newline(value.value)) { last_newline_end = run_end; }
    }
    if (last_newline_end != none) { return last_newline_end; }
    if (run_end == end) { return run_end; }
    return count >= 2 ? last_begin : run_end;
}

// The end of Flint's o200k word pattern's match at `at` within a piece ending at `end`, as a
// backtracking engine takes its alternatives in order; npos where none matches.
std::size_t flint_match(std::string_view text, std::size_t at, std::size_t end) {
    constexpr std::size_t none = std::string_view::npos;
    if (const std::size_t word = o200k_word_match(text, at, end); word != none) { return word; }
    const auto cp = [&](std::size_t offset) { return input_codepoint_at(text, offset); };
    //  ?[\p{P}\p{S}]+[\r\n]*
    const auto punctuation = [](std::int32_t value) {
        return uni::is_punctuation(value) || uni::is_symbol(value);
    };
    const std::int32_t c = cp(at).value;
    std::size_t marks = c == ' ' && at + 1 < end && punctuation(cp(at + 1).value) ? at + 1 : at;
    if (punctuation(cp(marks).value)) {
        while (marks < end && punctuation(cp(marks).value)) { marks += cp(marks).length; }
        while (marks < end && is_newline(cp(marks).value)) { marks += cp(marks).length; }
        return marks;
    }
    return whitespace_match(text, at, end);
}

// `piece_end` carries the end of the current piece of the first two splits from one word to the
// next.
std::size_t flint_word_end(std::string_view text, std::size_t begin, std::size_t& piece_end) {
    if (begin >= piece_end) { piece_end = flint_piece_end(text, begin); }
    if (uni::is_number(input_codepoint_at(text, begin).value)) { return piece_end; }
    if (const std::size_t matched = flint_match(text, begin, piece_end);
        matched != std::string_view::npos) {
        return matched;
    }
    // Code points no alternative matches at stay together until one does.
    std::size_t end = begin + input_codepoint_at(text, begin).length;
    while (end < piece_end && flint_match(text, end, piece_end) == std::string_view::npos) {
        end += input_codepoint_at(text, end).length;
    }
    return end;
}

// The end of DeepSeek's word pattern's match at `at` within a piece ending at `end`, its
// alternatives taken in order; npos where none matches.
std::size_t deepseek_match(std::string_view text, std::size_t at, std::size_t end) {
    const auto cp           = [&](std::size_t offset) { return input_codepoint_at(text, offset); };
    const auto ascii_letter = [](std::int32_t value) {
        return (value >= 'A' && value <= 'Z') || (value >= 'a' && value <= 'z');
    };
    const auto ascii_mark = [](std::int32_t value) {
        return value >= 0x21 && value <= 0x7E && !(value >= '0' && value <= '9') &&
               !(value >= 'A' && value <= 'Z') && !(value >= 'a' && value <= 'z');
    };
    const auto punctuation = [](std::int32_t value) {
        return uni::is_punctuation(value) || uni::is_symbol(value);
    };
    const uni::CodepointSpan first = cp(at);
    const std::int32_t c           = first.value;
    const std::size_t after        = at + first.length;
    const std::int32_t next        = after < end ? cp(after).value : -1;
    // [ASCII punctuation][A-Za-z]+
    if (ascii_mark(c) && next >= 0 && ascii_letter(next)) {
        std::size_t word_end = after;
        while (word_end < end && ascii_letter(cp(word_end).value)) {
            word_end += cp(word_end).length;
        }
        return word_end;
    }
    // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+, tried with the prefix first.
    const auto letters = [&](std::size_t from) {
        std::size_t word_end = from;
        while (word_end < end && is_letter_or_mark(cp(word_end).value)) {
            word_end += cp(word_end).length;
        }
        return word_end;
    };
    if (!is_newline(c) && !uni::is_letter(c) && !punctuation(c) && next >= 0 &&
        is_letter_or_mark(next)) {
        return letters(after);
    }
    if (is_letter_or_mark(c)) { return letters(at); }
    //  ?[\p{P}\p{S}]+[\r\n]*
    std::size_t marks = c == ' ' && next >= 0 && punctuation(next) ? after : at;
    if (punctuation(cp(marks).value)) {
        while (marks < end && punctuation(cp(marks).value)) { marks += cp(marks).length; }
        while (marks < end && is_newline(cp(marks).value)) { marks += cp(marks).length; }
        return marks;
    }
    return whitespace_match(text, at, end);
}

// The end of o200k_base's match at `begin` (Inkling 2), its alternatives taken in order: the
// word forms, up to three numbers, a run of anything but whitespace, letters and numbers (a space
// before it, line breaks after it), then whitespace. Some alternative matches at every code point.
std::size_t o200k_word_end(std::string_view text, std::size_t begin, bool tekken,
                           std::size_t& digits_end) {
    constexpr std::size_t none = std::string_view::npos;
    const std::size_t end      = text.size();
    if (const std::size_t word = o200k_word_match(text, begin, end, !tekken); word != none) { return word; }
    const auto cp = [&](std::size_t offset) { return input_codepoint_at(text, offset); };
    const uni::CodepointSpan first = cp(begin);
    // \p{N}{1,3}
    if (uni::is_number(first.value)) {
        // Find a numeric run once. Subsequent groups in this run have three digits.
        int limit = 3;
        if (tekken && begin >= digits_end) {
            digits_end = begin;
            int remainder = 0;
            while (digits_end < end && uni::is_number(cp(digits_end).value)) {
                digits_end += cp(digits_end).length;
                remainder = (remainder + 1) % 3;
            }
            if (remainder) { limit = remainder; }
        }
        std::size_t digits = begin;
        for (int count = 0; count < limit && digits < end && uni::is_number(cp(digits).value);
             ++count) {
            digits += cp(digits).length;
        }
        return digits;
    }
    //  ?[^\s\p{L}\p{N}]+[\r\n/]*: the run takes every '/' after it, so only line breaks remain.
    const auto mark = [](std::int32_t value) {
        return !uni::is_whitespace(value) && !uni::is_letter(value) && !uni::is_number(value);
    };
    const std::size_t after = begin + first.length;
    std::size_t marks       = first.value == ' ' && after < end && mark(cp(after).value) ? after
                                                                                          : begin;
    if (mark(cp(marks).value)) {
        while (marks < end && mark(cp(marks).value)) { marks += cp(marks).length; }
        while (marks < end && is_newline(cp(marks).value)) { marks += cp(marks).length; }
        return marks;
    }
    if (const std::size_t space = whitespace_match(text, begin, end); space != none) {
        return space;
    }
    return after;
}

// Flint's, DeepSeek's or o200k_base's word at `begin`; `piece_end` carries the end of the current
// piece of Flint's and DeepSeek's first two splits from one word to the next.
std::size_t split_word_end(ByteLevelSplit split, std::string_view text, std::size_t begin,
                           std::size_t& piece_end) {
    if (split == ByteLevelSplit::O200k || split == ByteLevelSplit::Tekken) {
        return o200k_word_end(text, begin, split == ByteLevelSplit::Tekken, piece_end);
    }
    if (split == ByteLevelSplit::Flint) { return flint_word_end(text, begin, piece_end); }
    if (begin >= piece_end) { piece_end = flint_piece_end(text, begin); }
    if (uni::is_number(input_codepoint_at(text, begin).value)) { return piece_end; }
    if (const std::size_t matched = deepseek_match(text, begin, piece_end);
        matched != std::string_view::npos) {
        return matched;
    }
    std::size_t end = begin + input_codepoint_at(text, begin).length;
    while (end < piece_end && deepseek_match(text, end, piece_end) == std::string_view::npos) {
        end += input_codepoint_at(text, end).length;
    }
    return end;
}

bool is_stop_token_id(std::span<const int> stop_token_ids, int id) {
    return std::find(stop_token_ids.begin(), stop_token_ids.end(), id) != stop_token_ids.end();
}

struct BpeNode {
    int symbol               = -1;
    int previous             = -1;
    int next                 = -1;
    std::size_t end          = 0;
    std::uint32_t generation = 0;
    bool live                = true;
};

struct BpeCandidate {
    int rank                       = 0;
    int left                       = -1;
    int right                      = -1;
    int result                     = -1;
    std::uint32_t left_generation  = 0;
    std::uint32_t right_generation = 0;
};

struct BpeWordEnd {
    std::size_t normalized_offset = 0;
    std::size_t token_frontier    = 0;
};

struct LaterBpeCandidate {
    bool operator()(const BpeCandidate& lhs, const BpeCandidate& rhs) const noexcept {
        if (lhs.rank != rhs.rank) { return lhs.rank > rhs.rank; }
        return lhs.left > rhs.left;
    }
};

std::array<int, 256> load_byte_token_ids(const std::unordered_map<std::string, int>& token_to_id) {
    static const std::array<std::string, 256> byte_encoder = build_byte_level_encoder();
    std::array<int, 256> ids;
    ids.fill(-1);
    for (std::size_t byte = 0; byte < ids.size(); ++byte) {
        const auto token = token_to_id.find(byte_encoder[byte]);
        if (token != token_to_id.end()) { ids[byte] = token->second; }
    }
    return ids;
}

constexpr std::size_t kShortWordBytes = 16;
// One initial symbol per byte at most, including byte fallback.
constexpr std::size_t kShortSymbols = kShortWordBytes;

// A direct-mapped memo for one immutable run. Keys borrow the run's bytes.
// Keep byte ends even when the caller only needs IDs, so hits can replay
// either kind of encoding without deriving byte lengths from decoded text.
struct PieceEntry {
    const char* data = nullptr;
    int ids[4];
    std::uint8_t ends[4];
    std::uint8_t size  = 0;
    std::uint8_t count = 0;

    bool matches(std::string_view word) const noexcept {
        return size == word.size() && std::string_view(data, size) == word;
    }

    bool append(std::vector<int>& output, std::size_t max_tokens,
                std::vector<std::size_t>* token_ends, std::size_t offset) const {
        for (int i = 0; i < count; ++i) {
            output.push_back(ids[i]);
            if (token_ends) { token_ends->push_back(offset + ends[i]); }
            if (output.size() == max_tokens) { return false; }
        }
        return true;
    }
};

class PieceMemo {
public:
    // No allocation on small runs or short suffixes of reused prefixes.
    explicit PieceMemo(std::size_t bytes) {
        if (bytes >= 4096) { entries_.resize(4096); }
    }

    PieceEntry* slot(std::string_view word) {
        if (entries_.empty() || word.size() > kShortWordBytes) { return nullptr; }
        return &entries_[std::hash<std::string_view>{}(word) & (entries_.size() - 1)];
    }

private:
    std::vector<PieceEntry> entries_;
};

// For short pieces, keep live symbols in input order. Only the two edges
// around a merge can change. Equal ranks pick the first edge, as in the
// heap for long pieces. Each initial end is relative to the piece.
struct ShortPiece {
    int symbols[kShortSymbols];
    std::uint8_t ends[kShortSymbols];
};

template <bool byte_level>
bool append_short_piece(std::vector<int>& ids, std::string_view word, ShortPiece& piece, int count,
                        const BpeMergeTable& merge_rules, std::size_t max_tokens,
                        std::vector<std::size_t>* token_ends, std::size_t offset,
                        PieceEntry* slot) {
    auto& symbols = piece.symbols;
    BpeMergeRule pairs[kShortSymbols];
    int next[kShortSymbols];
    const auto update = [&](int i) {
        if (next[i] == count) { return; }
        const auto* rule = merge_rules.find(merge_pair_key(symbols[i], symbols[next[i]]));
        pairs[i]         = rule ? BpeMergeRule{rule->rank, rule->result} : BpeMergeRule{};
    };
    for (int i = 0; i < count; ++i) {
        next[i] = i + 1;
        if constexpr (byte_level) {
            if (i + 1 < count) {
                const auto a = static_cast<unsigned char>(word[i]);
                const auto b = static_cast<unsigned char>(word[i + 1]);
                if ((a | b) < 128) {
                    pairs[i] = merge_rules.ascii_pair(a, b);
                    continue;
                }
            }
        }
        update(i);
    }
    for (;;) {
        int best = -1, before = -1, previous = -1;
        for (int i = 0; next[i] < count; i = next[i]) {
            if (pairs[i].result >= 0 && (best < 0 || pairs[i].rank < pairs[best].rank)) {
                best   = i;
                before = previous;
            }
            previous = i;
        }
        if (best < 0) { break; }
        symbols[best] = pairs[best].result;
        next[best]    = next[next[best]];
        update(best);
        if (before >= 0) { update(before); }
    }
    const auto end_at = [&](int right) {
        return byte_level ? static_cast<std::uint8_t>(right) : piece.ends[right - 1];
    };
    const auto start = ids.size();
    for (int i = 0; i < count; i = next[i]) {
        const auto end = end_at(next[i]);
        ids.push_back(symbols[i]);
        if (token_ends) { token_ends->push_back(offset + end); }
        if (ids.size() == max_tokens) { return false; }
    }
    const auto length = ids.size() - start;
    if (slot && length <= std::size(slot->ids)) {
        slot->data  = word.data();
        slot->size  = static_cast<std::uint8_t>(word.size());
        slot->count = static_cast<std::uint8_t>(length);
        int i       = 0;
        for (std::size_t j = 0; j < length; ++j) {
            slot->ids[j]  = symbols[i];
            i             = next[i];
            slot->ends[j] = end_at(i);
        }
    }
    return true;
}

// The heap handles long byte-level words and long dependent SentencePiece segments.
bool append_merged_nodes(std::vector<int>& ids, std::vector<BpeNode>& nodes,
                         const BpeMergeTable& merge_rules, std::size_t max_tokens,
                         std::vector<std::size_t>* token_ends, std::size_t offset) {
    std::priority_queue<BpeCandidate, std::vector<BpeCandidate>, LaterBpeCandidate> queue;
    const auto push_candidate = [&](int left) {
        if (left < 0 || !nodes[static_cast<std::size_t>(left)].live) { return; }
        const int right = nodes[static_cast<std::size_t>(left)].next;
        if (right < 0) { return; }
        const BpeMergeEntry* rule =
            merge_rules.find(merge_pair_key(nodes[static_cast<std::size_t>(left)].symbol,
                                            nodes[static_cast<std::size_t>(right)].symbol));
        if (rule == nullptr) { return; }
        queue.push(BpeCandidate{
            .rank             = rule->rank,
            .left             = left,
            .right            = right,
            .result           = rule->result,
            .left_generation  = nodes[static_cast<std::size_t>(left)].generation,
            .right_generation = nodes[static_cast<std::size_t>(right)].generation,
        });
    };
    for (std::size_t index = 0; index + 1 < nodes.size(); ++index) {
        push_candidate(static_cast<int>(index));
    }
    while (!queue.empty()) {
        const BpeCandidate candidate = queue.top();
        queue.pop();
        BpeNode& left  = nodes[static_cast<std::size_t>(candidate.left)];
        BpeNode& right = nodes[static_cast<std::size_t>(candidate.right)];
        if (!left.live || !right.live || left.next != candidate.right ||
            left.generation != candidate.left_generation ||
            right.generation != candidate.right_generation) {
            continue;
        }
        left.symbol = candidate.result;
        left.end    = right.end;
        ++left.generation;
        left.next  = right.next;
        right.live = false;
        ++right.generation;
        if (left.next >= 0) {
            nodes[static_cast<std::size_t>(left.next)].previous = candidate.left;
        }
        push_candidate(left.previous);
        push_candidate(candidate.left);
    }
    for (int node = nodes.empty() ? -1 : 0; node >= 0;
         node     = nodes[static_cast<std::size_t>(node)].next) {
        ids.push_back(nodes[static_cast<std::size_t>(node)].symbol);
        if (token_ends != nullptr) {
            token_ends->push_back(offset + nodes[static_cast<std::size_t>(node)].end);
        }
        if (ids.size() == max_tokens) { return false; }
    }
    return true;
}

bool append_long_word(std::vector<int>& ids, std::string_view word,
                      const BpeMergeTable& merge_rules, const std::array<int, 256>& byte_token_ids,
                      std::size_t max_tokens, std::vector<std::size_t>* token_ends,
                      std::size_t offset) {
    std::vector<BpeNode> nodes(word.size());
    for (std::size_t index = 0; index < word.size(); ++index) {
        const unsigned char byte = static_cast<unsigned char>(word[index]);
        const int symbol         = byte_token_ids[byte];
        if (symbol < 0) {
            throw std::invalid_argument(
                "Tokenizer::encode produced byte symbol outside vocabulary");
        }
        nodes[index] = BpeNode{.symbol   = symbol,
                               .previous = index == 0 ? -1 : static_cast<int>(index - 1),
                               .next = index + 1 == word.size() ? -1 : static_cast<int>(index + 1),
                               .end  = index + 1};
    }

    return append_merged_nodes(ids, nodes, merge_rules, max_tokens, token_ends, offset);
}

// `offset` is where `normalized` starts in the run whose token_ends and word_ends it extends. With
// `whole_words` (model.ignore_merges), a word whose byte symbols the vocabulary holds whole is
// that one token. Keep word frontiers relative to the run so a prefix can be copied as is.
bool append_normalized_bpe_ids(std::vector<int>& ids, std::string_view normalized,
                               ByteLevelSplit split, const BpeMergeTable& merge_rules,
                               const std::array<int, 256>& byte_token_ids,
                               const WholeWords* whole_words, std::size_t max_tokens,
                               std::vector<std::size_t>* token_ends,
                               std::vector<BpeWordEnd>* word_ends, std::size_t offset,
                               std::size_t token_base) {
    if (normalized.empty()) { return true; }
    if (ids.size() == max_tokens) { return false; }

    PieceMemo memo(normalized.size());
    std::size_t piece_end = 0;
    for (std::size_t begin = 0; begin < normalized.size();) {
        const std::size_t end = split == ByteLevelSplit::Qwen
                                    ? qwen_word_end(normalized, begin)
                                    : split_word_end(split, normalized, begin, piece_end);
        const std::string_view word(normalized.data() + begin, end - begin);
        const int single = word.size() == 1
                               ? byte_token_ids[static_cast<unsigned char>(word.front())]
                           : whole_words != nullptr ? whole_words->find(word)
                                                    : -1;
        if (single >= 0) {
            ids.push_back(single);
            if (token_ends != nullptr) { token_ends->push_back(offset + end); }
            if (ids.size() == max_tokens) { return false; }
        } else if (word.size() <= kShortWordBytes) {
            auto* slot = memo.slot(word);
            if (slot && slot->matches(word)) {
                if (!slot->append(ids, max_tokens, token_ends, offset + begin)) { return false; }
            } else {
                ShortPiece piece;
                for (std::size_t i = 0; i < word.size(); ++i) {
                    piece.symbols[i] = byte_token_ids[static_cast<unsigned char>(word[i])];
                    if (piece.symbols[i] < 0) {
                        throw std::invalid_argument(
                            "Tokenizer::encode produced byte symbol outside vocabulary");
                    }
                }
                if (!append_short_piece<true>(ids, word, piece, static_cast<int>(word.size()),
                                              merge_rules, max_tokens, token_ends, offset + begin,
                                              slot)) {
                    return false;
                }
            }
        } else if (!append_long_word(ids, word, merge_rules, byte_token_ids, max_tokens, token_ends,
                                     offset + begin)) {
            return false;
        }
        if (word_ends != nullptr) {
            word_ends->push_back(BpeWordEnd{.normalized_offset = offset + end,
                                            .token_frontier    = ids.size() - token_base});
        }
        begin = end;
    }
    return true;
}

struct IndexedByteBoundary {
    std::size_t offset = 0;
    std::size_t index  = 0;
};

// ---- SentencePiece-style BPE (Gemma 4) ----------------------------------------------------------

constexpr std::string_view kSentencePieceSpace = "\xe2\x96\x81"; // U+2581

bool is_sentencepiece(const Json& root) {
    if (!root.contains("normalizer") || !root["normalizer"].is_object()) { return false; }
    const Json& normalizer = root["normalizer"];
    return normalizer.value("type", std::string{}) == "Replace" &&
           normalizer.contains("pattern") && normalizer["pattern"].is_object() &&
           normalizer["pattern"].value("String", std::string{}) == " " &&
           normalizer.value("content", std::string{}) == kSentencePieceSpace;
}

// Every <0xXX> token of the vocabulary, by byte.
std::array<int, 256> load_byte_fallback_ids(const std::unordered_map<std::string, int>& token_to_id) {
    std::array<int, 256> ids;
    ids.fill(-1);
    for (int byte = 0; byte < 256; ++byte) {
        char name[8];
        std::snprintf(name, sizeof(name), "<0x%02X>", byte);
        const auto found = token_to_id.find(name);
        if (found != token_to_id.end()) { ids[static_cast<std::size_t>(byte)] = found->second; }
    }
    return ids;
}

// A vocabulary entry's bytes: <0xXX> is that byte, U+2581 is a space.
std::string decode_sentencepiece_token(std::string_view token) {
    if (token.size() == 6 && token.starts_with("<0x") && token.back() == '>') {
        unsigned value = 0;
        const auto [end, error] =
            std::from_chars(token.data() + 3, token.data() + 5, value, 16);
        if (error == std::errc{} && end == token.data() + 5) {
            return std::string(1, static_cast<char>(value));
        }
    }
    std::string out;
    out.reserve(token.size());
    for (std::size_t i = 0; i < token.size();) {
        if (token.compare(i, kSentencePieceSpace.size(), kSentencePieceSpace) == 0) {
            out.push_back(' ');
            i += kSentencePieceSpace.size();
        } else {
            out.push_back(token[i++]);
        }
    }
    return out;
}

// BPE over the code points of one ordinary run, with spaces replaced by U+2581. `ends` receives
// each token's end in the run's original bytes.
bool append_sentencepiece_ids(std::vector<int>& ids, std::string_view text,
                              const BpeMergeTable& merge_rules, const SentencePieceSymbols& symbols,
                              const std::array<int, 256>& byte_ids, std::size_t max_tokens,
                              std::vector<std::size_t>* ends) {
    if (text.empty()) { return true; }
    if (ids.size() == max_tokens) { return false; }
    PieceMemo memo(text.size());
    ShortPiece piece;
    std::vector<BpeNode> nodes;
    std::size_t start = 0;
    int count         = 0;
    const auto push   = [&](int id, std::size_t end) {
        if (count < static_cast<int>(kShortSymbols)) {
            piece.symbols[count] = id;
            // Each of the first 16 symbols spans at most four input bytes.
            piece.ends[count++] = static_cast<std::uint8_t>(end - start);
            return;
        }
        if (nodes.empty()) {
            for (int i = 0; i < count; ++i) {
                nodes.push_back(BpeNode{.symbol = piece.symbols[i], .end = piece.ends[i]});
            }
        }
        nodes.push_back(BpeNode{.symbol = id, .end = end - start});
    };
    const auto flush = [&](std::size_t end) {
        const auto word = text.substr(start, end - start);
        if (!nodes.empty()) {
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                nodes[i].previous = i == 0 ? -1 : static_cast<int>(i - 1);
                nodes[i].next     = i + 1 == nodes.size() ? -1 : static_cast<int>(i + 1);
            }
            append_merged_nodes(ids, nodes, merge_rules, max_tokens, ends, start);
            nodes.clear();
        } else if (count == 1) {
            ids.push_back(piece.symbols[0]);
            if (ends) { ends->push_back(end); }
        } else {
            auto* slot = memo.slot(word);
            if (slot && slot->matches(word)) {
                slot->append(ids, max_tokens, ends, start);
            } else {
                append_short_piece<false>(ids, word, piece, count, merge_rules, max_tokens, ends,
                                          start, slot);
            }
        }
        count = 0;
        start = end;
    };

    unsigned char last = 0;
    for (std::size_t begin = 0; begin < text.size();) {
        const uni::CodepointSpan cp = input_codepoint_at(text, begin);
        const std::size_t end       = begin + cp.length;
        const int id                = symbols.find(cp.value);
        // Use the spelling in model.vocab, including the angle brackets
        // of <0xXX>. Never split a fallback sequence inside a code point.
        const auto spelling = id < 0            ? std::string_view("<0xXX>")
                              : cp.value == ' ' ? kSentencePieceSpace
                                                : text.substr(begin, cp.length);
        if (begin && ids.size() < max_tokens && !symbols.may_join(last, spelling.front())) {
            flush(begin);
        }
        last = spelling.back();
        // Validate the entire run even when an earlier piece reached the cap.
        if (id >= 0) {
            if (ids.size() < max_tokens) { push(id, end); }
        } else {
            for (std::size_t b = begin; b < end; ++b) {
                const int symbol = byte_ids[static_cast<unsigned char>(text[b])];
                if (symbol < 0) {
                    throw std::invalid_argument("Tokenizer::encode found no byte-fallback token");
                }
                if (ids.size() < max_tokens) { push(symbol, b + 1); }
            }
        }
        begin = end;
    }
    if (count) { flush(text.size()); }
    return ids.size() < max_tokens;
}

// The SentencePiece form of append_ordinary_text: a requested boundary is exact where a token
// ends there, else it falls back to the run's start.
bool append_sentencepiece_text(BoundaryEncodedText& encoded, std::string_view text,
                               std::size_t text_offset,
                               std::span<const IndexedByteBoundary> boundaries,
                               const BpeMergeTable& merge_rules,
                               const SentencePieceSymbols& symbols,
                               const std::array<int, 256>& byte_ids, std::size_t max_tokens) {
    const std::size_t token_base = encoded.input_ids.size();
    std::vector<std::size_t> ends;
    const bool complete =
        append_sentencepiece_ids(encoded.input_ids, text, merge_rules, symbols, byte_ids,
                                 max_tokens, boundaries.empty() ? nullptr : &ends);
    for (const IndexedByteBoundary boundary : boundaries) {
        const std::size_t local = boundary.offset - text_offset;
        if (local == 0) {
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = token_base, .stable_frontier = token_base};
            continue;
        }
        const auto at = std::find(ends.begin(), ends.end(), local);
        if (at != ends.end()) {
            const std::size_t frontier = token_base + std::size_t(at - ends.begin()) + 1;
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
        } else {
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = std::nullopt, .stable_frontier = token_base};
        }
    }
    return complete;
}

// A remembered ordinary run (the text between added tokens): its text as written and its tokens. A
// byte-level run of kKeptRunBytes normalized bytes or more also keeps its normalized text, each
// token's and each word's end in that text, and the tokens before each word end: a prefix source.
struct OrdinaryRun {
    std::string text;
    std::vector<int> ids;
    std::string normalized;
    std::vector<std::size_t> token_ends;
    std::vector<BpeWordEnd> word_ends;
};

// Where a run continues a prefix source: its first `words` words are the source's, which end at
// `offset`.
struct RunReuse {
    std::shared_ptr<const OrdinaryRun> run;
    std::size_t words  = 0;
    std::size_t offset = 0;
};

// Runs of this many bytes or more are remembered, within this many bytes of remembered runs.
constexpr std::size_t kRememberedRunBytes = 64;
constexpr std::size_t kRememberedBytes    = 64ULL << 20;
// Byte-level runs of this many normalized bytes or more are prefix sources; a run searches the
// kKeptRuns most recently used ones.
constexpr std::size_t kKeptRunBytes = 4096;
constexpr std::size_t kKeptRuns     = 8;
// The bytes past a word's end that decide where it ends: the code point there (qwen_word_end
// reads one past a word, past a whitespace run's last, and two past an apostrophe).
constexpr std::size_t kWordLookaheadBytes = 4;

// Whether a word that ends before `next` ends there whatever follows `next`. Qwen's words end
// before anything but whitespace that way. A Flint word can end inside a run of letters by a
// capital that a lower-case letter further on would have joined to it, so only a number, a CJK
// ideograph or kana, punctuation or a symbol decide it alone; the same decide a DeepSeek word.
bool reusable_word_end(ByteLevelSplit split, std::int32_t next) noexcept {
    if (split == ByteLevelSplit::Qwen) { return !uni::is_whitespace(next); }
    // A longer numeric suffix can change every earlier group of that number.
    if (split == ByteLevelSplit::Tekken) { return uni::is_punctuation(next) || uni::is_symbol(next); }
    // o200k_base has no CJK split: an ideograph or kana is a letter its word may continue with.
    if (split == ByteLevelSplit::O200k) {
        return uni::is_number(next) || uni::is_punctuation(next) || uni::is_symbol(next);
    }
    return uni::is_number(next) || is_flint_cjk(next) || uni::is_punctuation(next) ||
           uni::is_symbol(next);
}

std::size_t remembered_bytes(const OrdinaryRun& run) noexcept {
    return sizeof(OrdinaryRun) + run.text.size() + run.normalized.size() +
           run.ids.size() * sizeof(int) + run.token_ends.size() * sizeof(std::size_t) +
           run.word_ends.size() * sizeof(BpeWordEnd);
}

} // namespace

void BpeMergeTable::index_ascii(const std::array<int, 256>& byte_ids) {
    ascii_pairs_.resize(128 * 128);
    for (int a = 0; a < 128; ++a) {
        for (int b = 0; b < 128; ++b) {
            if (byte_ids[a] < 0 || byte_ids[b] < 0) { continue; }
            if (const auto* rule = find(merge_pair_key(byte_ids[a], byte_ids[b]))) {
                ascii_pairs_[a * 128 + b] = {rule->rank, rule->result};
            }
        }
    }
}

// The tokenizer's remembered ordinary runs, the most recently used first, the least recently used
// dropped past kRememberedBytes. A run equal to a remembered one takes its tokens whole: a
// conversation resends its earlier messages with every turn. A byte-level run that starts with a
// prefix source's text takes the source's words up to a word end both texts decide alike, and
// encodes only the rest: the prompts of one decision request share their state, and a message
// can grow from one request to the next.
class OrdinaryRunCache {
public:
    [[nodiscard]] std::shared_ptr<const OrdinaryRun> find_exact(std::string_view text) {
        // An immediate repeat already has its candidate. Compare the bytes
        // outside the lock and skip a full second pass to hash a long run.
        if (text.size() >= kKeptRunBytes) {
            std::shared_ptr<const OrdinaryRun> recent;
            {
                const std::lock_guard lock(mutex_);
                if (!order_.empty()) { recent = order_.front().run; }
            }
            if (recent && recent->text == text) { return recent; }
        }
        const std::size_t hash = std::hash<std::string_view>{}(text);
        const std::lock_guard lock(mutex_);
        const auto [first, last] = by_hash_.equal_range(hash);
        for (auto at = first; at != last; ++at) {
            if (at->second->run->text == text) {
                order_.splice(order_.begin(), order_, at->second);
                return at->second->run;
            }
        }
        return nullptr;
    }

    [[nodiscard]] std::optional<RunReuse> find(std::string_view normalized,
                                               ByteLevelSplit split) const {
        std::shared_ptr<const OrdinaryRun> best;
        std::size_t common = 0;
        {
            const std::lock_guard lock(mutex_);
            std::size_t searched = 0;
            for (const Entry& entry : order_) {
                const OrdinaryRun& run = *entry.run;
                if (run.normalized.empty()) { continue; }
                const std::size_t limit = std::min(run.normalized.size(), normalized.size());
                const auto first =
                    std::mismatch(normalized.begin(), normalized.begin() + std::ptrdiff_t(limit),
                                  run.normalized.begin())
                        .first;
                const auto shared = static_cast<std::size_t>(first - normalized.begin());
                if (shared > common) {
                    common = shared;
                    best   = entry.run;
                }
                if (++searched == kKeptRuns) { break; }
            }
        }
        if (!best || common < kWordLookaheadBytes) { return std::nullopt; }
        // The last word end whose next code point lies within the shared text and decides it:
        // every word before it ends where it does in both texts, a whitespace run included, since
        // such a run stops before that code point.
        const auto& ends = best->word_ends;
        auto at          = std::upper_bound(
            ends.begin(), ends.end(), common - kWordLookaheadBytes,
            [](std::size_t bound, const BpeWordEnd& end) { return bound < end.normalized_offset; });
        while (at != ends.begin()) {
            --at;
            const std::size_t offset = at->normalized_offset;
            if (offset == 0) { break; }
            if (reusable_word_end(split, input_codepoint_at(normalized, offset).value)) {
                return RunReuse{.run    = std::move(best),
                                .words  = static_cast<std::size_t>(at - ends.begin()) + 1,
                                .offset = offset};
            }
        }
        return std::nullopt;
    }

    void keep(std::shared_ptr<const OrdinaryRun> run) {
        const std::size_t hash  = std::hash<std::string_view>{}(run->text);
        const std::size_t bytes = remembered_bytes(*run);
        if (bytes > kRememberedBytes) { return; }
        const std::lock_guard lock(mutex_);
        const auto [first, last] = by_hash_.equal_range(hash);
        for (auto at = first; at != last; ++at) {
            // Another request encoded the same run meanwhile.
            if (at->second->run->text == run->text) {
                order_.splice(order_.begin(), order_, at->second);
                return;
            }
        }
        while (!order_.empty() && bytes_ + bytes > kRememberedBytes) {
            drop(std::prev(order_.end()));
        }
        order_.push_front(Entry{.run = std::move(run), .hash = hash, .bytes = bytes});
        by_hash_.emplace(hash, order_.begin());
        bytes_ += bytes;
    }

private:
    struct Entry {
        std::shared_ptr<const OrdinaryRun> run;
        std::size_t hash  = 0;
        std::size_t bytes = 0;
    };

    using Order = std::list<Entry>;

    void drop(Order::iterator at) {
        const auto [first, last] = by_hash_.equal_range(at->hash);
        for (auto it = first; it != last; ++it) {
            if (it->second == at) {
                by_hash_.erase(it);
                break;
            }
        }
        bytes_ -= at->bytes;
        order_.erase(at);
    }

    mutable std::mutex mutex_;
    Order order_;
    std::unordered_multimap<std::size_t, Order::iterator> by_hash_;
    std::size_t bytes_ = 0;
};

namespace {

// Appends a remembered run's tokens for a run whose boundaries all lie at its ends, when they stay
// below max_tokens; otherwise the caller encodes the run, which stops at the limit as before.
bool append_remembered(BoundaryEncodedText& encoded, const OrdinaryRun& run,
                       std::size_t text_offset, std::span<const IndexedByteBoundary> boundaries,
                       std::size_t max_tokens) {
    const std::size_t token_base = encoded.input_ids.size();
    if (token_base + run.ids.size() >= max_tokens) { return false; }
    encoded.input_ids.insert(encoded.input_ids.end(), run.ids.begin(), run.ids.end());
    const std::size_t token_end = encoded.input_ids.size();
    for (const IndexedByteBoundary boundary : boundaries) {
        const std::size_t frontier = boundary.offset == text_offset ? token_base : token_end;
        encoded.boundaries[boundary.index] =
            TokenBoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
    }
    return true;
}

// A SentencePiece run: a remembered run's tokens, or append_sentencepiece_text's, remembered.
bool append_sentencepiece_run(BoundaryEncodedText& encoded, std::string_view text,
                              std::size_t text_offset,
                              std::span<const IndexedByteBoundary> boundaries,
                              const BpeMergeTable& merge_rules, const SentencePieceSymbols& symbols,
                              const std::array<int, 256>& byte_ids, std::size_t max_tokens,
                              OrdinaryRunCache* cache) {
    const bool remembered = cache != nullptr && text.size() >= kRememberedRunBytes;
    const bool whole =
        std::none_of(boundaries.begin(), boundaries.end(), [&](IndexedByteBoundary boundary) {
            const std::size_t local = boundary.offset - text_offset;
            return local != 0 && local != text.size();
        });
    if (remembered && whole) {
        if (const auto run = cache->find_exact(text);
            run && append_remembered(encoded, *run, text_offset, boundaries, max_tokens)) {
            return true;
        }
    }
    const std::size_t token_base = encoded.input_ids.size();
    const bool complete = append_sentencepiece_text(encoded, text, text_offset, boundaries,
                                                    merge_rules, symbols, byte_ids, max_tokens);
    if (remembered && complete) {
        auto run  = std::make_shared<OrdinaryRun>();
        run->text = std::string(text);
        run->ids.assign(encoded.input_ids.begin() + std::ptrdiff_t(token_base),
                        encoded.input_ids.end());
        cache->keep(std::move(run));
    }
    return complete;
}

bool append_ordinary_text(BoundaryEncodedText& encoded, std::string_view text,
                          std::size_t text_offset, std::span<const IndexedByteBoundary> boundaries,
                          bool nfc, ByteLevelSplit split, const BpeMergeTable& merge_rules,
                          const std::array<int, 256>& byte_token_ids, const WholeWords* whole_words,
                          std::size_t max_tokens, OrdinaryRunCache* cache) {
    const std::size_t token_base = encoded.input_ids.size();
    if (text.empty()) {
        for (const IndexedByteBoundary boundary : boundaries) {
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = token_base, .stable_frontier = token_base};
        }
        return true;
    }

    const bool has_internal_boundary =
        std::any_of(boundaries.begin(), boundaries.end(), [&](IndexedByteBoundary boundary) {
            const std::size_t local = boundary.offset - text_offset;
            return local != 0 && local != text.size();
        });
    const bool remembered = cache != nullptr && text.size() >= kRememberedRunBytes;
    if (remembered && !has_internal_boundary) {
        if (const auto run = cache->find_exact(text);
            run && append_remembered(encoded, *run, text_offset, boundaries, max_tokens)) {
            return true;
        }
    }

    const auto normalize = [nfc](std::string_view raw) {
        return nfc ? uni::normalize_nfc(raw) : std::string(raw);
    };
    const std::string normalized = normalize(text);
    const bool kept              = cache != nullptr && normalized.size() >= kKeptRunBytes;
    const bool ends              = has_internal_boundary || kept;
    std::vector<std::size_t> token_ends;
    std::vector<BpeWordEnd> word_ends;
    if (ends) { token_ends.reserve(normalized.size() / 2); }
    // The words a prefix source shares with this run come from it.
    std::size_t restart = 0;
    if (kept) {
        if (const std::optional<RunReuse> reuse = cache->find(normalized, split)) {
            const OrdinaryRun& run   = *reuse->run;
            const std::size_t tokens = run.word_ends[reuse->words - 1].token_frontier;
            if (token_base + tokens < max_tokens) {
                encoded.input_ids.insert(encoded.input_ids.end(), run.ids.begin(),
                                         run.ids.begin() + std::ptrdiff_t(tokens));
                token_ends.assign(run.token_ends.begin(),
                                  run.token_ends.begin() + std::ptrdiff_t(tokens));
                // Leave room for a short continuation without doubling a large prefix.
                const std::size_t suffix = normalized.size() - reuse->offset;
                word_ends.reserve(reuse->words + std::min(reuse->words, suffix));
                word_ends.assign(run.word_ends.begin(),
                                 run.word_ends.begin() + std::ptrdiff_t(reuse->words));
                restart = reuse->offset;
            }
        }
    }
    if (!append_normalized_bpe_ids(encoded.input_ids, std::string_view(normalized).substr(restart),
                                   split, merge_rules, byte_token_ids, whole_words, max_tokens,
                                   ends ? &token_ends : nullptr, ends ? &word_ends : nullptr,
                                   restart, token_base)) {
        return false;
    }
    const std::size_t token_end = encoded.input_ids.size();
    if (remembered || kept) {
        auto run  = std::make_shared<OrdinaryRun>();
        run->text = std::string(text);
        run->ids.assign(encoded.input_ids.begin() + std::ptrdiff_t(token_base),
                        encoded.input_ids.end());
        if (kept) {
            run->normalized = normalized;
            run->token_ends = token_ends;
            run->word_ends  = word_ends;
        }
        cache->keep(std::move(run));
    }
    if (!has_internal_boundary) {
        for (const IndexedByteBoundary boundary : boundaries) {
            const std::size_t frontier = boundary.offset == text_offset ? token_base : token_end;
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
        }
        return true;
    }

    std::vector<std::size_t> normalized_boundaries(boundaries.size());
    std::string independently_normalized;
    independently_normalized.reserve(normalized.size());
    std::size_t raw_begin = 0;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t raw_end = boundaries[request].offset - text_offset;
        if (raw_end != raw_begin) {
            independently_normalized += normalize(text.substr(raw_begin, raw_end - raw_begin));
            raw_begin = raw_end;
        }
        normalized_boundaries[request] = independently_normalized.size();
    }
    if (raw_begin != text.size()) {
        independently_normalized += normalize(text.substr(raw_begin));
    }

    if (independently_normalized != normalized) {
        // A requested marker splits a canonical-composition sequence. The full token stream stays
        // authoritative; conservatively retain only the preceding added-token/ordinary boundary.
        for (const IndexedByteBoundary boundary : boundaries) {
            const std::size_t local = boundary.offset - text_offset;
            if (local == 0 || local == text.size()) {
                const std::size_t frontier = local == 0 ? token_base : token_end;
                encoded.boundaries[boundary.index] =
                    TokenBoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
            } else {
                encoded.boundaries[boundary.index] = TokenBoundaryResult{
                    .exact_frontier = std::nullopt, .stable_frontier = token_base};
            }
        }
        return true;
    }

    std::size_t token_cursor    = 0;
    std::size_t word_cursor     = 0;
    std::size_t stable_frontier = token_base;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t normalized_boundary = normalized_boundaries[request];
        while (token_cursor < token_ends.size() &&
               token_ends[token_cursor] <= normalized_boundary) {
            ++token_cursor;
        }
        while (word_cursor < word_ends.size() &&
               word_ends[word_cursor].normalized_offset <= normalized_boundary) {
            stable_frontier = token_base + word_ends[word_cursor].token_frontier;
            ++word_cursor;
        }
        const bool exact =
            normalized_boundary == 0 ||
            (token_cursor != 0 && token_ends[token_cursor - 1] == normalized_boundary);
        const std::size_t frontier                    = token_base + token_cursor;
        encoded.boundaries[boundaries[request].index] = TokenBoundaryResult{
            .exact_frontier  = exact ? std::optional<std::size_t>(frontier) : std::nullopt,
            .stable_frontier = stable_frontier};
    }
    return true;
}

// Appends the tokens a model sampled for this run, when they spell its text and stay below
// max_tokens. A boundary inside the run is exact at a token's end; ahead of it only the run's start
// is stable, since the tokens after it do not follow from the text alone.
bool append_sampled(BoundaryEncodedText& encoded, const TokenizerVocabulary& vocabulary,
                    std::span<const int> tokens, std::string_view text, std::size_t text_offset,
                    std::span<const IndexedByteBoundary> boundaries, std::size_t max_tokens);

} // namespace

// Parsed vocabulary and merge tables contain no references to the JSON assets.
struct TokenizerVocabulary {
    explicit TokenizerVocabulary(TokenizerResources resources);
    void load_sentencepiece(const nlohmann::json& root, const nlohmann::json& config,
                            const nlohmann::json& model, TokenizerResources resources);

    void index_added_token(std::size_t index);

    std::shared_ptr<const SentencePieceSymbols> sentencepiece_;
    // Byte-level: whether ordinary text is NFC-normalized first, and how it splits into words.
    bool nfc_             = true;
    ByteLevelSplit split_ = ByteLevelSplit::Qwen;
    // model.ignore_merges: a word the vocabulary holds whole is that token, before any merge.
    std::shared_ptr<const WholeWords> whole_words_;
    std::vector<std::string> decoded_token_bytes_;
    std::vector<bool> valid_token_ids_;
    std::vector<bool> special_token_ids_;
    std::vector<bool> added_token_ids_;
    BpeMergeTable bpe_merge_rules_;
    std::array<int, 256> byte_token_ids_{};
    std::vector<AddedToken> added_tokens_;
    std::string added_initials_;
    std::array<bool, 256> added_second_bytes_{};
    std::array<std::vector<std::size_t>, 256> added_token_candidates_;
    std::vector<int> default_stop_token_ids_;
};

void TokenizerVocabulary::index_added_token(std::size_t index) {
    const std::string& content = added_tokens_[index].content;
    if (content.empty()) { return; }
    const auto id = static_cast<std::size_t>(added_tokens_[index].id);
    if (id >= added_token_ids_.size()) { added_token_ids_.resize(id + 1); }
    added_token_ids_[id] = true;
    auto& candidates = added_token_candidates_[static_cast<unsigned char>(content.front())];
    if (candidates.empty()) { added_initials_.push_back(content.front()); }
    candidates.push_back(index);
    // A one-byte token can precede any byte. Otherwise reject impossible second
    // bytes before comparing the candidates, which can number in the thousands.
    if (content.size() == 1) {
        added_second_bytes_.fill(true);
    } else {
        added_second_bytes_[static_cast<unsigned char>(content[1])] = true;
    }
}

TokenizerVocabulary::TokenizerVocabulary(TokenizerResources resources) {
    if (resources.tokenizer_json.empty() || resources.tokenizer_config_json.empty() ||
        resources.generation_config_json.empty()) {
        throw std::invalid_argument("embedded tokenizer resources are empty");
    }
    constexpr std::string_view tokenizer_label        = "tokenizer.json";
    constexpr std::string_view tokenizer_config_label = "tokenizer_config.json";
    const Json root = read_json_asset(resources.tokenizer_json, tokenizer_label);
    const Json tokenizer_config =
        read_json_asset(resources.tokenizer_config_json, tokenizer_config_label);
    const Json& model = require_object_field(root, "model", tokenizer_label);
    if (is_sentencepiece(root)) {
        load_sentencepiece(root, tokenizer_config, model, resources);
        return;
    }
    const ByteLevelPipeline pipeline = validate_pipeline(root, model);
    nfc_                             = pipeline.nfc;
    split_                           = pipeline.split;

    VocabMetadata vocab_metadata = load_vocab(model, tokenizer_label);
    added_tokens_                = load_added_tokens(root, tokenizer_label, vocab_metadata, nfc_);
    merge_added_tokens_decoder(tokenizer_config, tokenizer_config_label, vocab_metadata,
                               added_tokens_, nfc_);
    decoded_token_bytes_ = std::move(vocab_metadata.id_to_token);
    valid_token_ids_     = vocab_metadata.occupied_ids;
    for (std::size_t index = 0; index < added_tokens_.size(); ++index) { index_added_token(index); }
    if (valid_token_ids_.size() < decoded_token_bytes_.size()) {
        valid_token_ids_.resize(decoded_token_bytes_.size());
    }
    std::vector<bool> added_token_ids(decoded_token_bytes_.size());
    special_token_ids_.resize(decoded_token_bytes_.size());
    for (const AddedToken& token : added_tokens_) {
        const auto index             = static_cast<std::size_t>(token.id);
        valid_token_ids_.at(index)   = true;
        added_token_ids.at(index)    = true;
        special_token_ids_.at(index) = token.special;
    }
    auto words = pipeline.whole_words
                     ? std::make_shared<WholeWords>(vocab_metadata.token_to_id.size())
                     : nullptr;
    for (std::size_t index = 0; index < decoded_token_bytes_.size(); ++index) {
        if (!valid_token_ids_[index]) { continue; }
        const int id = static_cast<int>(index);
        auto& token  = decoded_token_bytes_[index];
        if (!added_token_ids[index]) {
            token = decode_byte_level_token(token, id);
            if (words) { words->insert(id, token); }
        } else if (words && vocab_metadata.has_id(id)) {
            words->insert(id, decode_byte_level_token(token, id, true));
        }
    }
    whole_words_     = std::move(words);
    bpe_merge_rules_ = load_bpe_merge_rules(model, tokenizer_label, vocab_metadata.token_to_id);
    byte_token_ids_  = load_byte_token_ids(vocab_metadata.token_to_id);
    bpe_merge_rules_.index_ascii(byte_token_ids_);
    default_stop_token_ids_ = load_default_stop_token_ids(resources.generation_config_json);
}

void TokenizerVocabulary::load_sentencepiece(const nlohmann::json& root,
                                             const nlohmann::json& config,
                                             const nlohmann::json& model,
                                             TokenizerResources resources) {
    constexpr std::string_view label = "tokenizer.json";
    if (model.value("byte_fallback", false) != true) {
        throw std::invalid_argument("SentencePiece tokenizer.json must use byte fallback");
    }
    VocabMetadata vocab = load_vocab(model, label);
    decoded_token_bytes_.resize(vocab.id_to_token.size());
    for (std::size_t id = 0; id < vocab.id_to_token.size(); ++id) {
        decoded_token_bytes_[id] = decode_sentencepiece_token(vocab.id_to_token[id]);
    }
    auto symbols = std::make_shared<SentencePieceSymbols>(vocab.id_to_token);
    valid_token_ids_ = std::move(vocab.occupied_ids);
    // Added tokens may repeat a vocabulary entry (<bos>, <eos>, ...); their content is matched in
    // the input text and decodes as itself.
    const auto add = [&](AddedToken token) {
        const auto index = static_cast<std::size_t>(token.id);
        if (index >= decoded_token_bytes_.size()) {
            decoded_token_bytes_.resize(index + 1);
            valid_token_ids_.resize(index + 1, false);
        }
        for (const AddedToken& existing : added_tokens_) {
            if (existing.id == token.id) { return; }
        }
        decoded_token_bytes_[index] = token.content;
        valid_token_ids_[index]     = true;
        added_tokens_.push_back(std::move(token));
    };
    if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
        for (const Json& item : root["added_tokens"]) { add(parse_added_token(item, label)); }
    }
    if (config.contains("added_tokens_decoder") && config["added_tokens_decoder"].is_object()) {
        for (const auto& item : config["added_tokens_decoder"].items()) {
            const int id = parse_added_token_decoder_id(item.key(), "tokenizer_config.json");
            add(parse_added_token_decoder_entry(id, item.value(), "tokenizer_config.json"));
        }
    }
    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const AddedToken& lhs, const AddedToken& rhs) { return lhs.id < rhs.id; });
    // Longest content first among candidates sharing a first byte, so "<|tool_call>" wins over a
    // shorter added token it starts with.
    std::vector<std::size_t> order(added_tokens_.size());
    for (std::size_t i = 0; i < order.size(); ++i) { order[i] = i; }
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return added_tokens_[a].content.size() > added_tokens_[b].content.size();
    });
    for (const std::size_t index : order) { index_added_token(index); }
    special_token_ids_.assign(decoded_token_bytes_.size(), false);
    for (const AddedToken& token : added_tokens_) {
        special_token_ids_[static_cast<std::size_t>(token.id)] = token.special;
    }
    bpe_merge_rules_        = load_bpe_merge_rules(model, label, vocab.token_to_id, symbols.get());
    sentencepiece_          = std::move(symbols);
    byte_token_ids_         = load_byte_fallback_ids(vocab.token_to_id);
    default_stop_token_ids_ = load_default_stop_token_ids(resources.generation_config_json);
}

namespace {

struct KeptVocabulary {
    std::string tokenizer_json, tokenizer_config_json, generation_config_json;
    std::once_flag once;
    std::shared_ptr<const TokenizerVocabulary> vocabulary;

    explicit KeptVocabulary(const TokenizerResources& resources)
        : tokenizer_json(resources.tokenizer_json),
          tokenizer_config_json(resources.tokenizer_config_json),
          generation_config_json(resources.generation_config_json) {}

    [[nodiscard]] bool holds(const TokenizerResources& resources) const {
        return tokenizer_json == resources.tokenizer_json &&
               tokenizer_config_json == resources.tokenizer_config_json &&
               generation_config_json == resources.generation_config_json;
    }
};

std::shared_ptr<KeptVocabulary> kept_vocabulary(const TokenizerResources& resources) {
    static std::mutex mutex;
    static std::array<std::shared_ptr<KeptVocabulary>, 2> entries;
    static std::size_t next = 0;

    // Release the evicted assets and vocabulary after unlocking. An outstanding build keeps its own
    // reference, and loaded models retain only the vocabulary.
    std::shared_ptr<KeptVocabulary> retired;
    const std::lock_guard lock(mutex);
    for (const auto& entry : entries) {
        if (entry && entry->holds(resources)) { return entry; }
    }
    auto entry = std::make_shared<KeptVocabulary>(resources);
    retired    = std::exchange(entries[next], entry);
    next       = (next + 1) % entries.size();
    return entry;
}

std::shared_ptr<const TokenizerVocabulary> shared_vocabulary(TokenizerResources resources) {
    const auto entry = kept_vocabulary(resources);
    // Concurrent loads that find this entry wait for its build. Other assets can build in parallel.
    std::call_once(entry->once, [&] {
        entry->vocabulary = std::make_shared<const TokenizerVocabulary>(TokenizerResources{
            entry->tokenizer_json, entry->tokenizer_config_json, entry->generation_config_json});
    });
    return entry->vocabulary;
}

} // namespace

Tokenizer::Tokenizer(TokenizerResources resources)
    : vocabulary_(shared_vocabulary(resources)), run_cache_(std::make_shared<OrdinaryRunCache>()) {}

const std::vector<int>& Tokenizer::default_stop_token_ids() const noexcept {
    return vocabulary_->default_stop_token_ids_;
}

std::size_t Tokenizer::vocab_size() const noexcept {
    return vocabulary_->decoded_token_bytes_.size();
}

bool Tokenizer::sentencepiece() const noexcept { return vocabulary_->sentencepiece_ != nullptr; }

std::vector<int> Tokenizer::encode(std::string_view text, EncodeOptions options) const {
    BoundaryEncodedText encoded = encode_with_boundaries(text, {}, options);
    return std::move(encoded.input_ids);
}

BoundaryEncodedText Tokenizer::encode_with_boundaries(
    std::string_view text, std::span<const std::size_t> byte_boundaries, EncodeOptions options,
    std::span<const text::ByteSpan> literal_spans) const {
    std::size_t previous_end = 0;
    for (const auto span : literal_spans) {
        if (span.begin < previous_end || span.begin >= span.end || span.end > text.size())
            throw std::invalid_argument(
                "Tokenizer literal spans must be ordered disjoint input ranges");
        previous_end = span.end;
    }
    BoundaryEncodedText encoded;
    encoded.boundaries.resize(byte_boundaries.size());
    std::vector<IndexedByteBoundary> boundaries;
    boundaries.reserve(byte_boundaries.size());
    for (std::size_t index = 0; index < byte_boundaries.size(); ++index) {
        if (byte_boundaries[index] > text.size()) {
            throw std::out_of_range("Tokenizer byte boundary exceeds input text");
        }
        boundaries.push_back(IndexedByteBoundary{.offset = byte_boundaries[index], .index = index});
    }
    std::stable_sort(
        boundaries.begin(), boundaries.end(),
        [](IndexedByteBoundary lhs, IndexedByteBoundary rhs) { return lhs.offset < rhs.offset; });
    if (options.max_tokens == 0) { return encoded; }

    TextHash before; // the text ahead of the next piece, with options.sampled
    std::size_t boundary_cursor     = 0;
    const auto boundary_end_through = [&](std::size_t offset) {
        std::size_t end = boundary_cursor;
        while (end < boundaries.size() && boundaries[end].offset <= offset) { ++end; }
        return end;
    };
    const auto append_ordinary = [&](std::size_t begin, std::size_t end) {
        const std::size_t request_end = boundary_end_through(end);
        const auto requests = std::span<const IndexedByteBoundary>(boundaries)
                                  .subspan(boundary_cursor, request_end - boundary_cursor);
        if (options.sampled) {
            encoded.open_run = OpenRun{.before = before, .first_token = encoded.input_ids.size()};
            before.add(text.substr(begin, end - begin));
            if (const auto tokens = options.sampled->find(before, end - begin);
                tokens && append_sampled(encoded, *vocabulary_, *tokens,
                                         text.substr(begin, end - begin), begin, requests,
                                         options.max_tokens)) {
                boundary_cursor = request_end;
                return true;
            }
        }
        const bool complete =
            vocabulary_->sentencepiece_
                ? append_sentencepiece_run(
                      encoded, text.substr(begin, end - begin), begin, requests,
                      vocabulary_->bpe_merge_rules_, *vocabulary_->sentencepiece_,
                      vocabulary_->byte_token_ids_, options.max_tokens, run_cache_.get())
                : append_ordinary_text(encoded, text.substr(begin, end - begin), begin, requests,
                                       vocabulary_->nfc_, vocabulary_->split_,
                                       vocabulary_->bpe_merge_rules_, vocabulary_->byte_token_ids_,
                                       vocabulary_->whole_words_.get(), options.max_tokens,
                                       run_cache_.get());
        boundary_cursor = request_end;
        return complete;
    };

    if (!options.parse_added_tokens || vocabulary_->added_initials_.empty()) {
        (void)append_ordinary(0, text.size());
        return encoded;
    }

    std::size_t ordinary_begin = 0;
    std::size_t pos            = 0;
    while (pos < text.size()) {
        // Most vocabularies start every added token with the same byte.
        if (vocabulary_->added_initials_.size() == 1 &&
            text[pos] != vocabulary_->added_initials_.front()) {
            pos = text.find(vocabulary_->added_initials_.front(), pos + 1);
            if (pos == std::string_view::npos) { break; }
        }
        const auto& candidates =
            vocabulary_->added_token_candidates_[static_cast<unsigned char>(text[pos])];
        if (candidates.empty() ||
            (pos + 1 < text.size() &&
             !vocabulary_->added_second_bytes_[static_cast<unsigned char>(text[pos + 1])])) {
            ++pos;
            continue;
        }
        const AddedToken* match_token = nullptr;
        for (const std::size_t index : candidates) {
            const AddedToken& token = vocabulary_->added_tokens_[index];
            if (token.content.size() <= text.size() - pos &&
                text.compare(pos, token.content.size(), token.content) == 0 &&
                !text::overlaps(literal_spans, pos, pos + token.content.size())) {
                match_token = &token;
                break;
            }
        }

        if (match_token == nullptr) {
            ++pos;
            continue;
        }

        if (!append_ordinary(ordinary_begin, pos)) { return encoded; }

        const std::size_t token_end       = pos + match_token->content.size();
        const std::size_t stable_frontier = encoded.input_ids.size();
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset < token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] = TokenBoundaryResult{
                .exact_frontier = std::nullopt, .stable_frontier = stable_frontier};
            ++boundary_cursor;
        }
        encoded.input_ids.push_back(match_token->id);
        if (encoded.input_ids.size() == options.max_tokens) { return encoded; }
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset == token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] =
                TokenBoundaryResult{.exact_frontier  = encoded.input_ids.size(),
                                    .stable_frontier = encoded.input_ids.size()};
            ++boundary_cursor;
        }
        if (options.sampled) { before.add(match_token->content); }
        pos            = token_end;
        ordinary_begin = pos;
    }
    (void)append_ordinary(ordinary_begin, text.size());
    return encoded;
}

namespace {

bool append_sampled(BoundaryEncodedText& encoded, const TokenizerVocabulary& vocabulary,
                    std::span<const int> tokens, std::string_view text, std::size_t text_offset,
                    std::span<const IndexedByteBoundary> boundaries, std::size_t max_tokens) {
    const std::size_t token_base = encoded.input_ids.size();
    if (tokens.size() >= max_tokens - token_base) { return false; }
    std::vector<TokenBoundaryResult> found(boundaries.size());
    std::size_t at = 0, boundary = 0;
    const auto settle = [&](std::size_t frontier, bool last) {
        for (; boundary < boundaries.size() && boundaries[boundary].offset - text_offset <= at;
             ++boundary) {
            const bool exact = boundaries[boundary].offset - text_offset == at;
            found[boundary]  = TokenBoundaryResult{
                 .exact_frontier  = exact ? std::optional<std::size_t>(frontier) : std::nullopt,
                 .stable_frontier = exact && (at == 0 || last) ? frontier : token_base};
        }
    };
    settle(token_base, false);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const std::string_view bytes =
            vocabulary.decoded_token_bytes_[static_cast<std::size_t>(tokens[i])];
        if (text.substr(at, bytes.size()) != bytes) { return false; }
        at += bytes.size();
        settle(token_base + i + 1, i + 1 == tokens.size());
    }
    if (at != text.size()) { return false; }
    encoded.input_ids.insert(encoded.input_ids.end(), tokens.begin(), tokens.end());
    encoded.sampled_tokens += tokens.size();
    for (std::size_t i = 0; i < boundaries.size(); ++i) {
        encoded.boundaries[boundaries[i].index] = found[i];
    }
    return true;
}

} // namespace

std::string Tokenizer::decode(std::span<const int> ids, DecodeOptions options) const {
    std::string text;
    const std::size_t terminal_stop_index =
        (!ids.empty() && is_stop_token_id(options.stop_token_ids, ids.back())) ? ids.size() - 1
                                                                               : ids.size();

    for (std::size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        if (i == terminal_stop_index) { continue; }
        text += decode_token_bytes(id, options.skip_special_tokens);
    }
    (void)uni::utf8_codepoints(text, "Tokenizer::decode reconstructed output");
    return text;
}

DecodedTokenView Tokenizer::decoded_token(int id) const {
    if (id < 0) {
        throw std::invalid_argument("Tokenizer::decode received negative token id " +
                                    std::to_string(id));
    }
    const auto index = static_cast<std::size_t>(id);
    if (index >= vocabulary_->decoded_token_bytes_.size() ||
        index >= vocabulary_->valid_token_ids_.size() || !vocabulary_->valid_token_ids_.at(index)) {
        throw std::out_of_range("Tokenizer::decode token id " + std::to_string(id) +
                                " is outside loaded vocabulary");
    }
    return DecodedTokenView{.bytes   = vocabulary_->decoded_token_bytes_[index],
                            .special = vocabulary_->special_token_ids_[index]};
}

std::string_view Tokenizer::decode_token_bytes(int id, bool skip_special_tokens) const {
    const DecodedTokenView token = decoded_token(id);
    return skip_special_tokens && token.special ? std::string_view{} : token.bytes;
}

bool Tokenizer::is_special_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < vocabulary_->special_token_ids_.size() &&
           vocabulary_->special_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_added_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < vocabulary_->added_token_ids_.size() &&
           vocabulary_->added_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_valid_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < vocabulary_->valid_token_ids_.size() &&
           vocabulary_->valid_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::has_exact_token_domain(std::size_t size) const noexcept {
    return vocabulary_->valid_token_ids_.size() == size &&
           std::find(vocabulary_->valid_token_ids_.begin(), vocabulary_->valid_token_ids_.end(),
                     false) == vocabulary_->valid_token_ids_.end();
}

} // namespace ninfer::models::qwen3_5::frontend
