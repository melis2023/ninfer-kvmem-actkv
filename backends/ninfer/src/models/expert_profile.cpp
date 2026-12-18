#include "models/expert_profile.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ninfer::models {
namespace {
std::string identity(const artifact::ArtifactId& artifact) {
    constexpr char hex[] = "0123456789abcdef";
    std::string out;
    for (const auto byte : artifact) {
        const auto value = std::to_integer<unsigned>(byte);
        out += hex[value >> 4]; out += hex[value & 15];
    }
    return out;
}

// A built-in profile: its family, its layers' bank widths and their counts, layer after layer.
struct Builtin {
    std::string_view family;
    std::span<const std::uint16_t> widths;
    std::span<const std::uint32_t> counts;
};

#include "models/expert_profiles/builtin.inc"

} // namespace

ExpertRouteCounts read_expert_profile(const std::filesystem::path& path,
    const artifact::ArtifactId& artifact, std::span<const std::size_t> experts) {
    std::ifstream file(path);
    if (!file) { throw std::runtime_error("cannot read expert profile " + path.string()); }
    const auto data = nlohmann::json::parse(file);
    if (!data.is_object() || data.value("version", 0) != 1 ||
        data.value("artifact_id", std::string{}) != identity(artifact) || !data.contains("counts") ||
        !data["counts"].is_array() || data["counts"].size() < experts.size()) {
        throw std::invalid_argument("expert profile does not describe this artifact's layers");
    }
    ExpertRouteCounts out(experts.size());
    for (std::size_t layer = 0; layer < experts.size(); ++layer) {
        const auto& values = data["counts"][layer];
        if (!values.is_array() || values.size() != experts[layer]) {
            throw std::invalid_argument("expert profile bank width differs from the model");
        }
        for (const auto& value : values) {
            if (!value.is_number_unsigned()) {
                throw std::invalid_argument("expert profile counts must be nonnegative integers");
            }
            out[layer].push_back(value.get<std::uint64_t>());
        }
    }
    return out;
}

void write_expert_profile(const std::filesystem::path& path,
    const artifact::ArtifactId& artifact, const ExpertRouteCounts& counts) {
    const nlohmann::json data{{"version", 1}, {"artifact_id", identity(artifact)}, {"counts", counts}};
    std::ofstream file(path, std::ios::trunc);
    file << data.dump() << '\n';
    file.close();
    if (!file) { throw std::runtime_error("cannot write expert profile " + path.string()); }
}

std::optional<ExpertRouteCounts> expert_profile(const std::filesystem::path& path,
                                                const artifact::ArtifactId& artifact,
                                                std::string_view family,
                                                std::span<const std::size_t> experts,
                                                const ExpertRouteCounts& embedded) {
    if (!path.empty()) { return read_expert_profile(path, artifact, experts); }
    if (!embedded.empty()) {
        if (embedded.size() < experts.size()) {
            throw std::invalid_argument("embedded expert profile has too few layers");
        }
        for (std::size_t i = 0; i < experts.size(); ++i) {
            if (embedded[i].size() != experts[i]) {
                throw std::invalid_argument(
                    "embedded expert profile bank width differs from model");
            }
        }
        return ExpertRouteCounts(embedded.begin(), embedded.begin() + experts.size());
    }
    return builtin_expert_profile(family, experts);
}

std::optional<ExpertRouteCounts> builtin_expert_profile(std::string_view family,
                                                        std::span<const std::size_t> experts) {
    const auto leads = [&](const Builtin& profile) {
        if (profile.family != family || profile.widths.size() < experts.size()) { return false; }
        for (std::size_t layer = 0; layer < experts.size(); ++layer) {
            if (profile.widths[layer] != experts[layer]) { return false; }
        }
        return true;
    };
    // A profile of exactly these layers, else one whose leading layers they are.
    const Builtin* found = nullptr;
    for (const Builtin& profile : kBuiltinProfiles) {
        if (!leads(profile)) { continue; }
        if (profile.widths.size() == experts.size()) {
            found = &profile;
            break;
        }
        if (found == nullptr) { found = &profile; }
    }
    if (found == nullptr) { return std::nullopt; }
    ExpertRouteCounts out(experts.size());
    std::size_t at = 0;
    for (std::size_t layer = 0; layer < experts.size(); ++layer) {
        out[layer].assign(found->counts.begin() + std::ptrdiff_t(at),
                          found->counts.begin() + std::ptrdiff_t(at + experts[layer]));
        at += experts[layer];
    }
    return out;
}

ExpertRouteCounts placement_profile(const std::filesystem::path& path,
                                    const artifact::ArtifactId& artifact, std::string_view family,
                                    std::span<const std::size_t> experts,
                                    const ExpertRouteCounts& embedded) {
    auto profile = expert_profile(path, artifact, family, experts, embedded);
    if (!profile) {
        throw std::invalid_argument("--expert-placement hot: no built-in routing profile of these "
                                    "experts; give one with --expert-profile");
    }
    return std::move(*profile);
}

std::vector<std::pair<std::uint32_t, std::uint32_t>> pinning_order(const ExpertRouteCounts& counts,
                                                                   std::size_t cached) {
    struct Ranked {
        double share;
        std::uint32_t layer, expert;
    };
    std::vector<Ranked> ranked;
    for (std::size_t layer = 0; layer < counts.size(); ++layer) {
        const double total = std::accumulate(counts[layer].begin(), counts[layer].end(), 0.0);
        for (std::size_t expert = 0; expert < counts[layer].size(); ++expert) {
            ranked.push_back({total > 0 ? double(counts[layer][expert]) / total : 0.0,
                              std::uint32_t(layer), std::uint32_t(expert)});
        }
    }
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const Ranked& a, const Ranked& b) { return a.share > b.share; });
    const auto split = ranked.begin() + std::ptrdiff_t(std::min(cached, ranked.size()));
    std::reverse(ranked.begin(), split);
    std::rotate(ranked.begin(), split, ranked.end());
    std::vector<std::pair<std::uint32_t, std::uint32_t>> out;
    out.reserve(ranked.size());
    for (const Ranked& r : ranked) { out.emplace_back(r.layer, r.expert); }
    return out;
}

} // namespace ninfer::models
