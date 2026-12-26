#pragma once

// The models a router-mode server can serve, read from a models directory and a preset file in
// llama.cpp's conventions. Each model carries the layers of serve options it is started with: its
// preset's global section, then its own section, then the router's configuration files and command
// line, each overriding the ones before (product/option_layers.h) -- the command line's precedence
// over presets is llama.cpp's.

#include "product/launch_config/launch_config.h"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::serve {

struct CatalogModel {
    // Public id: the preset section name, or the artifact's stem (or its directory's name) in a
    // models directory.
    std::string id;
    std::vector<std::string> aliases;
    std::filesystem::path artifact;
    // The n-gram or Engram table beside the artifact of a models directory, for a model that
    // stores none; its --ngram-table is the lowest layer.
    std::filesystem::path table;
    // The model's own section asks for --model-suspend, which a family without suspend refuses;
    // asked for in what the models share, it applies to those that have it.
    bool needs_suspend = false;
    // Serve option layers for this model, lowest precedence first, without the program name and
    // artifact path.
    std::vector<product::ArgumentLayer> layers;
    bool load_on_startup = false;
};

// What an artifact's header says of its n-gram or Engram table.
struct ArtifactTable {
    // The artifact is such a table alone, not a model.
    bool alone = false;
    // The table's SHA-256: of the table it holds alone, or of the one the model names and does not
    // store. Empty for every other model.
    std::string digest;
};
using ArtifactTableReader = std::function<ArtifactTable(const std::filesystem::path& artifact)>;

// The models of `directory`: every .ninfer directly in it, and each subdirectory holding exactly
// one. Tables that `table_of` tells apart are no models: a model takes the one beside it that has
// the digest it names, or the only one. Without `table_of`, for a caller that reads no headers and
// only wants the models' options, a subdirectory with several artifacts counts as one model.
[[nodiscard]] std::vector<CatalogModel>
discover_models(const std::filesystem::path& directory, const ArtifactTableReader& table_of = {});

// Merges the directory's models with the preset's sections. A preset (product::read_config_file) has
// `[*]` with defaults for every model; any other section is a model: `model` (or `artifact`) is its
// artifact path, `alias` a comma-separated list of further ids, `load-on-startup` a boolean; every
// other key is a serve option without its leading dashes, as in a launch configuration
// (product::append_config_option). A section whose name matches a model found in the models
// directory configures that model and needs no path. Each model's layers are its table, `[*]`, its
// own section, then `shared` (the router's configuration files and command line). Throws
// std::invalid_argument for an unknown or duplicate id, a section without an artifact, or a
// malformed entry.
[[nodiscard]] std::vector<CatalogModel>
build_catalog(const std::optional<std::filesystem::path>& models_dir,
              const std::optional<product::ConfigFile>& preset,
              const std::vector<product::ArgumentLayer>& shared,
              const ArtifactTableReader& table_of = {});

} // namespace ninfer::serve
