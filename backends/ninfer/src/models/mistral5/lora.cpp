#include "models/mistral5/lora.h"

#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::mistral5 {
namespace {

// Where a decoder layer's writes run: its mixer's Model::layers entry, and its FFN's (the same
// entry for a MoE block, the next for a dense FFN, none without an FFN).
struct DecoderLayer {
    int mixer = -1, ffn = -1;
};

std::vector<DecoderLayer> decoder_layers(const Model& model) {
    std::vector<DecoderLayer> out;
    for (int i = 0; i < int(model.layers.size()); ++i) {
        const Layer& l = model.layers[std::size_t(i)];
        if (l.kind == '-') {
            if (out.empty()) { throw std::logic_error("Mistral 5: an FFN before any mixer"); }
            out.back().ffn = i;
            continue;
        }
        out.push_back({i, l.bank >= 0 ? i : -1});
    }
    return out;
}

std::string shape_text(const std::array<std::uint64_t, 4>& ne) {
    return "[" + std::to_string(ne[0]) + ", " + std::to_string(ne[1]) + ", " +
           std::to_string(ne[2]) + ", " + std::to_string(ne[3]) + "]";
}

} // namespace

LoadedLora load_lora(const std::vector<LoraAdapterSource>& sources, const Model& model) {
    const int hidden                         = model.hidden();
    const std::vector<DecoderLayer> decoders = decoder_layers(model);
    LoadedLora out;
    const std::vector<qwen3_5::LoraFile> files =
        qwen3_5::read_lora_files(sources, true, out.steering);
    Lora& edits    = out.edits;
    edits.adapters = std::uint32_t(sources.size());
    edits.sites.assign(model.layers.size(), {});
    // Each site's directions, adapter by adapter, before they are laid out site by site.
    struct Direction {
        std::vector<float> unit;
        float factor = 0;
        int adapter  = 0;
        bool routed  = false;
    };
    std::vector<std::array<std::vector<Direction>, 2>> found(model.layers.size());
    for (std::size_t id = 0; id < sources.size(); ++id) {
        const qwen3_5::LoraFile& file = files[id];
        const std::string prefix      = "LoRA adapter " + sources[id].path.string() + ": ";
        const auto fail = [&](const std::string& message) {
            throw std::invalid_argument(prefix + message);
        };
        if (file.direction
                ? (file.architecture != "nemochonk_nano" || model.flash || decoders.size() != 40)
                : file.architecture != "nemochonk") {
            fail("is an adapter for '" + file.architecture + "', and the model is 'nemochonk'");
        }
        for (const auto& [base, tensors] : file.sites) {
            const auto site_fail = [&](const std::string& message) {
                fail("tensor '" + base + "' " + message);
            };
            const auto name             = qwen3_5::lora_site_name(base);
            const std::string_view kind = name ? name->kind : std::string_view();
            if (kind.starts_with("ffn_down_exps") || kind.starts_with("ffn_up_exps") ||
                kind.starts_with("ffn_latent_")) {
                site_fail("edits the routed experts, which this engine does not apply: only "
                          "attn_output, ffn_down and ffn_down_shexp");
            }
            if (!name || name->layer >= decoders.size()) {
                site_fail("is not a site this engine applies: only blk.N.attn_output, "
                          "blk.N.ffn_down and blk.N.ffn_down_shexp of the model's " +
                          std::to_string(decoders.size()) + " decoder layers");
            }
            const DecoderLayer& d = decoders[name->layer];
            int entry = -1, write = 0;
            if (file.direction) {
                if (kind == "attn_output") {
                    entry = d.mixer;
                } else if (kind == "ffn_output" && d.ffn >= 0) {
                    entry = d.ffn;
                    write = 1;
                } else {
                    site_fail("expected a Nano mixer or full FFN output");
                }
            } else if (kind == "attn_output.weight") {
                entry = d.mixer;
            } else if (kind == "ffn_down.weight" || kind == "ffn_down_shexp.weight") {
                const bool moe = d.ffn >= 0 && model.layers[std::size_t(d.ffn)].bank >= 0;
                if (d.ffn < 0 || moe != (kind == "ffn_down_shexp.weight")) {
                    site_fail(std::string("names ") +
                              (kind == "ffn_down.weight" ? "a dense FFN" : "a shared expert") +
                              ", which decoder layer " + std::to_string(name->layer) + " lacks");
                }
                entry = d.ffn;
                write = 1;
            } else {
                site_fail("is not a site this engine applies: only attn_output, ffn_down and "
                          "ffn_down_shexp");
            }
            const Layer& l = model.layers[std::size_t(entry)];
            const Matrix& w = write == 0 ? l.out : l.down;
            const std::uint64_t input = std::uint64_t(w.values) / std::uint64_t(hidden);
            // llama.cpp's layouts: lora_b [rank, hidden], lora_a [input, rank].
            const std::uint64_t rank = tensors.b[0];
            if (tensors.b[1] != std::uint64_t(hidden) || tensors.b[2] != 1 || tensors.b[3] != 1 ||
                (!file.direction && (tensors.a[0] != input || tensors.a[1] != rank)) ||
                tensors.a[2] != 1 || tensors.a[3] != 1) {
                site_fail("has lora_a " + shape_text(tensors.a) + " and lora_b " +
                          shape_text(tensors.b) + ", which do not fit the model's [" +
                          std::to_string(input) + ", rank] and [rank, " +
                          std::to_string(hidden) + "]");
            }
            if (rank < 1 || rank > std::uint64_t(lora_rank)) {
                site_fail("has rank " + std::to_string(rank) + "; this engine runs adapters "
                          "that remove 1 to " + std::to_string(lora_rank) +
                          " directions a site");
            }
            const double per_rank = file.alpha != 0.0F ? double(file.alpha) / double(rank) : 1.0;
            // Row e's value i: ggml stores lora_b's rank values of each hidden index together.
            const auto b = [&](std::uint64_t e, int i) {
                return double(tensors.b_values[std::uint64_t(i) * rank + e]);
            };
            std::vector<double> norms(rank);
            for (std::uint64_t e = 0; e < rank; ++e) {
                for (int i = 0; i < hidden; ++i) { norms[e] += b(e, i) * b(e, i); }
                if (!(norms[e] > 0.0)) { site_fail("has a lora_b row that is zero"); }
            }
            // The rows must be orthogonal: then the edit removes each direction on its own.
            for (std::uint64_t e = 0; e < rank; ++e) {
                for (std::uint64_t f = e + 1; f < rank; ++f) {
                    double dot = 0.0;
                    for (int i = 0; i < hidden; ++i) { dot += b(e, i) * b(f, i); }
                    if (std::abs(dot) > 1e-4 * std::sqrt(norms[e] * norms[f])) {
                        site_fail("has lora_b rows that are not orthogonal; this engine runs "
                                  "adapters that remove orthogonal directions");
                    }
                }
            }
            auto& directions = found[std::size_t(entry)][std::size_t(write)];
            for (std::uint64_t e = 0; e < rank; ++e) {
                Direction direction;
                direction.unit.resize(std::size_t(hidden));
                const double inverse = file.direction ? 1.0 : 1.0 / std::sqrt(norms[e]);
                for (int i = 0; i < hidden; ++i) {
                    direction.unit[std::size_t(i)] = float(b(e, i) * inverse);
                }
                direction.factor =
                    file.direction ? tensors.strengths[e] : float(per_rank * norms[e]);
                direction.routed  = file.direction && write == 1 && l.bank >= 0;
                direction.adapter = int(id);
                directions.push_back(std::move(direction));
            }
        }
    }
    for (std::size_t entry = 0; entry < found.size(); ++entry) {
        for (std::size_t write = 0; write < 2; ++write) {
            LoraSite& site = edits.sites[entry][write];
            site.first     = std::uint32_t(edits.factors.size());
            for (const Direction& direction : found[entry][write]) {
                edits.directions.insert(edits.directions.end(), direction.unit.begin(),
                                        direction.unit.end());
                if (direction.routed) { site.routed |= 1U << (edits.factors.size() - site.first); }
                edits.factors.push_back(direction.factor);
                edits.owners.push_back(direction.adapter);
            }
            site.count = std::uint32_t(edits.factors.size()) - site.first;
        }
    }
    return out;
}

} // namespace ninfer::models::mistral5
