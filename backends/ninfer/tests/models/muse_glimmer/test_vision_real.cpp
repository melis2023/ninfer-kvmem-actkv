// Muse Glimmer's vision tower against a real artifact (skipped without one):
//   NINFER_MUSE_VISION_ARTIFACT  a .ninfer converted with the `vision` component
//   NINFER_MUSE_VISION_IMAGE     an image file
//   NINFER_MUSE_VISION_DIR       a directory: the test writes the frontend's patches there
//                                (patches.bin, BF16 words, and grid.json) and the tower's rows
//                                (device.bin: FP32 [rows][text hidden]); when reference.bin is
//                                there too (tools/reference/muse_glimmer_vision.py --out, FP64),
//                                the rows are checked against it, and probe.bin (--probe, its
//                                conditioning probes) marks its ill-conditioned rows
//   NINFER_MUSE_VISION_VIDEO     optional, a video file: its first group of two frames likewise
//                                (video_patches.bin, video_grid.json, video_device.bin,
//                                video_reference.bin and video_probe.bin, the reference run with
//                                --pool 2)
//   NINFER_MUSE_VISION_OVERLAY   optional, 1: the tower's block matrices in pinned host memory
//                                through its two-slot window (--vision-residency overlay); the
//                                rows go to overlay_device.bin (video_overlay_device.bin) and must
//                                equal a resident run's device.bin there bit for bit
// The frontend prepares a user turn holding the media: an image's rows are (W / 2) x (H / 2)
// <|patch|> placeholders for a W x H patch grid, a video group's (W / 4) x (H / 4) <|video|> ones
// after the 2 x 2 pool, and each item's patches are its grid's. The device tower rounds its
// matrices' inputs, Q, K, V and the attention probabilities to BF16 (results FP32). A few rows of a
// real image turn by tens of degrees under any such rounding, the release's BF16 tower included:
// the reference's two probes find them. Every other row keeps its cosine against the FP64 oracle at
// 0.995 or more, those rows' relative RMS error stays within 3%, and all rows' within 3% or twice
// the larger probe's.

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "models/muse_glimmer/model.h"
#include "models/muse_glimmer/vision.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/registry.h"

#include <cuda_bf16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace mg   = ninfer::models::muse_glimmer;
namespace qwen = ninfer::models::qwen3_5;

constexpr TokenId kVideoToken = 200091;
constexpr TokenId kPatchToken = 200092;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

struct RowError {
    double cosine = 1.0, err = 0.0, norm = 0.0;
};

template <class T>
std::vector<RowError> row_errors(const std::vector<T>& got, const std::vector<double>& want,
                                 std::size_t width) {
    std::vector<RowError> rows(want.size() / width);
    for (std::size_t t = 0; t < rows.size(); ++t) {
        double dot = 0.0, a = 0.0, b = 0.0;
        for (std::size_t c = 0; c < width; ++c) {
            const double x = got[t * width + c], y = want[t * width + c];
            dot += x * y;
            a += x * x;
            b += y * y;
            rows[t].err += (x - y) * (x - y);
        }
        rows[t].norm   = b;
        rows[t].cosine = dot / std::sqrt(a * b);
    }
    return rows;
}

double relative_error(const std::vector<RowError>& rows, const std::vector<bool>* only) {
    double err = 0.0, norm = 0.0;
    for (std::size_t t = 0; t < rows.size(); ++t) {
        if (only == nullptr || (*only)[t]) {
            err += rows[t].err;
            norm += rows[t].norm;
        }
    }
    return norm > 0.0 ? std::sqrt(err / norm) : 0.0;
}

// Against the FP64 oracle. A row that one of the oracle's conditioning probes (the same tower with
// every product's inputs rounded to BF16, or scaled by 1 + e, e uniform in [-2^-9, 2^-9]) turns
// below a cosine of 0.9999 is ill-conditioned: those rows count only towards the whole relative RMS
// error, which may reach twice the larger probe's. Every other row keeps a cosine of 0.995 or more
// and their relative RMS error stays within 3%. A looser mark, 0.999, let through a row of the
// 1,280 x 960 test image that three more uniform probes turned to 0.973.
void compare(const std::vector<float>& got, const std::vector<double>& want,
             const std::vector<double>& probes, std::size_t width, const std::string& label) {
    if (got.size() != want.size() || want.empty() || probes.size() % want.size() != 0) {
        expect(false, label + ": row count differs from the reference");
        return;
    }
    const auto device = row_errors(got, want, width);
    std::vector<bool> conditioned(device.size(), true);
    double probe_relative = 0.0, probe_worst = 1.0;
    for (std::size_t at = 0; at < probes.size(); at += want.size()) {
        const std::vector<double> probe(probes.begin() + std::ptrdiff_t(at),
                                        probes.begin() + std::ptrdiff_t(at + want.size()));
        const auto probed = row_errors(probe, want, width);
        for (std::size_t t = 0; t < probed.size(); ++t) {
            conditioned[t] = conditioned[t] && probed[t].cosine >= 0.9999;
            probe_worst    = std::min(probe_worst, probed[t].cosine);
        }
        probe_relative = std::max(probe_relative, relative_error(probed, nullptr));
    }
    double worst = 1.0, worst_ill = 1.0;
    std::size_t ill = 0;
    for (std::size_t t = 0; t < device.size(); ++t) {
        if (conditioned[t]) {
            worst = std::min(worst, device[t].cosine);
        } else {
            ++ill;
            worst_ill = std::min(worst_ill, device[t].cosine);
        }
    }
    const double relative = relative_error(device, &conditioned);
    const double whole    = relative_error(device, nullptr);
    std::cout << label << ": " << device.size() - ill << " conditioned rows: worst cosine " << worst
              << ", relative RMS error " << relative << "; " << ill
              << " ill-conditioned rows (probe worst cosine " << probe_worst
              << "): worst cosine " << worst_ill << "; all rows: relative RMS error " << whole
              << " (probe " << probe_relative << ")\n";
    expect(worst >= 0.995, label + ": a conditioned row's cosine is below 0.995");
    expect(relative <= 0.03, label + ": conditioned rows' relative RMS error above 3%");
    expect(whole <= std::max(0.03, 2.0 * probe_relative),
           label + ": relative RMS error above 3% and twice the probe's");
}

std::vector<double> read_doubles(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) { return {}; }
    const auto bytes = read_bytes(path);
    std::vector<double> values(bytes.size() / sizeof(double));
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(double));
    return values;
}

struct Case {
    const char* prefix; // file name prefix in the directory
    MediaKind kind;
    int pool;
};

void run(const Case& c, const std::filesystem::path& media, const std::filesystem::path& dir,
         const mg::Model& model, qwen::Frontend& frontend, DeviceContext& device) {
    const bool overlay = model.vision_overlay();
    const mg::VisionConfig& vc = *model.vision_config();
    PromptInput input;
    ChatMessage user;
    user.role = ChatRole::User;
    MessagePart part;
    part.kind        = MessagePartKind::Media;
    part.media.kind  = c.kind;
    part.media.bytes = read_bytes(media);
    user.parts.push_back(std::move(part));
    MessagePart text;
    text.text = "Describe this.";
    user.parts.push_back(std::move(text));
    input.messages.push_back(std::move(user));
    const auto prompt = frontend.prepare(std::move(input));
    const auto& data  = qwen::PreparedPromptAccess::view(prompt);
    const std::string label = std::string(c.kind == MediaKind::Image ? "image" : "video group 0") +
                              (overlay ? " (overlay)" : "");

    expect(data.vision_items.size() == 1, label + ": one vision item");
    if (data.vision_items.size() != 1) { return; }
    const auto& item = data.vision_items.front();
    const int gw = item.grid.width, gh = item.grid.height;
    const auto rows = mg::VisionTower::rows(gh, gw, c.pool);
    const std::size_t features = std::size_t(vc.patch_temporal) * 3 * vc.patch_size * vc.patch_size;
    const std::size_t group    = std::size_t(gw) * std::size_t(gh) * features;
    std::cout << label << ": patch grid " << gw << " x " << gh << " x " << item.grid.temporal
              << ", " << rows << " rows a group\n";
    expect(gw % (2 * c.pool) == 0 && gh % (2 * c.pool) == 0, label + ": whole pooled cells");
    expect(!item.token_spans.empty() && item.token_spans.front().count == rows,
           label + ": a group's run of rows");
    const auto ids = std::span<const TokenId>(data.token_ids);
    const TokenId pad = c.kind == MediaKind::Image ? kPatchToken : kVideoToken;
    bool placeholders = !item.token_spans.empty();
    for (const auto span : item.token_spans) {
        for (std::size_t i = 0; i < span.count; ++i) {
            placeholders &= ids[span.begin + i] == pad && data.token_types[span.begin + i] != 0;
        }
    }
    expect(placeholders, label + ": the runs are <|patch|> (an image) or <|video|> placeholders");
    const auto patches = data.media_payloads.front()->span();
    expect(patches.size() == group * std::size_t(std::max(item.grid.temporal, 1)),
           label + ": the item's patches");
    if (patches.size() < group) { return; }

    std::filesystem::create_directories(dir);
    const std::string prefix = c.prefix;
    std::ofstream(dir / (prefix + "patches.bin"), std::ios::binary)
        .write(reinterpret_cast<const char*>(patches.data()), std::streamsize(group * 2));
    std::ofstream(dir / (prefix + "grid.json"))
        << nlohmann::json{{"w", gw}, {"h", gh}, {"pool", c.pool}, {"rows", rows}}.dump() << '\n';

    const std::size_t width = vc.text_hidden_size;
    mg::VisionTower tower(model, std::uint32_t(gw * gh), true, false);
    WorkspaceArena workspace(tower.workspace_bytes());
    DeviceBuffer d_patches(std::max(group, std::size_t(rows) * width) * 2),
        d_out(std::size_t(rows) * width * 2);
    d_patches.copy_from_host(patches.data(), group * 2);
    tower.encode(static_cast<const __nv_bfloat16*>(d_patches.p), gh, gw, c.pool,
                 static_cast<__nv_bfloat16*>(d_out.p), workspace, device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    std::vector<__nv_bfloat16> raw(std::size_t(rows) * width);
    d_out.copy_to_host(raw.data(), raw.size() * 2);
    std::vector<float> got(raw.size());
    bool finite = true;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        got[i] = __bfloat162float(raw[i]);
        finite &= std::isfinite(got[i]);
    }
    expect(finite, label + ": finite rows");
    std::ofstream(dir / (prefix + (overlay ? "overlay_device.bin" : "device.bin")),
                  std::ios::binary)
        .write(reinterpret_cast<const char*>(got.data()), std::streamsize(got.size() * 4));
    // The overlay window changes where the matrices are read from, not the arithmetic.
    if (const auto resident = dir / (prefix + "device.bin");
        overlay && std::filesystem::exists(resident)) {
        const auto bytes = read_bytes(resident);
        expect(bytes.size() == got.size() * 4 &&
                   std::memcmp(bytes.data(), got.data(), bytes.size()) == 0,
               label + ": the rows equal the resident tower's bit for bit");
    }

    // The executor reuses the patch buffer for the output rows.
    auto* io = static_cast<__nv_bfloat16*>(d_patches.p);
    tower.encode(io, gh, gw, c.pool, io, workspace, device.stream);
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    std::vector<__nv_bfloat16> again(raw.size());
    d_patches.copy_to_host(again.data(), again.size() * 2);
    expect(std::memcmp(again.data(), raw.data(), raw.size() * 2) == 0,
           label + ": in-place encode gives the same rows");

    const auto reference_path = dir / (prefix + "reference.bin");
    if (!std::filesystem::exists(reference_path)) {
        std::cout << label << ": patches written to " << dir
                  << "; run tools/reference/muse_glimmer_vision.py and save " << prefix
                  << "reference.bin to compare\n";
        return;
    }
    compare(got, read_doubles(reference_path), read_doubles(dir / (prefix + "probe.bin")), width,
            label);
}

} // namespace

int main() {
    const char* artifact_path = std::getenv("NINFER_MUSE_VISION_ARTIFACT");
    const char* image_path    = std::getenv("NINFER_MUSE_VISION_IMAGE");
    const char* dir_value     = std::getenv("NINFER_MUSE_VISION_DIR");
    if (artifact_path == nullptr || image_path == nullptr || dir_value == nullptr) {
        std::cout << "SKIP: set NINFER_MUSE_VISION_ARTIFACT, _IMAGE and _DIR\n";
        return 77;
    }
    const std::filesystem::path dir(dir_value);
    DeviceContext device(0);
    const artifact::Reader reader(artifact_path);
    const char* overlay = std::getenv("NINFER_MUSE_VISION_OVERLAY");
    const auto model    = mg::load_model(reader,
                                         {.artifact       = artifact_path,
                                          .vision         = true,
                                          .vision_overlay = overlay != nullptr &&
                                                            std::string(overlay) == "1"},
                                         device);
    expect(model->vision_config().has_value(), "the artifact's vision tower is bound");
    if (!model->vision_config()) { return 1; }
    const auto cells = qwen::muse_media_cells(model->resources(), 0);
    auto frontend    = qwen::make_frontend(model->resources(),
                                           {.architecture   = models::Architecture::MuseGlimmer,
                                            .vision_enabled = true,
                                            .max_context    = 65536});
    std::cout << "media cells: images up to " << cells.image << ", video groups up to "
              << cells.frame << '\n';

    run({"", MediaKind::Image, 1}, image_path, dir, *model, frontend, device);
    if (const char* video = std::getenv("NINFER_MUSE_VISION_VIDEO"); video != nullptr) {
        const int pool =
            int(std::lround(std::sqrt(double(model->vision_config()->video_compression_ratio))));
        run({"video_", MediaKind::Video, pool}, video, dir, *model, frontend, device);
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " muse glimmer vision real\n";
    return failures == 0 ? 0 : 1;
}
