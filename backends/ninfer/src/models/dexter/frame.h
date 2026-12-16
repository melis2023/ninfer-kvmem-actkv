#pragma once

// Screen frames on the device. A frame arrives as a JPEG: the host decodes its Huffman codes, the
// device does the rest and keeps the pixels with the image resized to the model's grid, so a step
// that reads the frame finds it ready.

#include "core/arena.h"
#include "core/device.h"
#include "core/pinned_memory.h"
#include "models/dexter/config.h"
#include "models/dexter/jpeg.h"
#include "models/dexter/kernels.h"
#include "models/dexter/layout.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::dexter {

// What every step on screens of one size reads: the resize weights of the screen and of the fovea,
// and the positions and rotations of their patches.
class Capture {
public:
    Capture(const Config& config, const float* position_embedding, int width, int height,
            const DeviceContext& device);

    [[nodiscard]] int width() const noexcept { return width_; }

    [[nodiscard]] int height() const noexcept { return height_; }

    [[nodiscard]] Grid screen() const noexcept { return screen_; }

    [[nodiscard]] Grid fovea() const noexcept { return fovea_; }

    [[nodiscard]] int screen_patches() const noexcept { return 4 * screen_.tokens(); }

    [[nodiscard]] int fovea_patches() const noexcept { return 4 * fovea_.tokens(); }

    // The screen's patches come first, the fovea's after whole tiles of rows.
    [[nodiscard]] int fovea_begin() const noexcept { return kernels::tiled(screen_patches()); }

    [[nodiscard]] const kernels::ResizeTable& screen_x() const noexcept { return screen_x_; }

    [[nodiscard]] const kernels::ResizeTable& screen_y() const noexcept { return screen_y_; }

    [[nodiscard]] const kernels::ResizeTable& crop() const noexcept { return crop_; }

    [[nodiscard]] const float* positions() const noexcept { return positions_; }

    [[nodiscard]] const float2* rotation() const noexcept { return rotation_; }

private:
    int width_, height_;
    Grid screen_, fovea_;
    std::unique_ptr<DeviceArena> memory_;
    kernels::ResizeTable screen_x_, screen_y_, crop_;
    float* positions_ = nullptr; // [patches][768]
    float2* rotation_ = nullptr; // [patches][32]
};

class FrameImage {
public:
    FrameImage(std::uint64_t id, const uchar4* pixels, const uchar4* screen,
               std::shared_ptr<const CudaCompletionEvent> ready)
        : id_(id), pixels_(pixels), screen_(screen), ready_(std::move(ready)) {}

    // Frames of equal bytes in a row share one image, so equal ids mean equal pixels.
    [[nodiscard]] std::uint64_t id() const noexcept { return id_; }

    [[nodiscard]] const uchar4* pixels() const noexcept { return pixels_; } // the capture's size

    [[nodiscard]] const uchar4* screen() const noexcept { return screen_; } // the model's grid

    void wait(cudaStream_t stream) const { ready_->wait(stream); }

private:
    std::uint64_t id_;
    const uchar4* pixels_;
    const uchar4* screen_;
    std::shared_ptr<const CudaCompletionEvent> ready_;
};

// One session's decoder. decode() returns once the device work is queued.
class FrameDecoder {
public:
    // Room for `frames` images; more are allocated when a caller holds more.
    FrameDecoder(std::shared_ptr<const Capture> capture, const DeviceContext& device,
                 std::size_t frames);
    ~FrameDecoder();

    // Throws JpegError for bytes that are no baseline JPEG, std::invalid_argument for a frame of
    // another size than the capture's.
    [[nodiscard]] std::shared_ptr<const FrameImage> decode(std::span<const std::uint8_t> jpeg);

private:
    struct Pool;

    struct Staging {
        std::optional<PinnedHostBuffer> memory;
        std::unique_ptr<CudaCompletionEvent> done;
    };

    std::shared_ptr<const Capture> capture_;
    const DeviceContext& device_;
    std::shared_ptr<Pool> pool_;
    std::array<Staging, 3> staging_;
    std::size_t next_staging_ = 0;
    std::unique_ptr<DeviceArena> scratch_;
    std::uint32_t block_capacity_ = 0;
    std::uint64_t next_id_        = 1;
    std::vector<std::uint8_t> last_bytes_;
    std::shared_ptr<const FrameImage> last_;
};

} // namespace ninfer::models::dexter
