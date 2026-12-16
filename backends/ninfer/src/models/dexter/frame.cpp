#include "models/dexter/frame.h"

#include "core/device_launch.h"
#include "core/layout.h"
#include "models/dexter/pixels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ninfer::models::dexter {
namespace {

namespace g = geometry;

// torch.linspace(0, side - 1, count) in float32: counted from whichever end is nearer.
float grid_position(int index, int count) {
    const float end = float(g::kPositionSide - 1);
    if (count == 1) { return 0.0f; }
    const float step = end / float(count - 1);
    return index < count / 2 ? step * float(index) : end - step * float(count - 1 - index);
}

// One image's patches in merge order: the mix of the learned position table, and the angles of
// the vision tower's two-axis rotation, 16 pairs for the row and 16 for the column.
void describe_patches(Grid grid, kernels::PositionMix* mix, float2* rotation) {
    const int rows = grid.rows * g::kMerge, cols = grid.cols * g::kMerge;
    std::array<float, 16> frequency{};
    for (int i = 0; i < 16; ++i) { frequency[i] = 1.0f / std::pow(10000.0f, float(2 * i) / 32.0f); }
    std::size_t patch = 0;
    for (int token = 0; token < grid.tokens(); ++token) {
        for (int sub = 0; sub < g::kMerge * g::kMerge; ++sub, ++patch) {
            const int row = token / grid.cols * g::kMerge + sub / g::kMerge;
            const int col = token % grid.cols * g::kMerge + sub % g::kMerge;
            const float y = grid_position(row, rows), x = grid_position(col, cols);
            const int y0 = int(y), x0 = int(x);
            const int y1   = std::min(y0 + 1, g::kPositionSide - 1);
            const int x1   = std::min(x0 + 1, g::kPositionSide - 1);
            const float dy = y - float(y0), dx = x - float(x0);
            mix[patch] = {{y0 * g::kPositionSide + x0, y0 * g::kPositionSide + x1,
                           y1 * g::kPositionSide + x0, y1 * g::kPositionSide + x1},
                          {(1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx}};
            for (int i = 0; i < 32; ++i) {
                const float angle        = float(i < 16 ? row : col) * frequency[i & 15];
                rotation[patch * 32 + i] = make_float2(std::cos(angle), std::sin(angle));
            }
        }
    }
}

kernels::ResizeTable upload_axis(const ResizeAxis& axis, DeviceArena& memory, cudaStream_t stream) {
    const auto first   = memory.alloc_bytes(axis.first.size() * sizeof(axis.first[0]));
    const auto weights = memory.alloc_bytes(axis.weights.size() * sizeof(axis.weights[0]));
    CUDA_CHECK(cudaMemcpyAsync(first.data, axis.first.data(), first.bytes, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(weights.data, axis.weights.data(), weights.bytes,
                               cudaMemcpyHostToDevice, stream));
    return {static_cast<const int*>(first.data),
            static_cast<const std::int16_t*>(weights.data),
            axis.inputs,
            axis.outputs,
            axis.taps,
            axis.precision};
}

std::size_t axis_bytes(const ResizeAxis& axis) {
    return axis.first.size() * 4 + axis.weights.size() * 2 + 512;
}

} // namespace

Capture::Capture(const Config& config, const float* position_embedding, int width, int height,
                 const DeviceContext& device)
    : width_(width), height_(height), screen_(screen_grid(width, height, config.vision.min_pixels,
                                                          config.policy.max_image_pixels)) {
    const int token = g::kPatch * g::kMerge, render = int(config.policy.fovea_render);
    fovea_           = {render / token, render / token};
    const auto x     = resize_axis(width, screen_.cols * token),
               y     = resize_axis(height, screen_.rows * token);
    const auto crop  = resize_axis(int(config.policy.fovea_crop), render);
    const int rows   = fovea_begin() + kernels::tiled(fovea_patches());
    const auto bytes = std::size_t(rows) * (g::kVisionDim * sizeof(float) + 32 * sizeof(float2));
    memory_          = std::make_unique<DeviceArena>(bytes + axis_bytes(x) + axis_bytes(y) +
                                                     axis_bytes(crop) + 1024);
    const cudaStream_t stream = device.stream;
    screen_x_                 = upload_axis(x, *memory_, stream);
    screen_y_                 = upload_axis(y, *memory_, stream);
    crop_                     = upload_axis(crop, *memory_, stream);
    positions_                = static_cast<float*>(
        memory_->alloc_bytes(std::size_t(rows) * g::kVisionDim * sizeof(float)).data);
    rotation_ =
        static_cast<float2*>(memory_->alloc_bytes(std::size_t(rows) * 32 * sizeof(float2)).data);

    // Rows past an image's last patch mix nothing: their positions are zero.
    std::vector<kernels::PositionMix> mix(std::size_t(rows), kernels::PositionMix{});
    std::vector<float2> rotation(std::size_t(rows) * 32, make_float2(1, 0));
    describe_patches(screen_, mix.data(), rotation.data());
    describe_patches(fovea_, mix.data() + fovea_begin(), rotation.data() + fovea_begin() * 32);
    DeviceArena mix_memory(mix.size() * sizeof(mix[0]));
    const auto on_device = mix_memory.alloc_bytes(mix.size() * sizeof(mix[0]));
    CUDA_CHECK(cudaMemcpyAsync(on_device.data, mix.data(), on_device.bytes, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(rotation_, rotation.data(), rotation.size() * sizeof(float2),
                               cudaMemcpyHostToDevice, stream));
    kernels::mix_positions(position_embedding,
                           static_cast<const kernels::PositionMix*>(on_device.data), rows,
                           positions_, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

// The device memory of one session's frames. A frame's storage returns here when its last reader
// lets go of it, which a step does only after the device has finished with it.
struct FrameDecoder::Pool {
    struct Storage {
        std::unique_ptr<DeviceArena> memory;
        uchar4* pixels = nullptr;
        uchar4* screen = nullptr;
        std::shared_ptr<CudaCompletionEvent> ready;
    };

    const DeviceContext& device;
    std::size_t pixels, screen;
    std::mutex mutex;
    std::vector<Storage> free;

    Storage make() const {
        Storage out;
        out.memory = std::make_unique<DeviceArena>((pixels + screen) * sizeof(uchar4) + 512);
        out.pixels = static_cast<uchar4*>(out.memory->alloc_bytes(pixels * sizeof(uchar4)).data);
        out.screen = static_cast<uchar4*>(out.memory->alloc_bytes(screen * sizeof(uchar4)).data);
        out.ready  = std::make_shared<CudaCompletionEvent>(device);
        return out;
    }

    Storage take() {
        {
            const std::lock_guard lock(mutex);
            if (!free.empty()) {
                Storage out = std::move(free.back());
                free.pop_back();
                return out;
            }
        }
        return make();
    }

    void give(Storage storage) {
        const std::lock_guard lock(mutex);
        free.push_back(std::move(storage));
    }
};

FrameDecoder::FrameDecoder(std::shared_ptr<const Capture> capture, const DeviceContext& device,
                           std::size_t frames)
    : capture_(std::move(capture)), device_(device) {
    const int token = g::kPatch * g::kMerge;
    pool_.reset(new Pool{device,
                         std::size_t(capture_->width()) * capture_->height(),
                         std::size_t(capture_->screen().tokens()) * token * token,
                         {},
                         {}});
    for (std::size_t i = 0; i < frames; ++i) { pool_->give(pool_->make()); }
    for (auto& staging : staging_) { staging.done = std::make_unique<CudaCompletionEvent>(device); }
}

FrameDecoder::~FrameDecoder() { (void)cudaStreamSynchronize(device_.transfer_stream); }

std::shared_ptr<const FrameImage> FrameDecoder::decode(std::span<const std::uint8_t> jpeg) {
    if (last_ && std::ranges::equal(jpeg, last_bytes_)) { return last_; }
    const JpegHeader header = read_jpeg_header(jpeg);
    if (header.width != capture_->width() || header.height != capture_->height()) {
        throw std::invalid_argument("the frame is " + std::to_string(header.width) + "x" +
                                    std::to_string(header.height) + ", the capture is " +
                                    std::to_string(capture_->width()) + "x" +
                                    std::to_string(capture_->height()));
    }
    const cudaStream_t stream = device_.transfer_stream;
    const std::size_t blocks  = header.blocks;
    const std::size_t resized = std::size_t(capture_->screen_x().outputs) * capture_->height();
    if (blocks > block_capacity_) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        scratch_.reset();
        scratch_ = std::make_unique<DeviceArena>(blocks * (4 + 64 * 4 + 64) +
                                                 resized * sizeof(uchar4) + 4096);
        for (auto& staging : staging_) { staging.memory.reset(); }
        block_capacity_ = std::uint32_t(blocks);
    }
    Staging& staging = staging_[next_staging_];
    next_staging_    = (next_staging_ + 1) % staging_.size();
    if (!staging.memory) {
        staging.memory.emplace(std::size_t(block_capacity_) * (4 + 64 * 4));
    } else {
        staging.done->synchronize();
    }
    auto* const entries = static_cast<std::uint32_t*>(staging.memory->data());
    auto* const values  = entries + blocks;
    const std::uint32_t count =
        decode_jpeg_coefficients(jpeg, header, {entries, blocks}, {values, blocks * 64});

    kernels::JpegImage image;
    image.width      = header.width;
    image.height     = header.height;
    image.components = header.components;
    image.h_max      = header.h_max;
    image.v_max      = header.v_max;
    image.rgb        = header.rgb;
    for (int c = 0; c < header.components; ++c) {
        const auto& from = header.component[c];
        auto& to         = image.plane[c];
        to.first_block   = from.first_block;
        to.blocks_w      = from.blocks_w;
        to.blocks_h      = from.blocks_h;
        to.width         = from.width;
        to.height        = from.height;
        to.h             = from.h;
        to.v             = from.v;
        std::ranges::copy(from.quant, to.quant);
    }

    scratch_->reset();
    const std::size_t packed = (blocks + count) * sizeof(std::uint32_t);
    auto* const on_device    = static_cast<std::uint32_t*>(scratch_->alloc_bytes(packed).data);
    auto* const samples      = static_cast<std::uint8_t*>(scratch_->alloc_bytes(blocks * 64).data);
    auto* const rows = static_cast<uchar4*>(scratch_->alloc_bytes(resized * sizeof(uchar4)).data);
    Pool::Storage storage = pool_->take();
    CUDA_CHECK(cudaMemcpyAsync(on_device, entries, packed, cudaMemcpyHostToDevice, stream));
    staging.done->record(stream);
    kernels::inverse_dct(image, on_device, on_device + blocks, int(blocks), samples, stream);
    kernels::samples_to_rgb(image, samples, storage.pixels, stream);
    kernels::resize(storage.pixels, header.width, header.height, 0, 0, capture_->screen_x(),
                    capture_->screen_y(), rows, storage.screen, stream);
    storage.ready->record(stream);
    (void)cudaStreamQuery(stream); // submits the work on a batching driver

    const uchar4 *pixels = storage.pixels, *screen = storage.screen;
    auto ready = storage.ready;
    auto held  = std::make_shared<Pool::Storage>(std::move(storage));
    last_      = std::shared_ptr<const FrameImage>(
        new FrameImage(next_id_++, pixels, screen, std::move(ready)),
        [pool = pool_, held](const FrameImage* image) {
            delete image;
            pool->give(std::move(*held));
        });
    last_bytes_.assign(jpeg.begin(), jpeg.end());
    return last_;
}

} // namespace ninfer::models::dexter
