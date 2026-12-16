#pragma once

// One Dexter step on the device: the vision tower over the images that changed, the text stack
// over the tokens that changed, and the heads. A step generates no tokens: its whole answer is
// read from one pass over the prefix.
//
// What a session keeps between steps is exact. An image the last step also read keeps its
// embeddings. Tokens equal to the last step's up to a snapshot of the recurrent states keep their
// keys, values and pointer keys, and the pass starts at the snapshot. A pass works in whole tiles
// of 64 tokens and the recurrent prefill in chunks of 64, so a pass that starts at a multiple of 64
// computes the same numbers the whole one does.

#include "core/arena.h"
#include "core/device.h"
#include "core/pinned_memory.h"
#include "models/dexter/frame.h"
#include "models/dexter/history.h"
#include "models/dexter/layout.h"
#include "models/dexter/library_products.h"
#include "models/dexter/model.h"
#include "models/dexter/readout.h"

#include <array>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::dexter {

// The caches of one session.
class SessionCache {
public:
    explicit SessionCache(std::shared_ptr<const Capture> capture) : capture_(std::move(capture)) {}

    [[nodiscard]] const Capture& capture() const noexcept { return *capture_; }

    // Forgets the last step.
    void clear();

private:
    friend class Executor;

    struct Snapshot {
        int tokens             = 0; // the prefix it continues; 0 when it holds nothing
        float* states          = nullptr;
        __nv_bfloat16* history = nullptr; // the convolution's last three rows
    };

    struct FoveaKey {
        std::uint64_t frame = 0;
        int x0 = 0, y0 = 0;
        friend bool operator==(const FoveaKey&, const FoveaKey&) = default;
    };

    std::shared_ptr<const Capture> capture_;
    std::unique_ptr<DeviceArena> memory_;
    int capacity_ = 0; // tokens
    // [attention layers][capacity][512]; an INT8 scale per head, [layers][heads][capacity].
    kernels::Rows key_, value_;
    float *screen_ = nullptr, *fovea_ = nullptr; // embeddings
    float *pointer_key_ = nullptr, *prompt_query_ = nullptr;
    std::array<Snapshot, 3> snapshot_; // of the prompt, the screen and the fovea

    std::vector<TokenSlot> tokens_;
    std::array<std::uint64_t, 2> screen_key_{};
    FoveaKey fovea_key_;
};

struct StepStats {
    int tokens   = 0;                                 // of the prefix
    int computed = 0;                                 // of them, run by this step
    int patches  = 0;                                 // of the images, run by this step
    std::array<float, geometry::kGestures> gesture{}; // the heads' numbers before the readout
    std::array<float, geometry::kStatuses> status{};
};

class Executor {
public:
    Executor(const Model& model, DeviceContext& device);
    ~Executor();

    [[nodiscard]] std::shared_ptr<const Capture> capture(int width, int height);

    // The answer at the window's newest observation. `prompt` is the tokenized instruction. With
    // `reuse` off the step computes everything.
    [[nodiscard]] StepReadout step(SessionCache& session, const HistoryWindow& window,
                                   std::span<const int> prompt, bool reuse = true,
                                   StepStats* stats = nullptr);

    [[nodiscard]] std::vector<int> encode_instruction(const std::string& text, int width,
                                                      int height) const;
    [[nodiscard]] std::size_t workspace_bytes() const noexcept;

private:
    struct Plan;
    void reserve(SessionCache& session, int tokens);
    void encode_images(SessionCache& session, const HistoryWindow& window, const FoveaBox& box,
                       bool screen, bool fovea);
    // residual += x * weight + bias, through the library where it is faster.
    void add_product(const kernels::Rows& x, const Matrix& weight, const float* bias,
                     float* residual, int outputs, int inputs, int rows);
    void run_layers(SessionCache& session, const Plan& plan, float* residual,
                    const float2* rotation);

    const Model& model_;
    DeviceContext& device_;
    std::vector<std::shared_ptr<const Capture>> captures_;
    std::unique_ptr<DeviceArena> workspace_;
    std::unique_ptr<DeviceArena> constants_;
    const __nv_bfloat16* pixel_values_ = nullptr; // [3][256], normalized levels
    const float* zero_states_          = nullptr; // one layer's
    unsigned* made_                    = nullptr; // zeros between the products that use them
    kernels::RotaryAxes rotary_;
    LibraryProducts products_;
    std::unique_ptr<PinnedHostBuffer> upload_, results_;
    CudaCompletionEvent done_;
};

} // namespace ninfer::models::dexter
