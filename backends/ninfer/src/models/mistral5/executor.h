#pragma once

#include "models/mistral5/kv_rows.h"
#include "models/mistral5/lora.h"
#include "ninfer/kv_cache_storage.h"
#include "models/mistral5/model.h"
#include "models/expert_profile.h"
#include "models/score_rows.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/program/vision_embedding_key.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace ninfer::models::mistral5 {

struct Options {
    std::uint32_t max_context{}, sequences{}, prefill_chunk = 2048, lookup_tokens{}, mtp_tokens{};
    std::uint32_t trail_rows{}; // intermediate recurrent states in one verification round
    bool checkpoints{}, cuda_graphs{};
    // Routed experts a token (--experts-per-token, 1..most_selected); 0: the trained ten.
    std::uint32_t experts_per_token{};
    // Banned words (--structured-output): each sequence keeps its recurrent state where a banned
    // word's hold began, in a buffer of that state's size, and can return there (hold()).
    bool holds{};
    // The target layers' rows (kv_rows.h); the MTP layer's are BF16. With `Index` the target
    // layers keep their keys and values in sealed pages of `sealed_kv` (core/sealed_kv.h).
    KvForm kv_form = KvForm::Exact;
    KvCacheStorage sealed_kv = KvCacheStorage::SealedK4V4;
    // Beside an elastic expert cache, where the sequences' attention caches cannot all reach
    // max_context, they share the room the device has (Executor::shared_bytes) when it holds one
    // whole context; otherwise such a run does not start.
    bool share_context{};
    std::uint32_t image_cells{};
    // Sequence images start with their whole blocks of positions (core/image_blocks.h), so later
    // images of the same state share them in the context cache (--host-cache-sharing).
    bool image_blocks{};
    std::optional<std::uint64_t> expert_cache_bytes;
    std::optional<ExpertRouteCounts> profile;
    // The share of a narrow call's missing experts copied to the GPU while CPU threads compute the
    // rest (cpu_experts.h). Unset: each call splits its misses by measured CPU and bus speeds.
    std::optional<float> expert_dma_share;
    std::uint32_t expert_cpu_threads{}; // 0: pool_cpu_count()
    ExpertDiskReads disk{};
    // --expert-map (ExpertDeliveryOptions::map).
    std::filesystem::path expert_map;
    // Expert parallelism over every device of the context (--tensor-parallel, host or disk
    // experts): each device serves a contiguous share of every layer's routed experts from a
    // delivery and cache of its own, the shares in proportion to `expert_split` or, when it is
    // empty, to each device's room and bus speed.
    bool expert_parallel{};
    std::vector<double> expert_split;
    // The frontend's cache of encoded images: an image it holds is copied in, not encoded again,
    // and an encoded one goes to it.
    qwen3_5::VisionEmbeddings embeddings;
    // --expert-route-bias (lossy, host or disk experts on one device): added to the score of each
    // expert the device holds when the router ranks them, in decode and verification calls, and
    // with expert_route_bias_prompts in prompt calls too.
    float expert_route_bias = 0.0F;
    bool expert_route_bias_prompts{};
    // --fast-prefill (lossy): a prompt's dense products of the text layers' matrices run on the
    // MMQ integer kernels, Q8_0 weights against Q8_1 inputs, and its routed experts in E4M3 or
    // int8 (grouped_experts).
    bool fast_prefill{};
    // The LoRA adapters each sequence may run at its own scales (set_lora); none without --lora.
    std::shared_ptr<const Lora> lora;
    // Device bytes of the shared KV page pool (models/kv_page_pool.h) that holds every sequence's
    // attention rows (0: none; --kv-page-budget). It takes the place of growing caches.
    std::uint64_t kv_page_budget_bytes{};
};

struct Memory {
    // kv_backed_bytes: what the device backs now, of kv_bytes at most. Beside an elastic expert
    // cache the attention caches grow with their sequences (kv_grows).
    std::uint64_t kv_bytes{}, kv_backed_bytes{}, workspace_bytes{}, drafter_bytes{};
    std::uint64_t trail_bytes{}; // included in kv_bytes
    // The image encoder's activations (in workspace_bytes) and, streamed, its window of two
    // block slots on the device (in workspace_bytes too) and its blocks in pinned host memory.
    std::uint64_t vision_encode_bytes{}, vision_window_bytes{}, vision_pinned_bytes{};
    bool kv_grows{};
    // The shared KV page pool (0 pages: none): its pages, their size, and the positions one
    // sequence holds with the whole pool.
    std::uint32_t kv_pages{};
    std::uint64_t kv_page_bytes{};
    std::uint32_t kv_page_positions{};
    ExpertDeliveryMemory experts;
};

struct Snapshot {
    std::uint32_t position{};
    // The cache identity of the LoRA scales the state was computed with (Executor::set_lora): zero
    // for none.
    std::array<std::uint64_t, 2> lora{};
};

struct Piece {
    std::uint32_t sequence;
    std::span<const std::int32_t> tokens;
    bool logits;
};

class Executor {
public:
    static constexpr std::uint32_t kMaxLogitRows = 256;
    Executor(const Model& model, DeviceContext& device, Options options);
    ~Executor();
    const Options& options() const;
    Memory memory() const;
    Memory rank_memory(std::size_t rank) const;
    void warm_up();
    cudaStream_t head_stream() const;
    void check_experts() const;
    ExpertDeliveryStats expert_stats() const;
    ExpertRouteCounts expert_totals() const;
    std::string expert_cpu_description() const; // ExpertDelivery::cpu_description
    // Each device's experts [first, last) under expert parallelism; empty otherwise.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> expert_ranges() const;

    // The most tokens one forward() takes: a chunk, or a span of several.
    std::uint32_t prompt_step() const;

    // The device bytes the sequences' attention caches share (Options::share_context): a request
    // holds context_bytes() of its prompt and output in them while it runs. 0 where every sequence
    // has room for max_context.
    std::uint64_t shared_bytes() const;
    // The positions the shared bytes hold, as one sequence's rows; 0 where not shared.
    std::uint32_t shared_positions() const;
    // The device bytes a sequence's attention caches take backed to `positions`.
    std::uint64_t context_bytes(std::uint32_t positions) const;
    // The positions sequence `sequence`'s attention caches are backed to.
    std::uint32_t backed_positions(std::uint32_t sequence) const;

    void set_media(std::uint32_t sequence, const qwen3_5::PreparedPromptData& prompt);
    // After the prompt stream has completed.
    double vision_seconds(std::uint32_t sequence) const;
    // Position 0; growing caches give the sequence's rows back, and the shared KV page pool takes
    // its pages back unless `keep_pages`.
    void reset(std::uint32_t sequence, bool keep_pages = false);
    // The shared KV page pool (ExecutorOptions::kv_page_budget_bytes, runtime/engine/kv_page_pool.h).
    // Admission runs on the engine thread and grants a request its positions before any work on its
    // sequence; reserve_pages() is false when the pool lacks the pages.
    [[nodiscard]] bool paged_kv() const noexcept;
    [[nodiscard]] std::uint32_t kv_pool_pages() const noexcept;
    [[nodiscard]] std::uint32_t pages_for(std::uint32_t sequence, std::uint32_t tokens) const;
    [[nodiscard]] std::uint32_t held_pages(std::uint32_t sequence) const;
    [[nodiscard]] bool reserve_pages(std::uint32_t sequence, std::uint32_t tokens);
    void trim_pages(std::uint32_t sequence, std::uint32_t tokens);
    std::uint32_t position(std::uint32_t sequence) const;
    // The scales of Options::lora's adapters that the sequence's next tokens run with, and their
    // cache identity (qwen3_5::lora_identity); a sequence starts with none. Its state holds what
    // its tokens computed so far: lora_key() is the identity of that state, which snapshots and
    // images keep (Snapshot::lora).
    void set_lora(std::uint32_t sequence, std::span<const float> scales,
                  const std::array<std::uint64_t, 2>& key);
    std::array<std::uint64_t, 2> lora_key(std::uint32_t sequence) const;
    void forward(std::uint32_t seq, std::span<const std::int32_t> tokens, std::uint32_t rows,
                 std::uint32_t state_at = 0);
    void score(std::uint32_t seq, std::span<const std::int32_t> tokens, std::size_t first,
               const LogitRows& take);
    void forward_branches(std::uint32_t seq, std::span<const std::int32_t> tokens,
                          std::span<const std::uint32_t> lengths);
    void forward_prompt_branches(std::uint32_t seq, std::span<const std::int32_t> prompt,
                                 std::span<const std::int32_t> tokens,
                                 std::span<const std::uint32_t> lengths);

    void forward_pieces(std::span<const Piece> pieces);
    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens);
    Tensor logits(std::uint32_t rows) const;

    std::uint32_t draft_tokens() const { return options().mtp_tokens; }

    void draft(std::span<const std::uint32_t> slots, std::span<const int> anchors,
               std::uint32_t steps, std::span<int> drafts, std::span<float> confidence);

    std::uint32_t verify_tokens() const {
        return std::max(options().lookup_tokens, options().mtp_tokens);
    }

    void verify(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens,
                std::span<const std::uint32_t> widths);
    void commit(std::span<const std::uint32_t> sequences, std::span<const std::uint32_t> kept);
    void snapshot(std::uint32_t seq, Snapshot& out);
    void restore(std::uint32_t seq, const Snapshot& from);

    // Banned words: keeps the state after the sequence's first `at` tokens, now where the sequence
    // stands there, else from the round that commit() keeps past it (Options::holds).
    void hold(std::uint32_t seq, std::uint32_t at);
    // Takes the sequence back `n` tokens to the state hold() kept; false where it kept none there.
    bool rewind(std::uint32_t seq, std::uint32_t n);
    // Any distance where hold() keeps, is to keep or can keep the state at `position` (the
    // sequence's position or a later one); 0 elsewhere and without Options::holds.
    std::uint32_t rewind_reach(std::uint32_t seq, std::uint32_t position) const;

    std::uint64_t image_bytes(std::uint32_t position) const;

    // The leading bytes of an image at `position` that every later image of the same state
    // repeats: its whole blocks of positions.
    std::uint64_t image_stable_bytes(std::uint32_t position) const;

    // The lowest position the sequence went back to since the last take or loaded image
    // (ImageFloors).
    std::uint32_t take_image_floor(std::uint32_t seq);

    Snapshot save_image(std::uint32_t seq, const Snapshot* at, std::span<std::byte* const> pages,
                        std::size_t page_bytes, std::size_t first_page = 0);
    void load_image(std::uint32_t seq, const Snapshot& at, std::span<std::byte* const> pages,
                    std::size_t page_bytes);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::mistral5
