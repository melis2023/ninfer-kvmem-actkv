#pragma once

// Isolated AnyJev compatibility adapter: POST /v1/decide (single decision or {"items": [...]}
// batch, grouped by shared (model, state, instructions, media, debias, recheck_margin) prefix for
// Engine::submit_branches reuse) and GET /v1/stats (decision escalation counters, leaving existing
// GET /stats untouched).

#include "serve/request.h"
#include "serve/request_json.h"
#include "serve/systemone.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace ninfer::serve {

struct DecideItem {
    // A batch can have hundreds of questions over the same document or encoded media.
    // Inherit each field independently, including when a question replaces just one of them.
    std::shared_ptr<const std::string> model = std::make_shared<const std::string>();
    std::shared_ptr<const std::string> state = std::make_shared<const std::string>();
    std::shared_ptr<const std::string> instructions = std::make_shared<const std::string>();
    std::shared_ptr<const std::vector<ContentPart>> media =
        std::make_shared<const std::vector<ContentPart>>();
    DecisionQuestion question;
    bool runoff                    = false;
    std::optional<RotationOptions> rotations;
    double recheck_margin          = 0.0;
    bool adaptive                  = false;
    double tau                     = 0.5;
};

struct DecideBatchRequest {
    bool is_batch = false;
    std::vector<DecideItem> items;
};

// Prefix-sharing execution group: items sharing identical (model, state, instructions, media,
// mode, rotation options, recheck_margin) execute together. A batch prior also groups
// different states and retains each one on the corresponding question. In both cases
// Engine::submit_branches shares their common prefix. Each item retains its own reasoning_budget,
// adaptive flag, tau threshold, and question (including first_level).
struct DecideGroup {
    std::vector<std::size_t> item_indices;
};

// Model-scoped execution bucket: all prefix groups targeting one model run under one lease, which
// is released before acquiring the next model's lease so mixed-model batches never hold two leases
// concurrently on a single-slot server.
struct DecideModelBucket {
    std::string model;
    std::vector<DecideGroup> groups;
};

struct DecideStatsSnapshot {
    std::uint64_t decisions = 0;
    std::uint64_t escalated = 0;
    double cot_share        = 0.0;
};

class DecideStats {
public:
    void record(std::uint64_t decisions, std::uint64_t escalated);
    [[nodiscard]] DecideStatsSnapshot snapshot() const;

private:
    mutable std::mutex mutex_;
    std::uint64_t decisions_ = 0;
    std::uint64_t escalated_ = 0;
};

// Log-odds margin between the top two option probabilities: ln(p1 / p2), matching AnyJev's
// logp[best] - logp[second]. Returns +inf when p1 > 0 and p2 == 0, and 0 when fewer than 2 options.
[[nodiscard]] double decide_log_margin(std::span<const double> probabilities);

// True when an item should escalate to CoT reasoning based on its Pass-1 probabilities.
[[nodiscard]] bool decide_should_escalate(const DecideItem& item, const DecisionAnswer& answer);

// Strictly parses a POST /v1/decide body (single item or {"items": [...]}).
// Each item can override shared defaults. An explicit raw level resets the inherited mode
// before the parser applies the item's own debias and adaptive settings.
[[nodiscard]] DecideBatchRequest parse_decide_request(const RequestJson& body);

// Groups batch items by shared Pass-1 prefix & execution settings, preserving first-seen order.
[[nodiscard]] std::vector<DecideGroup> group_decide_items(const DecideBatchRequest& request);

// Partitions prefix groups into per-model buckets in first-seen model order.
[[nodiscard]] std::vector<DecideModelBucket> plan_decide_models(const DecideBatchRequest& request);

// Each question carries its own reasoning budget into the shared read.
[[nodiscard]] DecisionRequest build_decide_group_request(const DecideBatchRequest& request,
                                                         const DecideGroup& group);

// Orchestrates execution one model bucket at a time, preserving input order and updating `stats`
// only after every bucket succeeds.
[[nodiscard]] std::vector<DecisionAnswer> run_decide_batch(
    const DecideBatchRequest& request,
    const std::function<void(const DecideModelBucket&, std::vector<DecisionAnswer>&)>& run_bucket,
    DecideStats& stats);

// Serializes POST /v1/decide response (one object for single item, {"decisions": [...]} for batch).
[[nodiscard]] std::string make_decide_response(const DecideBatchRequest& request,
                                               std::span<const DecisionAnswer> answers);

// Serializes GET /v1/stats response matching AnyJev's Tacit stats schema.
[[nodiscard]] std::string make_decide_stats_response(const DecideStatsSnapshot& stats);

} // namespace ninfer::serve
