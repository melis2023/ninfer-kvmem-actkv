#include "serve/decide_http.h"
#include "serve/http_server.h"
#include "serve/http_transport.h"
#include "serve/request_validation.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::serve {

namespace {

using Json    = RequestJson;
using OutJson = nlohmann::ordered_json;

[[noreturn]] void not_implemented(const std::string& message, const std::string& param) {
    ApiError error;
    error.status  = 501;
    error.type    = "not_implemented_error";
    error.param   = param;
    error.message = message;
    throw ApiException(std::move(error));
}

bool present(const Json& object, const char* key) {
    return object.contains(key) && !object.at(key).is_null();
}

void refuse_unsupported_modes(const Json& object, const std::string& scope) {
    for (const char* field : {"max_cot_share", "cot_window"}) {
        if (present(object, field)) {
            bad_request(scope + field +
                            " is a server setting. Use --decision-max-cot-share and "
                            "--decision-cot-window at startup.",
                        scope + field);
        }
    }
    if (present(object, "thinking_mode")) {
        bad_request(scope +
                        "thinking_mode is not supported on /v1/decide yet; use adaptive=true "
                        "(or level='tacit') with tau for adaptive CoT escalation",
                    scope + "thinking_mode");
    }
}

void refuse_unknown(const Json& object, std::initializer_list<const char*> known,
                    const std::string& scope) {
    for (const auto& [key, value] : object.items()) {
        if (std::find_if(known.begin(), known.end(),
                         [&key](const char* name) { return key == name; }) == known.end()) {
            bad_request("unknown field " + scope + key, scope + key);
        }
    }
}

std::string json_text(const Json& value) {
    return value.is_string() ? value.get<std::string>() : value.dump();
}

ContentPart parse_media_entry(const Json& value, const std::string& param) {
    if (!value.is_string()) { bad_request(param + " must be a data URL or HTTP(S) URL", param); }
    const std::string& url = value.get_ref<const std::string&>();
    ContentPart part;
    if (url.starts_with("http://") || url.starts_with("https://")) {
        part.kind         = ContentKind::Image;
        part.type_raw     = "image_url";
        part.source.kind  = ninfer::product::media_acquire::SourceKind::Url;
        part.source.value = url;
        return part;
    }
    if (url.starts_with("data:image/")) {
        part.kind     = ContentKind::Image;
        part.type_raw = "image_url";
    } else if (url.starts_with("data:video/")) {
        part.kind     = ContentKind::Video;
        part.type_raw = "video_url";
    } else if (url.starts_with("data:audio/")) {
        not_implemented("audio is not supported: decisions read text, images and video", param);
    } else {
        bad_request(param + " must be an image or video data URL or HTTP(S) URL", param);
    }
    part.source.kind  = ninfer::product::media_acquire::SourceKind::Data;
    part.source.value = url;
    return part;
}

std::uint32_t parse_budget_value(const Json& val, const std::string& param) {
    if (!val.is_number_integer() || val.is_boolean()) {
        bad_request(param + " must be between 1 and " +
                        std::to_string(kMaximumDecisionReasoningBudget),
                    param);
    }
    const std::int64_t budget = val.get<std::int64_t>();
    if (budget < 1 || budget > static_cast<std::int64_t>(kMaximumDecisionReasoningBudget)) {
        bad_request(param + " must be between 1 and " +
                        std::to_string(kMaximumDecisionReasoningBudget),
                    param);
    }
    return static_cast<std::uint32_t>(budget);
}

void parse_shared_settings(const Json& object, DecideItem& target, const std::string& scope) {
    refuse_unsupported_modes(object, scope);
    if (present(object, "audio")) {
        not_implemented("audio is not supported: decisions read text, images and video",
                        scope + "audio");
    }
    if (present(object, "videos")) {
        not_implemented("videos are not supported via videos field: pass data:video/... in images",
                        scope + "videos");
    }
    if (present(object, "model")) {
        if (!object.at("model").is_string()) {
            bad_request(scope + "model must be a string", scope + "model");
        }
        target.model = std::make_shared<const std::string>(
            object.at("model").get_ref<const std::string&>());
    }
    if (present(object, "instructions")) {
        target.instructions = std::make_shared<const std::string>(json_text(object.at("instructions")));
    }
    if (present(object, "state")) {
        target.state = std::make_shared<const std::string>(json_text(object.at("state")));
    }
    if (present(object, "images")) {
        const Json& images = object.at("images");
        if (!images.is_array()) {
            bad_request(scope + "images must be an array of media sources", scope + "images");
        }
        auto media = std::make_shared<std::vector<ContentPart>>();
        for (std::size_t i = 0; i < images.size(); ++i) {
            media->push_back(
                parse_media_entry(images[i], scope + "images[" + std::to_string(i) + "]"));
        }
        target.media = std::move(media);
    }
    if (present(object, "first_level")) {
        const Json& val = object.at("first_level");
        if (!val.is_number_integer() || val.is_boolean() ||
            (val.get<std::int64_t>() != 0 && val.get<std::int64_t>() != 1)) {
            bad_request(scope + "first_level must be 0 or 1", scope + "first_level");
        }
        target.question.first_level = static_cast<int>(val.get<std::int64_t>());
    }
    bool level_l0 = false;
    if (present(object, "level")) {
        const Json& val = object.at("level");
        if (!val.is_string()) {
            bad_request(scope + "level must be raw, tacit or L0", scope + "level");
        }
        const std::string& level = val.get_ref<const std::string&>();
        if (level == "raw") {
            target.adaptive = false;
            target.runoff   = false;
            target.rotations.reset();
        } else if (level == "tacit") {
            target.adaptive = true;
        } else if (level == "L0" || level == "l0") {
            level_l0 = true;
        } else {
            bad_request(scope + "level must be raw, tacit or L0", scope + "level");
        }
    }
    parse_decision_mode(object, scope, target.runoff, target.rotations, level_l0);
    if (present(object, "adaptive")) {
        const Json& val = object.at("adaptive");
        if (!val.is_boolean()) {
            bad_request(scope + "adaptive must be a boolean", scope + "adaptive");
        }
        target.adaptive = val.get<bool>();
    }
    if (present(object, "tau")) {
        const Json& val = object.at("tau");
        if (!val.is_number() || val.is_boolean()) {
            bad_request(scope + "tau must be a non-negative number", scope + "tau");
        }
        const double tau = val.get<double>();
        if (!std::isfinite(tau) || tau < 0.0) {
            bad_request(scope + "tau must be a non-negative number", scope + "tau");
        }
        target.tau = tau;
    }
    if (present(object, "recheck_margin")) {
        const Json& val = object.at("recheck_margin");
        if (!val.is_number() || val.is_boolean()) {
            bad_request(scope + "recheck_margin must be between 0 and 1", scope + "recheck_margin");
        }
        const double m = val.get<double>();
        if (!std::isfinite(m) || m < 0.0 || m > 1.0) {
            bad_request(scope + "recheck_margin must be between 0 and 1", scope + "recheck_margin");
        }
        target.recheck_margin = m;
    }
    const bool has_rb  = present(object, "reasoning_budget");
    const bool has_cot = present(object, "cot_max_tokens");
    if (has_rb && has_cot) {
        const std::uint32_t rb =
            parse_budget_value(object.at("reasoning_budget"), scope + "reasoning_budget");
        const std::uint32_t cot =
            parse_budget_value(object.at("cot_max_tokens"), scope + "cot_max_tokens");
        if (rb != cot) {
            bad_request(scope + "reasoning_budget and cot_max_tokens must match when both are set",
                        scope + "reasoning_budget");
        }
        target.question.reasoning_budget = rb;
    } else if (has_rb) {
        target.question.reasoning_budget =
            parse_budget_value(object.at("reasoning_budget"), scope + "reasoning_budget");
    } else if (has_cot) {
        target.question.reasoning_budget =
            parse_budget_value(object.at("cot_max_tokens"), scope + "cot_max_tokens");
    }
}

DecideItem parse_single_item(const Json& obj, const DecideItem& defaults,
                             const std::string& scope) {
    if (!obj.is_object()) { bad_request(scope + "must be a JSON object", scope); }
    refuse_unsupported_modes(obj, scope);
    refuse_unknown(obj,
                   {"model", "state", "question", "options", "kind", "first_level", "level",
                    "debias", "canonical_order", "max_permutations", "adaptive_shifts",
                    "adaptive_wave", "adaptive_min_shifts", "adaptive_margin", "prior", "prior_strength",
                    "adaptive", "tau", "recheck_margin", "reasoning_budget",
                    "cot_max_tokens", "images", "instructions", "audio", "videos"},
                   scope);
    DecideItem item = defaults;
    parse_shared_settings(obj, item, scope);
    if (!present(obj, "question")) {
        bad_request(scope + "question is required", scope + "question");
    }
    item.question.instructions = json_text(obj.at("question"));
    if (item.question.instructions.empty()) {
        bad_request(scope + "question must not be empty", scope + "question");
    }
    std::string kind = "choice";
    if (present(obj, "kind")) {
        if (!obj.at("kind").is_string()) {
            bad_request(scope + "kind must be choice, yes_no, noul or score", scope + "kind");
        }
        kind = obj.at("kind").get<std::string>();
    }
    if (kind == "yes_no" || kind == "noul") {
        item.question.type        = DecisionType::Noul;
        item.question.first_level = 0;
        // Match AnyJev's Question.noul options ("Yes", "No"); decision_labels reads both cases.
        item.question.options = {{.value = Json("Yes"), .text = "Yes", .description = std::nullopt},
                                 {.value = Json("No"), .text = "No", .description = std::nullopt}};
    } else if (kind == "choice" || kind == "score") {
        item.question.type = kind == "score" ? DecisionType::Score : DecisionType::Choice;
        if (item.question.type == DecisionType::Choice) { item.question.first_level = 0; }
        if (!present(obj, "options") || !obj.at("options").is_array()) {
            bad_request(scope + "options must be an array of at least 2 distinct labels",
                        scope + "options");
        }
        const Json& opts    = obj.at("options");
        const std::size_t n = opts.size();
        if (item.question.type == DecisionType::Choice &&
            (n < 2 || n > kMaximumDecisionOptions)) {
            bad_request(scope + "options must contain 2 to " +
                            std::to_string(kMaximumDecisionOptions) + " entries",
                        scope + "options");
        }
        if (item.question.type == DecisionType::Score) {
            const std::size_t max_levels =
                item.question.first_level == 1 ? 9 : kMaximumDecisionLevels;
            if (n < 2 || n > max_levels) {
                bad_request(scope + "options for score must contain 2 to " +
                                std::to_string(max_levels) + " levels",
                            scope + "options");
            }
        }
        std::set<std::string> seen;
        item.question.options.clear();
        item.question.options.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            const std::string label = json_text(opts[i]);
            if (label.empty()) {
                bad_request(scope + "options[" + std::to_string(i) + "] must not be empty",
                            scope + "options[" + std::to_string(i) + "]");
            }
            if (!seen.insert(label).second) {
                bad_request(scope + "options must be distinct",
                            scope + "options[" + std::to_string(i) + "]");
            }
            item.question.options.push_back(
                DecisionOption{.value = Json(label), .text = label, .description = std::nullopt});
        }
    } else {
        bad_request(scope + "kind must be choice, yes_no, noul or score", scope + "kind");
    }
    return item;
}

bool same_prefix(const DecideItem& a, const DecideItem& b) {
    const auto same_text = [](const auto& x, const auto& y) { return x == y || *x == *y; };
    if (a.runoff != b.runoff || a.rotations != b.rotations || a.recheck_margin != b.recheck_margin ||
        !same_text(a.model, b.model) ||
        ((!a.rotations || a.rotations->prior != ChoicePrior::Batch) && !same_text(a.state, b.state)) ||
        !same_text(a.instructions, b.instructions)) {
        return false;
    }
    return a.media == b.media ||
           std::equal(a.media->begin(), a.media->end(), b.media->begin(), b.media->end(),
                      [](const ContentPart& x, const ContentPart& y) {
                          return x.kind == y.kind && x.source.kind == y.source.kind &&
                                 x.source.value == y.source.value;
                      });
}

OutJson serialize_single_pass(const DecideItem& item, std::span<const double> probs,
                              const char* route) {
    const auto best = decision_winner(item.question, probs,
                                      item.rotations && item.rotations->canonical);
    OutJson prob_map = OutJson::object();
    for (std::size_t i = 0; i < item.question.options.size() && i < probs.size(); ++i) {
        prob_map[item.question.options[i].text] = probs[i];
    }
    const double lm = decide_log_margin(probs);
    OutJson entry   = {{"answer", item.question.options.at(best).text},
                       {"index", best},
                       {"probs", std::move(prob_map)},
                       {"margin", std::isfinite(lm) ? OutJson(lm) : OutJson(nullptr)},
                       {"route", route}};
    if (item.question.type == DecisionType::Score) {
        const int base = item.question.first_level;
        double score   = 0.0;
        for (std::size_t i = 0; i < probs.size(); ++i) {
            score += probs[i] * static_cast<double>(static_cast<int>(i) + base);
        }
        entry["score"] = score;
    }
    return entry;
}

OutJson serialize_decide_item(const DecideItem& item, const DecisionAnswer& answer) {
    const char* route = answer.reasoned ? "cot" : "one_forward";
    OutJson entry     = serialize_single_pass(item, answer.probabilities, route);
    if (answer.reasoned) {
        entry["reasoning_tokens"] = answer.reasoning_tokens;
        if (!answer.one_pass_probabilities.empty()) {
            entry["first_pass"] =
                serialize_single_pass(item, answer.one_pass_probabilities, "one_forward");
        }
    }
    OutJson diag        = {{"label_mass", answer.label_mass},
                           {"argmax_is_label", answer.argmax_is_label},
                           {"readout", answer.exact ? "exact" : "top_k"}};
    if (answer.shifts_used && item.rotations) {
        diag["shifts_used"] = answer.shifts_used;
        diag["prior_method"] = item.rotations->method();
        diag["prior_strength"] = item.rotations->strength();
    }
    entry["diagnostics"] = std::move(diag);
    return entry;
}

} // namespace

void DecideStats::record(std::uint64_t decisions, std::uint64_t escalated) {
    std::lock_guard<std::mutex> lock(mutex_);
    decisions_ += decisions;
    escalated_ += escalated;
}

DecideStatsSnapshot DecideStats::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    DecideStatsSnapshot out;
    out.decisions = decisions_;
    out.escalated = escalated_;
    out.cot_share = decisions_ == 0
                        ? 0.0
                        : static_cast<double>(escalated_) / static_cast<double>(decisions_);
    return out;
}

double decide_log_margin(std::span<const double> probabilities) {
    if (probabilities.size() < 2) { return 0.0; }
    double p1 = -1.0;
    double p2 = -1.0;
    for (const double p : probabilities) {
        if (p > p1) {
            p2 = p1;
            p1 = p;
        } else if (p > p2) {
            p2 = p;
        }
    }
    if (p1 <= 0.0) { return 0.0; }
    if (p2 <= 0.0) { return std::numeric_limits<double>::infinity(); }
    return std::log(p1) - std::log(p2);
}

bool decide_should_escalate(const DecideItem& item, const DecisionAnswer& answer) {
    if (!item.adaptive || answer.reasoned) { return false; }
    return decide_log_margin(answer.probabilities) < item.tau;
}

DecideBatchRequest parse_decide_request(const RequestJson& body) {
    if (!body.is_object()) { bad_request("request body must be a JSON object", ""); }
    DecideItem defaults;
    // AnyJev's score rubrics default to 1-based numbering unless first_level=0 is passed.
    defaults.question.first_level = 1;

    DecideBatchRequest out;
    if (body.contains("items")) {
        out.is_batch = true;
        refuse_unsupported_modes(body, "");
        refuse_unknown(body,
                       {"items", "model", "state", "instructions", "first_level", "level", "debias",
                        "canonical_order", "max_permutations", "adaptive_shifts", "adaptive_wave",
                        "adaptive_min_shifts", "adaptive_margin", "prior", "prior_strength",
                    "adaptive", "tau", "recheck_margin", "reasoning_budget", "cot_max_tokens",
                        "images", "audio", "videos"},
                       "");
        parse_shared_settings(body, defaults, "");
        if (!body.at("items").is_array() || body.at("items").empty()) {
            bad_request("items must be a non-empty array", "items");
        }
        const Json& items = body.at("items");
        if (items.size() > kMaximumDecisionQuestions) {
            bad_request("items may contain at most " + std::to_string(kMaximumDecisionQuestions) +
                            " entries",
                        "items");
        }
        out.items.reserve(items.size());
        for (std::size_t i = 0; i < items.size(); ++i) {
            out.items.push_back(
                parse_single_item(items[i], defaults, "items[" + std::to_string(i) + "]."));
        }
        return out;
    }

    out.is_batch = false;
    out.items.push_back(parse_single_item(body, defaults, ""));
    return out;
}

std::vector<DecideGroup> group_decide_items(const DecideBatchRequest& request) {
    std::vector<DecideGroup> groups;
    // At most 200 items. Compare the shared fields directly instead of serializing each
    // inherited document and media payload as a separate group key.
    for (std::size_t i = 0; i < request.items.size(); ++i) {
        const auto group = std::find_if(groups.begin(), groups.end(), [&](const DecideGroup& g) {
            return same_prefix(request.items[g.item_indices.front()], request.items[i]);
        });
        if (group == groups.end()) {
            groups.push_back(DecideGroup{{i}});
        } else {
            group->item_indices.push_back(i);
        }
    }
    return groups;
}

std::vector<DecideModelBucket> plan_decide_models(const DecideBatchRequest& request) {
    std::vector<DecideGroup> groups = group_decide_items(request);
    std::vector<DecideModelBucket> buckets;
    std::map<std::string, std::size_t> by_model;
    for (DecideGroup& group : groups) {
        const std::string& model = *request.items[group.item_indices.front()].model;
        auto [it, inserted]      = by_model.emplace(model, buckets.size());
        if (inserted) { buckets.push_back(DecideModelBucket{.model = model, .groups = {}}); }
        buckets[it->second].groups.push_back(std::move(group));
    }
    return buckets;
}

DecisionRequest build_decide_group_request(const DecideBatchRequest& request,
                                           const DecideGroup& group) {
    const DecideItem& rep = request.items[group.item_indices.front()];
    DecisionRequest dreq;
    dreq.dialect          = DecisionDialect::SystemOne;
    dreq.model            = *rep.model;
    dreq.state            = *rep.state;
    dreq.instructions     = *rep.instructions;
    dreq.media            = *rep.media;
    dreq.runoff           = rep.runoff;
    dreq.rotations        = rep.rotations;
    dreq.recheck_margin   = rep.recheck_margin;
    dreq.reasoning_margin = 0.0;
    dreq.questions.reserve(group.item_indices.size());
    for (const std::size_t idx : group.item_indices) {
        DecisionQuestion q = request.items[idx].question;
        q.id               = "item_" + std::to_string(idx);
        if (rep.rotations && rep.rotations->prior == ChoicePrior::Batch) {
            q.item_state = request.items[idx].state;
        }
        dreq.questions.push_back(std::move(q));
    }
    validate_choice_prior(dreq);
    return dreq;
}

std::vector<DecisionAnswer> run_decide_batch(
    const DecideBatchRequest& request,
    const std::function<void(const DecideModelBucket&, std::vector<DecisionAnswer>&)>& run_bucket,
    DecideStats& stats) {
    std::vector<DecisionAnswer> answers(request.items.size());
    const std::vector<DecideModelBucket> buckets = plan_decide_models(request);
    for (const DecideModelBucket& bucket : buckets) { run_bucket(bucket, answers); }
    std::uint64_t escalated = 0;
    for (const DecisionAnswer& answer : answers) {
        if (answer.reasoned) { ++escalated; }
    }
    stats.record(static_cast<std::uint64_t>(request.items.size()), escalated);
    return answers;
}

std::string make_decide_response(const DecideBatchRequest& request,
                                 std::span<const DecisionAnswer> answers) {
    if (!request.is_batch) {
        return serialize_decide_item(request.items.front(), answers.front()).dump();
    }
    OutJson list = OutJson::array();
    for (std::size_t i = 0; i < request.items.size(); ++i) {
        list.push_back(serialize_decide_item(request.items[i], answers[i]));
    }
    return OutJson{{"decisions", std::move(list)}}.dump();
}

std::string make_decide_stats_response(const DecideStatsSnapshot& stats) {
    return OutJson{{"decisions", stats.decisions},
                   {"escalated", stats.escalated},
                   {"cot_share", stats.cot_share}}
        .dump();
}

void HttpServer::handle_decide_stats(httplib::Response& res) const {
    res.set_header("Cache-Control", "no-store");
    res.set_content(make_decide_stats_response(decide_stats_.snapshot()), "application/json");
}

void HttpServer::handle_decide(const httplib::Request& req, httplib::Response& res) {
    try {
        const RequestJson body         = parse_json_body(req);
        const DecideBatchRequest batch = parse_decide_request(body);
        const std::vector<DecisionAnswer> answers = run_decide_batch(
            batch,
            [&](const DecideModelBucket& bucket, std::vector<DecisionAnswer>& out) {
                // One lease per model bucket: released on scope exit before the next model's lease
                // is acquired so mixed-model batches never deadlock a single-slot server.
                ModelRegistry::Lease lease = lease_model(bucket.model, req);
                for (const DecideGroup& group : bucket.groups) {
                    DecisionRequest dreq = build_decide_group_request(batch, group);
                    dreq.model           = lease.model();
                    const auto should_escalate = [&](std::size_t pos,
                                                     const DecisionAnswer& answer) {
                        return decide_should_escalate(batch.items[group.item_indices[pos]], answer);
                    };
                    DecisionExecutionResult part = execute_decisions(
                        dreq, nullptr, lease, req, "anyjev_decide", should_escalate);
                    for (std::size_t pos = 0; pos < group.item_indices.size(); ++pos) {
                        out[group.item_indices[pos]] = std::move(part.answers[pos]);
                    }
                }
            },
            decide_stats_);
        res.set_content(make_decide_response(batch, answers), "application/json");
    } catch (const ApiException& exception) {
        write_openai_error(res, exception.error());
    } catch (const std::exception& exception) {
        ApiError error;
        error.status  = 500;
        error.type    = "internal_error";
        error.message = exception.what();
        write_openai_error(res, error);
    }
}

} // namespace ninfer::serve
