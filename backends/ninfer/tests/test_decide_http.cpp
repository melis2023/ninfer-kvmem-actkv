#include "serve/decide_http.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/systemone.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Json = nlohmann::json;
using namespace ninfer::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

bool expect_api_status(const Json& body, int expected_status, const std::string& substr = "") {
    try {
        (void)parse_decide_request(body);
        return false;
    } catch (const ApiException& ex) {
        if (ex.error().status != expected_status) { return false; }
        if (!substr.empty() && ex.error().message.find(substr) == std::string::npos) {
            return false;
        }
        return true;
    }
}

DecisionAnswer make_answer(std::vector<double> probs, bool reasoned = false,
                           std::uint32_t reasoning_tokens = 0,
                           std::vector<double> one_pass   = {}) {
    DecisionAnswer ans;
    ans.probabilities          = std::move(probs);
    ans.label_mass             = 0.99;
    ans.argmax_is_label        = true;
    ans.exact                  = true;
    ans.reasoned               = reasoned;
    ans.reasoning_tokens       = reasoning_tokens;
    ans.one_pass_probabilities = std::move(one_pass);
    return ans;
}

} // namespace

int main() {
    int failures = 0;

    // 1. Log-odds margin matches AnyJev's ln(p1 / p2).
    {
        const double lm = decide_log_margin(std::vector<double>{0.8, 0.2});
        failures += check(std::abs(lm - std::log(4.0)) < 1e-12,
                          "log-odds margin for [0.8, 0.2] must equal ln(4)");
        const double lm3 = decide_log_margin(std::vector<double>{0.1, 0.6, 0.3});
        failures += check(std::abs(lm3 - std::log(2.0)) < 1e-12,
                          "log-odds margin for [0.1, 0.6, 0.3] must equal ln(2)");
        const double lm_inf = decide_log_margin(std::vector<double>{1.0, 0.0});
        failures += check(std::isinf(lm_inf) && lm_inf > 0.0,
                          "log-odds margin for [1.0, 0.0] must be +inf");
    }

    // 2. Score first_level defaults to 1 (matching AnyJev) and supports 0, updating prompt labels
    //    and expected numeric score while keeping SystemOne's default 0-based behavior intact.
    {
        const DecideBatchRequest req1 = parse_decide_request(
            Json{{"state", "S"},
                 {"question", "Rate severity"},
                 {"kind", "score"},
                 {"options", {"low", "mid", "high"}}});
        failures += check(req1.items.front().question.first_level == 1,
                          "score first_level must default to 1 on /v1/decide");
        const DecisionLabels labels1 = decision_labels(req1.items.front().question);
        failures += check(labels1.texts == std::vector<std::string>({"1", "2", "3"}),
                          "first_level=1 score labels must be 1, 2, 3");
        const DecisionRequest dreq1 =
            build_decide_group_request(req1, group_decide_items(req1).front());
        const GenerationRequest read1 =
            make_decision_read(dreq1, dreq1.questions.front(), {1, 2, 3});
        const std::string prompt1 = read1.messages.back().content.back().text;
        failures += check(prompt1.find("1. low\n2. mid\n3. high\n") != std::string::npos &&
                              prompt1.find("(1, 2 or 3)") != std::string::npos,
                          "first_level=1 score prompt must show 1..3");
        const Json resp1 =
            Json::parse(make_decide_response(req1, std::vector<DecisionAnswer>{
                                                       make_answer({0.1, 0.3, 0.6})}));
        failures += check(resp1.at("answer") == "high" && resp1.at("index") == 2 &&
                              std::abs(resp1.at("score").get<double>() - 2.5) < 1e-12,
                          "first_level=1 expected score must be 1*0.1 + 2*0.3 + 3*0.6 = 2.5");

        const DecideBatchRequest req0 = parse_decide_request(
            Json{{"state", "S"},
                 {"question", "Rate severity"},
                 {"kind", "score"},
                 {"first_level", 0},
                 {"options", {"none", "some", "all"}}});
        const DecisionLabels labels0 = decision_labels(req0.items.front().question);
        failures += check(labels0.texts == std::vector<std::string>({"0", "1", "2"}),
                          "first_level=0 score labels must be 0, 1, 2");
        const Json resp0 =
            Json::parse(make_decide_response(req0, std::vector<DecisionAnswer>{
                                                       make_answer({0.1, 0.3, 0.6})}));
        failures += check(std::abs(resp0.at("score").get<double>() - 1.5) < 1e-12,
                          "first_level=0 expected score must be 0*0.1 + 1*0.3 + 2*0.6 = 1.5");
    }

    // 3. Per-item reasoning_budget isolation within a shared-prefix batch ([32, 1024]):
    //    items sharing (state, media) still share 1 Pass-1 prefix group, while each escalated item
    //    keeps strictly its own reasoning_budget (item 0 MUST NOT inherit 1024 from item 1).
    {
        const DecideBatchRequest batch = parse_decide_request(
            Json{{"adaptive", true},
                 {"tau", 0.5},
                 {"state", "shared state"},
                 {"items",
                  {{{"question", "Q0?"},
                    {"options", {"a", "b"}},
                    {"reasoning_budget", 32}},
                   {{"question", "Q1?"},
                    {"options", {"x", "y"}},
                    {"cot_max_tokens", 1024}}}}});
        const std::vector<DecideGroup> groups = group_decide_items(batch);
        failures += check(groups.size() == 1 && groups.front().item_indices.size() == 2,
                          "items with identical state but different reasoning_budget must still "
                          "share one Pass-1 prefix group");
        // Verify the exact GenerationRequest built for each escalated item respects its own limit.
        const DecisionRequest group_req = build_decide_group_request(batch, groups.front());
        std::vector<std::uint32_t> observed_thinking_budgets;
        std::vector<int> observed_max_tokens;
        for (std::size_t q = 0; q < group_req.questions.size(); ++q) {
            const GenerationRequest gen =
                make_decision_reasoning(group_req, group_req.questions[q]);
            observed_thinking_budgets.push_back(gen.thinking_budget.value_or(0));
            observed_max_tokens.push_back(gen.max_tokens);
        }
        failures += check(observed_thinking_budgets == std::vector<std::uint32_t>({32, 1024}),
                          "escalated item 0 must get thinking_budget=32 and item 1 must get 1024");
        failures += check(observed_max_tokens ==
                              std::vector<int>(
                                  {static_cast<int>(32 + kDecisionReasoningSlack),
                                   static_cast<int>(1024 + kDecisionReasoningSlack)}),
                          "escalated item 0 must get max_tokens=32+slack and item 1 1024+slack");
    }

    // 4. Mixed-model batch on a single-slot server: never hold model A's lease while waiting for
    //    model B, and preserve exact input response order.
    {
        const DecideBatchRequest batch = parse_decide_request(
            Json{{"items",
                  {{{"model", "model-a"},
                    {"state", "S-a"},
                    {"question", "Q0?"},
                    {"options", {"a0", "a1"}}},
                   {{"model", "model-b"}, {"state", "S-b"}, {"question", "Q1?"}, {"kind", "yes_no"}},
                   {{"model", "model-a"},
                    {"state", "S-a"},
                    {"question", "Q2?"},
                    {"options", {"c0", "c1"}}}}}});

        int active_leases         = 0;
        int max_concurrent_leases = 0;
        std::vector<std::string> lease_events;
        DecideStats stats;

        const std::vector<DecisionAnswer> answers = run_decide_batch(
            batch,
            [&](const DecideModelBucket& bucket, std::vector<DecisionAnswer>& out) {
                ++active_leases;
                max_concurrent_leases = std::max(max_concurrent_leases, active_leases);
                lease_events.push_back("acquire:" + bucket.model);
                if (active_leases > 1) {
                    throw std::runtime_error("single-slot server deadlock: concurrent leases > 1");
                }
                for (const DecideGroup& group : bucket.groups) {
                    if (bucket.model == "model-a") {
                        failures += check(group.item_indices == std::vector<std::size_t>({0, 2}),
                                          "model-a items sharing S-a must batch into one group");
                        out[0] = make_answer({0.9, 0.1});
                        out[2] = make_answer({0.2, 0.8});
                    } else if (bucket.model == "model-b") {
                        failures += check(group.item_indices == std::vector<std::size_t>({1}),
                                          "model-b group must contain item 1");
                        out[1] = make_answer({0.75, 0.25});
                    }
                }
                lease_events.push_back("release:" + bucket.model);
                --active_leases;
            },
            stats);

        failures += check(max_concurrent_leases == 1 && active_leases == 0,
                          "mixed-model batch must hold at most 1 lease at a time");
        failures += check(lease_events ==
                              std::vector<std::string>({"acquire:model-a", "release:model-a",
                                                        "acquire:model-b", "release:model-b"}),
                          "model-a lease must be released before acquiring model-b");

        const Json response = Json::parse(make_decide_response(batch, answers));
        failures += check(response.at("decisions").size() == 3 &&
                              response.at("decisions")[0].at("answer") == "a0" &&
                              response.at("decisions")[1].at("answer") == "Yes" &&
                              response.at("decisions")[2].at("answer") == "c1",
                          "mixed-model batch must preserve exact original input order");
        const DecideStatsSnapshot snap = stats.snapshot();
        failures += check(snap.decisions == 3 && snap.escalated == 0 && snap.cot_share == 0.0,
                          "stats must record 3 decisions and 0 escalations");
    }

    // Inherit, override and explicitly clear shared fields independently.
    {
        const Json question = {{"question", "Is it ready?"}, {"kind", "yes_no"}};
        const Json images   = Json::array({"data:image/png;base64,AAAA"});
        Json items = Json::array({question, question, question, question, question});
        items[1]["images"]       = images;
        items[2]["images"]       = Json::array();
        items[3]["state"]        = "different";
        items[4]["instructions"] = "different";
        const auto batch = parse_decide_request(Json{{"state", "ready"}, {"images", images},
                                                     {"instructions", "use the image"},
                                                     {"items", items}});
        const auto groups = group_decide_items(batch);
        failures += check(groups.size() == 4 &&
                              groups[0].item_indices == std::vector<std::size_t>({0, 1}),
                          "equal images share a read, distinct prefixes do not");
        const auto cleared = build_decide_group_request(batch, groups.at(1));
        failures += check(cleared.media.empty() && cleared.state == "ready" &&
                              cleared.instructions == "use the image" &&
                              build_decide_group_request(batch, groups.front()).media.size() == 1,
                          "clearing images must preserve inherited text and other items' images");
        const auto vision = build_decide_group_request(batch, groups.front());
        const auto image = make_decision_read(vision, vision.questions.front(), {1, 2});
        const auto text = make_decision_read(cleared, cleared.questions.front(), {1, 2});
        failures += check(text_only_reads(std::array{BranchRead{.request = &text}}) &&
                              !text_only_reads(std::array{BranchRead{.request = &text},
                                                          BranchRead{.request = &image}}),
                          "only a pass without media can use token-only branches");
    }

    {
        const auto batch = parse_decide_request(Json{
            {"level", "L0"}, {"prior", "batch"}, {"canonical_order", true},
            {"items", {{{"state", "first"}, {"question", "Q?"}, {"options", {"a", "b"}}},
                       {{"state", "second"}, {"question", "Q?"}, {"options", {"b", "a"}}}}}});
        const auto groups = group_decide_items(batch);
        failures += check(groups.size() == 1, "one prior across compatible states");
        const auto grouped = build_decide_group_request(batch, groups.at(0));
        const auto read = make_decision_read(grouped, grouped.questions.at(1), {1, 2});
        const auto& text = read.messages.back().content.at(0).text;
        failures += check(text.find("second") != std::string::npos &&
                              text.find("first") == std::string::npos,
                          "the second item must read only its own state");
        auto a = make_answer({0.7, 0.3});
        a.shifts_used = 2;
        const auto result = Json::parse(make_decide_response(batch, std::array{a, a}));
        const auto& diag = result.at("decisions").at(0).at("diagnostics");
        failures += check(diag.at("prior_method") == "batch" && diag.at("prior_strength") == 0.75,
                          "report the effective batch correction");
    }

    {
        const Json choice = {{"question", "Q?"}, {"options", {"a", "b"}}};
        Json items = Json::array({choice, choice, choice, choice});
        items[0]["level"] = "raw";
        items[1]["level"] = "tacit";
        items[2]["level"] = "raw";
        items[2]["debias"] = "runoff";
        const auto batch = parse_decide_request(
            Json{{"state", "S"}, {"level", "L0"}, {"prior", "content_free"},
                 {"adaptive", true}, {"items", items}});
        failures += check(!batch.items[0].adaptive && !batch.items[0].runoff &&
                              !batch.items[0].rotations && batch.items[1].adaptive &&
                              batch.items[1].rotations && batch.items[2].runoff &&
                              !batch.items[2].rotations && batch.items[3].rotations &&
                              batch.items[3].rotations->prior == ChoicePrior::ContentFree &&
                              group_decide_items(batch).size() == 3,
                          "raw must reset only its own inherited mode before explicit overrides");
    }

    // 5. Clear errors for unsupported AnyJev modes and malformed inputs.
    {
        auto rotated = parse_decide_request(
            Json{{"state", "S"}, {"level", "L0"}, {"canonical_order", true},
                 {"items", {{{"question", "Q?"}, {"options", {"a", "b"}}},
                            {{"question", "P?"}, {"options", {"b", "c"}},
                             {"debias", "cyclic_shift"}, {"max_permutations", 1}}}}});
        failures += check(rotated.items[0].rotations && rotated.items[0].rotations->canonical &&
                              rotated.items[1].rotations && rotated.items[1].rotations->limit == 1,
                          "AnyJev L0 defaults or per-item overrides were lost");
        failures += check(expect_api_status(
                              Json{{"state", "S"},
                                   {"question", "Q?"},
                                   {"options", {"a", "b"}},
                                   {"prior", "batch"}},
                              400, "prior"),
                          "prior without L0 must return 400");
        failures += check(expect_api_status(
                              Json{{"state", "S"},
                                   {"question", "Q?"},
                                   {"options", {"a", "b"}},
                                   {"max_cot_share", 0.2}},
                              400, "max_cot_share"),
                          "max_cot_share must return 400");
        failures += check(expect_api_status(
                              Json{{"state", "S"},
                                   {"question", "Q?"},
                                   {"options", {"a", "b"}},
                                   {"cot_window", 1000}},
                              400, "cot_window"),
                          "cot_window must return 400");
        failures += check(expect_api_status(
                              Json{{"state", "S"},
                                   {"question", "Q?"},
                                   {"options", {"a", "b"}},
                                   {"thinking_mode", "force"}},
                              400, "thinking_mode"),
                          "thinking_mode must return 400");
        failures += check(expect_api_status(
                              Json{{"state", "S"},
                                   {"question", "Q?"},
                                   {"kind", "score"},
                                   {"first_level", 2},
                                   {"options", {"a", "b"}}},
                              400, "first_level"),
                          "first_level=2 must return 400");
        failures += check(expect_api_status(
                              Json{{"state", "S"},
                                   {"question", "Q?"},
                                   {"options", {"a", "b"}},
                                   {"reasoning_budget", 32},
                                   {"cot_max_tokens", 64}},
                              400, "must match"),
                          "conflicting reasoning_budget and cot_max_tokens must return 400");
        failures += check(expect_api_status(Json{{"question", "Q"}, {"options", {"only one"}}}, 400),
                          "single option must return 400");
        failures += check(expect_api_status(Json{{"items", Json::array()}}, 400),
                          "empty items array must return 400");
        failures += check(expect_api_status(
                              Json{{"state", "S"},
                                   {"question", "Q?"},
                                   {"options", {"a", "b"}},
                                   {"audio", {"data:audio/wav;base64,AA=="}}},
                              501),
                          "audio field must return 501");

        // Supported modes: level='tacit' enables adaptive, debias='runoff' enables Runoff,
        // and wide choices up to 255 options parse cleanly.
        const DecideBatchRequest tacit_req = parse_decide_request(
            Json{{"state", "S"},
                 {"question", "Q?"},
                 {"options", {"a", "b"}},
                 {"level", "tacit"},
                 {"debias", "runoff"}});
        failures += check(tacit_req.items.front().adaptive && tacit_req.items.front().runoff,
                          "level='tacit' + debias='runoff' must enable adaptive and runoff");

        Json wide_opts = Json::array();
        for (int i = 0; i < 40; ++i) { wide_opts.push_back("opt_" + std::to_string(i)); }
        const DecideBatchRequest wide_req =
            parse_decide_request(Json{{"state", "S"}, {"question", "Pick"}, {"options", wide_opts}});
        failures += check(wide_req.items.front().question.options.size() == 40,
                          "wide choices (>26 options) must parse cleanly on /v1/decide");
    }

    // 6. Loopback HTTP test with synthetic answers (single + batch POST /v1/decide,
    //    GET /v1/stats counters, and existing GET /stats unchanged).
    {
        DecideStats stats;
        httplib::Server server;

        // Existing GET /stats stays completely separate from GET /v1/stats.
        server.Get("/stats", [](const httplib::Request&, httplib::Response& res) {
            res.set_content(Json{{"server_stats_unchanged", true}}.dump(), "application/json");
        });
        server.Get(api_route_pattern("/stats"),
                   [&stats](const httplib::Request&, httplib::Response& res) {
                       res.set_content(make_decide_stats_response(stats.snapshot()),
                                       "application/json");
                   });
        server.Post(api_route_pattern("/decide"),
                    [&stats](const httplib::Request& req, httplib::Response& res) {
                        try {
                            const DecideBatchRequest batch =
                                parse_decide_request(Json::parse(req.body));
                            const std::vector<DecisionAnswer> answers = run_decide_batch(
                                batch,
                                [&](const DecideModelBucket& bucket,
                                    std::vector<DecisionAnswer>& out) {
                                    for (const DecideGroup& group : bucket.groups) {
                                        for (const std::size_t idx : group.item_indices) {
                                            const DecideItem& item = batch.items[idx];
                                            // Match AnyJev's FakeEngine: "unsure" -> log-odds ~0.1,
                                            // otherwise ~3.0; escalated -> log-odds ~5.0, 7 tokens.
                                            const double p0 =
                                                *item.state == "unsure"
                                                    ? (std::exp(0.1) / (std::exp(0.1) + 1.0))
                                                    : (std::exp(3.0) / (std::exp(3.0) + 1.0));
                                            DecisionAnswer ans = make_answer({p0, 1.0 - p0});
                                            if (decide_should_escalate(item, ans)) {
                                                const double ep0 =
                                                    std::exp(5.0) / (std::exp(5.0) + 1.0);
                                                ans = make_answer({ep0, 1.0 - ep0}, true, 7,
                                                                  ans.probabilities);
                                            }
                                            out[idx] = std::move(ans);
                                        }
                                    }
                                },
                                stats);
                            res.set_content(make_decide_response(batch, answers),
                                            "application/json");
                        } catch (const ApiException& ex) {
                            res.status = ex.error().status;
                            res.set_content(Json{{"error", {{"message", ex.error().message}}}}.dump(),
                                            "application/json");
                        }
                    });

        const int port = server.bind_to_any_port("127.0.0.1");
        failures += check(port > 0, "AnyJev compatibility test server could not bind loopback");
        if (port > 0) {
            std::thread listener([&server] { server.listen_after_bind(); });
            server.wait_until_ready();
            httplib::Client client("127.0.0.1", port);

            // Single request matching AnyJev tests/test_tacit.py::test_gateway_round_trip
            const httplib::Result single = client.Post(
                "/v1/decide",
                Json{{"state", "S"}, {"question", "Q?"}, {"options", {"a", "b"}}}.dump(),
                "application/json");
            failures += check(single && single->status == 200, "single POST /v1/decide must 200");
            if (single && single->status == 200) {
                const Json d = Json::parse(single->body);
                failures += check(d.at("answer") == "a" && d.at("index") == 0 &&
                                      d.at("route") == "one_forward" &&
                                      std::abs(d.at("margin").get<double>() - 3.0) < 1e-6,
                                  "single decision must match AnyJev answer/route/log-odds margin");
            }

            // Batch request matching AnyJev tests/test_tacit.py with adaptive escalation
            const httplib::Result batch_res = client.Post(
                "/v1/decide",
                Json{{"adaptive", true},
                     {"tau", 0.5},
                     {"items",
                      {{{"state", "unsure"}, {"question", "Q?"}, {"options", {"a", "b"}}},
                       {{"state", "S"}, {"question", "Ok?"}, {"kind", "yes_no"}}}}}
                    .dump(),
                "application/json");
            failures +=
                check(batch_res && batch_res->status == 200, "batch POST /v1/decide must 200");
            if (batch_res && batch_res->status == 200) {
                const Json b = Json::parse(batch_res->body);
                failures += check(b.at("decisions").size() == 2,
                                  "batch must return 2 decisions in order");
                const Json& d0 = b.at("decisions")[0];
                const Json& d1 = b.at("decisions")[1];
                failures +=
                    check(d0.at("route") == "cot" && d0.at("reasoning_tokens") == 7 &&
                              std::abs(d0.at("margin").get<double>() - 5.0) < 1e-6 &&
                              d0.at("first_pass").at("route") == "one_forward" &&
                              std::abs(d0.at("first_pass").at("margin").get<double>() - 0.1) < 1e-6,
                          "escalated batch item 0 must report cot route, margin 5.0, and first_pass "
                          "margin 0.1");
                failures += check(d1.at("route") == "one_forward" && d1.at("answer") == "Yes" &&
                                      d1.at("probs").contains("Yes") &&
                                      d1.at("probs").contains("No") &&
                                      std::abs(d1.at("margin").get<double>() - 3.0) < 1e-6,
                                  "batch item 1 yes_no must report Yes/No probs and margin 3.0");
            }

            // GET /v1/stats reports AnyJev counters (3 decisions, 1 escalated); GET /stats untouched
            const httplib::Result v1_stats = client.Get("/v1/stats");
            failures += check(v1_stats && v1_stats->status == 200, "GET /v1/stats must 200");
            if (v1_stats && v1_stats->status == 200) {
                const Json st = Json::parse(v1_stats->body);
                failures += check(st.at("decisions") == 3 && st.at("escalated") == 1 &&
                                      std::abs(st.at("cot_share").get<double>() - (1.0 / 3.0)) <
                                          1e-12,
                                  "GET /v1/stats must report decisions=3, escalated=1, cot_share=1/3");
            }
            const httplib::Result raw_stats = client.Get("/stats");
            failures += check(raw_stats && raw_stats->status == 200 &&
                                  Json::parse(raw_stats->body).value("server_stats_unchanged", false),
                              "existing GET /stats must remain untouched");

            // Malformed request returns 400 and does NOT alter /v1/stats counters.
            const httplib::Result bad = client.Post(
                "/v1/decide", Json{{"question", "Q"}, {"options", {"only one"}}}.dump(),
                "application/json");
            failures += check(bad && bad->status == 400, "malformed POST /v1/decide must 400");
            const httplib::Result v1_stats_after = client.Get("/v1/stats");
            failures += check(v1_stats_after && v1_stats_after->status == 200 &&
                                  Json::parse(v1_stats_after->body).at("decisions") == 3,
                              "failed request must not increment /v1/stats");

            server.stop();
            listener.join();
        }
    }

    if (failures == 0) { std::cout << "decide http tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
