// HTTP handling of the typed decision endpoints: POST /v1/systemone and POST /v1/decisions, one
// read per question (per label character for a wide choice) on the served chat model.
#include "ninfer/request.h"
#include "serve/http_server.h"
#include "serve/http_transport.h"
#include "serve/openai_chat.h"
#include "serve/request_events.h"
#include "serve/request_validation.h"
#include "serve/systemone.h"
#include "serve/decision_rotations.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::serve {

HttpServer::DecisionExecutionResult HttpServer::execute_decisions(
    DecisionRequest& request, GenerationRequest* conversation, ModelRegistry::Lease& lease,
    const httplib::Request& req, const char* protocol,
    std::function<bool(std::size_t, const DecisionAnswer&)> should_escalate) {
    std::vector<DecisionLabels> labels;
    // Each question's reads (decision_read_nodes): its label characters as the model's tokens,
    // each one token.
    std::vector<std::vector<DecisionReadNode>> nodes;
    std::vector<GenerationRequest> questions;
    // Reads of media run as requests that resume from the first read's state in the context
    // cache: a branch's prompt is its tokens alone.
    bool has_media = false;
    std::map<std::string, ninfer::TokenId> resolved;
    const auto token = [&](const std::string& piece) {
        auto found = resolved.find(piece);
        if (found == resolved.end()) {
            const std::vector<ninfer::TokenId> ids = lease.service().tokenize(piece, false);
            if (ids.size() != 1) {
                bad_request("label " + piece + " is not one token of the model's tokenizer",
                            "questions");
            }
            found = resolved.emplace(piece, ids.front()).first;
        }
        return found->second;
    };
    validate_decision_media(request, conversation);
    has_media = !request.media.empty() || (conversation && conversation->media_item_count() != 0);
    if (has_media) {
        if (!lease.service().options().enable_vision) {
            ApiError error;
            error.status  = 501;
            error.type    = "not_implemented_error";
            error.param   = request.media.empty() ? "conversation.messages" : "images";
            error.message = "the served model reads no images or video";
            throw ApiException(std::move(error));
        }
        std::vector<ContentPart*> media;
        for (ContentPart& part : request.media) { media.push_back(&part); }
        if (conversation) {
            for (ChatTurn& turn : conversation->messages) {
                for (ContentPart& part : turn.content) {
                    if (part.kind != ContentKind::Text) { media.push_back(&part); }
                }
            }
        }
        // Bound owned copies before materializing sources. Later digit reads refer to these
        // requests, not new media copies; Runoff also owns judgements and rotated listings.
        std::size_t copies = 1 + request.questions.size();
        if (request.runoff) {
            ++copies;
            for (const DecisionQuestion& question : request.questions) {
                if (question.type == DecisionType::Choice) {
                    copies += 2 * question.options.size();
                }
            }
        }
        // L0 keeps one additional listing per active question at a time.
        if (request.rotations) { copies += request.questions.size(); }
        lease.service().acquire_read_media(media, kMaximumDecisionMediaCopies / copies,
                                           [&req] { return client_disconnected(req); });
    }
    // Canonicalize first so the initial read, every shift and any later reasoning all see
    // the same base order. Restore the caller's indices and typed values before serialization.
    std::map<std::size_t, std::vector<std::size_t>> canonical;
    std::map<std::size_t, ChoiceRotations> rotations;
    if (request.rotations) {
        for (std::size_t q = 0; q < request.questions.size(); ++q) {
            auto& question = request.questions[q];
            if (question.type != DecisionType::Choice) { continue; }
            rotations.try_emplace(q, question.options.size(), *request.rotations);
            if (request.rotations->canonical) {
                auto& order = canonical[q];
                order = canonical_choices(question);
                auto original = question.options;
                for (std::size_t i = 0; i < order.size(); ++i) {
                    question.options[i] = std::move(original[order[i]]);
                }
            }
        }
    }
    resolve_decision_labels(request, [&](const std::string& text) {
        return lease.service().tokenize(text, false);
    });
    for (const DecisionQuestion& question : request.questions) {
        labels.push_back(decision_labels(question));
        nodes.push_back(decision_read_nodes(labels.back(), token));
        questions.push_back(
            make_decision_read(request, question, nodes.back().front().readout, conversation));
    }
    GenerationService& service = lease.service();
    const auto cancelled       = [&req] { return client_disconnected(req); };
    // A read is never continued, so its own continuation is the first the cache evicts, and it
    // starts no session lineage.
    const ninfer::ContextCacheHints read_cache{
        .retention            = ninfer::CacheRetentionHint::Disposable,
        .update_session_index = false,
    };
    const RequestLogMetadata metadata{.model = request.model};
    std::uint64_t input_tokens  = 0;
    std::uint64_t output_tokens = 0;
    // Runs `reads` and returns their first tokens' records in order. With the Engine's branched
    // reads the state runs once, up to its cache boundary, and each read runs as a block over it in
    // shared passes. Otherwise (no branched reads, or media) the first read runs alone and leaves
    // the state in the context cache, and the rest resume from it a lane's worth at a time, each
    // window submitted as one group.
    const auto run_pass = [&](std::span<const BranchRead> reads) {
        std::vector<ninfer::TokenLogprob> records;
        records.reserve(reads.size());
        std::optional<PreparedRequest> branched;
        if (service.runs_branches() && text_only_reads(reads)) {
            try {
                branched.emplace(
                    service.submit_branches(reads, {.phase_timings = true}, cancelled, read_cache));
            } catch (const std::length_error&) {
                // A read longer past the state than one shared pass holds: the windows read them.
            }
        }
        if (branched) {
            PreparedRequest& prepared = *branched;
            const std::shared_ptr<RequestLifecycle> lifecycle =
                begin_request(make_request_log_context(++request_seq_, protocol,
                                                       *reads.front().request, metadata, prepared));
            GenerationOutcome outcome;
            try {
                outcome = service.run(prepared, nullptr, cancelled);
            } catch (const ApiException& exception) {
                lifecycle->failure(make_generation_request_failure(exception.error()));
                throw;
            }
            lifecycle->done(outcome);
            if (outcome.branches.size() != reads.size()) {
                throw std::logic_error(
                    "the branched read returned a record count unlike its reads");
            }
            for (ninfer::BranchResult& branch : outcome.branches) {
                input_tokens += branch.prompt_tokens;
                output_tokens += 1;
                records.push_back(std::move(branch.first));
            }
            return records;
        }
        const std::size_t lanes =
            std::max<std::size_t>(1, static_cast<std::size_t>(service.options().max_concurrency));
        for (std::size_t begin = 0; begin < reads.size();) {
            const std::size_t end =
                std::min(begin == 0 ? std::size_t{1} : begin + lanes, reads.size());
            std::vector<StagedRequest> staged;
            for (std::size_t index = begin; index < end; ++index) {
                staged.push_back(service.stage_read(reads[index], {.phase_timings = true},
                                                    cancelled, read_cache));
            }
            std::vector<PreparedRequest> batch = service.submit_group(std::move(staged));
            std::vector<std::shared_ptr<RequestLifecycle>> lifecycles;
            for (std::size_t offset = 0; offset < batch.size(); ++offset) {
                lifecycles.push_back(begin_request(make_request_log_context(
                    ++request_seq_, protocol, *reads[begin + offset].request, metadata,
                    batch[offset])));
            }
            for (std::size_t offset = 0; offset < batch.size(); ++offset) {
                GenerationOutcome outcome;
                try {
                    outcome = service.run(batch[offset], nullptr, cancelled);
                } catch (const ApiException& exception) {
                    lifecycles[offset]->failure(make_generation_request_failure(exception.error()));
                    throw;
                }
                lifecycles[offset]->done(outcome);
                input_tokens += outcome.prompt_tokens;
                output_tokens += outcome.completion_tokens;
                if (outcome.content_logprobs.empty()) {
                    throw std::runtime_error("the decision read produced no answer token");
                }
                records.push_back(std::move(outcome.content_logprobs.front()));
            }
            begin = end;
        }
        return records;
    };
    const auto run_reads = [&](std::span<const BranchRead> reads) {
        constexpr auto limit = ninfer::kMaximumGenerationBranches;
        if (reads.size() <= limit) { return run_pass(reads); }
        std::vector<ninfer::TokenLogprob> records;
        records.reserve(reads.size());
        while (!reads.empty()) {
            auto part = reads.first(std::min(limit, reads.size()));
            for (auto& record : run_pass(part)) { records.push_back(std::move(record)); }
            reads = reads.subspan(part.size());
        }
        return records;
    };
    // Runs `requests` as generations, a lane's worth (--max-concurrency) at a time, each window
    // submitted as one group, and returns their outcomes in order.
    const auto run_generations = [&](std::span<const GenerationRequest> requests) {
        std::vector<GenerationOutcome> outcomes;
        outcomes.reserve(requests.size());
        const std::size_t lanes =
            std::max<std::size_t>(1, static_cast<std::size_t>(service.options().max_concurrency));
        for (std::size_t begin = 0; begin < requests.size();) {
            const std::size_t end = std::min(begin + lanes, requests.size());
            std::vector<StagedRequest> staged;
            for (std::size_t index = begin; index < end; ++index) {
                staged.push_back(service.stage(requests[index], GenerationConsumerMode::Aggregate,
                                               {.phase_timings = true}, cancelled, read_cache));
            }
            std::vector<PreparedRequest> batch = service.submit_group(std::move(staged));
            std::vector<std::shared_ptr<RequestLifecycle>> lifecycles;
            for (std::size_t offset = 0; offset < batch.size(); ++offset) {
                lifecycles.push_back(begin_request(make_request_log_context(
                    ++request_seq_, protocol, requests[begin + offset], metadata, batch[offset])));
            }
            for (std::size_t offset = 0; offset < batch.size(); ++offset) {
                GenerationOutcome outcome;
                try {
                    outcome = service.run(batch[offset], nullptr, cancelled);
                } catch (const ApiException& exception) {
                    lifecycles[offset]->failure(make_generation_request_failure(exception.error()));
                    throw;
                }
                lifecycles[offset]->done(outcome);
                input_tokens += outcome.prompt_tokens;
                output_tokens += outcome.completion_tokens;
                outcomes.push_back(std::move(outcome));
            }
            begin = end;
        }
        return outcomes;
    };
    // The reads of the questions `which` names, in order, and the first read of each.
    const auto reads_of = [&](std::span<const std::size_t> which, std::vector<std::size_t>& first) {
        std::vector<BranchRead> reads;
        for (const std::size_t q : which) {
            first.push_back(reads.size());
            for (const DecisionReadNode& node : nodes[q]) {
                reads.push_back(BranchRead{.request      = &questions[q],
                                           .continuation = node.continuation,
                                           .readout      = node.readout});
            }
        }
        return reads;
    };
    const auto answer_of = [&](std::size_t q, std::span<const ninfer::TokenLogprob> records,
                               std::size_t first) {
        std::vector<const ninfer::TokenLogprob*> pointers;
        for (std::size_t n = 0; n < nodes[q].size(); ++n) {
            pointers.push_back(&records[first + n]);
        }
        return read_decision(pointers, nodes[q], labels[q]);
    };
    const GenerationRequest* conversation_read = conversation;
    std::vector<DecisionAnswer> answers(request.questions.size());
    {
        // Questions read directly, and choice questions Runoff answers.
        std::vector<std::size_t> direct;
        std::vector<std::size_t> runoff;
        for (std::size_t q = 0; q < request.questions.size(); ++q) {
            const bool by_runoff =
                request.runoff && request.questions[q].type == DecisionType::Choice;
            (by_runoff ? runoff : direct).push_back(q);
        }
        // One run: the direct questions' reads and Runoff's pointwise reads (Consider).
        std::vector<std::size_t> first;
        std::vector<BranchRead> reads = reads_of(direct, first);
        DecisionQuestion noul;
        noul.type    = DecisionType::Noul;
        noul.options = {{.value = RequestJson("yes"), .text = "yes", .description = std::nullopt},
                        {.value = RequestJson("no"), .text = "no", .description = std::nullopt}};
        const DecisionLabels noul_labels               = decision_labels(noul);
        const std::vector<DecisionReadNode> noul_nodes = decision_read_nodes(noul_labels, token);
        std::size_t judged_reads                       = 0;
        for (const std::size_t q : runoff) { judged_reads += request.questions[q].options.size(); }
        std::vector<GenerationRequest> judgements;
        judgements.reserve(judged_reads);
        std::vector<std::size_t> judged_first;
        for (const std::size_t q : runoff) {
            judged_first.push_back(reads.size());
            const DecisionQuestion& question = request.questions[q];
            for (const std::size_t option : runoff_order(question)) {
                judgements.push_back(
                    make_runoff_pointwise(request, question, question.options[option],
                                          noul_nodes.front().readout, conversation_read));
                reads.push_back(BranchRead{.request = &judgements.back(),
                                           .readout = noul_nodes.front().readout});
            }
        }
        const std::vector<ninfer::TokenLogprob> records = run_reads(reads);
        for (std::size_t k = 0; k < direct.size(); ++k) {
            answers[direct[k]] = answer_of(direct[k], records, first[k]);
        }
        if (!runoff.empty()) {
            // Choose: each question's candidates in listings where each takes every position.
            DecisionRequest listed_request = request;
            listed_request.layout          = DecisionLayout::StateFirst;
            std::vector<RunoffCandidates> candidates;
            auto& listings = listed_request.questions;
            listings.clear();
            std::vector<DecisionLabels> listing_labels;
            std::vector<std::vector<DecisionReadNode>> listing_nodes;
            std::size_t listing_count = 0;
            for (std::size_t k = 0; k < runoff.size(); ++k) {
                const DecisionQuestion& question = request.questions[runoff[k]];
                std::vector<DecisionAnswer> judged;
                for (std::size_t n = 0; n < question.options.size(); ++n) {
                    judged.push_back(read_decision(records[judged_first[k] + n], noul_labels,
                                                   noul_nodes.front().readout));
                }
                candidates.push_back(runoff_consider(question, judged));
                listing_count += candidates.back().ranking.size();
            }
            listings.reserve(listing_count);
            std::vector<GenerationRequest> listing_reads;
            listing_reads.reserve(listing_count);
            std::vector<BranchRead> second;
            std::vector<std::size_t> listing_first;
            for (std::size_t k = 0; k < runoff.size(); ++k) {
                const DecisionQuestion& question = request.questions[runoff[k]];
                for (std::size_t shift = 0; shift < candidates[k].ranking.size(); ++shift) {
                    listings.push_back(runoff_listing(question, candidates[k], shift));
                }
            }
            // A shortlist can have fewer digits than the original question.
            resolve_decision_labels(listed_request, [&](const std::string& text) {
                return lease.service().tokenize(text, false);
            });
            for (const auto& listing : listings) {
                listing_labels.push_back(decision_labels(listing));
                listing_nodes.push_back(decision_read_nodes(listing_labels.back(), token));
                listing_reads.push_back(make_decision_read(listed_request, listing,
                                                           listing_nodes.back().front().readout,
                                                           conversation_read));
                listing_first.push_back(second.size());
                for (const DecisionReadNode& node : listing_nodes.back()) {
                    second.push_back(BranchRead{.request      = &listing_reads.back(),
                                                .continuation = node.continuation,
                                                .readout      = node.readout});
                }
            }
            const std::vector<ninfer::TokenLogprob> listed = run_reads(second);
            std::size_t listing                            = 0;
            for (std::size_t k = 0; k < runoff.size(); ++k) {
                std::vector<DecisionAnswer> listing_answers;
                for (std::size_t shift = 0; shift < candidates[k].ranking.size(); ++shift) {
                    std::vector<const ninfer::TokenLogprob*> pointers;
                    for (std::size_t n = 0; n < listing_nodes[listing].size(); ++n) {
                        pointers.push_back(&listed[listing_first[listing] + n]);
                    }
                    listing_answers.push_back(
                        read_decision(pointers, listing_nodes[listing], listing_labels[listing]));
                    ++listing;
                }
                answers[runoff[k]] =
                    runoff_choose(request.questions[runoff[k]], candidates[k], listing_answers);
            }
        }
        // A near tie is read again alone, so its answer does not depend on what shared its pass;
        // the branch memo holds the record read beside the others, so the read passes it by.
        for (const std::size_t q : direct) {
            if (answers[q].margin >= request.recheck_margin) { continue; }
            const std::array<std::size_t, 1> one{q};
            std::vector<std::size_t> alone_first;
            std::vector<BranchRead> alone = reads_of(one, alone_first);
            for (BranchRead& read : alone) { read.memo = false; }
            const std::vector<ninfer::TokenLogprob> again = run_reads(alone);
            answers[q]                                    = answer_of(q, again, 0);
        }
        const auto listing = [&](std::size_t q, const ChoiceRotations& state) {
            auto listed = request.questions[q];
            auto& opts = listed.options;
            std::rotate(opts.begin(), opts.begin() + state.next(), opts.end());
            return listed;
        };
        // Build probes from scratch. Never copy a conversation, media or an item state.
        const auto content_free = [&] {
            DecisionRequest probe;
            probe.instructions = request.instructions;
            probe.has_letter_digit = request.has_letter_digit;
            constexpr std::array probes{"N/A", "", "[MASK]"};
            std::vector<GenerationRequest> prompts;
            prompts.reserve(rotations.size() * probes.size());
            std::vector<BranchRead> pending;
            for (const auto& [q, state] : rotations) {
                const auto listed = listing(q, state);
                for (auto text : probes) {
                    probe.state = text;
                    prompts.push_back(make_decision_read(probe, listed, nodes[q].front().readout));
                    for (const auto& node : nodes[q]) {
                        pending.push_back({.request = &prompts.back(),
                                           .continuation = node.continuation,
                                           .readout = node.readout});
                    }
                }
            }
            const auto records = run_reads(pending);
            std::size_t pos = 0;
            for (const auto& entry : rotations) {
                const auto q = entry.first;
                std::vector<double> mean(answers[q].probabilities.size());
                for (std::size_t i = 0; i < probes.size(); ++i) {
                    const auto read = answer_of(q, records, pos);
                    pos += nodes[q].size();
                    answers[q].exact = answers[q].exact && read.exact;
                    for (std::size_t j = 0; j < mean.size(); ++j) {
                        mean[j] += read.probabilities[j] / probes.size();
                    }
                }
                correct_choice_prior(answers[q], mean, request.rotations->strength());
            }
        };
        // The direct read is shift zero. Preserve it exactly for a one-listing control.
        while (!rotations.empty()) {
            if (request.rotations->prior == ChoicePrior::ContentFree &&
                request.rotations->strength() > 0) {
                content_free();
            }
            for (auto it = rotations.begin(); it != rotations.end();) {
                auto& [q, state] = *it;
                if (!state.record(answers[q])) {
                    ++it;
                    continue;
                }
                if (state.used() == 1) { answers[q].shifts_used = 1; }
                else { answers[q] = state.answer(); }
                it = rotations.erase(it);
            }
            if (rotations.empty()) { break; }
            std::vector<GenerationRequest> shifted;
            shifted.reserve(rotations.size());
            std::vector<BranchRead> pending;
            for (const auto& [q, state] : rotations) {
                shifted.push_back(make_decision_read(request, listing(q, state),
                                                     nodes[q].front().readout, conversation_read));
                for (const auto& node : nodes[q]) {
                    pending.push_back({.request = &shifted.back(), .continuation = node.continuation,
                                       .readout = node.readout});
                }
            }
            const auto results = run_reads(pending);
            std::size_t position = 0;
            for (const auto& entry : rotations) {
                const auto q = entry.first;
                answers[q] = answer_of(q, results, position);
                position += nodes[q].size();
            }
        }
        if (request.rotations && request.rotations->prior == ChoicePrior::Batch) {
            calibrate_choice_batch(answers, request.rotations->strength());
        }
        // An answer still below reasoning_margin is asked again with thinking on: the model
        // reasons about the question, and its labels are read exactly at the first token after
        // the reasoning, a read that continues the question's prompt by the generated tokens up
        // to the answer. A reasoning that reaches no answer leaves the answer as it was.
        std::vector<std::size_t> uncertain;
        for (std::size_t q = 0; q < request.questions.size(); ++q) {
            const bool escalate = should_escalate
                                      ? should_escalate(q, answers[q])
                                      : (answers[q].margin < request.reasoning_margin);
            if (escalate) { uncertain.push_back(q); }
        }
        decision_budget_.reserve(answers.size(), uncertain);
        if (!uncertain.empty()) {
            std::vector<GenerationRequest> reasoning;
            reasoning.reserve(uncertain.size());
            for (const std::size_t q : uncertain) {
                reasoning.push_back(
                    make_decision_reasoning(request, request.questions[q], conversation_read));
            }
            const std::vector<GenerationOutcome> thought = run_generations(reasoning);
            std::vector<GenerationRequest> reasoned;
            reasoned.reserve(uncertain.size());
            std::vector<BranchRead> after;
            // Per question that reached an answer: its first read, its index in `uncertain`
            // and how many generated tokens came before the answer.
            std::vector<std::size_t> after_first;
            std::vector<std::size_t> after_of;
            std::vector<std::size_t> before_answer;
            for (std::size_t k = 0; k < uncertain.size(); ++k) {
                const std::size_t q = uncertain[k];
                const std::optional<std::size_t> end =
                    decision_reasoning_end(thought[k].tokens, thought[k].content_logprobs);
                if (!end) { continue; }
                reasoned.push_back(
                    make_decision_reasoned_read(reasoning[k], nodes[q].front().readout));
                after_first.push_back(after.size());
                after_of.push_back(k);
                before_answer.push_back(*end);
                const auto reasoning_tokens = std::span(thought[k].tokens).first(*end);
                for (const DecisionReadNode& node : nodes[q]) {
                    std::vector<ninfer::TokenId> continuation(reasoning_tokens.begin(),
                                                              reasoning_tokens.end());
                    continuation.insert(continuation.end(), node.continuation.begin(),
                                        node.continuation.end());
                    after.push_back(BranchRead{.request      = &reasoned.back(),
                                               .continuation = std::move(continuation),
                                               .readout      = node.readout});
                }
            }
            if (!after.empty()) {
                const std::vector<ninfer::TokenLogprob> read_after = run_reads(after);
                for (std::size_t r = 0; r < after_of.size(); ++r) {
                    const std::size_t k     = after_of[r];
                    const std::size_t q     = uncertain[k];
                    DecisionAnswer answer   = answer_of(q, read_after, after_first[r]);
                    answer.shifts_used       = answers[q].shifts_used;
                    answer.reasoned         = true;
                    answer.reasoning_tokens = static_cast<std::uint32_t>(before_answer[r]);
                    answer.one_pass_probabilities = std::move(answers[q].probabilities);
                    answer.one_pass_margin        = answers[q].margin;
                    answers[q]                    = std::move(answer);
                }
            }
        }
    }
    for (const auto& [q, order] : canonical) {
        const auto restore = [&](auto& values) {
            if (values.empty()) { return; }
            auto sorted = values;
            for (std::size_t i = 0; i < order.size(); ++i) {
                values[order[i]] = std::move(sorted[i]);
            }
        };
        restore(request.questions[q].options);
        restore(answers[q].probabilities);
        restore(answers[q].one_pass_probabilities);
    }
    return DecisionExecutionResult{
        .answers       = std::move(answers),
        .input_tokens  = input_tokens,
        .output_tokens = output_tokens,
    };
}

void HttpServer::handle_decisions(const httplib::Request& req, httplib::Response& res,
                                  DecisionDialect dialect) {
    const bool system_one = dialect == DecisionDialect::SystemOne;
    const char* protocol  = system_one ? "systemone" : "openai_decisions";
    try {
        const RequestJson body = parse_json_body(req);
        DecisionRequest request =
            system_one ? parse_systemone_request(body) : parse_decisions_request(body);
        ModelRegistry::Lease lease = lease_model(request.model, req);
        request.model              = lease.model();
        std::optional<GenerationRequest> conversation;
        if (request.conversation) {
            try {
                conversation =
                    parse_chat_completion_request(*request.conversation, request_limits(options_))
                        .generation;
            } catch (ApiException& exception) {
                ApiError error = exception.error();
                error.param    = "conversation." + error.param;
                throw ApiException(std::move(error));
            }
        }
        const DecisionExecutionResult result = execute_decisions(
            request, conversation ? &*conversation : nullptr, lease, req, protocol);
        res.set_content(make_decision_response(request, result.answers, result.input_tokens,
                                               result.output_tokens),
                        kJsonType);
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
