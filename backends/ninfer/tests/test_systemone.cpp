// Typed decisions on the wire, without an Engine: System One's and OpenAI's requests, the labels
// and the prompt each question becomes, the answer read from the first token's readout (or its
// top alternatives), and both responses.

#include "serve/generation_service.h"
#include "serve/systemone.h"
#include "serve/decision_rotations.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer::serve;
using Json = nlohmann::json;
using ninfer::product::media_acquire::SourceKind;

int failures = 0;

void expect(bool condition, const std::string& label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << '\n';
    ++failures;
}

bool close_to(double a, double b) { return std::abs(a - b) < 1e-6; }

// The user turn's text as the chat template renders it: its parts back to back.
std::string user_text(const GenerationRequest& read) {
    std::string text;
    for (const ContentPart& part : read.messages.at(1).content) { text += part.text; }
    return text;
}

struct Refusal {
    int status = 0;
    std::string param;
};

Refusal systemone_refusal(const char* body) {
    try {
        (void)parse_systemone_request(RequestJson::parse(body));
    } catch (const ApiException& error) {
        return {.status = error.error().status, .param = error.error().param};
    }
    return {};
}

Refusal decisions_refusal(const char* body) {
    try {
        (void)parse_decisions_request(RequestJson::parse(body));
    } catch (const ApiException& error) {
        return {.status = error.error().status, .param = error.error().param};
    }
    return {};
}

const char* kSystemOne = R"({
  "model": "m",
  "state": {"ticket": "My card was charged twice for one order."},
  "questions": {
    "team": {"type": "choice", "instructions": "Which team?",
             "criteria": {"billing": "payments and refunds", "shipping": null}},
    "urgent": {"type": "noul", "instructions": "Reply within the hour?",
               "criteria": {"true": "money is moving"}},
    "tone": {"type": "score", "instructions": "How upset?",
             "criteria": ["calm", "annoyed", "furious"]}
  }
})";

const char* kOpenAI = R"({
  "model": "m",
  "input": [{"role": "user", "content": [{"type": "input_text", "text": "Broken screen."}]},
            {"role": "user", "content": "Second message."}],
  "questions": [
    {"type": "predicate", "name": "damaged", "instructions": "Damaged item?"},
    {"type": "choice", "name": "department", "instructions": "Which department?",
     "choices": [{"value": "returns", "description": "RMA"}, {"value": true}]},
    {"type": "score", "instructions": "How severe?",
     "levels": [{"label": "cosmetic"}, {"label": "broken"}]}
  ]
})";

// A first-token record whose readout holds the given label log probabilities and whose top
// alternatives are the given (id, probability) pairs, most likely first.
ninfer::TokenLogprob read(std::vector<double> readout,
                          std::vector<std::pair<ninfer::TokenId, double>> top) {
    ninfer::TokenLogprob first;
    first.top_ids.fill(-1);
    for (std::size_t k = 0; k < top.size(); ++k) {
        first.top_ids[k]    = top[k].first;
        first.top_values[k] = static_cast<float>(std::log(top[k].second));
    }
    first.id      = first.top_ids[0];
    first.logprob = first.top_values[0];
    first.readout.assign(readout.begin(), readout.end());
    return first;
}

void systemone_parsing() {
    const DecisionRequest request = parse_systemone_request(RequestJson::parse(kSystemOne));
    expect(request.dialect == DecisionDialect::SystemOne && request.model == "m",
           "System One dialect and model");
    expect(request.state == R"({"ticket":"My card was charged twice for one order."})",
           "a JSON state becomes its compact text");
    expect(request.questions.size() == 3 && request.questions[0].id == "team" &&
               request.questions[1].id == "urgent" && request.questions[2].id == "tone",
           "questions keep the request's order");
    const DecisionQuestion& team = request.questions[0];
    expect(team.type == DecisionType::Choice && team.options.size() == 2 &&
               team.options[0].text == "billing" &&
               team.options[0].description == "payments and refunds" &&
               team.options[1].text == "shipping" && !team.options[1].description,
           "a choice's options with and without descriptions");
    const DecisionQuestion& urgent = request.questions[1];
    expect(urgent.type == DecisionType::Noul && urgent.options.size() == 2 &&
               urgent.options[0].text == "yes" && urgent.options[0].description == "money is moving" &&
               urgent.options[1].text == "no" && !urgent.options[1].description,
           "a noul's yes and no with the true description");
    const DecisionQuestion& tone = request.questions[2];
    expect(tone.type == DecisionType::Score && tone.options.size() == 3 &&
               tone.options[2].text == "furious" && tone.options[2].value == Json(2),
           "a score's levels, lowest first");
    const DecisionRequest plain = parse_systemone_request(RequestJson::parse(
        R"({"state": "s", "instructions": "ctx",
            "questions": {"q": {"type": "noul", "instructions": {"k": 1}}}})"));
    expect(plain.state == "s" && plain.instructions == "ctx" &&
               plain.questions[0].instructions == R"({"k":1})" &&
               !plain.questions[0].options[0].description,
           "a string state, context, JSON instructions, a noul without criteria");

    expect(systemone_refusal(R"({"questions": {"q": {"type": "noul", "instructions": "i"}}})")
                   .param == "state",
           "a state is required");
    expect(systemone_refusal(R"({"state": "s", "questions": {}})").param == "questions",
           "at least one question");
    expect(systemone_refusal(R"({"state": "s", "extra": 1, "questions": {}})").param == "extra",
           "unknown top-level fields are refused");
    expect(systemone_refusal(
               R"({"state": "s", "questions": {"q": {"type": "noul", "instructions": "i", "x": 1}}})")
                   .param == "questions.q.x",
           "unknown question fields are refused");
    expect(systemone_refusal(
               R"({"state": "s", "questions": {"q": {"type": "choice", "instructions": "i",
                   "criteria": {"only": null}}}})")
                   .param == "questions.q.criteria",
           "a choice needs two options");
    expect(systemone_refusal(
               R"({"state": "s", "questions": {"q": {"type": "score", "instructions": "i",
                   "criteria": []}}})")
                   .param == "questions.q.criteria",
           "a System One score needs at least one level");
    expect(systemone_refusal(
               R"({"state": "s", "questions": {"q": {"type": "predicate", "instructions": "i"}}})")
                   .param == "questions.q.type",
           "OpenAI's predicate is not a System One type");
    expect(systemone_refusal(
               R"({"state": "s", "joint": true, "questions": {"q": {"type": "noul", "instructions": "i"}}})")
                   .param == "joint",
           "joint reads are refused");
    expect(systemone_refusal(
               R"({"state": "s", "audio": ["data:audio/wav;base64,AA=="],
                   "questions": {"q": {"type": "noul", "instructions": "i"}}})")
                   .status == 501,
           "audio is not implemented");
    std::string many = R"({"state": "s", "questions": {)";
    for (int q = 0; q < 201; ++q) {
        many += (q ? "," : "") + std::string("\"q") + std::to_string(q) +
                R"(": {"type": "noul", "instructions": "i"})";
    }
    many += "}}";
    expect(systemone_refusal(many.c_str()).param == "questions", "at most 200 questions");
}

void decisions_parsing() {
    expect(decisions_refusal(
               R"({"input":"s","questions":[{"type":"score","instructions":"i",
                   "levels":[{"label":"only"}]}]})").param == "questions[0].levels",
           "an OpenAI score still needs two levels");
    const DecisionRequest request = parse_decisions_request(RequestJson::parse(kOpenAI));
    expect(request.dialect == DecisionDialect::OpenAI && request.model == "m",
           "OpenAI dialect and model");
    expect(request.state == "Broken screen.\n\nSecond message.",
           "user messages with input_text parts and strings join the state");
    expect(request.questions.size() == 3, "three questions");
    const DecisionQuestion& damaged = request.questions[0];
    expect(damaged.type == DecisionType::Noul && damaged.named && damaged.id == "damaged" &&
               damaged.options.size() == 2,
           "a predicate is a noul");
    const DecisionQuestion& department = request.questions[1];
    expect(department.type == DecisionType::Choice && department.options.size() == 2 &&
               department.options[0].text == "returns" && department.options[0].description == "RMA" &&
               department.options[1].text == "true" && department.options[1].value == Json(true),
           "choice values keep their type");
    const DecisionQuestion& severity = request.questions[2];
    expect(severity.type == DecisionType::Score && !severity.named &&
               severity.options[1].text == "broken",
           "an unnamed score with labelled levels");

    expect(decisions_refusal(R"({"input": "i", "questions": [{"type": "noul", "instructions": "i"}]})")
                   .param == "questions[0].type",
           "System One's noul is not an OpenAI type");
    expect(decisions_refusal(
               R"({"input": "i", "questions": [{"type": "choice", "instructions": "i",
                   "choices": [{"value": "a"}, {"value": "a"}]}]})")
                   .param == "questions[0].choices[1]",
           "choice values are unique");
    expect(decisions_refusal(
               R"({"input": [{"role": "system", "content": "s"}],
                   "questions": [{"type": "predicate", "instructions": "i"}]})")
                   .param == "input[0].role",
           "only user messages");
    expect(decisions_refusal(
               R"({"input": "i", "stream": true, "questions": [{"type": "predicate", "instructions": "i"}]})")
                   .param == "stream",
           "unknown fields are refused");
    expect(decisions_refusal(
               R"({"input": "i", "questions": [{"type": "predicate", "instructions": "i",
                   "levels": [{"label": "a"}, {"label": "b"}]}]})")
                   .param == "questions[0]",
           "a predicate takes no levels");
}

void prompts() {
    const DecisionRequest request = parse_systemone_request(RequestJson::parse(kSystemOne));
    const DecisionLabels team     = decision_labels(request.questions[0]);
    const DecisionLabels urgent   = decision_labels(request.questions[1]);
    const DecisionLabels tone     = decision_labels(request.questions[2]);
    expect(team.texts == std::vector<std::string>({"A", "B"}) &&
               team.option == std::vector<std::size_t>({0, 1}) &&
               tone.texts == std::vector<std::string>({"0", "1", "2"}) &&
               tone.option == std::vector<std::size_t>({0, 1, 2}),
           "letters and digits label the options");
    // A choice wider than the letters: fixed-width numbers read a digit at a time.
    DecisionQuestion wide_choice;
    wide_choice.type = DecisionType::Choice;
    wide_choice.options.resize(120);
    const DecisionLabels numbers = decision_labels(wide_choice);
    expect(numbers.width == 3 && numbers.texts.front() == "000" && numbers.texts.back() == "119",
           "a choice of 120 options is labelled 000 to 119");
    const std::vector<DecisionReadNode> nodes = decision_read_nodes(
        numbers, [](const std::string& piece) { return static_cast<ninfer::TokenId>(piece[0]); });
    // The root, the hundreds 0 and 1, then 10 tens under 0 and 2 under 1.
    expect(nodes.size() == 1 + 2 + 12 &&
               nodes.front().next == std::vector<std::string>({"0", "1"}) &&
               nodes[2].prefix == "1" && nodes[2].next == std::vector<std::string>({"0", "1"}) &&
               nodes.back().prefix == "11" && nodes.back().next.size() == 10 &&
               nodes.back().continuation == std::vector<ninfer::TokenId>({'1', '1'}),
           "the label trie's nodes, each continued by its prefix");
    std::vector<ninfer::TokenLogprob> records(nodes.size());
    std::vector<const ninfer::TokenLogprob*> pointers;
    for (std::size_t n = 0; n < nodes.size(); ++n) {
        records[n].top_ids.fill(-1);
        records[n].top_ids[0] = nodes[n].readout[0];
        // Uniform over each node's digits.
        records[n].readout.assign(nodes[n].readout.size(),
                                  static_cast<float>(-std::log(double(nodes[n].readout.size()))));
        pointers.push_back(&records[n]);
    }
    // Make 105 likelier: its path 1, 0, 5.
    records[0].readout = {static_cast<float>(std::log(0.2)), static_cast<float>(std::log(0.8))};
    const DecisionAnswer digits = read_decision(pointers, nodes, numbers);
    expect(digits.exact && digits.probabilities.size() == 120 &&
               close_to(digits.probabilities[105], 0.8 * 0.5 * 0.1) &&
               close_to(digits.probabilities[5], 0.2 * 0.1 * 0.1) &&
               close_to(digits.label_mass, 1.0),
           "a wide label's probability is the product along its digits");
    {
        DecisionRequest mixed;
        mixed.layout = DecisionLayout::SchemaFirst;
        mixed.questions.resize(3);
        mixed.questions[0].options.resize(2);
        mixed.questions[1].options.resize(255);
        mixed.questions[2].type = DecisionType::Box;
        mixed.questions[2].options.resize(101);
        const auto chars = [](const std::string& code) {
            return std::vector<ninfer::TokenId>(code.begin(), code.end());
        };
        resolve_decision_labels(mixed, chars);
        expect(decision_labels(mixed.questions[1]).texts.back() == "254",
               "separate digit tokens keep decimal labels");
        resolve_decision_labels(mixed, [&](const std::string& code) {
            // An interior label merges even though the last label tokenizes cleanly.
            return code == "023" ? std::vector<ninfer::TokenId>{999} : chars(code);
        });
        const auto& choice = mixed.questions[1];
        const auto codes = decision_labels(choice);
        expect(codes.texts.front() == "A0" && codes.texts.back() == "Z4" &&
                   decision_labels(mixed.questions[0]).texts.back() == "B" &&
                   decision_labels(mixed.questions[2]).texts.back() == "K0",
               "wide choices and fine grids switch alphabets independently of small choices");
        const auto tree = decision_read_nodes(codes, [](const std::string& piece) {
            return static_cast<ninfer::TokenId>(piece.front());
        });
        expect(tree.size() == 27 && tree[26].next.size() == 5,
               "255 codes fit in one root and 26 children");
        std::vector<ninfer::TokenLogprob> probs(tree.size());
        std::vector<const ninfer::TokenLogprob*> paths;
        for (std::size_t i = 0; i < tree.size(); ++i) {
            probs[i].top_ids.fill(-1);
            probs[i].top_ids[0] = tree[i].readout.front();
            probs[i].readout.assign(tree[i].readout.size(), float(-std::log(double(tree[i].readout.size()))));
            paths.push_back(&probs[i]);
        }
        const auto result = read_decision(paths, tree, codes);
        expect(result.exact && close_to(result.label_mass, 1.0) &&
                   close_to(result.probabilities.front(), 1.0 / 260) &&
                   close_to(result.probabilities.back(), 1.0 / 130),
               "the partial final group uses five conditional probabilities");
        const auto read = make_decision_read(mixed, choice, tree.front().readout);
        expect(user_text(read).find("A0 to Z4") != std::string::npos &&
                   user_text(read).find("K0") != std::string::npos,
               "the schema and answer request use the selected alphabet");
        DecisionRequest invalid;
        invalid.questions.push_back(wide_choice);
        bool refused = false;
        try {
            resolve_decision_labels(invalid, [](const std::string& code) {
                return std::vector<ninfer::TokenId>(code.size(), 7);
            });
        } catch (const ApiException& error) { refused = error.error().status == 400; }
        expect(refused, "aliased labels cannot identify distinct answers");
    }
    expect(urgent.texts == std::vector<std::string>({"yes", "Yes", "no", "No"}) &&
               urgent.option == std::vector<std::size_t>({0, 0, 1, 1}),
           "a noul reads yes and no in both cases");
    const GenerationRequest choice = make_decision_read(request, request.questions[0], {32, 33});
    expect(choice.messages.size() == 2 && choice.messages[0].role == ninfer::ChatRole::System &&
               choice.messages[0].content.at(0).text.find("one label only") != std::string::npos &&
               choice.messages[0].cache_boundary_after == CacheBoundary{} &&
               choice.messages[1].role == ninfer::ChatRole::User,
           "the system turn asking for one label, with an explicit cache boundary, then the "
           "user turn");
    const std::vector<ContentPart>& parts = choice.messages[1].content;
    expect(parts.size() == 2 && parts[0].text.rfind("State:\n{\"ticket\"", 0) == 0 &&
               parts[0].text.ends_with("}\n\n") &&
               parts[0].cache_boundary_after == CacheBoundary{} &&
               parts[1].text.rfind("Question: Which team?\n", 0) == 0 &&
               parts[1].continues_previous && !parts[1].cache_boundary_after,
           "the state ends the first part, with an explicit cache boundary, and the question "
           "continues it in the second");
    const ninfer::PromptInput input =
        to_prompt_input(choice, resolve_prompt_semantics(choice, ServeOptions{}),
                        [](const ContentPart&) -> ninfer::OwnedMedia {
                            throw std::logic_error("a decision read has no media");
                        });
    const ninfer::PromptCacheMarker after_system{
        .after_message_count = 1,
        .kind                = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
        .evidence            = ninfer::SharedCandidateEvidence::ExplicitBoundary,
        .location            = ninfer::PromptCacheMarkerLocation::MessageBoundary,
    };
    const ninfer::PromptCacheMarker after_state{
        .after_message_count      = 2,
        .kind                     = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
        .evidence                 = ninfer::SharedCandidateEvidence::ExplicitBoundary,
        .location                 = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
        .after_message_part_count = 1,
    };
    expect(input.messages.size() == 2 && input.messages[1].parts.size() == 2 &&
               input.context_cache.markers ==
                   std::vector<ninfer::PromptCacheMarker>({after_system, after_state}),
           "the Engine sees shared-prefix markers after the system turn and the state part");
    const std::string text = user_text(choice);
    expect(text.find("State:\n{\"ticket\"") == 0 &&
               text.find("Question: Which team?\nOptions:\nA. billing - payments and refunds\n"
                         "B. shipping\nReply with a single letter (A or B) and nothing else.") !=
                   std::string::npos,
           "the state, the question and the labelled options");
    expect(choice.enable_thinking == false && choice.max_tokens == 1 && choice.logprobs &&
               choice.readout_tokens == std::vector<ninfer::TokenId>({32, 33}) && choice.graft &&
               choice.graft->empty() && choice.sampling.temperature == 0.0 &&
               choice.sampling.presence_penalty == 0.0 && !choice.speculative_drafting,
           "one greedy token with the labels read out, no thinking, no graft, no penalties, no "
           "drafter");
    expect(choice.raw_output, "a read whose model picks a stop token loses its record");
    expect(choice.open_answer, "a read opens the answer it reads (Inkling 2's text block)");
    {
        // 27 options take two-digit labels: the second digit's reads resume from this read's
        // endpoint, which a request publishes on an Engine with --spec only while it drafts.
        DecisionQuestion two_digit = request.questions[0];
        two_digit.options.resize(27, two_digit.options.back());
        expect(make_decision_read(request, two_digit, {1, 2, 3}).speculative_drafting,
               "a read of two-digit labels publishes no endpoint under --spec");
    }
    const GenerationRequest noul = make_decision_read(request, request.questions[1], {1, 2, 3, 4});
    expect(user_text(noul).find(
               "Question: Reply within the hour?\nyes: money is moving\n"
               "Answer with one word, yes or no, in lower case.") != std::string::npos,
           "a noul shows the described answers");
    const GenerationRequest score = make_decision_read(request, request.questions[2], {1, 2, 3});
    expect(user_text(score).find(
               "Levels, lowest first:\n0. calm\n1. annoyed\n2. furious\n"
               "Reply with a single number (0, 1 or 2) and nothing else.") != std::string::npos,
           "a score lists its levels under their numbers");
    const DecisionRequest with_context = parse_systemone_request(RequestJson::parse(
        R"({"state": "s", "instructions": "ctx",
            "questions": {"q": {"type": "noul", "instructions": "i"},
                          "wide": {"type": "choice", "instructions": "i",
                                   "criteria": {"a": null, "b": null, "c": null, "d": null, "e": null}}}})"));
    const GenerationRequest first = make_decision_read(with_context, with_context.questions[0],
                                                       {1, 2, 3, 4});
    const GenerationRequest wide = make_decision_read(with_context, with_context.questions[1],
                                                      {1, 2, 3, 4, 5});
    expect(first.messages[1].content.at(0).text == "ctx\n\nState:\ns\n\n" &&
               wide.messages[1].content.at(0).text == first.messages[1].content.at(0).text,
           "context goes ahead of the state, and every question shares that part");
    expect(user_text(wide).find("Reply with a single letter (A to E) and nothing else.") !=
               std::string::npos,
           "many options are spanned");
}

void rotations() {
    RequestJson body = RequestJson::parse(kSystemOne);
    body["debias"] = "l0";
    body["canonical_order"] = true;
    body["max_permutations"] = 1;
    const auto request = parse_systemone_request(body);
    expect(request.rotations && request.rotations->canonical && request.rotations->limit == 1,
           "one canonical listing");
    auto openai = RequestJson::parse(kOpenAI);
    openai["debias"] = "l0";
    expect(parse_decisions_request(openai).rotations.has_value(), "OpenAI choice rotation");
    body["runoff"] = true;
    expect(systemone_refusal(body.dump().c_str()).param == "debias", "mutually exclusive modes");
    body.erase("runoff");
    body["adaptive_wave"] = 0;
    expect(systemone_refusal(body.dump().c_str()).param == "adaptive_wave", "reject a zero wave");

    body.erase("adaptive_wave");
    body["prior"] = "batch";
    expect(systemone_refusal(body.dump().c_str()).param == "prior", "reject a singleton prior");
    body["questions"]["another"] = body.at("questions").at("team");
    expect(parse_systemone_request(body).rotations->strength() == 0.75, "batch default strength");
    body["questions"]["another"]["criteria"]["billing"] = "a different class";
    expect(systemone_refusal(body.dump().c_str()).param == "prior", "check descriptions too");
    openai["prior"] = "content_free";
    expect(parse_decisions_request(openai).rotations->strength() == 1, "probe default strength");
    body["prior_strength"] = 1.01;
    expect(systemone_refusal(body.dump().c_str()).param == "prior_strength", "reject bad strength");

    std::array<DecisionAnswer, 3> sample;
    sample[0].probabilities = {0.9, 0.1};
    sample[1].probabilities = {0.6, 0.4};
    sample[2].probabilities = {1, 0};
    sample[0].shifts_used = 2;
    sample[1].shifts_used = 1;
    calibrate_choice_batch(sample, 1);
    // Mean 3:1. The posterior odds become 9/3 and 1.5/3 respectively.
    expect(close_to(sample[0].probabilities[0], 0.75) && close_to(sample[0].margin, 0.5) &&
               close_to(sample[1].probabilities[0], 1.0 / 3) &&
               close_to(sample[1].margin, 1.0 / 3) && sample[2].probabilities[0] == 1,
           "correct from the original mean once per question, excluding non-choices");
    const auto control = sample[0].probabilities;
    correct_choice_prior(sample[0], sample[2].probabilities, 0);
    expect(sample[0].probabilities == control, "strength zero preserves all bits");
    const std::array<double, 2> biased{0.9, 0.1};
    correct_choice_prior(sample[0], biased, 0.5);
    expect(close_to(sample[0].probabilities[0], 0.5), "square root of 9:1 cancels 3:1");
    correct_choice_prior(sample[0], sample[2].probabilities, 1);
    expect(std::isfinite(sample[0].margin) && sample[0].probabilities[1] == 1,
           "a zero probe probability stays finite");

    DecisionQuestion ties;
    ties.options = {{.value = "z", .text = "same", .description = "b"},
                    {.value = "a", .text = "same", .description = "a"}};
    const std::array<double, 2> equal{0.5, 0.5};
    expect(decision_winner(ties, equal, true) == 1 &&
               decision_winner(ties, equal, false) == 0,
           "a canonical tie follows the displayed description and returns the original index");

    // Option strengths 1:2:4 under a 10:1:1 position bias. Each option sees that bias once.
    ChoiceRotations full(3, {});
    for (std::size_t shift = 0; shift < 3; ++shift) {
        expect(full.next() == shift, "full cyclic order");
        DecisionAnswer read;
        double total = 0;
        for (std::size_t pos = 0; pos < 3; ++pos) {
            const double value = double(1 << ((pos + shift) % 3)) * (pos ? 1 : 10);
            read.probabilities.push_back(value);
            total += value;
        }
        for (auto& p : read.probabilities) { p /= total; }
        expect(full.record(read) == (shift == 2), "stop after a full cycle");
    }
    const auto answer = full.answer();
    expect(close_to(answer.probabilities[2], 4.0 / 7) && close_to(answer.margin, 2.0 / 7) &&
               answer.shifts_used == 3, "full L0 cancels the position effect");

    RotationOptions o;
    o.adaptive = true;
    o.limit = 5;
    o.margin = 4;
    ChoiceRotations easy(4, o), hard(255, o);
    std::vector<bool> used(255);
    for (int step = 0; step < 5; ++step) {
        if (step < 2) {
            DecisionAnswer read;
            read.probabilities.assign(4, 0.001);
            read.probabilities[(4 - easy.next()) % 4] = 0.997;
            expect(easy.record(read) == (step == 1), "only the easy question stops at two");
        }
        DecisionAnswer read;
        read.probabilities.assign(255, 1.0 / 255);
        expect(!used[hard.next()], "distinct shifts on wide choices");
        used[hard.next()] = true;
        expect(hard.record(read) == (step == 4), "hard cap inside a wave");
    }
    expect(hard.answer().shifts_used == 5 && easy.answer().shifts_used == 2,
           "independent rotation counts");
}

void singleton_score() {
    const auto request   = parse_systemone_request(RequestJson::parse(
        R"({"state":"s","runoff":true,"recheck_margin":1,"reasoning_margin":1,
            "questions":{"q":{"type":"score","instructions":"i","criteria":["only"]}}})"));
    const auto& question = request.questions.at(0);
    const auto labels    = decision_labels(question);
    expect(labels.texts == std::vector<std::string>{"0"}, "one score level has label zero");
    const auto nodes =
        decision_read_nodes(labels, [](const std::string& label) { return label == "0" ? 7 : -1; });
    expect(nodes.size() == 1 && nodes.front().readout == std::vector<ninfer::TokenId>{7},
           "one score level needs one native label read");
    const auto prompt = make_decision_read(request, question, nodes.front().readout);
    expect(user_text(prompt).find("Reply with a single number (0)") != std::string::npos,
           "the score prompt names the only valid answer");
    for (const bool exact : {true, false}) {
        const auto record = exact ? read({std::log(0.25)}, {{9, 0.75}, {7, 0.25}})
                                  : read({}, {{9, 0.75}, {7, 0.25}});
        const std::array<const ninfer::TokenLogprob*, 1> records{&record};
        const std::array answers{read_decision(records, nodes, labels)};
        const auto body        = Json::parse(make_decision_response(request, answers, 10, 1));
        const auto& result     = body.at("answers").at("q");
        const auto& diagnostic = body.at("diagnostics").at("q");
        expect(result.at("score") == 0 && result.at("margin") == 1 &&
                   result.at("probabilities") == Json{{"0", 1}} &&
                   result.at("legend") == Json{{"0", "only"}},
               "a one-level score has no runner-up and never needs a tie-break");
        expect(close_to(result.at("confidence").get<double>(), 0.25) &&
                   close_to(diagnostic.at("label_mass").get<double>(), 0.25) &&
                   diagnostic.at("argmax_is_label") == false &&
                   diagnostic.at("readout") == (exact ? "exact" : "top_k"),
               "one-level confidence and diagnostics still reflect the model's label mass");
    }
}

void reading() {
    const DecisionLabels three{.texts = {"A", "B", "C"}, .option = {0, 1, 2}};
    const std::vector<ninfer::TokenId> labels{7, 8, 9};
    // Exact readout: 0.6, 0.2 and 0.1 of the vocabulary on the labels.
    const DecisionAnswer exact =
        read_decision(read({std::log(0.6), std::log(0.2), std::log(0.1)}, {{7, 0.6}, {8, 0.2}}),
                      three, labels);
    expect(exact.exact && close_to(exact.label_mass, 0.9) &&
               close_to(exact.probabilities[0], 0.6 / 0.9) &&
               close_to(exact.probabilities[2], 0.1 / 0.9) && close_to(exact.margin, 0.4 / 0.9) &&
               exact.argmax_is_label,
           "softmax over the exact label log probabilities, their total as the label mass");
    const auto tie = read_decision(read({std::log(0.4), std::log(0.2), std::log(0.4)}, {{7, 0.4}}),
                                   three, labels);
    expect(tie.margin == 0.0, "equal top probabilities still have zero margin");
    const DecisionAnswer other = read_decision(
        read({std::log(0.3), std::log(0.1), std::log(0.1)}, {{5, 0.5}, {7, 0.3}}), three, labels);
    expect(!other.argmax_is_label && close_to(other.label_mass, 0.5),
           "the model's favourite token outside the labels is reported");
    // No readout: the top alternatives, a missing label as likely as the least likely of them.
    const DecisionAnswer top =
        read_decision(read({}, {{7, 0.5}, {4, 0.2}, {9, 0.1}}), three, labels);
    expect(!top.exact && close_to(top.label_mass, 0.7) && close_to(top.probabilities[0], 0.5 / 0.7) &&
               close_to(top.probabilities[1], 0.1 / 0.7) && close_to(top.probabilities[2], 0.1 / 0.7),
           "without a readout the labels are read from the top alternatives");
    const DecisionAnswer short_readout = read_decision(read({0.0, 0.0}, {{7, 0.5}}), three, labels);
    expect(!short_readout.exact, "a readout of another size is not this question's");
    // A noul's two cases add up per option.
    const DecisionLabels noul{.texts = {"yes", "Yes", "no", "No"}, .option = {0, 0, 1, 1}};
    const std::vector<ninfer::TokenId> noul_tokens{11, 12, 13, 14};
    const DecisionAnswer merged = read_decision(
        read({std::log(0.5), std::log(0.2), std::log(0.1), std::log(0.1)}, {{7, 0.5}}), noul,
        noul_tokens);
    expect(merged.exact && merged.probabilities.size() == 2 &&
               close_to(merged.probabilities[0], 0.7 / 0.9) &&
               close_to(merged.probabilities[1], 0.2 / 0.9) && close_to(merged.label_mass, 0.9),
           "yes and Yes answer yes, no and No answer no");
    // Runoff: options judged alone in text order, the consideration set, the listings' merge.
    DecisionQuestion choice;
    choice.type = DecisionType::Choice;
    for (const char* text : {"delta", "alpha", "charlie", "bravo"}) {
        choice.options.push_back({.value = RequestJson(text), .text = text, .description = {}});
    }
    expect(runoff_order(choice) == std::vector<std::size_t>({1, 3, 2, 0}),
           "runoff reads the options in text order");
    // Odds of yes over no, in text order (alpha, bravo, charlie, delta): 8, 1, 1/8, 1/1000.
    const auto judged_answer = [](double yes, double no) {
        DecisionAnswer answer;
        answer.probabilities = {yes / (yes + no), no / (yes + no)};
        return answer;
    };
    const std::vector<DecisionAnswer> judged{judged_answer(8, 1), judged_answer(1, 1),
                                             judged_answer(1, 8), judged_answer(1, 1000)};
    const RunoffCandidates candidates = runoff_consider(choice, judged);
    const double total                = 8.0 + 1.0 + 0.125 + 0.001;
    expect(candidates.ranking == std::vector<std::size_t>({1, 3, 2}) &&
               close_to(candidates.pointwise[1], 8.0 / total) &&
               close_to(candidates.pointwise[0], 0.001 / total),
           "the consideration set keeps the top three by pointwise probability");
    const DecisionQuestion shifted = runoff_listing(choice, candidates, 1);
    expect(shifted.options.size() == 3 && shifted.options[0].text == "bravo" &&
               shifted.options[2].text == "alpha",
           "a listing rotates the canonical ranking");
    // Every listing puts charlie first at 0.5 and splits the rest evenly: charlie wins.
    std::vector<DecisionAnswer> listings(3);
    for (std::size_t shift = 0; shift < 3; ++shift) {
        listings[shift].probabilities.assign(3, 0.25);
        listings[shift].label_mass                         = 0.9;
        listings[shift].probabilities[(2 + 3 - shift) % 3] = 0.5;
    }
    const DecisionAnswer chosen = runoff_choose(choice, candidates, listings);
    const double set            = (8.0 + 1.0 + 0.125) / total;
    expect(close_to(chosen.probabilities[2], set * 0.5 / 1.0) &&
               close_to(chosen.probabilities[0], 0.001 / total) && close_to(chosen.label_mass, 0.9),
           "the candidates share the set's probability by their listings' geometric mean");
    bool refused = false;
    try {
        ninfer::TokenLogprob empty;
        empty.top_ids.fill(-1);
        (void)read_decision(empty, three, labels);
    } catch (const std::runtime_error&) { refused = true; }
    expect(refused, "a read without an answer token is an error, not an answer");
}

void responses() {
    const DecisionRequest request = parse_systemone_request(RequestJson::parse(kSystemOne));
    std::vector<DecisionAnswer> answers(3);
    answers[0] = {.probabilities = {0.25, 0.75}, .label_mass = 0.8, .argmax_is_label = true};
    answers[1] = {.probabilities = {0.9, 0.1}, .label_mass = 0.5, .argmax_is_label = false};
    answers[2] = {.probabilities = {0.2, 0.5, 0.3},
                  .label_mass    = 1.0,
                  .argmax_is_label = true,
                  .exact         = false};
    const Json body = Json::parse(make_decision_response(request, answers, 120, 3));
    expect(body["object"] == "structured_decision" && body["model"] == "m" &&
               body["id"].get<std::string>().rfind("decision-", 0) == 0 &&
               body["usage"]["input_tokens"] == 120 && body["usage"]["output_tokens"] == 3,
           "a structured decision with usage");
    const Json& team = body["answers"]["team"];
    expect(team["type"] == "choice" && team["choice"] == "shipping" &&
               close_to(team["probabilities"]["billing"].get<double>(), 0.25) &&
               close_to(team["confidence"].get<double>(), 0.6),
           "the choice, its probabilities and the winner's share of the vocabulary");
    const Json& urgent = body["answers"]["urgent"];
    expect(urgent["type"] == "noul" && close_to(urgent["noul"].get<double>(), 0.9) &&
               close_to(urgent["probabilities"]["no"].get<double>(), 0.1) &&
               close_to(urgent["confidence"].get<double>(), 0.45),
           "a noul's probability of yes");
    const Json& tone = body["answers"]["tone"];
    expect(tone["type"] == "score" && close_to(tone["score"].get<double>(), 1.1) &&
               tone["legend"]["2"] == "furious" &&
               close_to(tone["probabilities"]["1"].get<double>(), 0.5) &&
               close_to(tone["confidence"].get<double>(), 0.5),
           "a score's expected level, legend and probabilities by level index");
    expect(close_to(body["diagnostics"]["team"]["label_mass"].get<double>(), 0.8) &&
               body["diagnostics"]["urgent"]["argmax_is_label"] == false &&
               body["diagnostics"]["team"]["readout"] == "exact" &&
               body["diagnostics"]["tone"]["readout"] == "top_k",
           "diagnostics per question");

    const DecisionRequest openai = parse_decisions_request(RequestJson::parse(kOpenAI));
    std::vector<DecisionAnswer> openai_answers(3);
    openai_answers[0] = {.probabilities = {0.3, 0.7}, .label_mass = 1.0, .argmax_is_label = true};
    openai_answers[1] = {.probabilities = {0.4, 0.6}, .label_mass = 0.5};
    openai_answers[2] = {.probabilities = {0.8, 0.2}, .label_mass = 1.0, .exact = false};
    const Json decision = Json::parse(make_decision_response(openai, openai_answers, 40, 3));
    expect(decision["object"] == "decision" && decision["answers"].is_array() &&
               decision["answers"].size() == 3 && decision["usage"]["total_tokens"] == 43,
           "an OpenAI decision with answers in question order");
    const Json& damaged = decision["answers"][0];
    expect(damaged["type"] == "predicate" && damaged["name"] == "damaged" &&
               close_to(damaged["probability"].get<double>(), 0.3),
           "a predicate's probability");
    const Json& department = decision["answers"][1];
    expect(department["type"] == "choice" && department["choice"] == true &&
               department["probabilities"][0]["value"] == "returns" &&
               close_to(department["probabilities"][1]["probability"].get<double>(), 0.6) &&
               close_to(department["confidence"].get<double>(), 0.3),
           "a choice echoes its values with their types");
    const Json& severity = decision["answers"][2];
    expect(severity["type"] == "score" && severity["name"].is_null() &&
               close_to(severity["score"].get<double>(), 0.2) &&
               severity["probabilities"][1]["label"] == "broken" &&
               severity["probabilities"][1]["value"] == 1,
           "an unnamed score with labelled, indexed levels");
    const Json& checks = decision["diagnostics"];
    expect(checks.is_array() && checks.size() == 3 &&
               checks[0]["argmax_is_label"] == true &&
               close_to(checks[1]["label_mass"].get<double>(), 0.5) &&
               checks[1]["argmax_is_label"] == false && checks[1]["readout"] == "exact" &&
               checks[2]["readout"] == "top_k",
           "OpenAI's diagnostics in question order");
}

// reasoning_margin: the fields, the request that reasons about a question, the read after the
// reasoning, where the answer starts among the generated tokens, and what the response reports.
void reasoning() {
    const DecisionRequest plain = parse_systemone_request(RequestJson::parse(kSystemOne));
    expect(plain.reasoning_margin == 0.0 &&
               plain.reasoning_budget == kDefaultDecisionReasoningBudget,
           "no reasoning unless asked, a default budget");
    const DecisionRequest asked = parse_systemone_request(RequestJson::parse(
        R"({"state": "s", "reasoning_margin": 0.4, "reasoning_budget": 256,
            "questions": {"q": {"type": "noul", "instructions": "i"}}})"));
    expect(close_to(asked.reasoning_margin, 0.4) && asked.reasoning_budget == 256,
           "System One's reasoning margin and budget");
    const DecisionRequest openai = parse_decisions_request(RequestJson::parse(
        R"({"input": "s", "reasoning_margin": 1, "reasoning_budget": 65536,
            "questions": [{"type": "predicate", "instructions": "i"}]})"));
    expect(close_to(openai.reasoning_margin, 1.0) && openai.reasoning_budget == 65536,
           "OpenAI's dialect takes them too");
    // The parameter a System One request with `field` set is refused for.
    const auto refused = [](const std::string& field) {
        const std::string body = R"({"state": "s", )" + field +
                                 R"(, "questions": {"q": {"type": "noul", "instructions": "i"}}})";
        return systemone_refusal(body.c_str()).param;
    };
    for (const char* value : {"1.5", "-0.1", "\"0.2\""}) {
        expect(refused(std::string(R"("reasoning_margin": )") + value) == "reasoning_margin",
               "a reasoning margin outside 0 to 1 is refused");
    }
    for (const char* value : {"0", "65537", "2.5", "true"}) {
        expect(refused(std::string(R"("reasoning_budget": )") + value) == "reasoning_budget",
               "a reasoning budget outside 1 to 65536 tokens is refused");
    }
    expect(decisions_refusal(R"({"input": "s", "reasoning_budget": -1,
                                 "questions": [{"type": "predicate", "instructions": "i"}]})")
                   .param == "reasoning_budget",
           "OpenAI's dialect refuses it too");

    DecisionRequest request             = parse_systemone_request(RequestJson::parse(kSystemOne));
    request.reasoning_budget            = 300;
    const DecisionQuestion& team        = request.questions[0];
    const GenerationRequest read        = make_decision_read(request, team, {65, 66});
    const GenerationRequest reasons     = make_decision_reasoning(request, team);
    const auto system_text = [](const GenerationRequest& r) {
        return r.messages.at(0).content.at(0).text;
    };
    expect(reasons.messages.size() == read.messages.size() &&
               system_text(reasons) == system_text(read) && user_text(reasons) == user_text(read),
           "the reasoning asks the read's question in the read's words");
    expect(reasons.enable_thinking == true && reasons.thinking_budget == 300u &&
               reasons.max_tokens == 300 + static_cast<int>(kDecisionReasoningSlack) &&
               reasons.logprobs && reasons.readout_tokens.empty() && !reasons.raw_output &&
               !reasons.open_answer && reasons.speculative_drafting &&
               reasons.sampling.temperature == 0.0,
           "it reasons greedily within the budget and keeps its content tokens' records");
    GenerationRequest chat;
    ChatTurn said;
    said.role = ninfer::ChatRole::User;
    said.content.push_back(ContentPart{.kind = ContentKind::Text, .text = "An agent's turn"});
    chat.messages.push_back(std::move(said));
    chat.chat_template_kwargs_json = R"({"enable_thinking": false, "custom": 1})";
    const GenerationRequest about  = make_decision_reasoning(request, team, &chat);
    const Json kwargs              = Json::parse(about.chat_template_kwargs_json);
    expect(!kwargs.contains("enable_thinking") && kwargs["custom"] == 1 &&
               resolve_prompt_semantics(about, ServeOptions{}).enable_thinking == true,
           "a conversation's own thinking switch yields to the reasoning's");
    const GenerationRequest after = make_decision_reasoned_read(reasons, {65, 66});
    expect(user_text(after) == user_text(read) && after.enable_thinking == true &&
               !after.thinking_budget && after.max_tokens == 1 && after.raw_output &&
               after.logprobs && after.readout_tokens == std::vector<ninfer::TokenId>({65, 66}) &&
               !after.speculative_drafting,
           "the read after the reasoning: its prompt, one token, the labels read out");

    const auto content = [](std::vector<std::pair<ninfer::TokenId, std::string>> tokens) {
        std::vector<ninfer::TokenLogprob> records(tokens.size());
        for (std::size_t k = 0; k < tokens.size(); ++k) {
            records[k].id    = tokens[k].first;
            records[k].bytes = tokens[k].second;
        }
        return records;
    };
    // Reasoning 1 2, its close 3, the answer B (66), the stop token 9.
    const std::vector<ninfer::TokenId> generated = {1, 2, 3, 66, 9};
    expect(decision_reasoning_end(generated, content({{66, "B"}})) == std::optional<std::size_t>(3),
           "the answer starts at its first content token, a stop token after it");
    expect(decision_reasoning_end(std::vector<ninfer::TokenId>{1, 2, 3, 66},
                                  content({{66, "B"}})) == std::optional<std::size_t>(3),
           "or with no stop token");
    expect(decision_reasoning_end(std::vector<ninfer::TokenId>{1, 2, 3, 7, 66, 9},
                                  content({{7, "\n\n"}, {66, "B"}})) ==
               std::optional<std::size_t>(4),
           "white space before the answer belongs to the reasoning's end");
    expect(decision_reasoning_end(std::vector<ninfer::TokenId>{66, 1, 66, 9},
                                  content({{66, "B"}})) == std::optional<std::size_t>(2),
           "the content is the tail, not an earlier equal token");
    expect(!decision_reasoning_end(generated, {}) &&
               !decision_reasoning_end(std::vector<ninfer::TokenId>{1, 7}, content({{7, " "}})) &&
               !decision_reasoning_end(generated, content({{70, "C"}})),
           "no answer: no content, only white space, or content the tokens do not end with");

    std::vector<DecisionAnswer> answers(3);
    answers[0] = {.probabilities = {0.1, 0.9}, .label_mass = 0.95, .argmax_is_label = true,
                  .margin = 0.8, .reasoned = true, .reasoning_tokens = 412,
                  .one_pass_probabilities = {0.55, 0.45}, .one_pass_margin = 0.1};
    answers[1] = {.probabilities = {0.9, 0.1}, .label_mass = 0.5, .margin = 0.8};
    answers[2] = {.probabilities = {0.2, 0.5, 0.3}, .label_mass = 1.0, .margin = 0.2};
    const Json body = Json::parse(make_decision_response(request, answers, 120, 3));
    const Json& reasoning = body["diagnostics"]["team"]["reasoning"];
    expect(body["answers"]["team"]["choice"] == "shipping" && reasoning["tokens"] == 412 &&
               close_to(reasoning["one_pass_probabilities"][0].get<double>(), 0.55) &&
               close_to(reasoning["one_pass_margin"].get<double>(), 0.1) &&
               !body["diagnostics"]["urgent"].contains("reasoning"),
           "an answer read after reasoning reports its reasoning and its one-pass read");
}

} // namespace

// Images and video as data URLs: where each endpoint takes them, their order, and their place in
// every read, ahead of the state inside the part its cache boundary closes.
void media() {
    const DecisionRequest system_one = parse_systemone_request(RequestJson::parse(R"({
        "state": [{"role": "user", "content": [
            {"type": "text", "text": "Receipt attached."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,Cw=="}}]}],
        "images": ["data:image/png;base64,Bw=="],
        "files": ["data:image/jpeg;base64,AQ==", "data:video/mp4;base64,Aw=="],
        "questions": {"q": {"type": "noul", "instructions": "Is it paid?"}}})"));
    expect(system_one.media.size() == 4 &&
               system_one.media[0].source.value == "data:image/jpeg;base64,AQ==" &&
               system_one.media[1].kind == ContentKind::Video &&
               system_one.media[2].source.value == "data:image/png;base64,Bw==" &&
               system_one.media[3].source.value == "data:image/png;base64,Cw==" &&
               system_one.media[3].kind == ContentKind::Image,
           "files, then images, then the state's image_url parts");
    expect(system_one.state.find("Receipt attached.") != std::string::npos &&
               system_one.state.find("image_url") == std::string::npos,
           "a state's image parts leave its text");

    const GenerationRequest read =
        make_decision_read(system_one, system_one.questions[0], {1, 2, 3, 4});
    const std::vector<ContentPart>& parts = read.messages.at(1).content;
    expect(parts.size() == 6 && parts[0].kind == ContentKind::Image &&
               parts[1].kind == ContentKind::Video && parts[3].kind == ContentKind::Image &&
               !parts[3].cache_boundary_after && parts[4].kind == ContentKind::Text &&
               parts[4].text.starts_with("State:\n") && parts[4].cache_boundary_after &&
               parts[5].text.starts_with("Question: Is it paid?"),
           "the media precede the state, inside the part its boundary closes");

    const DecisionRequest alone = parse_systemone_request(RequestJson::parse(
        R"({"images": ["data:image/png;base64,Bw=="],
            "questions": {"q": {"type": "noul", "instructions": "Is there a table?"}}})"));
    const GenerationRequest image_only =
        make_decision_read(alone, alone.questions[0], {1, 2, 3, 4});
    expect(user_text(image_only).find("State:") == std::string::npos &&
               image_only.messages.at(1).content.front().kind == ContentKind::Image,
           "a request about its images alone has no state block");

    const DecisionRequest text = parse_systemone_request(RequestJson::parse(kSystemOne));
    expect(
        text.media.empty() &&
            make_decision_read(text, text.questions[0], {32, 33}).messages.at(1).content.size() ==
                2,
        "a text request keeps its two parts");

    const auto sources = parse_systemone_request(RequestJson::parse(R"({
        "images": ["https://example.com/a.png", "http://example.com/b.png"],
        "questions": {"q": {"type": "noul", "instructions": "i"}}})"));
    expect(sources.media.size() == 2 && sources.media[0].source.kind == SourceKind::Url &&
               sources.media[1].source.kind == SourceKind::Url &&
               sources.media[0].kind == ContentKind::Image,
           "System One takes image URLs, which the server fetches under --media-urls");
    for (const char* source : {"/tmp/a.png", "C:\\\\photos\\\\a.png", "a.png",
                               "ftp://example.com/a.png", "file:///etc/passwd", ""}) {
        const auto refusal = systemone_refusal(
            (std::string(R"({"images": [")") + source +
             R"("], "questions": {"q": {"type": "noul", "instructions": "i"}}})")
                .c_str());
        expect(refusal.status == 400 && refusal.param == "images[0]",
               std::string("System One accepted the media source ") + source);
    }
    expect(systemone_refusal(R"({"state": "s", "files": ["data:audio/wav;base64,AA=="],
                                 "questions": {"q": {"type": "noul", "instructions": "i"}}})")
                   .status == 501,
           "an audio file is not implemented");
    expect(systemone_refusal(R"({"state": "s", "videos": ["data:video/mp4;base64,AA=="],
                                 "questions": {"q": {"type": "noul", "instructions": "i"}}})")
                   .status == 501,
           "System One's videos field is not implemented");
    expect(
        systemone_refusal(R"({"questions": {"q": {"type": "noul", "instructions": "i"}}})").param ==
            "state",
        "without media or a conversation the state is required");

    const DecisionRequest openai = parse_decisions_request(RequestJson::parse(R"({
        "input": [{"role": "user", "content": [
            {"type": "input_text", "text": "Which form is this?"},
            {"type": "input_image", "image_url": "data:image/png;base64,Bw==", "detail": "low"}]},
            {"role": "user", "content": [
            {"type": "input_image", "image_url": "data:image/png;base64,Cw=="}]}],
        "questions": [{"type": "predicate", "instructions": "Is it signed?"}]})"));
    expect(openai.media.size() == 2 && openai.media[0].image_detail == ninfer::ImageDetail::Low &&
               openai.media[1].source.value == "data:image/png;base64,Cw==" &&
               openai.state == "Which form is this?",
           "input_image parts in order; a message of images alone adds no text");
    const DecisionRequest linked = parse_decisions_request(RequestJson::parse(R"({
        "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": "https://example.com/a.png"}]}],
        "questions": [{"type": "predicate", "instructions": "i"}]})"));
    expect(linked.media.size() == 1 && linked.media[0].source.kind == SourceKind::Url,
           "OpenAI's input_image takes an HTTP(S) URL, which the server fetches under --media-urls");
    expect(decisions_refusal(R"({"input": [{"role": "user", "content": [
                                   {"type": "input_image", "image_url": "/etc/passwd"}]}],
                                 "questions": [{"type": "predicate", "instructions": "i"}]})")
                   .param == "input[0].content[0].image_url",
           "OpenAI's input_image took a local path");
    expect(decisions_refusal(R"({"input": [{"role": "user", "content": [
                                   {"type": "input_image", "file_id": "file-1"}]}],
                                 "questions": [{"type": "predicate", "instructions": "i"}]})")
                   .param == "input[0].content[0].file_id",
           "input_image.file_id needs a Files API");
    expect(decisions_refusal(R"({"input": "i", "images": ["data:image/png;base64,Bw=="],
                                 "questions": [{"type": "predicate", "instructions": "i"}]})")
                   .status == 501,
           "OpenAI's request has no images field");
}

namespace {

void boxes() {
    auto body           = RequestJson::parse(R"({"images":["data:image/png;base64,Bw=="],
        "questions":{"target":{"type":"box","instructions":"Find the button"},
                     "visible":{"type":"noul","instructions":"Is it visible?"}}})");
    const auto defaults = parse_systemone_request(body);
    expect(defaults.questions.size() == 5 && defaults.questions[0].options.size() == 101 &&
               defaults.questions[3].box_edge == 3 &&
               defaults.questions[4].type == DecisionType::Noul,
           "a box expands into four coordinate distributions beside ordinary questions");
    const auto labels = decision_labels(defaults.questions[0]);
    expect(labels.texts.front() == "000" && labels.texts.back() == "100",
           "the default box grid uses the existing multi-token label reader");
    for (const auto* aggregate : {"mode", "mean", "median"}) {
        body["questions"]["target"]["criteria"] = {{"step", 0.25}, {"aggregate", aggregate}};
        const auto request                      = parse_systemone_request(body);
        std::vector<DecisionAnswer> answers(5);
        const std::array<std::size_t, 4> winners{4, 0, 3, 1};
        for (std::size_t edge = 0; edge < winners.size(); ++edge) {
            answers[edge].probabilities.assign(5, 0.0);
            answers[edge].probabilities[winners[edge]] = 1.0;
            answers[edge].label_mass                   = 0.9;
        }
        answers[4].probabilities = {0.8, 0.2};
        answers[4].label_mass    = 0.9;
        const auto response      = Json::parse(make_decision_response(request, answers, 50, 5));
        const auto& target       = response["answers"]["target"];
        expect(response["answers"].size() == 2 && target["aggregate"] == aggregate &&
                   target["box"] ==
                       Json({{"top", 0.0}, {"bottom", 1.0}, {"left", 0.25}, {"right", 0.75}}) &&
                   target["confidence"] == 1.0 && target["edges"]["top"]["moved"] == true,
               "coordinate estimates fold and sort without exposing internal question ids");
        expect(close_to(response["answers"]["visible"]["confidence"], 0.72) &&
                   response["usage"]["output_tokens"] == 5,
               "box questions retain the existing noul confidence and usage contract");
        for (std::size_t edge = 0; edge < 4; ++edge) { answers[edge].probabilities.assign(5, 0.2); }
        const auto uniform = Json::parse(make_decision_response(request, answers, 50, 5));
        expect(uniform["answers"]["target"]["confidence"] == 0.0,
               "a uniform coordinate distribution has zero box confidence");
        for (std::size_t edge = 0; edge < 4; ++edge) {
            answers[edge].probabilities = {0.4, 0.0, 0.0, 0.0, 0.6};
        }
        const auto bimodal      = Json::parse(make_decision_response(request, answers, 50, 5));
        const double coordinate = std::string_view(aggregate) == "mean" ? 0.5 : 1.0;
        expect(bimodal["answers"]["target"]["box"]["top"] == coordinate,
               "mean snaps 0.6 to the grid while mode and median select 1.0");
    }
    for (const auto& step : RequestJson::array({0, -0.1, 0.3, 0.001, "0.1", nullptr})) {
        body["questions"]["target"]["criteria"] = {{"step", step}};
        expect(systemone_refusal(body.dump().c_str()).status == 400,
               "invalid box grids are refused");
    }
    body["questions"]["target"]["criteria"] = {{"aggregate", "first"}};
    expect(systemone_refusal(body.dump().c_str()).status == 400,
           "unknown box aggregation is refused");
    body["questions"]["target"].erase("criteria");
    body.erase("images");
    body["state"] = "text alone";
    expect(systemone_refusal(body.dump().c_str()).status == 400, "a box requires an image");
    body["conversation"] = {
        {"messages",
         RequestJson::array({{{"role", "user"}, {"content", "An existing conversation"}}})}};
    const auto conversational = parse_systemone_request(body);
    GenerationRequest conversation;
    ChatTurn turn;
    turn.content.push_back(ContentPart{.kind = ContentKind::Image});
    conversation.messages.push_back(std::move(turn));
    validate_decision_media(conversational, &conversation);
    bool refused                                       = false;
    conversation.messages.front().content.front().kind = ContentKind::Video;
    try {
        validate_decision_media(conversational, &conversation);
    } catch (const ApiException& error) { refused = error.error().status == 400; }
    expect(refused, "a conversation with no still image cannot satisfy a box");
}

} // namespace

int main() {
    try {
        systemone_parsing();
        decisions_parsing();
        prompts();
        media();
        boxes();
        singleton_score();
        rotations();
        reading();
        responses();
        reasoning();
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " expectation(s) failed\n";
        return 1;
    }
    std::cout << "systemone: ok\n";
    return 0;
}
