#include "serve/systemone.h"

#include "serve/generation_service.h"
#include "serve/json_dump.h"
#include "serve/openai_common.h"
#include "serve/request_validation.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <tuple>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::serve {
namespace {

using Json    = RequestJson;
using OutJson = nlohmann::ordered_json;
constexpr std::array kBoxEdges{"top", "bottom", "left", "right"};

// The system turn of every read. It keeps the reply's first token on the labels: on a 27B chat
// model the labels' probability mass rose from 0.6-0.9 to 0.98-0.99 with it.
constexpr const char* kSystem =
    "You answer typed questions about a state with one label only: the letter of the best "
    "option, yes or no, or the number of the level. No words before or after the label.";

bool present(const Json& body, const char* key) {
    return body.contains(key) && !body.at(key).is_null();
}

[[noreturn]] void not_implemented(std::string message, std::string param) {
    ApiError error;
    error.status  = 501;
    error.type    = "not_implemented_error";
    error.message = std::move(message);
    error.param   = std::move(param);
    throw ApiException(std::move(error));
}

// A string as given, other JSON as its compact text.
std::string json_text(const Json& value) {
    if (value.is_string()) { return value.get<std::string>(); }
    return value.dump(-1, ' ', false, Json::error_handler_t::replace);
}

std::string required_text(const Json& object, const char* key, const std::string& param) {
    if (!present(object, key)) { bad_request(param + " is required", param); }
    const Json& value = object.at(key);
    if (!value.is_string() && !value.is_object() && !value.is_array()) {
        bad_request(param + " must be a string, an object or an array", param);
    }
    return json_text(value);
}

std::optional<std::string> optional_description(const Json& value, const std::string& param) {
    if (value.is_null()) { return std::nullopt; }
    if (!value.is_string()) { bad_request(param + " must be a string or null", param); }
    return value.get<std::string>();
}

void refuse_unknown_fields(const Json& object, std::initializer_list<const char*> known,
                           const std::string& scope) {
    for (const auto& [key, value] : object.items()) {
        if (std::find_if(known.begin(), known.end(),
                         [&key](const char* name) { return key == name; }) == known.end()) {
            bad_request("unknown field " + scope + key, scope + key);
        }
    }
}

void refuse_media(const Json& body, std::initializer_list<const char*> keys) {
    for (const char* key : keys) {
        if (present(body, key)) {
            not_implemented(std::string(key) +
                                " are not supported: decisions read text, images and video",
                            key);
        }
    }
}

// An image or video data URL, or an image's HTTP(S) URL, which the server fetches only when
// started with --media-urls (the acquisition refuses it otherwise); audio is not read.
ContentPart media_source(const Json& value, const std::string& param) {
    if (!value.is_string()) { bad_request(param + " must be a data URL or an HTTP(S) URL", param); }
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
        bad_request(param + " must be an image or video data URL (data:image/...;base64,...) or an "
                            "image's HTTP(S) URL",
                    param);
    }
    part.source.kind  = ninfer::product::media_acquire::SourceKind::Data;
    part.source.value = url;
    return part;
}

// System One's `files` or `images`: an array of media sources.
void append_media_array(const Json& body, const char* key, std::vector<ContentPart>& media) {
    if (!present(body, key)) { return; }
    const Json& values = body.at(key);
    if (!values.is_array()) {
        bad_request(std::string(key) + " must be an array of media sources", key);
    }
    for (std::size_t index = 0; index < values.size(); ++index) {
        media.push_back(
            media_source(values[index], std::string(key) + "[" + std::to_string(index) + "]"));
    }
}

bool chat_messages(const Json& value) {
    return value.is_array() && !value.empty() &&
           std::all_of(value.begin(), value.end(), [](const Json& message) {
               return message.is_object() && message.contains("role") &&
                      message.contains("content");
           });
}

// A state of chat messages, an array of them or an object with a `messages` array, as llama.cpp
// reads it: each image_url part of a message's content becomes one of the request's media, in
// order, and leaves the state.
void take_state_media(Json& state, std::vector<ContentPart>& media) {
    Json* messages = chat_messages(state) ? &state : nullptr;
    if (messages == nullptr && state.is_object() && state.contains("messages") &&
        chat_messages(state.at("messages"))) {
        messages = &state.at("messages");
    }
    if (messages == nullptr) { return; }
    for (std::size_t index = 0; index < messages->size(); ++index) {
        Json& content = (*messages)[index].at("content");
        if (!content.is_array()) { continue; }
        Json kept = Json::array();
        for (std::size_t part = 0; part < content.size(); ++part) {
            const Json& entry       = content[part];
            const std::string scope = "state.messages[" + std::to_string(index) + "].content[" +
                                      std::to_string(part) + "]";
            const std::string type =
                entry.is_object() && entry.contains("type") && entry.at("type").is_string()
                    ? entry.at("type").get<std::string>()
                    : std::string();
            if (type == "input_audio") {
                not_implemented("audio is not supported: decisions read text, images and video",
                                scope);
            }
            if (type != "image_url") {
                kept.push_back(entry);
                continue;
            }
            if (!entry.contains("image_url")) {
                bad_request(scope + " must contain image_url", scope);
            }
            const Json& url = entry.at("image_url");
            media.push_back(
                media_source(url.is_object() && url.contains("url") ? url.at("url") : url,
                             scope + ".image_url"));
        }
        content = std::move(kept);
    }
}

DecisionType parse_type(const Json& question, const std::string& param, DecisionDialect dialect) {
    const std::string field = param + ".type";
    if (!present(question, "type") || !question.at("type").is_string()) {
        bad_request(field + " must be a string", field);
    }
    const std::string type = question.at("type").get<std::string>();
    if (type == "choice") { return DecisionType::Choice; }
    if (type == "score") { return DecisionType::Score; }
    if (dialect == DecisionDialect::SystemOne && type == "box") { return DecisionType::Box; }
    if (dialect == DecisionDialect::SystemOne && type == "noul") { return DecisionType::Noul; }
    if (dialect == DecisionDialect::OpenAI && type == "predicate") { return DecisionType::Noul; }
    bad_request(field + " must be " +
                    (dialect == DecisionDialect::SystemOne ? "choice, noul, score or box"
                                                           : "predicate, choice or score"),
                field);
}

void require_option_count(std::size_t count, DecisionType type, DecisionDialect dialect,
                          const std::string& field) {
    if (type == DecisionType::Choice &&
        (count < 2 || count > kMaximumDecisionOptions)) {
        bad_request(field + " must list 2 to " + std::to_string(kMaximumDecisionOptions) +
                        " options",
                    field);
    }
    if (type == DecisionType::Score) {
        const std::size_t minimum = dialect == DecisionDialect::SystemOne ? 1 : 2;
        if (count < minimum || count > kMaximumDecisionLevels) {
            bad_request(field + " must list " + std::to_string(minimum) + " to " +
                            std::to_string(kMaximumDecisionLevels) + " levels",
                        field);
        }
    }
}

// System One's criteria: a choice's {option: description|null}, a score's [level, ...], a noul's
// optional {true: ..., false: ...}.
std::vector<DecisionOption> parse_criteria(const Json& question, DecisionType type,
                                           const std::string& param) {
    const std::string field = param + ".criteria";
    std::vector<DecisionOption> options;
    switch (type) {
    case DecisionType::Box:
        throw std::logic_error("box criteria must be expanded before parsing label options");
    case DecisionType::Choice: {
        if (!present(question, "criteria") || !question.at("criteria").is_object()) {
            bad_request(field + " must map each option to its description or null", field);
        }
        const Json& criteria = question.at("criteria");
        require_option_count(criteria.size(), type, DecisionDialect::SystemOne, field);
        for (const auto& [name, description] : criteria.items()) {
            if (name.empty()) { bad_request(field + " has an empty option name", field); }
            options.push_back({.value       = Json(name),
                               .text        = name,
                               .description = optional_description(description, field + "." + name)});
        }
        break;
    }
    case DecisionType::Score: {
        if (!present(question, "criteria") || !question.at("criteria").is_array()) {
            bad_request(field + " must be an array of level descriptions, lowest first", field);
        }
        const Json& criteria = question.at("criteria");
        require_option_count(criteria.size(), type, DecisionDialect::SystemOne, field);
        for (const Json& level : criteria) {
            if (!level.is_string() || level.get_ref<const std::string&>().empty()) {
                bad_request(field + " levels must be non-empty strings", field);
            }
            options.push_back({.value       = Json(options.size()),
                               .text        = level.get<std::string>(),
                               .description = std::nullopt});
        }
        break;
    }
    case DecisionType::Noul: {
        DecisionOption yes{.value = Json("yes"), .text = "yes", .description = std::nullopt};
        DecisionOption no{.value = Json("no"), .text = "no", .description = std::nullopt};
        if (present(question, "criteria")) {
            const Json& criteria = question.at("criteria");
            if (!criteria.is_object()) {
                bad_request(field + " must be null or an object with true and false descriptions",
                            field);
            }
            refuse_unknown_fields(criteria, {"true", "false"}, field + ".");
            if (criteria.contains("true")) {
                yes.description = optional_description(criteria.at("true"), field + ".true");
            }
            if (criteria.contains("false")) {
                no.description = optional_description(criteria.at("false"), field + ".false");
            }
        }
        options.push_back(std::move(yes));
        options.push_back(std::move(no));
        break;
    }
    }
    return options;
}

// OpenAI's choices [{value, description}] and levels [{label, description}].
std::vector<DecisionOption> parse_openai_options(const Json& question, DecisionType type,
                                                 const std::string& param) {
    std::vector<DecisionOption> options;
    const bool choice       = type == DecisionType::Choice;
    const std::string field = param + (choice ? ".choices" : ".levels");
    if (type == DecisionType::Noul) {
        if (present(question, "choices") || present(question, "levels")) {
            bad_request(param + " is a predicate and takes neither choices nor levels", param);
        }
        options.push_back({.value = Json("yes"), .text = "yes", .description = std::nullopt});
        options.push_back({.value = Json("no"), .text = "no", .description = std::nullopt});
        return options;
    }
    if (present(question, choice ? "levels" : "choices")) {
        bad_request(param + " takes " + (choice ? "choices, not levels" : "levels, not choices"),
                    param);
    }
    if (!present(question, choice ? "choices" : "levels") ||
        !question.at(choice ? "choices" : "levels").is_array()) {
        bad_request(field + " must be an array", field);
    }
    const Json& entries = question.at(choice ? "choices" : "levels");
    require_option_count(entries.size(), type, DecisionDialect::OpenAI, field);
    for (const Json& entry : entries) {
        const std::string scope = field + "[" + std::to_string(options.size()) + "]";
        if (!entry.is_object()) { bad_request(scope + " must be an object", scope); }
        refuse_unknown_fields(entry, {choice ? "value" : "label", "description"}, scope + ".");
        DecisionOption option;
        if (choice) {
            if (!present(entry, "value")) { bad_request(scope + ".value is required", scope); }
            const Json& value = entry.at("value");
            if (value.is_string()) {
                option.text = value.get<std::string>();
            } else if (value.is_boolean()) {
                option.text = value.get<bool>() ? "true" : "false";
            } else {
                bad_request(scope + ".value must be a string or a boolean", scope + ".value");
            }
            option.value = value;
        } else {
            if (!present(entry, "label") || !entry.at("label").is_string()) {
                bad_request(scope + ".label must be a string", scope + ".label");
            }
            option.text  = entry.at("label").get<std::string>();
            option.value = Json(options.size());
        }
        if (option.text.empty()) { bad_request(scope + " has an empty value", scope); }
        if (entry.contains("description")) {
            option.description =
                optional_description(entry.at("description"), scope + ".description");
        }
        for (const DecisionOption& earlier : options) {
            if (earlier.text == option.text) {
                bad_request(scope + " repeats " + option.text, scope);
            }
        }
        options.push_back(std::move(option));
    }
    return options;
}

std::optional<Json> parse_conversation(const Json& body) {
    if (!present(body, "conversation")) { return std::nullopt; }
    const Json& conversation = body.at("conversation");
    if (!conversation.is_object() || !present(conversation, "messages")) {
        bad_request("conversation must be a chat completion request with messages", "conversation");
    }
    return conversation;
}

bool parse_runoff(const Json& body) {
    if (!present(body, "runoff")) { return false; }
    if (!body.at("runoff").is_boolean()) { bad_request("runoff must be a boolean", "runoff"); }
    return body.at("runoff").get<bool>();
}

DecisionLayout parse_layout(const Json& body, bool conversation) {
    if (!present(body, "layout")) { return DecisionLayout::StateFirst; }
    const Json& layout = body.at("layout");
    if (layout == "state_first") { return DecisionLayout::StateFirst; }
    if (layout != "schema_first") {
        bad_request("layout must be state_first or schema_first", "layout");
    }
    if (conversation) {
        bad_request("a conversation comes first: its questions follow it", "layout");
    }
    return DecisionLayout::SchemaFirst;
}

double parse_recheck_margin(const Json& body) {
    if (!present(body, "recheck_margin")) { return 0.0; }
    const Json& value = body.at("recheck_margin");
    if (!value.is_number() || value.get<double>() < 0.0 || value.get<double>() > 1.0) {
        bad_request("recheck_margin must be a number from 0 to 1", "recheck_margin");
    }
    return value.get<double>();
}

double parse_reasoning_margin(const Json& body) {
    if (!present(body, "reasoning_margin")) { return 0.0; }
    const Json& value = body.at("reasoning_margin");
    if (!value.is_number() || value.get<double>() < 0.0 || value.get<double>() > 1.0) {
        bad_request("reasoning_margin must be a number from 0 to 1", "reasoning_margin");
    }
    return value.get<double>();
}

std::uint32_t parse_reasoning_budget(const Json& body) {
    if (!present(body, "reasoning_budget")) { return kDefaultDecisionReasoningBudget; }
    const Json& value = body.at("reasoning_budget");
    if (!value.is_number_integer() || value.get<std::int64_t>() < 1 ||
        value.get<std::int64_t>() > kMaximumDecisionReasoningBudget) {
        bad_request("reasoning_budget must be an integer from 1 to " +
                        std::to_string(kMaximumDecisionReasoningBudget),
                    "reasoning_budget");
    }
    return static_cast<std::uint32_t>(value.get<std::int64_t>());
}

void require_question_count(std::size_t count, const char* param) {
    if (count == 0) { bad_request(std::string(param) + " must hold at least one question", param); }
    if (count > kMaximumDecisionQuestions) {
        bad_request(std::string(param) + " holds more than " +
                        std::to_string(kMaximumDecisionQuestions) + " questions",
                    param);
    }
}

// OpenAI's input: its text, and its input_image parts appended to `media` in order.
std::string openai_input(const Json& input, std::vector<ContentPart>& media) {
    if (input.is_string()) { return input.get<std::string>(); }
    if (!input.is_array() || input.empty()) {
        bad_request("input must be a string or a non-empty array of user messages", "input");
    }
    std::string text;
    for (std::size_t index = 0; index < input.size(); ++index) {
        const std::string scope = "input[" + std::to_string(index) + "]";
        const Json& message     = input[index];
        if (!message.is_object()) { bad_request(scope + " must be a message object", scope); }
        refuse_unknown_fields(message, {"role", "content", "type"}, scope + ".");
        if (present(message, "type") && message.at("type") != "message") {
            bad_request(scope + ".type must be message", scope + ".type");
        }
        if (!present(message, "role") || message.at("role") != "user") {
            bad_request(scope + ".role must be user", scope + ".role");
        }
        if (!present(message, "content")) {
            bad_request(scope + ".content is required", scope + ".content");
        }
        const Json& content = message.at("content");
        std::string piece;
        // A message of images alone adds no text to the input.
        bool text_part = content.is_string();
        if (content.is_string()) {
            piece = content.get<std::string>();
        } else if (content.is_array()) {
            for (std::size_t part = 0; part < content.size(); ++part) {
                const std::string part_scope = scope + ".content[" + std::to_string(part) + "]";
                const Json& entry            = content[part];
                if (entry.is_object() && present(entry, "type") &&
                    entry.at("type") == "input_image") {
                    refuse_unknown_fields(entry, {"type", "image_url", "detail", "file_id"},
                                          part_scope + ".");
                    if (present(entry, "file_id")) {
                        bad_request("input_image.file_id requires a Files API, which NInfer does "
                                    "not provide",
                                    part_scope + ".file_id");
                    }
                    if (!present(entry, "image_url")) {
                        bad_request(part_scope + " must contain image_url", part_scope);
                    }
                    ContentPart image =
                        media_source(entry.at("image_url"), part_scope + ".image_url");
                    if (present(entry, "detail")) {
                        const std::optional<ninfer::ImageDetail> detail =
                            entry.at("detail").is_string()
                                ? parse_image_detail(entry.at("detail").get<std::string>())
                                : std::nullopt;
                        if (!detail) {
                            bad_request(part_scope + ".detail must be auto, low or high",
                                        part_scope + ".detail");
                        }
                        image.image_detail = *detail;
                    }
                    media.push_back(std::move(image));
                    continue;
                }
                if (!entry.is_object() || !present(entry, "type") ||
                    entry.at("type") != "input_text") {
                    bad_request(part_scope + " must be an input_text or input_image part",
                                part_scope);
                }
                refuse_unknown_fields(entry, {"type", "text"}, part_scope + ".");
                if (!present(entry, "text") || !entry.at("text").is_string()) {
                    bad_request(part_scope + ".text must be a string", part_scope + ".text");
                }
                if (!piece.empty()) { piece += '\n'; }
                piece += entry.at("text").get<std::string>();
                text_part = true;
            }
        } else {
            bad_request(scope + ".content must be a string or an array of input_text and "
                                "input_image parts",
                        scope + ".content");
        }
        if (!text_part) { continue; }
        if (!text.empty()) { text += "\n\n"; }
        text += piece;
    }
    return text;
}

ChatTurn text_turn(ChatRole role, std::string text) {
    ChatTurn turn;
    turn.role = role;
    turn.content.push_back(ContentPart{.kind = ContentKind::Text, .text = std::move(text)});
    return turn;
}

std::string label_line(const std::string& label, const DecisionOption& option) {
    std::string line = label + ". " + option.text;
    if (option.description && !option.description->empty()) {
        line += " - " + *option.description;
    }
    return line + "\n";
}

// "A, B or C" for a few labels, "A to Z" for more.
std::string label_span(const std::vector<std::string>& labels) {
    if (labels.size() > 4) { return labels.front() + " to " + labels.back(); }
    std::string span;
    for (std::size_t k = 0; k < labels.size(); ++k) {
        if (k > 0) { span += k + 1 == labels.size() ? " or " : ", "; }
        span += labels[k];
    }
    return span;
}

// The label the prompt shows for each option: the first of its labels.
std::vector<std::string> shown_labels(const DecisionQuestion& question) {
    const DecisionLabels labels = decision_labels(question);
    std::vector<std::string> shown(question.options.size());
    for (std::size_t k = labels.texts.size(); k-- > 0;) {
        shown[labels.option[k]] = labels.texts[k];
    }
    return shown;
}

double finite_probability(double value) {
    return std::isfinite(value) && value > 0.0 ? value : 0.0;
}

// A missing runner-up contributes zero, so a one-level score has margin one.
double probability_margin(std::span<const double> probabilities) {
    double first = 0.0, second = 0.0;
    for (const double value : probabilities) {
        if (value > first) {
            second = first;
            first  = value;
        } else if (value > second) {
            second = value;
        }
    }
    return first - second;
}

} // namespace

void parse_decision_mode(const RequestJson& body, const std::string& scope, bool& runoff,
                         std::optional<RotationOptions>& rotations, bool level_l0) {
    if (level_l0 || present(body, "debias")) {
        const auto mode = present(body, "debias") ? body.at("debias") : Json("l0");
        const bool l0 = mode == "l0" || mode == "L0" || mode == "cyclic_shift";
        if (!l0 && mode != "none" && mode != "runoff") {
            bad_request("debias must be none, runoff or l0", scope + "debias");
        }
        if ((level_l0 && !l0) || (present(body, "runoff") && runoff != (mode == "runoff"))) {
            bad_request("conflicting decision modes", scope + "debias");
        }
        runoff = mode == "runoff";
        if (!l0) { rotations.reset(); }
        else if (!rotations) { rotations.emplace(); }
    }
    for (const char* key : {"canonical_order", "max_permutations", "adaptive_shifts",
                            "adaptive_wave", "adaptive_min_shifts", "adaptive_margin", "prior", "prior_strength"}) {
        if (present(body, key) && !rotations) {
            bad_request(std::string(key) + " requires L0", scope + key);
        }
    }
    if (!rotations) { return; }
    auto& o = *rotations;
    if (present(body, "prior")) {
        const auto& value = body.at("prior");
        if (value == "none") { o.prior = ChoicePrior::None; }
        else if (value == "content_free") { o.prior = ChoicePrior::ContentFree; }
        else if (value == "batch") { o.prior = ChoicePrior::Batch; }
        else { bad_request("prior must be none, content_free or batch", scope + "prior"); }
        if (o.prior == ChoicePrior::None) { o.prior_strength.reset(); }
    }
    if (present(body, "prior_strength")) {
        const auto& value = body.at("prior_strength");
        if (o.prior == ChoicePrior::None || !value.is_number() ||
            !std::isfinite(value.get<double>()) || value < 0 || value > 1) {
            bad_request("prior_strength requires a prior and a value from 0 to 1",
                        scope + "prior_strength");
        }
        o.prior_strength = value.get<double>();
    }
    const auto flag = [&](const char* key, bool& target) {
        if (!present(body, key)) { return; }
        if (!body.at(key).is_boolean()) { bad_request("expected a boolean", scope + key); }
        target = body.at(key).get<bool>();
    };
    const auto count = [&](const char* key, std::size_t& target) {
        if (!present(body, key)) { return; }
        const auto& value = body.at(key);
        if (!value.is_number_integer() || value < 1 || value > kMaximumDecisionOptions) {
            bad_request("expected an integer from 1 to 255", scope + key);
        }
        target = value.get<std::size_t>();
    };
    flag("canonical_order", o.canonical);
    flag("adaptive_shifts", o.adaptive);
    count("max_permutations", o.limit);
    count("adaptive_wave", o.wave);
    count("adaptive_min_shifts", o.minimum);
    if (present(body, "adaptive_margin")) {
        const auto& value = body.at("adaptive_margin");
        if (!value.is_number() || !std::isfinite(value.get<double>()) || value < 0) {
            bad_request("adaptive_margin must be finite and nonnegative", scope + "adaptive_margin");
        }
        o.margin = value.get<double>();
    }
}

std::vector<std::size_t> canonical_choices(const DecisionQuestion& question) {
    std::vector<std::size_t> order(question.options.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto i, auto j) {
        const auto& a = question.options[i];
        const auto& b = question.options[j];
        return std::tie(a.text, a.description, a.value) < std::tie(b.text, b.description, b.value);
    });
    return order;
}

std::size_t decision_winner(const DecisionQuestion& question,
                            std::span<const double> probabilities, bool canonical) {
    if (probabilities.empty()) { throw std::logic_error("missing decision probabilities"); }
    const auto best = std::max_element(probabilities.begin(), probabilities.end());
    if (canonical && question.type == DecisionType::Choice &&
        std::count(probabilities.begin(), probabilities.end(), *best) > 1) {
        for (const auto i : canonical_choices(question)) {
            if (probabilities[i] == *best) { return i; }
        }
    }
    return static_cast<std::size_t>(best - probabilities.begin());
}

void validate_choice_prior(const DecisionRequest& request) {
    if (!request.rotations || request.rotations->prior != ChoicePrior::Batch) { return; }
    std::vector<DecisionOption> reference;
    std::size_t count = 0;
    for (const auto& q : request.questions) {
        if (q.type != DecisionType::Choice) { continue; }
        std::vector<DecisionOption> options;
        if (request.rotations->canonical) {
            for (auto i : canonical_choices(q)) { options.push_back(q.options[i]); }
        } else {
            options = q.options;
        }
        if (++count == 1) { reference = std::move(options); }
        else if (options != reference) {
            bad_request("batch prior requires matching choices in the same order", "prior");
        }
    }
    if (count < 2) { bad_request("batch prior requires two or more choices per group", "prior"); }
}

void correct_choice_prior(DecisionAnswer& answer, std::span<const double> prior, double strength) {
    if (strength == 0) { return; }
    auto& p = answer.probabilities;
    if (prior.size() != p.size() || p.empty()) { throw std::logic_error("wrong prior width"); }
    for (std::size_t i = 0; i < p.size(); ++i) {
        p[i] = std::log(std::max(p[i], 1e-300)) - strength * std::log(std::max(prior[i], 1e-300));
    }
    const double peak = *std::max_element(p.begin(), p.end());
    double total = 0;
    for (double& value : p) {
        value = std::exp(value - peak);
        total += value;
    }
    for (double& value : p) { value /= total; }
    answer.margin = probability_margin(p);
}

void calibrate_choice_batch(std::span<DecisionAnswer> answers, double strength) {
    if (strength == 0) { return; }
    std::vector<double> mean;
    std::size_t count = 0;
    for (const auto& answer : answers) {
        if (!answer.shifts_used) { continue; }
        const auto& p = answer.probabilities;
        if (count++ == 0) { mean.resize(p.size()); }
        if (p.size() != mean.size()) { throw std::logic_error("inconsistent batch prior"); }
        for (std::size_t i = 0; i < p.size(); ++i) { mean[i] += p[i]; }
    }
    if (count < 2) { throw std::logic_error("missing batch prior observations"); }
    for (auto& value : mean) { value /= static_cast<double>(count); }
    for (auto& answer : answers) {
        if (answer.shifts_used) { correct_choice_prior(answer, mean, strength); }
    }
}

DecisionRequest parse_systemone_request(const Json& body) {
    if (!body.is_object()) { bad_request("request body must be a JSON object"); }
    refuse_media(body, {"audio", "videos"});
    refuse_unknown_fields(body,
                          {"model", "state", "files", "images", "questions", "instructions",
                           "chat_template_kwargs", "joint", "recheck_margin", "conversation",
                           "layout", "runoff", "debias", "canonical_order", "max_permutations",
                           "adaptive_shifts", "adaptive_wave", "adaptive_min_shifts", "adaptive_margin",
                           "prior", "prior_strength",
                           "reasoning_margin", "reasoning_budget"},
                          "");
    if (present(body, "joint")) {
        if (!body.at("joint").is_boolean()) {
            bad_request("joint must be a boolean", "joint");
        }
        if (body.at("joint").get<bool>()) {
            bad_request("joint reads are not supported: questions are read one at a time",
                        "joint");
        }
    }
    DecisionRequest out;
    out.dialect = DecisionDialect::SystemOne;
    if (present(body, "model")) {
        if (!body.at("model").is_string()) { bad_request("model must be a string", "model"); }
        out.model = body.at("model").get<std::string>();
    }
    out.conversation = parse_conversation(body);
    append_media_array(body, "files", out.media);
    append_media_array(body, "images", out.media);
    // A request about its images alone, or about a conversation, may leave the state out.
    if (present(body, "state") || (!out.conversation && out.media.empty())) {
        Json state = present(body, "state") ? body.at("state") : Json();
        take_state_media(state, out.media);
        out.state = required_text(Json{{"state", std::move(state)}}, "state", "state");
    }
    out.recheck_margin   = parse_recheck_margin(body);
    out.reasoning_margin = parse_reasoning_margin(body);
    out.reasoning_budget = parse_reasoning_budget(body);
    out.layout           = parse_layout(body, out.conversation.has_value());
    out.runoff           = parse_runoff(body);
    parse_decision_mode(body, "", out.runoff, out.rotations);
    if (out.rotations && out.layout == DecisionLayout::SchemaFirst) {
        bad_request("rotating choices requires state_first", "layout");
    }
    if (out.runoff && out.layout == DecisionLayout::SchemaFirst) {
        bad_request("runoff reads each option alone, after the state: use state_first", "layout");
    }
    if (present(body, "instructions")) { out.instructions = json_text(body.at("instructions")); }
    if (present(body, "chat_template_kwargs")) {
        const Json& kwargs = body.at("chat_template_kwargs");
        if (!kwargs.is_object()) {
            bad_request("chat_template_kwargs must be an object", "chat_template_kwargs");
        }
        if (kwargs.contains("enable_thinking") && kwargs.at("enable_thinking") == true) {
            bad_request("decisions are read with thinking off",
                        "chat_template_kwargs.enable_thinking");
        }
    }
    if (!present(body, "questions") || !body.at("questions").is_object()) {
        bad_request("questions must be an object of question ids", "questions");
    }
    const Json& questions = body.at("questions");
    require_question_count(questions.size(), "questions");
    for (const auto& [id, question] : questions.items()) {
        const std::string param = "questions." + id;
        if (id.empty() || id.size() > kMaximumDecisionIdLength) {
            bad_request("question ids are 1 to " + std::to_string(kMaximumDecisionIdLength) +
                            " characters",
                        "questions");
        }
        if (!question.is_object()) { bad_request(param + " must be an object", param); }
        refuse_unknown_fields(question, {"type", "instructions", "criteria"}, param + ".");
        DecisionQuestion parsed;
        parsed.id           = id;
        parsed.type         = parse_type(question, param, DecisionDialect::SystemOne);
        parsed.instructions = required_text(question, "instructions", param + ".instructions");
        if (parsed.type == DecisionType::Box) {
            const Json criteria =
                present(question, "criteria") ? question.at("criteria") : Json::object();
            if (!criteria.is_object()) {
                bad_request(param + ".criteria must be an object", param);
            }
            refuse_unknown_fields(criteria, {"step", "aggregate"}, param + ".criteria.");
            if (criteria.contains("aggregate")) {
                if (!criteria.at("aggregate").is_string()) {
                    bad_request("aggregate must be mode, mean or median",
                                param + ".criteria.aggregate");
                }
                parsed.aggregate = criteria.at("aggregate").get<std::string>();
            }
            if (parsed.aggregate != "mode" && parsed.aggregate != "mean" &&
                parsed.aggregate != "median") {
                bad_request("aggregate must be mode, mean or median",
                            param + ".criteria.aggregate");
            }
            const Json step_json = criteria.value("step", Json(0.01));
            if (!step_json.is_number()) {
                bad_request("step must be numeric", param + ".criteria.step");
            }
            const double step      = step_json.get<double>();
            const double intervals = std::round(1.0 / step);
            if (!std::isfinite(step) || step <= 0 || !std::isfinite(intervals) || intervals < 1 ||
                intervals >= kMaximumDecisionOptions || std::abs(intervals * step - 1.0) > 1e-12) {
                bad_request("step must divide 0..1 into 2 to 255 coordinates",
                            param + ".criteria.step");
            }
            for (std::size_t k = 0; k <= static_cast<std::size_t>(intervals); ++k) {
                const double value = static_cast<double>(k) / intervals;
                parsed.options.push_back({.value       = Json(value),
                                          .text        = Json(value).dump(),
                                          .description = std::nullopt});
            }
            for (std::size_t edge = 0; edge < kBoxEdges.size(); ++edge) {
                auto coordinate     = parsed;
                coordinate.box_edge = edge;
                coordinate.instructions +=
                    "\nSelect the " + std::string(kBoxEdges[edge]) +
                    " edge of the requested object's bounding box in the image. Coordinates "
                    "run from 0 to 1 across the whole image: top/bottom measure downward, "
                    "left/right measure rightward. Select the label for the normalized coordinate.";
                out.questions.push_back(std::move(coordinate));
            }
            continue;
        }
        parsed.options      = parse_criteria(question, parsed.type, param);
        out.questions.push_back(std::move(parsed));
    }
    require_question_count(out.questions.size(), "questions (four reads per box)");
    validate_choice_prior(out);
    if (!out.conversation) { validate_decision_media(out); }
    return out;
}

void validate_decision_media(const DecisionRequest& request,
                             const GenerationRequest* conversation) {
    const auto image = [](const ContentPart& part) { return part.kind == ContentKind::Image; };
    bool has_image   = std::any_of(request.media.begin(), request.media.end(), image);
    if (conversation) {
        for (const ChatTurn& turn : conversation->messages) {
            has_image |= std::any_of(turn.content.begin(), turn.content.end(), image);
        }
    }
    if (has_image) { return; }
    for (const DecisionQuestion& question : request.questions) {
        if (question.type == DecisionType::Box) {
            bad_request("a box requires an image in images, files, state or conversation",
                        "questions." + question.id);
        }
    }
}

DecisionRequest parse_decisions_request(const Json& body) {
    if (!body.is_object()) { bad_request("request body must be a JSON object"); }
    refuse_media(body, {"images", "files", "audio", "videos"});
    refuse_unknown_fields(body,
                          {"model", "input", "questions", "safety_identifier", "recheck_margin",
                           "conversation", "layout", "runoff", "debias", "canonical_order", "max_permutations",
                           "adaptive_shifts", "adaptive_wave", "adaptive_min_shifts", "adaptive_margin",
                           "prior", "prior_strength",
                           "reasoning_margin",
                           "reasoning_budget"},
                          "");
    DecisionRequest out;
    out.dialect = DecisionDialect::OpenAI;
    if (present(body, "model")) {
        if (!body.at("model").is_string()) { bad_request("model must be a string", "model"); }
        out.model = body.at("model").get<std::string>();
    }
    out.conversation = parse_conversation(body);
    if (!present(body, "input") && !out.conversation) { bad_request("input is required", "input"); }
    if (present(body, "input")) { out.state = openai_input(body.at("input"), out.media); }
    out.recheck_margin   = parse_recheck_margin(body);
    out.reasoning_margin = parse_reasoning_margin(body);
    out.reasoning_budget = parse_reasoning_budget(body);
    out.layout           = parse_layout(body, out.conversation.has_value());
    out.runoff           = parse_runoff(body);
    parse_decision_mode(body, "", out.runoff, out.rotations);
    if (out.rotations && out.layout == DecisionLayout::SchemaFirst) {
        bad_request("rotating choices requires state_first", "layout");
    }
    if (out.runoff && out.layout == DecisionLayout::SchemaFirst) {
        bad_request("runoff reads each option alone, after the state: use state_first", "layout");
    }
    if (!present(body, "questions") || !body.at("questions").is_array()) {
        bad_request("questions must be an array", "questions");
    }
    const Json& questions = body.at("questions");
    require_question_count(questions.size(), "questions");
    for (std::size_t index = 0; index < questions.size(); ++index) {
        const std::string param = "questions[" + std::to_string(index) + "]";
        const Json& question    = questions[index];
        if (!question.is_object()) { bad_request(param + " must be an object", param); }
        refuse_unknown_fields(question, {"type", "name", "instructions", "choices", "levels"},
                              param + ".");
        DecisionQuestion parsed;
        parsed.named = present(question, "name");
        if (parsed.named) {
            if (!question.at("name").is_string()) {
                bad_request(param + ".name must be a string or null", param + ".name");
            }
            parsed.id = question.at("name").get<std::string>();
        }
        parsed.type = parse_type(question, param, DecisionDialect::OpenAI);
        if (!present(question, "instructions") || !question.at("instructions").is_string()) {
            bad_request(param + ".instructions must be a string", param + ".instructions");
        }
        parsed.instructions = question.at("instructions").get<std::string>();
        parsed.options      = parse_openai_options(question, parsed.type, param);
        out.questions.push_back(std::move(parsed));
    }
    validate_choice_prior(out);
    return out;
}

DecisionLabels decision_labels(const DecisionQuestion& question) {
    DecisionLabels labels;
    const auto add = [&labels](std::string text, std::size_t option) {
        labels.texts.push_back(std::move(text));
        labels.option.push_back(option);
    };
    switch (question.type) {
    case DecisionType::Box:
    case DecisionType::Choice:
        if (question.options.size() <= kMaximumLetterOptions) {
            for (std::size_t k = 0; k < question.options.size(); ++k) {
                add(std::string(1, static_cast<char>('A' + k)), k);
            }
            break;
        }
        if (question.letter_digit) {
            static_assert(kMaximumDecisionOptions <= 26 * 10);
            labels.width = 2;
            for (std::size_t k = 0; k < question.options.size(); ++k) {
                add(std::string{char('A' + k / 10), char('0' + k % 10)}, k);
            }
            break;
        }
        // 00..99 or 000..254: every label as wide as the last, so no label is another's prefix.
        labels.width = std::to_string(question.options.size() - 1).size();
        for (std::size_t k = 0; k < question.options.size(); ++k) {
            std::string text = std::to_string(k);
            add(std::string(labels.width - text.size(), '0') + text, k);
        }
        break;
    case DecisionType::Score:
        for (std::size_t k = 0; k < question.options.size(); ++k) {
            add(std::to_string(k + static_cast<std::size_t>(question.first_level)), k);
        }
        break;
    case DecisionType::Noul:
        // Both cases: a model that answers "Yes" is answering yes.
        add("yes", 0);
        add("Yes", 0);
        add("no", 1);
        add("No", 1);
        break;
    }
    return labels;
}

void resolve_decision_labels(
    DecisionRequest& request,
    const std::function<std::vector<ninfer::TokenId>(const std::string&)>& tokenize) {
    // All four edges of a box use the same grid. Check each character and code only once
    // per request, including batches of questions with overlapping ranges.
    std::map<std::string, std::vector<ninfer::TokenId>> cache;
    const auto ids = [&](const std::string& text) -> const auto& {
        auto [it, fresh] = cache.try_emplace(text);
        if (fresh) { it->second = tokenize(text); }
        return it->second;
    };
    const auto valid = [&](const DecisionLabels& labels) {
        std::set<std::vector<ninfer::TokenId>> seen;
        for (const auto& text : labels.texts) {
            const auto& path = ids(text);
            if (path.size() != labels.width || !seen.insert(path).second) { return false; }
            for (std::size_t i = 0; i < path.size(); ++i) {
                const auto& piece = ids(std::string(1, text[i]));
                if (piece.size() != 1 || piece.front() != path[i]) { return false; }
            }
        }
        return true;
    };
    std::map<std::size_t, bool> styles;
    request.has_letter_digit = false;
    for (auto& question : request.questions) {
        if (question.options.size() <= kMaximumLetterOptions) { continue; }
        question.letter_digit = false;
        auto [it, fresh] = styles.try_emplace(question.options.size(), false);
        if (fresh && !valid(decision_labels(question))) {
            question.letter_digit = true;
            if (!valid(decision_labels(question))) {
                bad_request("the tokenizer cannot represent distinct fixed-width option labels",
                            "questions");
            }
            it->second = true;
        }
        question.letter_digit = it->second;
        request.has_letter_digit |= question.letter_digit;
    }
}

// A question's options, after its instructions.
std::string question_options(const DecisionQuestion& question) {
    const std::vector<std::string> labels = shown_labels(question);
    std::string text;
    switch (question.type) {
    case DecisionType::Box:
    case DecisionType::Choice:
        text += "Options:\n";
        for (std::size_t k = 0; k < question.options.size(); ++k) {
            text += label_line(labels[k], question.options[k]);
        }
        break;
    case DecisionType::Noul:
        for (std::size_t k = 0; k < question.options.size(); ++k) {
            const DecisionOption& option = question.options[k];
            if (option.description && !option.description->empty()) {
                text += labels[k] + ": " + *option.description + "\n";
            }
        }
        break;
    case DecisionType::Score:
        text += "Levels, lowest first:\n";
        for (std::size_t k = 0; k < question.options.size(); ++k) {
            text += label_line(labels[k], question.options[k]);
        }
        break;
    }
    return text;
}

// The reply format a question asks for.
std::string question_reply(const DecisionQuestion& question) {
    const std::vector<std::string> labels = shown_labels(question);
    switch (question.type) {
    case DecisionType::Box:
    case DecisionType::Choice:
        if (question.letter_digit) {
            return "Reply with the option's code (" + label_span(labels) + ") and nothing else.";
        }
        return labels.front().size() == 1
                   ? "Reply with a single letter (" + label_span(labels) + ") and nothing else."
                   : "Reply with the option's number (" + label_span(labels) +
                         ") and nothing else.";
    case DecisionType::Noul:
        return "Answer with one word, yes or no, in lower case.";
    case DecisionType::Score:
        return "Reply with a single number (" + label_span(labels) + ") and nothing else.";
    }
    return {};
}

GenerationRequest make_decision_read(const DecisionRequest& request,
                                     const DecisionQuestion& question,
                                     std::vector<ninfer::TokenId> label_tokens,
                                     const GenerationRequest* conversation) {
    // The context and the state are the same for every question of the request: a cache boundary
    // after them lets the later reads resume from the first one's state instead of prefilling it
    // again. The parts render as one user turn, byte for byte.
    std::string shared;
    const char* system_text = request.has_letter_digit
                                  ? "Answer with one label only. Use the exact option code, yes or "
                                    "no, or the level number. Do not add any other words."
                                  : kSystem;
    if (conversation != nullptr) { shared += std::string(system_text) + "\n\n"; }
    if (!request.instructions.empty()) { shared += request.instructions + "\n\n"; }
    const auto& state = question.item_state ? *question.item_state : request.state;
    if (!state.empty() || (conversation == nullptr && request.media.empty())) {
        shared += "State:\n" + state + "\n\n";
    }
    // Schema first: every question with its options ahead of the state, a part of its own that
    // requests asking the same questions share, and after the state only which one to answer.
    std::string schema;
    std::string text;
    if (request.layout == DecisionLayout::SchemaFirst) {
        std::size_t number = 0;
        for (std::size_t k = 0; k < request.questions.size(); ++k) {
            const DecisionQuestion& listed = request.questions[k];
            schema += "Question " + std::to_string(k + 1) + ": " + listed.instructions + "\n" +
                      question_options(listed) + "\n";
            if (&listed == &question) { number = k + 1; }
        }
        text = "Answer question " + std::to_string(number) + ": " + question.instructions + "\n" +
               question_reply(question);
    } else {
        text = "Question: " + question.instructions + "\n" + question_options(question) +
               question_reply(question);
    }
    GenerationRequest out;
    if (conversation != nullptr) {
        // The conversation as its own request renders it; its end is where its session resumes.
        out.messages                  = conversation->messages;
        out.tools                     = conversation->tools;
        out.preserve_thinking         = conversation->preserve_thinking;
        out.chat_template_kwargs_json = conversation->chat_template_kwargs_json;
        if (!out.messages.empty() && !out.messages.back().content.empty()) {
            out.messages.back().content.back().cache_boundary_after = CacheBoundary{};
        }
    } else {
        // Every read of every request starts with this turn; a boundary after it lets a request's
        // first read resume there. The planner drops a structural boundary this close to the
        // prompt start, an explicit one it keeps.
        ChatTurn system             = text_turn(ChatRole::System, system_text);
        system.cache_boundary_after = CacheBoundary{};
        out.messages.push_back(std::move(system));
    }
    ChatTurn user;
    user.role = ChatRole::User;
    if (!schema.empty()) {
        user.content.push_back(ContentPart{.kind                 = ContentKind::Text,
                                           .text                 = std::move(schema),
                                           .cache_boundary_after = CacheBoundary{}});
    }
    // The media ahead of the state, inside the part the state's cache boundary closes.
    user.content.insert(user.content.end(), request.media.begin(), request.media.end());
    user.content.push_back(ContentPart{.kind                 = ContentKind::Text,
                                       .text                 = std::move(shared),
                                       .cache_boundary_after = CacheBoundary{},
                                       .continues_previous   = true});
    user.content.push_back(ContentPart{
        .kind = ContentKind::Text, .text = std::move(text), .continues_previous = true});
    out.messages.push_back(std::move(user));
    out.enable_thinking            = false;
    out.max_tokens                 = 1;
    out.sampling.temperature       = 0.0;
    out.sampling.presence_penalty  = 0.0;
    out.sampling.frequency_penalty = 0.0;
    out.logprobs                   = true;
    out.readout_tokens             = std::move(label_tokens);
    // A read whose most likely token is a stop token still has its record.
    out.raw_output  = true;
    out.open_answer = true;
    // One token drafts nothing, and --spec's drafter would only run over the prompt. The reads of
    // a wide label's next characters resume from this read's endpoint, which a Qwen3.5-core Engine
    // with --spec publishes only for a drafting request: such a read is prepared for drafting, and
    // GenerationService::stage_read keeps the drafter only where the endpoint needs it.
    out.speculative_drafting = decision_labels(question).width > 1;
    // The server's default graft would be a hidden prefix the question does not expect.
    out.graft = std::string();
    return out;
}

GenerationRequest make_decision_reasoning(const DecisionRequest& request,
                                          const DecisionQuestion& question,
                                          const GenerationRequest* conversation) {
    GenerationRequest out = make_decision_read(request, question, {}, conversation);
    // A conversation's own thinking switch would conflict with this one.
    if (!out.chat_template_kwargs_json.empty()) {
        Json kwargs = Json::parse(out.chat_template_kwargs_json);
        if (kwargs.is_object() && kwargs.erase("enable_thinking") != 0) {
            out.chat_template_kwargs_json = kwargs.dump();
        }
    }
    const auto budget     = question.reasoning_budget.value_or(request.reasoning_budget);
    out.enable_thinking   = true;
    out.thinking_budget   = budget;
    out.max_tokens        = static_cast<int>(budget + kDecisionReasoningSlack);
    out.top_logprobs      = 0;
    out.readout_tokens.clear();
    // The model writes its reasoning, and on Inkling 2 the answer block's header, itself.
    out.raw_output           = false;
    out.open_answer          = false;
    out.speculative_drafting = true;
    return out;
}

GenerationRequest make_decision_reasoned_read(const GenerationRequest& reasoning,
                                              std::vector<ninfer::TokenId> label_tokens) {
    // The prompt renders from the messages and thinking alone, so it is the reasoning request's.
    GenerationRequest out = reasoning;
    out.thinking_budget.reset();
    out.max_tokens           = 1;
    out.readout_tokens       = std::move(label_tokens);
    out.raw_output           = true;
    out.speculative_drafting = false;
    return out;
}

std::optional<std::size_t> decision_reasoning_end(std::span<const ninfer::TokenId> generated,
                                                  std::span<const ninfer::TokenLogprob> content) {
    const auto blank = [](const std::string& bytes) {
        return std::all_of(bytes.begin(), bytes.end(), [](char c) {
            return c == ' ' || c == '\n' || c == '\t' || c == '\r';
        });
    };
    std::size_t lead = 0;
    while (lead < content.size() && blank(content[lead].bytes)) { ++lead; }
    if (lead == content.size() || content.size() > generated.size()) { return std::nullopt; }
    // The content ends the generated tokens, but for stop and closing tokens after it.
    for (std::size_t start = generated.size() - content.size() + 1; start-- > 0;) {
        bool same = true;
        for (std::size_t k = 0; k < content.size() && same; ++k) {
            same = generated[start + k] == content[k].id;
        }
        if (same) { return start + lead; }
    }
    return std::nullopt;
}

std::vector<DecisionReadNode>
decision_read_nodes(const DecisionLabels& labels,
                    const std::function<ninfer::TokenId(const std::string&)>& token) {
    std::vector<DecisionReadNode> nodes;
    if (labels.width == 1) {
        DecisionReadNode root;
        for (const std::string& text : labels.texts) {
            root.readout.push_back(token(text));
            root.next.push_back(text);
        }
        nodes.push_back(std::move(root));
        return nodes;
    }
    // Breadth first: a node's prefix, then the characters its labels continue it with.
    std::vector<std::string> level{std::string()};
    for (std::size_t depth = 0; depth < labels.width; ++depth) {
        std::vector<std::string> deeper;
        for (const std::string& prefix : level) {
            DecisionReadNode node;
            node.prefix = prefix;
            for (const char character : prefix) {
                node.continuation.push_back(token(std::string(1, character)));
            }
            for (const std::string& text : labels.texts) {
                if (!text.starts_with(prefix)) { continue; }
                const std::string piece(1, text[depth]);
                if (std::find(node.next.begin(), node.next.end(), piece) != node.next.end()) {
                    continue;
                }
                node.next.push_back(piece);
                node.readout.push_back(token(piece));
                deeper.push_back(prefix + piece);
            }
            nodes.push_back(std::move(node));
        }
        level = std::move(deeper);
    }
    return nodes;
}

DecisionAnswer read_decision(std::span<const ninfer::TokenLogprob* const> records,
                             std::span<const DecisionReadNode> nodes,
                             const DecisionLabels& labels) {
    if (records.size() != nodes.size() || nodes.empty()) {
        throw std::logic_error("decision records do not match the read nodes");
    }
    if (nodes.size() == 1) {
        return read_decision(*records.front(), labels, nodes.front().readout);
    }
    // Each node's characters, read exactly or from its top alternatives.
    bool exact = true;
    std::vector<std::vector<double>> node_logprobs(nodes.size());
    for (std::size_t n = 0; n < nodes.size(); ++n) {
        const ninfer::TokenLogprob& record = *records[n];
        if (record.top_ids[0] < 0) {
            throw std::runtime_error("the decision read produced no answer token");
        }
        const DecisionReadNode& node = nodes[n];
        std::vector<double>& values  = node_logprobs[n];
        values.assign(node.readout.size(), -std::numeric_limits<double>::infinity());
        if (record.readout.size() == node.readout.size()) {
            for (std::size_t k = 0; k < values.size(); ++k) { values[k] = record.readout[k]; }
            continue;
        }
        exact        = false;
        double least = -std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < ninfer::kMaximumTokenLogprobs && record.top_ids[j] >= 0; ++j) {
            least = record.top_values[j];
            for (std::size_t k = 0; k < values.size(); ++k) {
                if (record.top_ids[j] == node.readout[k]) { values[k] = least; }
            }
        }
        for (double& value : values) {
            if (!std::isfinite(value)) { value = least; }
        }
    }
    const auto logprob_of = [&](const std::string& prefix, const std::string& piece) {
        for (std::size_t n = 0; n < nodes.size(); ++n) {
            if (nodes[n].prefix != prefix) { continue; }
            for (std::size_t k = 0; k < nodes[n].next.size(); ++k) {
                if (nodes[n].next[k] == piece) { return node_logprobs[n][k]; }
            }
        }
        throw std::logic_error("a label leaves the read nodes");
    };
    const std::size_t options = 1 + *std::max_element(labels.option.begin(), labels.option.end());
    DecisionAnswer answer;
    answer.exact = exact;
    answer.probabilities.assign(options, 0.0);
    for (std::size_t k = 0; k < labels.texts.size(); ++k) {
        const std::string& text = labels.texts[k];
        double logprob          = 0.0;
        for (std::size_t depth = 0; depth < text.size(); ++depth) {
            logprob += logprob_of(text.substr(0, depth), text.substr(depth, 1));
        }
        const double probability = finite_probability(std::exp(logprob));
        answer.probabilities[labels.option[k]] += probability;
        answer.label_mass += probability;
    }
    if (answer.label_mass > 0.0) {
        for (double& probability : answer.probabilities) { probability /= answer.label_mass; }
    } else {
        for (double& probability : answer.probabilities) {
            probability = 1.0 / static_cast<double>(options);
        }
    }
    const DecisionReadNode& root = nodes.front();
    answer.argmax_is_label       = std::find(root.readout.begin(), root.readout.end(),
                                             records.front()->top_ids[0]) != root.readout.end();
    answer.margin = probability_margin(answer.probabilities);
    return answer;
}

DecisionAnswer read_decision(const ninfer::TokenLogprob& first, const DecisionLabels& labels,
                             std::span<const ninfer::TokenId> label_tokens) {
    if (first.top_ids[0] < 0) {
        throw std::runtime_error("the decision read produced no answer token");
    }
    if (label_tokens.size() != labels.option.size() || labels.option.empty()) {
        throw std::logic_error("decision label tokens do not match the labels");
    }
    const std::size_t count           = label_tokens.size();
    const std::size_t options = 1 + *std::max_element(labels.option.begin(), labels.option.end());
    DecisionAnswer answer;
    answer.exact = first.readout.size() == count;
    std::vector<double> logprobs(count, -std::numeric_limits<double>::infinity());
    if (answer.exact) {
        for (std::size_t k = 0; k < count; ++k) { logprobs[k] = first.readout[k]; }
    } else {
        // The top alternatives only: a label outside them counts as likely as the least likely of
        // them, its upper bound.
        double least = -std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < ninfer::kMaximumTokenLogprobs && first.top_ids[j] >= 0; ++j) {
            least = first.top_values[j];
            for (std::size_t k = 0; k < count; ++k) {
                if (first.top_ids[j] == label_tokens[k]) { logprobs[k] = least; }
            }
        }
        for (double& value : logprobs) {
            if (!std::isfinite(value)) { value = least; }
        }
    }
    answer.probabilities.assign(options, 0.0);
    for (std::size_t k = 0; k < count; ++k) {
        const double probability = finite_probability(std::exp(logprobs[k]));
        answer.probabilities[labels.option[k]] += probability;
        answer.label_mass += probability;
    }
    if (answer.label_mass > 0.0) {
        for (double& probability : answer.probabilities) { probability /= answer.label_mass; }
    } else {
        for (double& probability : answer.probabilities) {
            probability = 1.0 / static_cast<double>(options);
        }
    }
    answer.argmax_is_label =
        std::find(label_tokens.begin(), label_tokens.end(), first.top_ids[0]) != label_tokens.end();
    answer.margin = probability_margin(answer.probabilities);
    return answer;
}

GenerationRequest make_runoff_pointwise(const DecisionRequest& request,
                                        const DecisionQuestion& question,
                                        const DecisionOption& option,
                                        std::vector<ninfer::TokenId> label_tokens,
                                        const GenerationRequest* conversation) {
    DecisionQuestion judged;
    judged.id   = question.id;
    judged.type = DecisionType::Noul;
    judged.instructions =
        question.instructions + "\nCandidate answer: " + option.text +
        (option.description && !option.description->empty() ? " - " + *option.description
                                                            : std::string()) +
        "\nIs this candidate the correct answer?";
    judged.options = {{.value = RequestJson("yes"), .text = "yes", .description = std::nullopt},
                      {.value = RequestJson("no"), .text = "no", .description = std::nullopt}};
    DecisionRequest single = request;
    single.layout          = DecisionLayout::StateFirst;
    single.questions       = {judged};
    single.has_letter_digit = false;
    return make_decision_read(single, single.questions.front(), std::move(label_tokens),
                              conversation);
}

std::vector<std::size_t> runoff_order(const DecisionQuestion& question) {
    std::vector<std::size_t> order(question.options.size());
    for (std::size_t k = 0; k < order.size(); ++k) { order[k] = k; }
    std::stable_sort(order.begin(), order.end(), [&question](std::size_t a, std::size_t b) {
        return question.options[a].text < question.options[b].text;
    });
    return order;
}

RunoffCandidates runoff_consider(const DecisionQuestion& question,
                                 std::span<const DecisionAnswer> judged, double alpha,
                                 std::size_t minimum) {
    const std::vector<std::size_t> order = runoff_order(question);
    if (judged.size() != order.size()) {
        throw std::logic_error("runoff needs one pointwise answer per option");
    }
    // f = log P(yes) - log P(no); its softmax over the options.
    std::vector<double> odds(order.size());
    for (std::size_t k = 0; k < order.size(); ++k) {
        const double yes = std::max(judged[k].probabilities[0], 1e-300);
        const double no  = std::max(judged[k].probabilities[1], 1e-300);
        odds[order[k]]   = std::log(yes) - std::log(no);
    }
    const double top = *std::max_element(odds.begin(), odds.end());
    RunoffCandidates out;
    out.pointwise.resize(odds.size());
    double total = 0.0;
    for (std::size_t k = 0; k < odds.size(); ++k) {
        out.pointwise[k] = std::exp(odds[k] - top);
        total += out.pointwise[k];
    }
    for (double& value : out.pointwise) { value /= total; }
    std::vector<std::size_t> ranked = order;
    std::stable_sort(ranked.begin(), ranked.end(), [&out](std::size_t a, std::size_t b) {
        return out.pointwise[a] > out.pointwise[b];
    });
    double mass = 0.0;
    for (std::size_t k = 0; k < ranked.size();) {
        // Options of equal probability enter together.
        const double value = out.pointwise[ranked[k]];
        while (k < ranked.size() && out.pointwise[ranked[k]] == value) {
            mass += value;
            out.ranking.push_back(ranked[k++]);
        }
        if (mass >= alpha && out.ranking.size() >= minimum) { break; }
    }
    return out;
}

DecisionQuestion runoff_listing(const DecisionQuestion& question,
                                const RunoffCandidates& candidates, std::size_t shift) {
    DecisionQuestion listing;
    listing.id           = question.id;
    listing.type         = DecisionType::Choice;
    listing.instructions = question.instructions;
    const std::size_t m  = candidates.ranking.size();
    for (std::size_t k = 0; k < m; ++k) {
        listing.options.push_back(question.options[candidates.ranking[(shift + k) % m]]);
    }
    return listing;
}

DecisionAnswer runoff_choose(const DecisionQuestion& question, const RunoffCandidates& candidates,
                             std::span<const DecisionAnswer> listings) {
    const std::size_t m = candidates.ranking.size();
    if (listings.size() != m) { throw std::logic_error("runoff needs one listing per candidate"); }
    // The mean log-probability of each candidate over the listings, at its position in each.
    std::vector<double> mean(m, 0.0);
    DecisionAnswer answer;
    answer.exact           = true;
    answer.argmax_is_label = true;
    for (std::size_t shift = 0; shift < m; ++shift) {
        const DecisionAnswer& listed = listings[shift];
        for (std::size_t position = 0; position < m; ++position) {
            mean[(shift + position) % m] +=
                std::log(std::max(listed.probabilities[position], 1e-300)) / static_cast<double>(m);
        }
        answer.exact           = answer.exact && listed.exact;
        answer.argmax_is_label = answer.argmax_is_label && listed.argmax_is_label;
        answer.label_mass += listed.label_mass / static_cast<double>(m);
    }
    const double top = *std::max_element(mean.begin(), mean.end());
    double total     = 0.0;
    for (double& value : mean) {
        value = std::exp(value - top);
        total += value;
    }
    double set_mass = 0.0;
    for (const std::size_t option : candidates.ranking) {
        set_mass += candidates.pointwise[option];
    }
    answer.probabilities = candidates.pointwise;
    for (std::size_t k = 0; k < m; ++k) {
        answer.probabilities[candidates.ranking[k]] = set_mass * mean[k] / total;
    }
    (void)question;
    answer.margin = probability_margin(answer.probabilities);
    return answer;
}

std::string make_decision_response(const DecisionRequest& request,
                                   std::span<const DecisionAnswer> answers, std::uint64_t input_tokens,
                                   std::uint64_t output_tokens) {
    if (answers.size() != request.questions.size()) {
        throw std::logic_error("decision answers do not match the questions");
    }
    const bool system_one = request.dialect == DecisionDialect::SystemOne;
    OutJson body;
    body["id"]      = new_openai_decision_id();
    body["object"]  = system_one ? "structured_decision" : "decision";
    body["created"] = unix_time_now();
    body["model"]   = request.model;
    OutJson rendered    = system_one ? OutJson::object() : OutJson::array();
    // By question id for System One; in question order for OpenAI's dialect, like its answers.
    OutJson diagnostics = system_one ? OutJson::object() : OutJson::array();
    // A read's label mass, argmax and readout; after reasoning, also the tokens before the answer
    // and the answer read without reasoning (its probabilities in the question's option order).
    const auto read_detail = [&request](const DecisionAnswer& read) {
        OutJson detail = {{"label_mass", read.label_mass},
                          {"argmax_is_label", read.argmax_is_label},
                          {"readout", read.exact ? "exact" : "top_k"}};
        if (read.shifts_used && request.rotations) {
            detail["shifts_used"] = read.shifts_used;
            detail["prior_method"] = request.rotations->method();
            detail["prior_strength"] = request.rotations->strength();
        }
        if (read.reasoned) {
            detail["reasoning"] = {{"tokens", read.reasoning_tokens},
                                   {"one_pass_probabilities", read.one_pass_probabilities},
                                   {"one_pass_margin", read.one_pass_margin}};
        }
        return detail;
    };
    for (std::size_t q = 0; q < answers.size(); ++q) {
        const DecisionQuestion& question = request.questions[q];
        const DecisionAnswer& answer     = answers[q];
        if (question.type == DecisionType::Box) {
            if (!system_one || question.box_edge != 0 || q + kBoxEdges.size() > answers.size()) {
                throw std::logic_error("incomplete box answer");
            }
            OutJson box = OutJson::object(), edges = OutJson::object(), detail = OutJson::object();
            std::array<double, 4> selected{};
            double confidence = 1.0;
            for (std::size_t edge = 0; edge < kBoxEdges.size(); ++edge) {
                const auto& coordinate = request.questions[q + edge];
                const auto& read       = answers[q + edge];
                const auto& ps         = read.probabilities;
                if (coordinate.type != DecisionType::Box || coordinate.box_edge != edge ||
                    coordinate.id != question.id || ps.size() != coordinate.options.size() ||
                    ps.size() < 2) {
                    throw std::logic_error("box reads do not match their coordinates");
                }
                double total = 0.0;
                for (const double p : ps) {
                    if (!std::isfinite(p) || p < 0 || p > 1) {
                        throw std::logic_error("invalid box probability");
                    }
                    total += p;
                }
                if (std::abs(total - 1.0) > 1e-8) {
                    throw std::logic_error("invalid box distribution");
                }
                const auto mode =
                    static_cast<std::size_t>(std::max_element(ps.begin(), ps.end()) - ps.begin());
                const auto value = [&](std::size_t i) {
                    return coordinate.options[i].value.get<double>();
                };
                double mean = 0.0, cumulative = 0.0, spread = 0.0, uniform = 0.0;
                std::size_t median = ps.size() - 1;
                bool found         = false;
                for (std::size_t i = 0; i < ps.size(); ++i) {
                    mean += ps[i] * value(i);
                    cumulative += ps[i];
                    if (!found && cumulative >= 0.5) {
                        median = i;
                        found  = true;
                    }
                    spread += ps[i] * std::abs(value(i) - value(mode));
                    uniform += std::abs(value(i) - 0.5) / ps.size();
                }
                std::size_t nearest = 0;
                for (std::size_t i = 1; i < ps.size(); ++i) {
                    if (std::abs(value(i) - mean) < std::abs(value(nearest) - mean)) {
                        nearest = i;
                    }
                }
                selected[edge]       = value(question.aggregate == "mean"     ? nearest
                                             : question.aggregate == "median" ? median
                                                                              : mode);
                box[kBoxEdges[edge]] = selected[edge];
                confidence = std::min(confidence, std::clamp(1.0 - spread / uniform, 0.0, 1.0));
                edges[kBoxEdges[edge]]  = {{"probability", ps[mode]},
                                           {"modal", value(mode)},
                                           {"mean", value(nearest)},
                                           {"median", value(median)}};
                detail[kBoxEdges[edge]] = read_detail(read);
            }
            // Sort crossed edges for a valid rectangle, while reporting the model's original edges.
            if (selected[0] > selected[1]) { std::swap(box["top"], box["bottom"]); }
            if (selected[2] > selected[3]) { std::swap(box["left"], box["right"]); }
            for (std::size_t edge = 0; edge < kBoxEdges.size(); ++edge) {
                edges[kBoxEdges[edge]]["moved"] =
                    selected[edge] != box[kBoxEdges[edge]].get<double>();
            }
            rendered[question.id]    = {{"type", "box"},
                                        {"aggregate", question.aggregate},
                                        {"box", std::move(box)},
                                        {"confidence", confidence},
                                        {"edges", std::move(edges)}};
            diagnostics[question.id] = std::move(detail);
            q += kBoxEdges.size() - 1;
            continue;
        }
        if (answer.probabilities.size() != question.options.size() ||
            answer.probabilities.empty()) {
            throw std::logic_error("decision probabilities do not match the options");
        }
        const auto best = decision_winner(question, answer.probabilities,
                                          request.rotations && request.rotations->canonical);
        const double confidence = answer.probabilities[best] * answer.label_mass;
        OutJson entry;
        OutJson diagnostic = read_detail(answer);
        if (system_one) {
            switch (question.type) {
            case DecisionType::Box:
                throw std::logic_error("box answer was not folded");
            case DecisionType::Choice: {
                OutJson probabilities = OutJson::object();
                for (std::size_t k = 0; k < question.options.size(); ++k) {
                    probabilities[question.options[k].text] = answer.probabilities[k];
                }
                entry = {{"type", "choice"},
                         {"choice", question.options[best].text},
                         {"probabilities", std::move(probabilities)},
                         {"confidence", confidence},
                         {"margin", answer.margin}};
                break;
            }
            case DecisionType::Noul:
                entry = {{"type", "noul"},
                         {"noul", answer.probabilities[0]},
                         {"probabilities",
                          {{"yes", answer.probabilities[0]}, {"no", answer.probabilities[1]}}},
                         {"confidence", confidence},
                         {"margin", answer.margin}};
                break;
            case DecisionType::Score: {
                OutJson legend        = OutJson::object();
                OutJson probabilities = OutJson::object();
                double score          = 0.0;
                for (std::size_t k = 0; k < question.options.size(); ++k) {
                    const std::string index = std::to_string(k);
                    legend[index]           = question.options[k].text;
                    probabilities[index]    = answer.probabilities[k];
                    score += answer.probabilities[k] * static_cast<double>(k);
                }
                entry = {{"type", "score"},
                         {"score", score},
                         {"legend", std::move(legend)},
                         {"probabilities", std::move(probabilities)},
                         {"confidence", confidence},
                         {"margin", answer.margin}};
                break;
            }
            }
            rendered[question.id]    = std::move(entry);
            diagnostics[question.id] = std::move(diagnostic);
            continue;
        }
        const OutJson name = question.named ? OutJson(question.id) : OutJson(nullptr);
        switch (question.type) {
        case DecisionType::Box:
            throw std::logic_error("boxes belong to System One");
        case DecisionType::Noul:
            entry = {{"type", "predicate"},
                     {"name", name},
                     {"probability", answer.probabilities[0]},
                     {"confidence", confidence},
                     {"margin", answer.margin}};
            break;
        case DecisionType::Choice: {
            OutJson probabilities = OutJson::array();
            for (std::size_t k = 0; k < question.options.size(); ++k) {
                probabilities.push_back({{"value", question.options[k].value},
                                         {"probability", answer.probabilities[k]}});
            }
            entry = {{"type", "choice"},
                     {"name", name},
                     {"choice", question.options[best].value},
                     {"probabilities", std::move(probabilities)},
                     {"confidence", confidence},
                     {"margin", answer.margin}};
            break;
        }
        case DecisionType::Score: {
            OutJson probabilities = OutJson::array();
            double score          = 0.0;
            for (std::size_t k = 0; k < question.options.size(); ++k) {
                probabilities.push_back({{"value", k},
                                         {"label", question.options[k].text},
                                         {"probability", answer.probabilities[k]}});
                score += answer.probabilities[k] * static_cast<double>(k);
            }
            entry = {{"type", "score"},          {"name", name},
                     {"score", score},           {"probabilities", std::move(probabilities)},
                     {"confidence", confidence}, {"margin", answer.margin}};
            break;
        }
        }
        rendered.push_back(std::move(entry));
        diagnostics.push_back(std::move(diagnostic));
    }
    body["answers"] = std::move(rendered);
    if (system_one) {
        body["usage"] = {{"input_tokens", input_tokens}, {"output_tokens", output_tokens}};
    } else {
        body["usage"] = {{"input_tokens", input_tokens},
                         {"output_tokens", output_tokens},
                         {"total_tokens", input_tokens + output_tokens}};
    }
    body["diagnostics"] = std::move(diagnostics);
    return dump_response(body);
}

} // namespace ninfer::serve
