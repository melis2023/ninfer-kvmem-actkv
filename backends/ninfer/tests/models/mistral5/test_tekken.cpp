// Set NINFER_MISTRAL5_TOKENIZER to the four converted text resources.
// The reference IDs come from mistral-common with the Nano Preview Tekken file.
#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/processor.h"
#include "models/qwen3_5/frontend/tokenizer.h"

#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/test_access.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/registry.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace {
namespace fi = ninfer::models::qwen3_5::frontend;

std::string resource(const char* root, const char* file) {
    std::ifstream input(std::filesystem::path(root) / file, std::ios::binary);
    if (!input) { throw std::runtime_error(std::string("Missing resource ") + file); }
    return {std::istreambuf_iterator<char>(input), {}};
}
} // namespace

int main() {
    const char* dir = std::getenv("NINFER_MISTRAL5_TOKENIZER");
    if (!dir) { return 77; }
    try {
        namespace q     = ninfer::models::qwen3_5;
        auto vocab      = resource(dir, "tokenizer.json"),
             config     = resource(dir, "tokenizer_config.json");
        auto generation = resource(dir, "generation_config.json"),
             source     = resource(dir, "chat_template.jinja");
        auto tok        = std::make_shared<const fi::Tokenizer>(
            fi::TokenizerResources{vocab, config, generation});
        auto chat             = fi::CompiledChatTemplate::resolve(source);
        const auto& tokenizer = *tok;
        std::vector<fi::ChatMessage> msgs(4);
        msgs[0].role = ninfer::ChatRole::System;
        msgs[0].parts.push_back(fi::ChatPart::text_part("Be brief."));
        msgs[1].role = ninfer::ChatRole::User;
        msgs[1].parts.push_back(fi::ChatPart::text_part("ご飯 1234567. Привет!"));
        msgs[2].role = ninfer::ChatRole::Assistant;
        msgs[2].parts.push_back(fi::ChatPart::text_part("Ok"));
        msgs[3].role = ninfer::ChatRole::User;
        msgs[3].parts.push_back(fi::ChatPart::text_part("what's next?"));
        using E = ninfer::ReasoningEffort;
        for (auto effort : {E::Low, E::High, E::Max}) {
            fi::ChatRenderOptions opts;
            opts.reasoning_effort     = effort;
            opts.tool_call_syntax     = fi::ToolCallSyntax::Mistral5;
            auto prompt               = chat.render(msgs, opts);
            auto ids                  = fi::encode_rendered_chat(tokenizer, prompt).input_ids;
            int id                    = effort == E::Low ? 2358 : effort == E::High ? 34037 : 5332;
            std::vector<int> expected = {1,     17,    5123,  24966,  1046,  18,   36,   3745,
                                         69242, 1322,  7435,  1719,   1449,  1557, 1418, id,
                                         23665, 37,    3,     27451,  12623, 1175, 1032, 1049,
                                         16557, 28299, 1046,  161244, 1891,  1033, 4,    28343,
                                         2,     3,     30321, 2083,   6259,  1063, 4};
            if (ids != expected || !prompt.model_opens_reasoning) {
                std::cerr << "Tekken mismatch at effort " << id << "\n" << prompt.text << "\n";
                for (auto n : ids) { std::cerr << n << " "; }
                return 1;
            }
        }
        q::FrontendResources r{.tokenizer_json         = vocab,
                               .tokenizer_config_json  = config,
                               .chat_template_jinja    = source,
                               .generation_config_json = generation,
                               .tokenizer              = tok,
                               .public_token_count     = 262144};
        auto frontend = q::make_frontend(r, {.architecture = ninfer::models::Architecture::Mistral5,
                                             .vision_enabled = true,
                                             .max_context    = 2048});
        ninfer::PromptInput input;
        auto png = resource(NINFER_SOURCE_DIR, "examples/cli/media/natural_scene.png");
        ninfer::MessagePart picture;
        picture.kind             = ninfer::MessagePartKind::Media;
        picture.media.kind       = ninfer::MediaKind::Image;
        picture.media.media_type = "image/png";
        picture.media.bytes.assign(png.begin(), png.end());
        input.messages.push_back(
            {.role  = ninfer::ChatRole::User,
             .parts = {std::move(picture),
                       {.kind = ninfer::MessagePartKind::Text, .text = "What?"}}});
        auto prompt = frontend.prepare(std::move(input));
        auto& data  = q::FrontendTestAccess::inspect(prompt);
        // 768 by 512, rounded up to 28 by 19 cells. Only cells are replaced by vectors.
        auto& item = data.vision_items.at(0);
        if (item.grid.width != 56 || item.grid.height != 38 || item.token_spans.size() != 19 ||
            data.media_payloads.at(0)->span().size() != 56 * 38 * 588) {
            throw std::runtime_error("Pixtral grid");
        }
        for (int row = 0; row < 19; ++row) {
            auto [start, n] = item.token_spans[row];
            if (n != 28 || data.token_ids.at(start + n) != (row == 18 ? 13 : 12)) {
                throw std::runtime_error("Pixtral row");
            }
        }
        std::cout << "Tekken v15 prompt IDs match mistral-common\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
