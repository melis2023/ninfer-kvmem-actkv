#pragma once

// The draft pass's LoRA product (tools/convert/solospec.py): an adapted layer's
// output gets `scale * B (A x)` beside its own product. A is [rank, in] and
// B is [out, rank], both BF16; the rank is small (at most 128 in the released
// SoloSpec adapter), so the intermediate is one narrow plane per token.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace ninfer::ops {

// The projection a SoloSpec adapter adapts: the sparse attention's output
// projection, or the Gated DeltaNet's (the linear attention).
enum class LoraModule { AttentionOutput, LinearAttentionOutput };

struct LoraLayer {
    std::uint32_t layer = 0;
    LoraModule module   = LoraModule::AttentionOutput;

    [[nodiscard]] bool operator==(const LoraLayer&) const = default;
};

// One adapted projection's factors: A [rank, in] and B [out, rank] on the
// device, and the scale of their product. The model owns the tensors.
struct LoraMatrices {
    Tensor a, b;
    float scale = 1.0F;
};

// The layers a list of adapter module names adapts ("model.layers.<n>.
// self_attn.o_proj" or "...linear_attn.out_proj"), sorted by layer and module.
// Throws for a name that is not a supported target.
[[nodiscard]] std::vector<LoraLayer> parse_lora_layers(std::span<const std::string> modules);

// One adapted projection of the runtime file: its layer, its module, its
// geometry and the host copies of A [rank, in] and B [out, rank], row-major.
struct LoraFileEntry {
    std::uint32_t layer = 0;
    LoraModule module   = LoraModule::AttentionOutput;
    std::int32_t rank = 0, input_size = 0, output_size = 0;
    float scale = 0.0F;
    std::vector<float> a, b;
};

// Reads the runtime LoRA file tools/convert/solospec.py writes (write_lora_bin):
// "SLSP", a version, a count, then one record a module. Throws
// std::runtime_error for a truncated or foreign file.
[[nodiscard]] std::vector<LoraFileEntry> read_lora_file(const std::filesystem::path& path);

// One LiteTree parameter of the runtime tree file (tools/convert/solospec.py's
// write_tree_bin): its name, its shape and its float32 values.
struct TreeTensor {
    std::string name;
    std::vector<std::int32_t> shape;
    std::vector<float> values;
};

// Reads the LiteTree head's parameters: "SLTR", a version, a count, then one
// record a tensor. Throws std::runtime_error for a truncated or foreign file.
[[nodiscard]] std::vector<TreeTensor> read_tree_file(const std::filesystem::path& path);

// The draft block's input rows: the top-k token ids and their softmax weights of
// each row, blended into one embedding row before the draft pass.
struct CarryRows {
    int width = 0, topk = 0;
    std::vector<std::int32_t> ids; // [width][topk], row-major
    std::vector<float> weights;    // [width][topk], each row summing to one or zero
};

// The carry of the next draft block from the verifier's logits [width][vocab]: row
// 0 is the pending token (id at [0][0], weight one), the rows the verifier
// predicted but did not commit (1 .. width - count - 1) take their top-k, the
// mask token excluded, and every later row is empty. `count` is the accepted run
// plus one. This is the reference rollout's shift of the unverified tail.
[[nodiscard]] CarryRows carry_rows(const float* verifier_logits, int width, int vocab,
                                   int count, int topk, std::int32_t mask_id,
                                   std::int32_t pending_id);

// The draft block's input rows: for each of `carry.width` rows, the weighted sum
// of its top-k embedding rows. table is BF16 [vocab, hidden], ids I32
// [width * topk] (a negative id contributes nothing), weights FP32
// [width * topk], out BF16 [hidden, width]. This is the reference rollout's
// `(embed(ids) * weights).sum(-2)`.
void blend_embedding(const Tensor& table, const Tensor& ids, const Tensor& weights, Tensor& out,
                     int width, int topk, cudaStream_t stream);

// The same weighted sum from top-k rows the caller already gathered through the
// model's embedding table (which may be quantized): gathered is BF16
// [hidden, width, topk] with slice k holding embed(ids_k), weights is FP32
// [topk, width] (row k the weight of slot k of every draft row), and out is BF16
// [hidden, width]. Each product is rounded to BF16 before the FP32 sum, matching
// the reference's BF16 multiply and reduction.
void blend_weighted_embeddings(const Tensor& gathered, const Tensor& weights, Tensor& out,
                               int width, int topk, cudaStream_t stream);

// y += scale * B (A x). x is BF16 [in, tokens], a BF16 [in, rank] (the file's
// row-major [rank, in] factors), b BF16 [rank, out] (row-major [out, rank]),
// y FP32/BF16 [out, tokens] (added to, not overwritten), and z a caller-provided
// FP32 [rank, tokens] scratch. Tensors use ninfer's fastest-first-axis layout, so
// the row-major file factors upload as [in, rank] and [rank, out].
void lora_apply(const Tensor& x, const Tensor& a, const Tensor& b, Tensor& y, Tensor& z,
                float scale, cudaStream_t stream);

// The LiteTree draft block's token ids: ids[0] = root[0] (a device I32 scalar), the rest mask_id;
// ids is contiguous I32 [width].
void solospec_draft_ids(const Tensor& root, std::int32_t mask_id, std::int32_t width, Tensor& ids,
                        cudaStream_t stream);

// The draft block's cache positions and the uniform full-visible query position: positions[j] =
// base_frontier[0] + j and attention_positions[j] = base_frontier[0] + width - 1 for 0 <= j <
// width; base_frontier is a device I32 scalar.
void solospec_draft_positions(const Tensor& base_frontier, std::int32_t width, Tensor& positions,
                              Tensor& attention_positions, cudaStream_t stream);

// The draft block's proposals: for each column c in [1, width) of contiguous BF16 or FP32 logits
// [vocab, width], drafts[c-1] is the lowest id attaining the largest logit with the mask token's
// logit replaced by -1e4 (the reference's `logits[..., mask_id] = -1e4; argmax(-1)`). drafts is
// contiguous I32 [width-1].
void solospec_draft_proposals(const Tensor& logits, Tensor& drafts, std::int32_t mask_id,
                              cudaStream_t stream);

// Fill a draft carry from one pending token: ids [width, topk] I32 become mask_id everywhere with
// row 0, candidate 0 the pending token; weights [width, topk] FP32 are zero except candidate 0
// of every row, one.
void solospec_carry_init(const Tensor& pending, Tensor& ids, Tensor& weights, std::int32_t mask_id,
                         cudaStream_t stream);

// Shift the verifier's uncommitted tail into the next draft carry: count is licensed_count[0]
// (accepted + 1); rows 1..width-1-count take the top-`topk` logits of verifier rows
// count..width-2 (the mask token excluded) and their softmax weights, row 0 is next_pending with
// weight one, and every later row is the mask token with candidate 0 weighted one. logits is
// contiguous BF16 or FP32 [vocab, width]; ids and weights are [width, topk] (element (row,
// candidate) at candidate * width + row).
void solospec_carry_update(const Tensor& logits, const Tensor& licensed_count,
                           const Tensor& next_pending, Tensor& ids, Tensor& weights,
                           std::int32_t mask_id, cudaStream_t stream);

} // namespace ninfer::ops
