#pragma once

#include "core/arena.h"
#include "core/expert_route_bias.h"
#include "core/paged_kv_view.h"
#include "models/mistral5/kv_rows.h"
#include "models/mistral5/weights.h"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace ninfer::models::mistral5::kernels {

// The functions that depend on the geometry take it as G (Nano or Flash, weights.h).
using B = __nv_bfloat16;
// The convolutions' last three rows of the queries, keys and values, and a layer's recurrent state.
template <class G> inline constexpr int history = 3 * (G::heads * key + 3 * G::heads * (key + value));
template <class G> inline constexpr int state_values = G::heads * key * value;
inline constexpr int cache_width = 256 + 256 + 128;
// The bytes a position takes in a layer's cache (kv_rows.h). A target layer rounds its keys, values
// and index keys to E4M3 over one power of two a 128; its exact rows store them so: the codes of
// the keys (bytes 0-255), the values (256-511) and the index keys (512-639), then each 128's power
// of two as the exponent byte of an FP32 (640-644; 0 when the 128 are zero), padded to 16 bytes.
// The MTP layer, whose keys and values are not rounded, keeps cache_width BF16 values.
inline constexpr int fp8_row = row_layout(KvForm::Exact).bytes, bf16_row = cache_width * 2;
// Calls of this many pairs or more group them by expert, of this many tokens or more run the
// recurrent mixer in spans.
inline constexpr int grouped_pairs = 160, span_tokens = 96;

void vision_norm(B* x, const B* update, Weight norm, B* out, int n, cudaStream_t stream);
void vision_rope(B* q, B* k, int n, int grid_width, cudaStream_t stream);
void vision_activation(B* gate, const B* up, int count, cudaStream_t stream);
void vision_merge(const B* x, B* out, int n, int grid_width, cudaStream_t stream);
template <class G>
void overlay(float* streams, const B* vectors, int n, cudaStream_t stream);
template <class G>
void save_embeddings(const float* streams, B* out, int n, cudaStream_t stream);
template <class G>
void embed(const int* tokens, Weight embedding, float* streams, int n, cudaStream_t stream);
// The most directions a write removes (Directions::count): four for each of eight LoRA adapters.
inline constexpr int write_directions = 32;
// The LoRA directions a write removes from its update (lora.h). Row t belongs to sequence
// rows[t / row_width], whose scale for adapter a is scales[sequence * adapters + a]. Direction e
// (FP32 unit[e * hidden...], factor[e], adapter owner[e]) removes
// scale * factor[e] * (unit_e . u) unit_e from the update u, all of them from the same u.
struct Directions {
    const float* unit         = nullptr;
    const float* factor       = nullptr;
    const std::int32_t* owner = nullptr;
    int count                 = 0; // 1 to write_directions
    const float* scales       = nullptr;
    int adapters              = 0;
    const std::int32_t* rows  = nullptr;
    int row_width             = 1;
    std::uint32_t routed      = 0;
};
// A write of the wide residual: each stream kept by its retention gate plus `update` (and `extra`,
// when given) by its write gate. With `directions`, the update loses its directions in FP32
// before `extra` joins it; a row whose sequence's scales are all zero writes what the plain write
// writes, bit for bit.
struct Write {
    const Connection* connection = nullptr;
    const B* update              = nullptr;
    const B* extra               = nullptr;
    const Directions* directions = nullptr;
};
// A read of the wide residual: the streams mixed by sigmoid(logit), normalized by `norm`, in `out`.
struct Read {
    Weight logit{}, norm{};
    B* out = nullptr;
};
// The write (none without a connection), then up to two reads of the written streams, in one pass
// a token: a layer's last write and the next layer's reads take one kernel.
template <class G>
void connect(float* streams, const Write& write, std::initializer_list<Read> reads, int n,
             cudaStream_t stream);
// The BF16 product of a wide call where cuBLAS multiplies no BF16 matrices (below sm_80): tiles of
// the weights and the inputs, widened in `space` (product_space values), in FP32 SGEMMs. Token t's
// rows start at value t * stride of `y`.
inline constexpr int product_weights = 4 << 20, product_input = 8 << 20, product_output = 4 << 20,
                     product_space = product_weights + product_input + product_output;
void linear_fp32(Weight weights, const B* x, void* y, int stride, int rows, int cols, int n,
                 bool fp32, float* space, cublasHandle_t blas, cudaStream_t stream);
// Whether wide calls on the current device take linear_fp16(): Volta and Turing, whose tensor cores
// multiply FP16 and not BF16.
bool fp16_products();
// BF16 values to FP16 in place, saturating at +-65504, as linear_fp16() converts its weights: a
// matrix decoded once for several wide calls. `values` is even.
void to_half(B* words, std::int64_t values, cudaStream_t stream);
// linear_fp32() on FP16 tensor cores (ops/linear/sm70/sm70_gemm.h): the inputs and a slab of
// weight rows converted to FP16 in `space` (product_space floats), or the weights as to_half() left
// them (`half_weights`), multiplied by cuBLAS with FP32 sums. Values below FP16's normal range keep
// its absolute precision (2^-25); inputs beyond its range add back in FP32 what saturation took.
// Columns are even.
void linear_fp16(Weight weights, bool half_weights, const B* x, void* y, int stride, int rows,
                 int cols, int n, bool fp32, void* space, cudaStream_t stream);
void activate(B* x, int count, cudaStream_t stream);
// The `routes` experts of each token (`selected` as trained, up to most_selected with
// --experts-per-token) by score (Flash: by logit) and bias, weighted by their scores over the
// chosen ones; `held` adds its bias to the score of each expert the device holds
// (expert_route_bias.h) before the ranking. A call's pairs are token-major: pair p is token
// p / routes's.
template <class G>
void route(const float* logits, Weight bias, int* ids, float* weights, int n, int routes,
           cudaStream_t stream, const ExpertRouteBias& held = {});
// The routed experts of n tokens: up and down products, a row a pair, and their weighted sum.
// `workspace` (expert_workspace_bytes) serves the calls that group the pairs (experts.cu).
template <class G>
void moe(const Layer& layer, const void* const* table, const int* ids, const float* weights,
         const B* input, B* intermediate, B* products, B* result, void* workspace, int n,
         int routes, cudaStream_t stream, bool fast = false);
template <class G>
std::size_t expert_workspace_bytes(int n, int routes);
// `table` (null: the layer's own experts on the device) holds `count` experts an alias, which the
// IDs number. A pair whose ID is -1 leaves its product row alone.
// The products of a call of fewer than grouped_pairs pairs.
template <class G>
void narrow_experts(const Layer& layer, const void* const* table, int count, const int* ids,
                    const B* input, B* intermediate, B* products, int n, int routes,
                    cudaStream_t stream);
// The products of a call, narrow or grouped by its pairs. `fast` (--fast-prefill's prompt calls):
// on a card with E4M3 tensor cores, a grouped call's products in E4M3, lossy (experts_e4m3.cu).
template <class G>
void expert_products(const Layer& layer, const void* const* table, int count, const int* ids,
                     const B* input, B* intermediate, B* products, void* workspace, int n,
                     int routes, cudaStream_t stream, bool fast = false);
// The rows of the pairs whose expert lies in [first, last) from another rank's products.
template <class G>
void gather_rows(const B* rows, B* products, const int* ids, int first, int last, int n,
                 int routes, cudaStream_t stream);
// ids[i] = map[ids[i]] for the `count` IDs: a hot placement's numbering of a call's routes.
void map_ids(int* ids, const int* map, int count, cudaStream_t stream);
// The CPU's product rows of the pairs that neither `cached` nor `missing` names, where *cpu says
// that there are any (ExpertDelivery::Call).
template <class G>
void take_rows(const void* rows, B* products, const int* cached, const int* missing, const int* cpu,
               int n, int routes, cudaStream_t stream);
// The weighted and normalized latent sum of each token's products.
template <class G>
void combine(const Layer& layer, const B* products, const float* weights, B* result, int n,
             int routes, cudaStream_t stream);
template <class G>
void grouped_experts(const Layer& layer, const void* const* table, int count, const int* ids,
                     const B* input, B* intermediate, B* products, void* workspace, int n,
                     int routes, cudaStream_t stream, bool fast = false);
// grouped_experts' route for `fast` on a card with E4M3 tensor cores (experts_e4m3.cu): the pairs
// grouped by expert as moe_sort_routes leaves them, `slots` blocks of active experts.
template <class G>
void e4m3_experts(const Layer& layer, const void* const* table, int count, const int* bounds,
                  const int* sorted, const int* active, const int* active_count, int slots,
                  const B* input, B* intermediate, B* products, int n, int routes,
                  cudaStream_t stream);
// grouped_experts' route for `fast` on the other cards of the Ampere tier (experts_i8.cu): int8
// products, the pairs grouped as e4m3_experts takes them.
template <class G>
void i8_experts(const Layer& layer, const void* const* table, int count, const int* bounds,
                const int* sorted, const int* active, const int* active_count, int slots,
                const B* input, B* intermediate, B* products, int n, int routes,
                cudaStream_t stream);

struct Delta {
    B *q, *k, *v, *beta, *decay, *gate, *out;
};

// Where a verification call of n tokens keeps the recurrent state after each token but its last:
// token t's at p + t * stride, laid out as the state and then the convolutions' rows.
struct Trail {
    std::byte* p       = nullptr;
    std::size_t stride = 0;
};

// `workspace` (span_workspace_bytes) serves the calls that run in spans (recurrence.cu).
template <class G>
void delta(const Layer& layer, Delta d, B* conv, float* state, void* workspace, int n, Trail trail,
           cudaStream_t stream);
template <class G>
std::size_t span_workspace_bytes(int n);
template <class G>
void delta_spans(const Layer& layer, Delta d, B* conv, float* state, void* workspace, int n,
                 cudaStream_t stream);

void norm(const B* x, Weight weight, Weight bias, B* out, int dim, int n, cudaStream_t stream);

struct Attention {
    B *q, *k, *v, *idx_q, *idx_k, *idx_weight, *out;
    unsigned* scores;
    int* top;
    KvForm form   = KvForm::Exact; // the cache's rows
    bool round_kv = true; // the layer rounds its keys and values to E4M3 (all but the MTP layer)
};

// The MTP cache for token t uses its embedding and the hidden row of t-1.
template <class G>
void draft_input(const int* ids, Weight embedding, const B* prior, const B* current, Weight norm_e,
                 Weight norm_h, B* paired, int n, cudaStream_t stream);
template <class G>
void draft_cache(Attention a, void* cache, const int* position, int n, cudaStream_t stream);
template <class G>
void residual_norm(const B* residual, const B* a, const B* b, Weight norm, B* sum, B* out, int n,
                   cudaStream_t stream);

// The graph reads a dynamic base. An eager call knows how many positions it can reach.
// `a.scores` holds `rows` token rows of index_stride(limit) at a time, and `parts` the partial
// results of a call of a few tokens (attention_parts).
template <class G>
void attend(Attention a, void* cache, const int* position, int limit, int rows, float* parts, int n,
            cudaStream_t stream);

// A sealed cache's lists (--kv-dtype sk4v4, sk4v2, sk2v2): each token's positions as the blocks of
// four that hold them, index_top a token in increasing order, each with the mask of its rows that
// it reads, and how many; and each token's position. `blocks` may be `a.top`, which it replaces.
struct SealedLists {
    int* blocks;
    unsigned char* masks;
    int* counts;
    int* positions;
};

// attend() over a sealed cache: the layer's rows (`index`, of KvForm::Index) hold its index keys,
// `kv` its keys and values in sealed pages and its sequence's edge store, which the call's rows
// enter (ops::sealed::store_selected); the call's window when it has more than 64 tokens.
// `workspace` holds the partial results of a call of a few tokens.
template <class G>
void attend_sealed(Attention a, void* index, const PagedKVLayerView& kv, const int* position,
                   int limit, int rows, SealedLists lists, WorkspaceArena& workspace, int n,
                   cudaStream_t stream);

// The score row of a context -- its keys' scores and the largest of every 32 -- and the rows a
// workspace for calls of n tokens holds (attention.cu).
inline constexpr int index_keys(int context) { return (context + 63) / 64 * 64; }
inline constexpr int index_stride(int context) { return index_keys(context) / 32 * 33; }

int index_rows(int context, int n);
template <class G>
void select_positions(Attention a, const void* cache, const int* position, int limit, int rows, int n,
                      cudaStream_t stream);
// The attention on tensor cores; false on a card without those instructions, and on Turing for all
// but E4M3 rows in calls of more than piece_tokens tokens. A call of a few tokens divides each
// token's positions, `parts` holding attention_parts values a token.
inline constexpr int attention_pieces = 16;
template <class G>
inline constexpr int attention_parts = attention_pieces * G::query_heads * (256 + 2);
template <class G>
bool attend_tiles(Attention a, const void* cache, const int* position, float* parts, int n,
                  cudaStream_t stream);
// The calls attend_tiles leaves divide the positions of calls of up to piece_tokens tokens into
// attention_pieces; merge_pieces makes the pieces' softmaxes one.
inline constexpr int piece_tokens = 4;
template <class G>
void merge_pieces(Attention a, const float* parts, int n, int pieces, cudaStream_t stream);

// Matrices [rows][cols] (Matrix: BF16 words, 12-bit or MXFP8) over the same BF16 input rows
// [n][cols], for a call of a few tokens (projection.cu); out[n][rows], BF16 or FP32. An encoded
// matrix gives the sums of its BF16 words bit for bit.
struct Projection {
    Matrix weights{};
    void* out = nullptr;
    int rows  = 0;
    bool fp32 = false;
};

inline constexpr int projection_parts = 6, projection_tokens = 8;
void project(const Projection* list, int count, const B* x, int cols, int n, cudaStream_t stream);

// The bytes of `rows` rows of a matrix (an MXFP8 one's codes), and the BF16 words of rows
// [first, first + rows) of an encoded one, for the products of a wide call.
inline constexpr std::int64_t matrix_bytes(const Matrix& m, std::int64_t rows, int cols) {
    return m.coded    ? rows * (cols / 256) * 400
           : m.scales ? rows * cols
                      : rows * cols * std::int64_t(sizeof(B));
}

void decode(const Matrix& matrix, int first, int rows, int cols, B* out, cudaStream_t stream);

// out <- `values` BF16 values (a whole number of 32-value blocks) as ggml Q8_0 blocks of 34 bytes,
// for --fast-prefill's integer products.
void round_q8_0(const B* x, std::int64_t values, void* out, cudaStream_t stream);

} // namespace ninfer::models::mistral5::kernels
