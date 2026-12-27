#pragma once

// Muse Glimmer's own kernels. Activations are token-major: the FP32 residual h[t][i], BF16
// projection inputs x[t][k] (a [K, T] Tensor), the projections' FP32 rows y[t][n].

#include "models/muse_glimmer/kv_format.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::muse_glimmer::kernels {

// The rows kernels below take a width of whole 512-value steps up to 16384 (a thread holds four
// float4s of a row).

// An NVFP4 matrix as stored: E2M1 codes [rows][k / 2] (the even value in the low nibble), E4M3
// scales of 16 values in the K16M128x4 tiles (ops/linear/nvfp4/nvfp4_layout.h), value =
// e2m1 * e4m3 * inverse_divisor. A fractional Q4 table holds its scale and offset in each
// 132-byte block instead and rounds to BF16 before the embedding norm; a BF16 table (a GGUF's)
// holds its values.
struct TokenRows {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* scales = nullptr;
    int rows = 0, k = 0;
    float inverse_divisor = 1.0f;
    bool fractional = false;
    bool bf16       = false;
};

// Token rows of a stored table: for ids[t] (< table.rows), its decoded row e. With h,
// h[t] = e * rsqrt(mean(e^2) + eps) (the weightless norm of the release's embedding); with raw,
// raw[t] = bf16(e) (the rows a DFlash2 drafter reads).
void embed(const TokenRows& table, const std::int32_t* ids, int tokens, float eps, float* h,
           __nv_bfloat16* raw, cudaStream_t stream);

// y[t] = x[t] * rsqrt(mean(x[t]^2) + eps) * w (w null: no gain), as BF16 rows (out) and FP32 rows
// (f32), each when given.
void rms_norm(const float* x, const float* w, int hidden, int tokens, float eps,
              __nv_bfloat16* out, float* f32, cudaStream_t stream);

// The rows src[i] ([count][hidden] FP32) into h at rows rows[i]: image and video features take
// their placeholders' places after the embedding's norm.
void scatter_rows(const float* src, const std::int32_t* rows, int count, int hidden, float* h,
                  cudaStream_t stream);

// dst[r] = the `values` BF16 values of row ids[r] of src (rows of `values`), r in [0, rows);
// `values` a multiple of 8.
void gather_bf16_rows(const __nv_bfloat16* src, const std::int32_t* ids, __nv_bfloat16* dst,
                      int rows, int values, cudaStream_t stream);

// Sets logits[r, c] = -inf for every row r with valid[r] == 0; logits is contiguous FP32
// [rows, columns] with rows fastest.
void mask_invalid_logit_rows(float* logits, const std::int32_t* valid, int rows, int columns,
                             cudaStream_t stream);

// The attention input of one block after its [Q; K; V; gate] product (FP32 rows of
// 2 Hq D + 2 Hkv D): per head, Q and K normed without a gain, Q times q_scale; with inv_freq both
// rotated by NeoX pairs (i, i + D/2) at angle position * inv_freq[i]; Q to FP32 [T][Hq][D], K and V
// to the F16 cache slots of their positions. Width 128.
struct QkvArgs {
    const float* qkvg = nullptr;
    int tokens = 0, query_heads = 0, kv_heads = 0;
    float eps = 1e-5f, q_scale = 1.0f;
    const std::int32_t* positions = nullptr; // [T]
    const float* inv_freq         = nullptr; // [D/2]; null: no rotation
    float* q_out                  = nullptr; // [T][Hq][D]
    // Cache element (d, slot, head, sequence) at base + sequence * seq_stride + head * head_stride
    // + slot * D + d; slot = position, or position % ring for a ring.
    __half* k_cache = nullptr;
    __half* v_cache = nullptr;
    std::int64_t seq_stride = 0, head_stride = 0;
    const std::int32_t* sequences = nullptr; // [T]; null: every token is `sequence`'s
    int sequence = 0;
    int ring     = 0;
    // [T]; the position whose slot token t's K and V take, when it is not the token's own.
    const std::int32_t* slots = nullptr;
    // Added to the chosen slot (positions[t] or slots[t]); a staged window maps absolute positions
    // into its compact buffer without a device-side per-token slot table.
    int slot_offset = 0;
};
void qkv_post(const QkvArgs& args, cudaStream_t stream);

// The gated attention output, the o-projection's input: out[t][j] = bf16(attn[t][j] *
// sigmoid(qkvg[t][gate + j])) for j < width, the attention rows FP32 [T][width] or BF16 (in place
// when out == attn_bf16).
struct GateArgs {
    const float* attn               = nullptr;
    const __nv_bfloat16* attn_bf16  = nullptr;
    const float* qkvg               = nullptr;
    int qkvg_stride = 0, gate = 0, width = 0, tokens = 0;
    __nv_bfloat16* out = nullptr;
};
void gate(const GateArgs& args, cudaStream_t stream);

// The prompt attention mask, F16 [tokens][slots] (models/flint/kernels.h's convention): 0 where
// the query at position first + t sees slot s, -inf elsewhere; ring 0 a linear cache, else a ring
// of `ring` slots with a window of `window` positions; `starts` and `shared` lay out branches.
void build_mask(__half* mask, int tokens, int slots, int first, int ring, int window,
                cudaStream_t stream, const std::int32_t* starts = nullptr, int shared = 0);

// A decode/verify pass's causal mask over a route-gathered key buffer: row t sees slots
// s < route[0] + t (route[0] is the device-side gathered key count of the first row).
void build_route_mask(__half* mask, int tokens, int slots, const std::int32_t* route,
                      cudaStream_t stream);

void f32_to_bf16(const float* in, __nv_bfloat16* out, std::int64_t n, cudaStream_t stream);

// Copies the K and V rows of positions [begin, end) of one sequence from one ring to another.
struct RingCopyArgs {
    const __half* src_k = nullptr;
    const __half* src_v = nullptr;
    __half* dst_k       = nullptr;
    __half* dst_v       = nullptr;
    std::int64_t src_head_stride = 0, dst_head_stride = 0;
    int src_ring = 0, dst_ring = 0, kv_heads = 0, head_dim = 0, begin = 0, end = 0;
};
void ring_copy(const RingCopyArgs& args, cudaStream_t stream);

// One token per row b of `batch` at positions[b] of sequence sequences[b]: attention over its
// sequence's F16 cache (linear: positions 0..p; ring: the window ending at p) or quantized planes
// (a linear cache only), split over `splits` key ranges and merged, then gated:
// out[b][j] = bf16(o[b][j] * sigmoid(gate[b * gate_stride + j])). Width 128, sixteen query heads
// per KV head.
struct TreeCommit {
    struct Layer {
        __half *keys, *values;
        std::int64_t stride;
        int ring;
    } layers[52];
    int path[16];
    int base, count, heads, blocks;
};

void compact_tree(const TreeCommit& args, cudaStream_t stream);

struct DecodeAttentionArgs {
    // For one verification tree, the ancestor rows (including self) at each depth.
    const std::int32_t* paths = nullptr;
    const int* route = nullptr; // visible count followed by four-token block IDs
    bool route_gathered = false; // true when selected blocks were already gathered into k_cache/v_cache
    const float* q         = nullptr; // [B][Hq][D]
    const __half* k_cache  = nullptr;
    const __half* v_cache  = nullptr;
    KvPlaneView k_plane, v_plane;
    std::int64_t seq_stride = 0, head_stride = 0;
    const std::int32_t* sequences = nullptr; // [B]
    const std::int32_t* positions = nullptr; // [B]
    int batch = 0, query_heads = 0, kv_heads = 0;
    int ring = 0, window = 0;
    int splits  = 1;
    float scale = 1.0f;
    const float* gate = nullptr;
    int gate_stride   = 0;
    float* partial = nullptr;     // workspace: decode_attention_workspace_floats
    bool pair_rows = false;       // share identical INT8 splits across adjacent verification rows
    __nv_bfloat16* out = nullptr; // [B][Hq * D]
};

// Copies the complete prefix through max(positions[0..rows)) from a host-VMM KV region to a
// device-resident staging cache. Used by Muse full-attention layers when --kv-host-vmm is enabled.
struct HostKvStageArgs {
    const __half* k_src = nullptr;
    const __half* v_src = nullptr;
    __half* k_dst = nullptr;
    __half* v_dst = nullptr;
    const std::int32_t* positions = nullptr;
    int rows = 0;
    std::int64_t src_slots = 0, dst_slots = 0;
    int heads = 0, head_dim = 0;
    // Copies cells [from_cell, cells). `cells` is exclusive. positions, when supplied, derives
    // cells as max(positions)+1.
    std::int64_t from_cell = 0, cells = 0;
};
void stage_host_kv(const HostKvStageArgs& args, cudaStream_t stream);

// Copies a Host-VMM layer's quantized planes (codes and scales, K and V) or F16 planes between
// its pinned host memory and device staging slot. A prefix call copies positions [0,
// positions[0]); a tail call copies the positions starting at positions[0]. When `bucket` is
// nonzero a tail call starts at that bucket's boundary below positions[0] and copies through
// positions[0] + rows. The dynamic device-side extent lets one captured decode graph serve every
// context position inside its bucket.
struct HostPlaneStageArgs {
    const std::uint8_t* src[4] = {};
    std::uint8_t* dst[4] = {};
    std::int64_t row_bytes[4] = {};
    int position_bytes[4] = {};
    int planes = 0, heads = 0, rows = 0;
    // When nonzero, a tail call starts at the bucket boundary below positions[0] and copies the
    // whole bucket prefix through positions[0] + rows.
    int bucket = 0;
    bool tail = false;
    const std::int32_t* positions = nullptr;
};
void stage_host_planes(const HostPlaneStageArgs& args, cudaStream_t stream);

[[nodiscard]] std::size_t decode_attention_workspace_floats(int batch, int query_heads,
                                                             int splits);
void decode_attention(const DecodeAttentionArgs& args, cudaStream_t stream);
void mean_k_sum_blocks(const __half* k, float* sums, int first_block, int blocks, int rows,
                       int heads, int stride, cudaStream_t stream);
// Like mean_k_sum_blocks, for a windowed staging buffer whose row 0 is logical block
// `src_block_base`; `rows` stays the absolute token frontier.
void mean_k_sum_blocks_stage(const __half* k, float* sums, int src_block_base, int first_block,
                             int blocks, int rows, int heads, int stride, cudaStream_t stream);
// Like mean_k_sum_blocks, for resident F16 keys at compact slots: block `first_block`'s first row
// is at resident slot `slot0`, successive rows at successive slots.
void mean_k_sum_blocks_slots(const __half* k, float* sums, int slot0, int first_block, int blocks,
                             int rows, int heads, std::int64_t stride, cudaStream_t stream);
const int* mean_k_route(int* ids, const int* pos, int budget, int reserve, cudaStream_t stream);

// Decode-time retrieval query capture. `ring_slots` > 0 writes each row to slot
// positions[row] % ring_slots; 0 writes row r to slot r (a verification staging pass).
void capture_decode_q(const float* q, float* out, const int* positions, int rows, int q_floats,
                      int ring_slots, cudaStream_t stream);
// Copies the first `kept` rows of a verification staging buffer (stride `temp_rows`) into the
// ring at slots (start_position + row) % ring_slots, for each of `layers` query groups.
void commit_decode_q(const float* temp, float* ring, int layers, int kept, int start_position,
                     int ring_slots, int temp_rows, int q_floats, cudaStream_t stream);

struct GatherKvArgs {
    const int* coarse_pages = nullptr;
    const __half* local_k = nullptr;
    const __half* local_v = nullptr;
    int coarse_tokens = 0;
    bool preload = false;
    const int* route = nullptr;
    const int* positions = nullptr;
    const __half* src_k = nullptr;
    const __half* src_v = nullptr;
    __half* dst_k = nullptr;
    __half* dst_v = nullptr;
    std::int64_t src_head_stride = 0;
    std::int64_t dst_head_stride = 0;
    int kv_heads = 0;
    int max_tokens = 0;
};
void gather_kv(const GatherKvArgs& args, cudaStream_t stream);

// Gathers selected 4-token route blocks from host-resident quantized K/V planes, decoding them to
// the F16 resident working set. Every Muse quantized row coding is supported.
struct GatherQuantKvArgs {
    KvPlaneView k_plane, v_plane;
    const int* route = nullptr;
    const int* positions = nullptr;
    __half* dst_k = nullptr;
    __half* dst_v = nullptr;
    std::int64_t dst_head_stride = 0;
    int kv_heads = 0;
    int max_tokens = 0;
};
void gather_quant_kv(const GatherQuantKvArgs& args, cudaStream_t stream);

// Rotates newly decoded F16 K rows at the compact resident slots into the Hadamard basis used by a
// rotated quantized key plane. `slots` holds one compact slot per row.
void rotate_k_rows(__half* k, const int* slots, int rows, int kv_heads,
                   std::int64_t head_stride, cudaStream_t stream);

// Encodes F16 rows into a quantized plane (models/flint/kernels.h's kv_store).
struct KvStoreArgs {
    const __half* src             = nullptr;
    std::int64_t src_head_stride  = 0;
    int src_first                 = 0;
    const std::int32_t* dst_slots = nullptr;
    int dst_first                 = 0;
    const std::int32_t* sequences = nullptr;
    int sequence = 0, rows = 0, heads = 0;
    KvPlaneView dst;
};
void kv_store(const KvStoreArgs& args, cudaStream_t stream);

// Decodes slots [begin, end) of one sequence's quantized plane into F16 rows.
struct KvLoadArgs {
    KvPlaneView src;
    int sequence = 0, begin = 0, end = 0, heads = 0;
    // Destination row for `begin`; -1 keeps the source position as the destination slot.
    int dst_begin = -1;
    __half* dst                  = nullptr;
    std::int64_t dst_head_stride = 0;
};
void kv_load(const KvLoadArgs& args, cudaStream_t stream);

// A sublayer's output y (FP32 [T][H], its projection's rows) into the residual, and the input of
// what follows:
//   y        -= strength * direction * (direction . y)      (with a direction: the ablation)
//   h        += rms_norm(y, post_eps) * post_norm
//   next_out  = bf16(rms_norm(h, next_eps) * next_norm)     (and/or next_f32, FP32)
struct TailDirections {
    const float* vectors          = nullptr; // [count, hidden]
    const std::uint32_t* owners   = nullptr;
    const float* scales           = nullptr; // [sequence, adapters], includes alpha
    const std::int32_t* sequences = nullptr;
    int count = 0, adapters = 0;
};

struct TailArgs {
    TailDirections lora{};
    float* h       = nullptr;
    const float* y = nullptr;
    int hidden = 0, tokens = 0;
    const float* direction = nullptr;
    float strength         = 0.0f;
    const float* post_norm = nullptr;
    float post_eps         = 1e-8f;
    const float* next_norm = nullptr;
    float next_eps         = 1e-5f;
    __nv_bfloat16* next_out = nullptr;
    float* next_f32         = nullptr;
};
void tail(const TailArgs& args, cudaStream_t stream);

// out[t][r] = bf16(silu(x[t][r]) * x[t][width + r]) for rows of [2 * width] FP32 values.
void swiglu(const float* x, int tokens, int width, __nv_bfloat16* out, cudaStream_t stream);

// The capped logits of `columns` head planes (FP32 [columns][stride]):
// out[c][i] = bf16(cap * tanh(plane[c][i] * multiplier / cap)) for i < vocab.
void softcap(const float* plane, int stride, int vocab, int columns, float multiplier, float cap,
             __nv_bfloat16* out, cudaStream_t stream);

} // namespace ninfer::models::muse_glimmer::kernels
