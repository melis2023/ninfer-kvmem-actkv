#include "models/hy4_flash/executor.h"

#include "core/decode_graph.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_parallel.h"
#include "core/image_blocks.h"
#include "core/pinned_memory.h"
#include "core/qtype.h"
#include "core/weight_view.h"
#include "models/hy4_flash/cpu_experts.h"
#include "models/hy4_flash/kernels.h"
#include "models/expert_bank_formats.h"
#include "models/kv_page_pool.h"
#include "ninfer/ops/batch_rows.h"
#include "ninfer/ops/linear_policy.h"
#include "ninfer/ops/ngram_rows.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/moe_experts/dense_rows.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::hy4_flash {
namespace {

namespace gguf = ops::gguf;

constexpr std::size_t kAlign = 256;
constexpr int kMaxDecodeGraphT = 8;

std::size_t round_up(std::size_t value, std::size_t to) { return (value + to - 1) / to * to; }

const float* fp32_ptr(const Model& model, WeightId id, std::int64_t count) {
    const Tensor tensor = weight_tensor(model.weight(id).view, {std::int32_t(count)});
    if (tensor.dtype != DType::FP32) {
        throw std::invalid_argument(model.weight(id).name + " must be stored as fp32");
    }
    return static_cast<const float*>(tensor.data);
}

struct LinearMatrix {
    bool is_bf16 = false;
    Weight w;
    const __nv_bfloat16* bf16 = nullptr;
    int rows = 0, k = 0;
    std::int64_t row_bytes = 0;
    gguf::GgmlType ggml{};
};

LinearMatrix bind_linear(const Model& model, WeightId id, bool has_use = true) {
    LinearMatrix m;
    const auto& bw = model.weight(id);
    if (has_use) {
        m.w = ops::prepare_linear_weight(model.input(id)).weight;
    } else {
        const auto region = contiguous_weight_region(bw.view);
        const auto& g     = region.parent->geometry;
        m.w.qtype         = g.format;
        m.w.n             = static_cast<std::int32_t>(bw.view.shape[0]);
        m.w.k             = static_cast<std::int32_t>(bw.view.shape[1]);
        m.w.qdata         = region.parent->data;
        if (is_gguf(g.format)) {
            const auto blk = gguf_block_shape(g.format);
            m.w.qdata = region.parent->data + (region.begin / blk.elements) * blk.bytes;
        } else if (g.format == QType::BF16) {
            m.w.qdata = region.parent->data + region.begin * 2;
        }
    }
    m.rows = m.w.n;
    m.k    = m.w.k;
    if (m.w.qtype == QType::BF16) {
        m.is_bf16   = true;
        m.row_bytes = std::int64_t(m.k) * 2;
        m.bf16    = reinterpret_cast<const __nv_bfloat16*>(m.w.qdata);
    } else if (is_gguf(m.w.qtype)) {
        m.ggml      = ops::detail::gguf_type(m.w.qtype);
        const auto b = gguf_block_shape(m.w.qtype);
        m.row_bytes = std::int64_t(m.k / b.elements) * b.bytes;
    } else {
        throw std::invalid_argument(bw.name + ": Hy4-Flash supports GGUF block or BF16 matrices");
    }
    return m;
}

std::vector<float> rope_freq(int dim, float base) {
    std::vector<float> f(std::size_t(dim) / 2);
    for (std::size_t i = 0; i < f.size(); ++i) {
        f[i] = 1.0F / std::pow(base, float(2 * i) / float(dim));
    }
    return f;
}

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("hy4_flash executor: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

struct PreparedIhc {
    const float* fn    = nullptr;
    const float* base  = nullptr;
    const float* scale = nullptr;
};

struct PreparedLayer {
    bool is_swa    = false;
    bool is_dense  = false;
    int heads      = 0;
    int sparse_idx = -1;
    int swa_idx    = -1;
    int engram_idx = -1;
    int moe_idx    = -1;

    PreparedIhc hc_attn, hc_ffn;
    const float* input_norm          = nullptr;
    const float* post_attention_norm = nullptr;
    const float* ffn_norm            = nullptr;
    const float* post_ffw_norm       = nullptr;

    LinearMatrix q_a, q_b, kv_a_mqa, k_b, v_b, gate, output;
    const float* q_a_norm  = nullptr;
    const float* kv_a_norm = nullptr;
    const float* sinks     = nullptr;

    // Sparse indexer
    LinearMatrix idx_q_b, idx_k;
    const float* idx_k_norm     = nullptr;
    const float* idx_proj       = nullptr;
    const float* idx_comp_value = nullptr;
    const float* idx_comp_gate  = nullptr;
    const float* idx_comp_ape   = nullptr;
    const float* idx_comp_norm  = nullptr;

    // Engram
    LinearMatrix eng_kv;
    const float* eng_kv_b        = nullptr;
    const float* eng_gate        = nullptr;
    const float* eng_lookup_norm = nullptr;
    const float* eng_pre_gamma   = nullptr;
    const float* eng_hc_scale    = nullptr;

    // Dense MLP
    LinearMatrix mlp_gate, mlp_up, mlp_down;

    // Latent MoE
    const float* router      = nullptr;
    const float* router_bias = nullptr;
    LinearMatrix routed_down, routed_up;
    LinearMatrix shared_gate, shared_up, shared_down;
    models::ExpertBankFormats exp;
    DeviceBuffer exp_tables; // device-resident single GPU: [4 * E] (gate, up, gate_up, down)
    // Expert-parallel per rank tables and held masks
    std::vector<DeviceBuffer> rank_tables;
    std::vector<DeviceBuffer> rank_held;
};

// A sparse layer's context-sized cache of every sequence: owned whole, or the shared KV page pool's
// granules as far as each sequence's grant reaches.
struct KvPlane {
    DeviceBuffer owned;
    GrowableRegion region;
    void* p = nullptr;

    KvPlane() = default;
    KvPlane(std::size_t bytes, const KvPagePool* pool) {
        if (pool != nullptr) {
            region = GrowableRegion(bytes, pool->region_options());
            p      = region.data();
        } else {
            owned = DeviceBuffer(bytes);
            p     = owned.p;
        }
    }
};

} // namespace

struct Executor::Impl {
    const Model& model;
    DeviceContext& device;
    ExecutorOptions options;
    TextConfig cfg;
    cudaStream_t stream = nullptr;

    LinearMatrix token_embedding, output_head;
    const float* final_norm    = nullptr;
    const float* hc_head_fn    = nullptr;
    const float* hc_head_base  = nullptr;
    const float* hc_head_scale = nullptr;
    std::vector<PreparedLayer> layers;

    DeviceBuffer freq_sparse, freq_swa;

    // Per-layer KV & Indexer caches (across all sequences)
    int swa_ring   = 0;
    int tail_ring  = 0;
    int max_pools  = 0;
    int lat_dim    = 0;
    std::vector<DeviceBuffer> swa_caches;       // [swa_layers] of [S][swa_ring][lat_dim] F16
    std::vector<DeviceBuffer> swa_checkpoints;  // [swa_layers] of [S][swa_ring][lat_dim] F16
    // The shared KV page pool (ExecutorOptions::kv_page_budget_bytes) behind the sparse layers'
    // caches, which give their granules back to it before it goes.
    std::unique_ptr<KvPagePool> pages;
    std::vector<KvPlane> sparse_caches;         // [sparse_layers] of [S][max_ctx][lat_dim] F16
    std::vector<KvPlane> pool_caches;           // [sparse_layers] of [S][max_pools][idx_dim] F16
    std::vector<DeviceBuffer> tail_iv, tail_ig; // [sparse_layers] of [S][tail_ring][idx_dim] F32
    std::vector<DeviceBuffer> cp_tail_iv, cp_tail_ig;

    // Sequence states
    std::vector<std::uint32_t> positions;
    std::vector<std::uint32_t> rewind_floors;
    ImageFloors image_floors;
    std::vector<EngramHasher::History> histories;
    std::vector<std::vector<std::int32_t>> compressed_ledger;
    std::vector<std::uint32_t> verify_widths;
    std::vector<std::uint32_t> verify_seqs;
    std::vector<std::int32_t> verify_tokens;
    std::vector<EngramHasher::History> verify_histories;

    // Engram
    std::unique_ptr<EngramHasher> hasher;
    std::unique_ptr<qwen4_exp::NgramTableReader> engram_reader;
    std::uint32_t engram_row_bytes = 0;
    std::unique_ptr<PinnedHostBuffer> h_engram_raw;
    std::unique_ptr<PinnedHostBuffer> h_engram_valid;
    DeviceBuffer d_engram_raw;
    DeviceBuffer d_engram_valid;
    std::vector<std::uint64_t> h_engram_ids;

    // Host/Disk ExpertDelivery + CPU experts
    std::unique_ptr<CpuExperts> cpu_experts;
    std::unique_ptr<ExpertDelivery> delivery;
    DeviceBuffer d_cpu_input_buf;

    // Workspace buffers (sized for max_T = prefill_chunk)
    int max_t = 0;
    DeviceBuffer d_tokens, d_positions, d_sequences, d_slots;
    DeviceBuffer d_h;           // [max_t][hc][H] F32
    DeviceBuffer d_hc_scratch;  // ihc_mix_scratch
    DeviceBuffer d_pre, d_post; // [max_t][hc] F32
    DeviceBuffer d_norm_bf16;   // [max_t][H] BF16
    DeviceBuffer d_norm_f32;    // [max_t][H] F32
    DeviceBuffer d_guard_bf16;  // [max_t][max_k] BF16 (scratch for f16-sum guarded inputs)
    DeviceBuffer d_guard_scale; // [max_t] F32
    DeviceBuffer d_ones;        // [max_t] F32 filled with 1.0f once for unguarded CPU experts
    DeviceBuffer d_mat_act;     // GGUF vector/matrix activation scratch
    DeviceBuffer d_mat_fixup;   // GGUF MMQ stream-k fixup
    DeviceBuffer d_dequant;     // BF16 dequant scratch (also used for k_b / v_b)
    // Attention buffers
    DeviceBuffer d_q_a;         // [max_t][q_lora] F32
    DeviceBuffer d_q_a_bf16;    // [max_t][q_lora] BF16
    DeviceBuffer d_q_b;         // [max_t][max_nh * qk_dim] F32
    DeviceBuffer d_q_nope_bf16; // [max_t][max_nh * qk_nope] BF16
    DeviceBuffer d_q_pe;        // [max_t][max_nh * qk_rope] F32
    DeviceBuffer d_q_abs;       // [max_t][max_nh * kv_lora] F32
    DeviceBuffer d_q_packed;    // [max_t][max_nh * lat_dim] F16
    DeviceBuffer d_kv_pe;       // [max_t][lat_dim] F32
    DeviceBuffer d_attn_lat;    // [max_t][max_nh * kv_lora] BF16
    DeviceBuffer d_attn_partial;
    DeviceBuffer d_attn_v;      // [max_t][max_nh * v_dim] F32
    DeviceBuffer d_attn_gate;   // [max_t][max_nh * v_dim] F32
    DeviceBuffer d_attn_gated;  // [max_t][max_nh * v_dim] BF16
    DeviceBuffer d_sub_out;     // [max_t][H] F32
    // Indexer buffers
    DeviceBuffer d_idx_q;       // [max_t][idx_heads * idx_dim] F32
    DeviceBuffer d_idx_k;       // [max_t][idx_dim] F32
    DeviceBuffer d_idx_iv;      // [max_t][idx_dim] F32
    DeviceBuffer d_idx_ig;      // [max_t][idx_dim] F32
    DeviceBuffer d_idx_w;       // [max_t][idx_heads] F32
    DeviceBuffer d_idx_scores;  // [max_t][max_pools] F32
    DeviceBuffer d_vis_pos;     // [max_t][top_k] I32
    DeviceBuffer d_vis_count;   // [max_t] I32
    // Engram buffers
    DeviceBuffer d_eng_rows;    // [max_t][n_cols * head_dim] BF16
    DeviceBuffer d_eng_kv;      // [max_t][(hc+1) * H] F32
    // FFN / MoE buffers
    DeviceBuffer d_mlp_gate;    // [max_t][max(intermediate, shared)] F32
    DeviceBuffer d_mlp_up;      // [max_t][max(intermediate, shared)] F32
    DeviceBuffer d_mlp_mid;     // [max_t][max(intermediate, shared)] BF16
    DeviceBuffer d_router_lg;   // [max_t][num_experts] F32
    DeviceBuffer d_exp_ids;     // [max_t][top_k] I32
    DeviceBuffer d_exp_wt;      // [max_t][top_k] F32
    DeviceBuffer d_routed_in;   // [max_t][exp_lat] F32
    DeviceBuffer d_routed_bf16; // [max_t][exp_lat] BF16
    DeviceBuffer d_moe_route;   // moe_sort_routes workspace
    DeviceBuffer d_moe_gu_out;  // [max_t * top_k][2 * moe_inter] F32
    DeviceBuffer d_moe_mid_bf16;// [max_t * top_k][moe_inter] BF16
    DeviceBuffer d_moe_dn_out;  // [max_t * top_k][exp_lat] F32
    DeviceBuffer d_moe_fixed;   // [max_t][exp_lat] U64
    DeviceBuffer d_moe_lat_f32; // [max_t][exp_lat] F32
    DeviceBuffer d_moe_lat_bf16;// [max_t][exp_lat] BF16
    DeviceBuffer d_moe_up_f32;  // [max_t][H] F32
    DeviceBuffer d_shared_f32;  // [max_t][H] F32
    // Expert-parallel scratch on all ranks (rank_ids[0] holds filtered rank-0 ids; rank_fixed_recv
    // lives on rank 0 so non-P2P cards still sum cleanly without peer memory reads)
    std::vector<DeviceBuffer> rank_ids, rank_wt, rank_x, rank_guard;
    std::vector<DeviceBuffer> rank_act, rank_route, rank_gu, rank_mid, rank_dn, rank_fixed;
    std::vector<DeviceBuffer> rank_fixed_recv;
    DeviceBuffer d_ep_parts_ptrs;
    // Output logits
    static constexpr int kLogitTmpChunk = 32;
    DeviceBuffer d_head_in;     // [kMaxLogitRows][H] BF16
    DeviceBuffer d_logits_bf16; // [kMaxLogitRows][vocab] BF16
    DeviceBuffer d_logits_tmp;  // [kLogitTmpChunk][vocab] F32 (only for wide non-BF16 output_head)
    // Pinned host staging for async token/position/sequence copies (3 * max_t * i32)
    std::unique_ptr<PinnedHostBuffer> h_meta;
    // Recorded after a call's copies out of h_meta and the Engram buffers: the next call rewrites
    // them only once those copies have run (a prompt chunk that keeps no logits is not
    // synchronized).
    std::unique_ptr<CudaCompletionEvent> staged;

    // CUDA graphs for single-GPU device-resident decode (keyed by T in 1..8)
    struct GraphEntry {
        DecodeGraphDefinition def;
        DecodeGraphExecutable exec;
    };
    std::map<int, GraphEntry> decode_graphs;

    std::uint64_t kv_bytes_total        = 0;
    std::uint64_t workspace_bytes_total = 0;

    Impl(const Model& m, DeviceContext& dev, ExecutorOptions opts)
        : model(m), device(dev), options(std::move(opts)), cfg(m.config()) {
        device.activate_rank(0);
        stream = device.rank(0).stream;
        if (options.sequences == 0 || options.sequences > ops::kMaximumDecodeRows) {
            throw std::invalid_argument("Hy4-Flash sequences must be in 1..64");
        }
        if (options.max_context == 0 || options.prefill_chunk == 0) {
            throw std::invalid_argument("Hy4-Flash max_context and prefill_chunk must be positive");
        }
        max_t     = static_cast<int>(std::max<std::uint32_t>(options.prefill_chunk,
                                                             options.sequences));
        lat_dim   = static_cast<int>(cfg.kv_latent_dim());
        swa_ring  = static_cast<int>(cfg.sliding_window +
                                     std::max<std::uint32_t>(options.prefill_chunk,
                                                             options.draft_tokens + 16));
        tail_ring = static_cast<int>(std::max<std::uint32_t>(32, cfg.index_kpool * 4));
        max_pools = static_cast<int>((options.max_context + cfg.index_kpool - 1) / cfg.index_kpool);

        // Bind global weights
        token_embedding = bind_linear(model, model.weights().token_embedding, false);
        output_head     = bind_linear(model, model.weights().output_head, true);
        final_norm      = fp32_ptr(model, model.weights().final_norm, cfg.hidden_size);
        hc_head_fn      = fp32_ptr(model, model.weights().hc_head_fn,
                                   std::int64_t(cfg.hc_mult) * cfg.hc_mult * cfg.hidden_size);
        hc_head_base    = fp32_ptr(model, model.weights().hc_head_base, cfg.hc_mult);
        hc_head_scale   = fp32_ptr(model, model.weights().hc_head_scale, 1);

        // RoPE frequency tables
        auto fs = rope_freq(int(cfg.qk_rope_head_dim), cfg.rope_theta);
        auto fw = rope_freq(int(cfg.qk_rope_head_dim), cfg.rope_theta_swa);
        freq_sparse = DeviceBuffer(fs.size() * 4);
        freq_swa    = DeviceBuffer(fw.size() * 4);
        freq_sparse.copy_from_host(fs.data(), fs.size() * 4);
        freq_swa.copy_from_host(fw.data(), fw.size() * 4);

        // Bind per-layer weights
        layers.resize(cfg.num_hidden_layers);
        int swa_count = 0, sparse_count = 0, moe_count = 0;
        const bool offload = model.expert_residency() != ExpertResidency::Device;
        for (std::uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            const auto& lw = model.weights().layers[i];
            auto& pl       = layers[i];
            pl.is_swa      = cfg.is_swa(i);
            pl.is_dense    = cfg.is_dense(i);
            pl.heads       = int(cfg.heads(i));
            pl.swa_idx     = pl.is_swa ? swa_count++ : -1;
            pl.sparse_idx  = !pl.is_swa ? sparse_count++ : -1;
            pl.engram_idx  = cfg.engram.index(i);
            pl.moe_idx     = pl.is_dense ? -1 : moe_count++;

            const std::int64_t hc_k = std::int64_t(cfg.hc_mult) * cfg.hidden_size;
            pl.hc_attn = {fp32_ptr(model, lw.hc_attn.fn, 2 * cfg.hc_mult * hc_k),
                          fp32_ptr(model, lw.hc_attn.base, 2 * cfg.hc_mult),
                          fp32_ptr(model, lw.hc_attn.scale, 2)};
            pl.hc_ffn  = {fp32_ptr(model, lw.hc_ffn.fn, 2 * cfg.hc_mult * hc_k),
                          fp32_ptr(model, lw.hc_ffn.base, 2 * cfg.hc_mult),
                          fp32_ptr(model, lw.hc_ffn.scale, 2)};
            pl.input_norm          = fp32_ptr(model, lw.input_norm, cfg.hidden_size);
            pl.post_attention_norm = fp32_ptr(model, lw.post_attention_norm, cfg.hidden_size);
            pl.ffn_norm            = fp32_ptr(model, lw.ffn_norm, cfg.hidden_size);
            pl.post_ffw_norm       = fp32_ptr(model, lw.post_ffw_norm, cfg.hidden_size);

            pl.q_a       = bind_linear(model, lw.attention.q_a);
            pl.q_a_norm  = fp32_ptr(model, lw.attention.q_a_norm, cfg.q_lora_rank);
            pl.q_b       = bind_linear(model, lw.attention.q_b);
            pl.kv_a_mqa  = bind_linear(model, lw.attention.kv_a_mqa);
            pl.kv_a_norm = fp32_ptr(model, lw.attention.kv_a_norm, cfg.kv_lora_rank);
            pl.k_b       = bind_linear(model, lw.attention.k_b, false);
            pl.v_b       = bind_linear(model, lw.attention.v_b, false);
            pl.gate      = bind_linear(model, lw.attention.gate);
            pl.output    = bind_linear(model, lw.attention.output);
            pl.sinks     = fp32_ptr(model, lw.attention.sinks, pl.heads);

            if (lw.indexer) {
                pl.idx_q_b        = bind_linear(model, lw.indexer->q_b);
                pl.idx_k          = bind_linear(model, lw.indexer->k);
                pl.idx_k_norm     = fp32_ptr(model, lw.indexer->k_norm, cfg.index_dim);
                pl.idx_proj       = fp32_ptr(model, lw.indexer->proj,
                                             std::int64_t(cfg.index_heads) * cfg.hidden_size);
                pl.idx_comp_value = fp32_ptr(model, lw.indexer->comp_value,
                                             std::int64_t(cfg.index_dim) * cfg.index_dim);
                pl.idx_comp_gate  = fp32_ptr(model, lw.indexer->comp_gate,
                                             std::int64_t(cfg.index_dim) * cfg.index_dim);
                pl.idx_comp_ape   = fp32_ptr(model, lw.indexer->comp_ape,
                                             std::int64_t(cfg.index_kpool) * cfg.index_dim);
                pl.idx_comp_norm  = fp32_ptr(model, lw.indexer->comp_norm, cfg.index_dim);
            }
            if (lw.engram) {
                pl.eng_kv          = bind_linear(model, lw.engram->kv);
                pl.eng_kv_b        = fp32_ptr(model, lw.engram->kv_b,
                                              std::int64_t(cfg.hc_mult + 1) * cfg.hidden_size);
                pl.eng_gate        = fp32_ptr(model, lw.engram->gate,
                                              std::int64_t(cfg.hc_mult) * cfg.hidden_size);
                pl.eng_lookup_norm = fp32_ptr(model, lw.engram->lookup_norm,
                                              std::int64_t(cfg.engram.columns()) * cfg.engram.head_dim);
                pl.eng_pre_gamma   = fp32_ptr(model, lw.engram->pre_gamma, cfg.hidden_size);
                pl.eng_hc_scale    = fp32_ptr(model, lw.engram->hc_scale,
                                              std::int64_t(cfg.hc_mult) * cfg.hidden_size);
            }
            if (pl.is_dense) {
                pl.mlp_gate = bind_linear(model, *lw.mlp_gate);
                pl.mlp_up   = bind_linear(model, *lw.mlp_up);
                pl.mlp_down = bind_linear(model, *lw.mlp_down);
            } else {
                const auto& mw  = *lw.moe;
                pl.router       = fp32_ptr(model, mw.router,
                                           std::int64_t(cfg.num_experts) * cfg.hidden_size);
                if (mw.router_bias) {
                    pl.router_bias = fp32_ptr(model, *mw.router_bias, cfg.num_experts);
                }
                pl.routed_down = bind_linear(model, mw.routed_down);
                pl.routed_up   = bind_linear(model, mw.routed_up);
                pl.shared_gate = bind_linear(model, mw.shared_gate);
                pl.shared_up   = bind_linear(model, mw.shared_up);
                pl.shared_down = bind_linear(model, mw.shared_down);
                if (offload) {
                    const auto& bank = model.expert_banks()[std::size_t(pl.moe_idx)];
                    pl.exp.set_banks(bank);
                } else if (model.expert_parallel()) {
                    const std::size_t nr = device.size();
                    pl.rank_tables.resize(nr);
                    pl.rank_held.resize(nr);
                    for (std::size_t r = 0; r < nr; ++r) {
                        device.activate_rank(r);
                        const auto gu   = bind_linear(model, mw.gate_up_shares[r]);
                        const auto dn   = bind_linear(model, mw.down_shares[r]);
                        const auto up   = mw.up_shares.empty()
                                              ? std::nullopt
                                              : std::optional(bind_linear(model, mw.up_shares[r]));
                        pl.exp.set_banks(gu.w, up ? &up->w : nullptr, dn.w);
                        const auto held = model.experts_held(std::size_t(pl.moe_idx), r);
                        std::vector<std::int32_t> mask(cfg.num_experts, 0);
                        for (const std::uint32_t e : held) { mask[e] = 1; }
                        const auto ptrs = models::expert_table(
                            pl.exp, gu.w.qdata, up ? up->w.qdata : nullptr, dn.w.qdata,
                            int(cfg.num_experts), int(cfg.moe_intermediate),
                            int(cfg.expert_latent_size), held);
                        pl.rank_tables[r] = DeviceBuffer(ptrs.size() * sizeof(void*));
                        pl.rank_tables[r].copy_from_host(ptrs.data(), ptrs.size() * sizeof(void*));
                        pl.rank_held[r] = DeviceBuffer(mask.size() * sizeof(std::int32_t));
                        pl.rank_held[r].copy_from_host(mask.data(), mask.size() * sizeof(std::int32_t));
                    }
                    device.activate_rank(0);
                } else {
                    const auto gu = bind_linear(model, *mw.gate_up);
                    const auto dn = bind_linear(model, *mw.down);
                    const auto up =
                        mw.up ? std::optional(bind_linear(model, *mw.up)) : std::nullopt;
                    pl.exp.set_banks(gu.w, up ? &up->w : nullptr, dn.w);
                    std::vector<std::uint32_t> all(cfg.num_experts, 0U);
                    std::iota(all.begin(), all.end(), 0U);
                    const auto ptrs = models::expert_table(
                        pl.exp, gu.w.qdata, up ? up->w.qdata : nullptr, dn.w.qdata,
                        int(cfg.num_experts), int(cfg.moe_intermediate),
                        int(cfg.expert_latent_size), all);
                    pl.exp_tables = DeviceBuffer(ptrs.size() * sizeof(void*));
                    pl.exp_tables.copy_from_host(ptrs.data(), ptrs.size() * sizeof(void*));
                }
            }
        }

        // Allocate KV & Indexer caches
        const std::size_t S = options.sequences;
        swa_caches.resize(std::size_t(swa_count));
        if (options.checkpoints) { swa_checkpoints.resize(std::size_t(swa_count)); }
        for (int i = 0; i < swa_count; ++i) {
            const std::size_t bytes = S * std::size_t(swa_ring) * lat_dim * sizeof(__half);
            swa_caches[i]           = DeviceBuffer(bytes);
            kv_bytes_total += bytes;
            if (options.checkpoints) {
                swa_checkpoints[i] = DeviceBuffer(bytes);
                kv_bytes_total += bytes;
            }
        }
        if (options.kv_page_budget_bytes != 0) {
            pages = std::make_unique<KvPagePool>(options.kv_page_budget_bytes, device.rank(0).device,
                                                 options.sequences, 256);
        }
        sparse_caches.resize(std::size_t(sparse_count));
        pool_caches.resize(std::size_t(sparse_count));
        tail_iv.resize(std::size_t(sparse_count));
        tail_ig.resize(std::size_t(sparse_count));
        if (options.checkpoints) {
            cp_tail_iv.resize(std::size_t(sparse_count));
            cp_tail_ig.resize(std::size_t(sparse_count));
        }
        for (int i = 0; i < sparse_count; ++i) {
            const std::size_t kv_b   = S * std::size_t(options.max_context) * lat_dim * sizeof(__half);
            const std::size_t pool_b = S * std::size_t(max_pools) * cfg.index_dim * sizeof(__half);
            const std::size_t tail_b = S * std::size_t(tail_ring) * cfg.index_dim * sizeof(float);
            sparse_caches[i]         = KvPlane(kv_b, pages.get());
            pool_caches[i]           = KvPlane(pool_b, pages.get());
            tail_iv[i]               = DeviceBuffer(tail_b);
            tail_ig[i]               = DeviceBuffer(tail_b);
            kv_bytes_total += (pages ? 0 : kv_b + pool_b) + 2 * tail_b;
            if (options.checkpoints) {
                cp_tail_iv[i] = DeviceBuffer(tail_b);
                cp_tail_ig[i] = DeviceBuffer(tail_b);
                kv_bytes_total += 2 * tail_b;
            }
        }

        if (pages) {
            // Each sequence's latent row and pool row of every sparse layer.
            const std::size_t row_b  = std::size_t(lat_dim) * sizeof(__half);
            const std::size_t pool_b = std::size_t(cfg.index_dim) * sizeof(__half);
            for (int i = 0; i < sparse_count; ++i) {
                for (std::uint32_t o = 0; o < options.sequences; ++o) {
                    pages->add(o, sparse_caches[i].region,
                               std::size_t(o) * options.max_context * row_b, 1, 0, row_b,
                               options.max_context);
                    pages->add_compressed(o, pool_caches[i].region,
                                          std::size_t(o) * std::size_t(max_pools) * pool_b, pool_b,
                                          cfg.index_kpool, std::size_t(max_pools) * pool_b);
                }
            }
            pages->require_sequence("Hy4-Flash");
            kv_bytes_total += std::uint64_t(pages->pages()) * pages->page_bytes();
        }
        positions.assign(S, 0);
        rewind_floors.assign(S, 0);
        image_floors.assign(S);
        histories.resize(S);
        compressed_ledger.resize(S);

        // Engram reader
        if (cfg.engram.enabled() && options.engram_table) {
            hasher = std::make_unique<EngramHasher>(cfg.engram, model.engram_token_map());
            engram_reader =
                std::make_unique<qwen4_exp::NgramTableReader>(*options.engram_table, options.engram_read);
            engram_row_bytes = options.engram_table->row_bytes;
            const std::size_t max_rows = std::size_t(max_t) * hasher->rows_per_token();
            h_engram_ids.resize(max_rows);
            h_engram_raw   = std::make_unique<PinnedHostBuffer>(max_rows * engram_row_bytes);
            h_engram_valid = std::make_unique<PinnedHostBuffer>(std::size_t(max_t));
            d_engram_raw   = DeviceBuffer(max_rows * engram_row_bytes);
            d_engram_valid = DeviceBuffer(std::size_t(max_t));
        }

        // Workspace allocation
        auto alloc = [&](std::size_t bytes) {
            const std::size_t aligned = round_up(std::max<std::size_t>(bytes, 256), kAlign);
            workspace_bytes_total += aligned;
            return DeviceBuffer(aligned);
        };
        const int H      = int(cfg.hidden_size);
        const int max_nh = int(cfg.max_attention_heads());
        const int qk_dim = int(cfg.qk_head_dim());
        const int v_dim  = int(cfg.v_head_dim);
        const int kv_l   = int(cfg.kv_lora_rank);
        const int qk_r   = int(cfg.qk_rope_head_dim);
        const int qk_n   = int(cfg.qk_nope_head_dim);
        const int max_ff = int(std::max(cfg.intermediate_size, cfg.shared_intermediate()));
        const int max_pairs = max_t * int(cfg.top_k_experts);

        d_tokens      = alloc(std::size_t(max_t) * 4);
        d_positions   = alloc(std::size_t(max_t) * 4);
        d_sequences   = alloc(std::size_t(max_t) * 4);
        d_slots       = alloc(std::size_t(max_t) * 4);
        d_h           = alloc(std::size_t(max_t) * cfg.hc_mult * H * 4);
        d_hc_scratch  = alloc(kernels::ihc_mix_scratch_floats(max_t, int(cfg.hc_mult)) * 4);
        d_pre         = alloc(std::size_t(max_t) * cfg.hc_mult * 4);
        d_post        = alloc(std::size_t(max_t) * cfg.hc_mult * 4);
        d_norm_bf16   = alloc(std::size_t(max_t) * H * 2);
        d_norm_f32    = alloc(std::size_t(max_t) * H * 4);
        d_guard_scale = alloc(std::size_t(max_t) * 4);
        d_ones        = alloc(std::size_t(max_t) * 4);
        {
            std::vector<float> ones(std::size_t(max_t), 1.0F);
            d_ones.copy_from_host(ones.data(), ones.size() * sizeof(float));
        }

        const int max_k = std::max({H, max_nh * v_dim, max_ff, int(cfg.expert_latent_size),
                                    int(cfg.moe_intermediate)});
        d_guard_bf16 = alloc(std::size_t(max_t) * max_k * 2);
        const std::size_t act_b = std::max({
            gguf::matrix_activation_bytes(gguf::matrix_padded_k(max_k), max_t),
            gguf::moe_matrix_activation_bytes(int(std::max(cfg.expert_latent_size, cfg.moe_intermediate)),
                                              max_pairs),
            gguf::vector_activation_bytes(max_k, max_t),
        });
        d_mat_act = alloc(act_b);
        d_mat_fixup = alloc(gguf::matrix_fixup_capacity_bytes());
        const std::size_t max_head_w =
            std::size_t(max_nh) * std::max<std::size_t>(std::size_t(kv_l) * qk_n, std::size_t(v_dim) * kv_l) * 2;
        d_dequant = alloc(std::max<std::size_t>(max_head_w, std::size_t(16) << 20));

        d_q_a          = alloc(std::size_t(max_t) * cfg.q_lora_rank * 4);
        d_q_a_bf16     = alloc(std::size_t(max_t) * cfg.q_lora_rank * 2);
        d_q_b          = alloc(std::size_t(max_t) * max_nh * qk_dim * 4);
        d_q_nope_bf16  = alloc(std::size_t(max_t) * max_nh * qk_n * 2);
        d_q_pe         = alloc(std::size_t(max_t) * max_nh * qk_r * 4);
        d_q_abs        = alloc(std::size_t(max_t) * max_nh * kv_l * 4);
        d_q_packed     = alloc(std::size_t(max_t) * max_nh * lat_dim * 2);
        d_kv_pe        = alloc(std::size_t(max_t) * lat_dim * 4);
        d_attn_lat     = alloc(std::size_t(max_t) * max_nh * kv_l * 2);
        d_attn_partial = alloc(kernels::mla_attention_workspace_floats(8, max_nh, kv_l, 8) * 4);
        d_attn_v       = alloc(std::size_t(max_t) * max_nh * v_dim * 4);
        d_attn_gate    = alloc(std::size_t(max_t) * max_nh * v_dim * 4);
        d_attn_gated   = alloc(std::size_t(max_t) * max_nh * v_dim * 2);
        d_sub_out      = alloc(std::size_t(max_t) * H * 4);

        d_idx_q      = alloc(std::size_t(max_t) * cfg.index_heads * cfg.index_dim * 4);
        d_idx_k      = alloc(std::size_t(max_t) * cfg.index_dim * 4);
        d_idx_iv     = alloc(std::size_t(max_t) * cfg.index_dim * 4);
        d_idx_ig     = alloc(std::size_t(max_t) * cfg.index_dim * 4);
        d_idx_w      = alloc(std::size_t(max_t) * cfg.index_heads * 4);
        d_idx_scores = alloc(std::size_t(max_t) * std::max(max_pools, 1) * 4);
        d_vis_pos    = alloc(std::size_t(max_t) * cfg.index_topk * 4);
        d_vis_count  = alloc(std::size_t(max_t) * 4);

        if (cfg.engram.enabled()) {
            d_eng_rows = alloc(std::size_t(max_t) * cfg.engram.columns() * cfg.engram.head_dim * 2);
            d_eng_kv   = alloc(std::size_t(max_t) *
                             std::max(std::size_t(cfg.hc_mult + 1) * H,
                                        std::size_t(cfg.engram.columns()) * cfg.engram.head_dim) *
                             4);
        }

        d_mlp_gate     = alloc(std::size_t(max_t) * max_ff * 4);
        d_mlp_up       = alloc(std::size_t(max_t) * max_ff * 4);
        d_mlp_mid      = alloc(std::size_t(max_t) * max_ff * 2);
        d_router_lg    = alloc(std::size_t(max_t) * cfg.num_experts * 4);
        d_exp_ids      = alloc(std::size_t(max_pairs) * 4);
        d_exp_wt       = alloc(std::size_t(max_pairs) * 4);
        d_routed_in    = alloc(std::size_t(max_t) * cfg.expert_latent_size * 4);
        d_routed_bf16  = alloc(std::size_t(max_t) * cfg.expert_latent_size * 2);
        d_moe_route    = alloc(gguf::moe_routing_bytes(int(cfg.num_experts), max_pairs));
        d_moe_gu_out   = alloc(std::size_t(max_pairs) * 2 * cfg.moe_intermediate * 4);
        d_moe_mid_bf16 = alloc(std::size_t(max_pairs) * cfg.moe_intermediate * 2);
        d_moe_dn_out   = alloc(std::size_t(max_pairs) * cfg.expert_latent_size * 4);
        d_moe_fixed    = alloc(std::size_t(max_t) * cfg.expert_latent_size * 8);
        d_moe_lat_f32  = alloc(std::size_t(max_t) * cfg.expert_latent_size * 4);
        d_moe_lat_bf16 = alloc(std::size_t(max_t) * cfg.expert_latent_size * 2);
        d_moe_up_f32   = alloc(std::size_t(max_t) * H * 4);
        d_shared_f32   = alloc(std::size_t(max_t) * H * 4);

        d_head_in     = alloc(std::size_t(kMaxLogitRows) * H * 2);
        d_logits_bf16 = alloc(std::size_t(kMaxLogitRows) * cfg.vocab_size * 2);
        if (!output_head.is_bf16) {
            d_logits_tmp = alloc(std::size_t(kLogitTmpChunk) * cfg.vocab_size * 4);
        }
        h_meta = std::make_unique<PinnedHostBuffer>(std::size_t(max_t) * 3 * sizeof(std::int32_t));
        staged = std::make_unique<CudaCompletionEvent>(device);

        // Expert-parallel per-rank scratch (zero dynamic allocations during execution)
        if (model.expert_parallel()) {
            const std::size_t nr = device.size();
            rank_ids.resize(nr);
            rank_wt.resize(nr);
            rank_x.resize(nr);
            rank_guard.resize(nr);
            rank_act.resize(nr);
            rank_route.resize(nr);
            rank_gu.resize(nr);
            rank_mid.resize(nr);
            rank_dn.resize(nr);
            rank_fixed.resize(nr);
            rank_fixed_recv.resize(nr);
            rank_ids[0] = alloc(std::size_t(max_pairs) * 4);
            std::vector<const unsigned long long*> part_ptrs;
            for (std::size_t r = 1; r < nr; ++r) {
                rank_fixed_recv[r] = alloc(std::size_t(max_t) * cfg.expert_latent_size * 8);
                part_ptrs.push_back(static_cast<const unsigned long long*>(rank_fixed_recv[r].p));
                device.activate_rank(r);
                rank_ids[r]   = DeviceBuffer(std::size_t(max_pairs) * 4);
                rank_wt[r]    = DeviceBuffer(std::size_t(max_pairs) * 4);
                rank_x[r]     = DeviceBuffer(std::size_t(max_t) * cfg.expert_latent_size * 2);
                rank_guard[r] = DeviceBuffer(std::size_t(max_t) * 4);
                rank_act[r]   = DeviceBuffer(act_b);
                rank_route[r] = DeviceBuffer(gguf::moe_routing_bytes(int(cfg.num_experts), max_pairs));
                rank_gu[r]    = DeviceBuffer(std::size_t(max_pairs) * 2 * cfg.moe_intermediate * 4);
                rank_mid[r]   = DeviceBuffer(std::size_t(max_pairs) * cfg.moe_intermediate * 2);
                rank_dn[r]    = DeviceBuffer(std::size_t(max_pairs) * cfg.expert_latent_size * 4);
                rank_fixed[r] = DeviceBuffer(std::size_t(max_t) * cfg.expert_latent_size * 8);
            }
            device.activate_rank(0);
            d_ep_parts_ptrs = DeviceBuffer(part_ptrs.size() * sizeof(void*));
            d_ep_parts_ptrs.copy_from_host(part_ptrs.data(), part_ptrs.size() * sizeof(void*));
        }

        // Host / Disk ExpertDelivery + CPU experts
        if (offload) {
            std::vector<ExpertDeliveryLayer> del_layers;
            std::vector<CpuExpertLayer> cpu_layers;
            for (const auto& bank : model.expert_banks()) {
                del_layers.push_back(bank.delivery);
                cpu_layers.push_back({bank.gate_up_type, bank.down_type,
                                      std::int64_t(bank.gate_up_row_bytes),
                                      std::int64_t(bank.down_row_bytes), bank.split, bank.up_type,
                                      std::int64_t(bank.up_row_bytes)});
            }
            bool any_cpu = false;
            for (const auto& cl : cpu_layers) {
                if (CpuExperts::computes(cl, int(cfg.expert_latent_size), int(cfg.moe_intermediate))) {
                    any_cpu = true;
                }
            }
            ExpertDeliveryOptions dopts;
            dopts.pair_capacity = static_cast<std::uint32_t>(max_pairs);
            dopts.top_k         = cfg.top_k_experts;
            dopts.cache_bytes   = options.expert_cache_bytes;
            dopts.disk          = options.expert_disk;
            dopts.map           = options.expert_map;
            if (any_cpu && (!options.expert_dma_share || *options.expert_dma_share < 1.0F)) {
                cpu_experts = std::make_unique<CpuExperts>(
                    std::move(cpu_layers), int(cfg.expert_latent_size), int(cfg.moe_intermediate),
                    int(cfg.top_k_experts), cfg.swiglu_limit);
                dopts.cpu.products      = cpu_experts.get();
                dopts.cpu.input_bytes   = cpu_experts->input_bytes();
                dopts.cpu.product_bytes = cpu_experts->product_bytes();
                dopts.cpu.threads       = options.expert_cpu_threads;
                if (options.expert_dma_share) {
                    dopts.cpu.share   = 1.0 - double(*options.expert_dma_share);
                    dopts.cpu.balance = false;
                } else {
                    dopts.cpu.balance = true;
                }
                d_cpu_input_buf = alloc(cpu_experts->input_bytes());
            }
            dopts.residents = expert_residents(model.storage_stats().device_bytes(0));
            delivery = std::make_unique<ExpertDelivery>(device.rank(0), model.expert_files(),
                                                        std::move(del_layers), dopts);
        }
        // Last, when the host experts have their memory. Disk experts keep the page cache.
        if (engram_reader && model.expert_residency() != ExpertResidency::Disk) {
            (void)engram_reader->warm(qwen4_exp::NgramTableReader::kWarmReserve);
        }
    }

    // Generic linear product: out[T][m.rows] (FP32) = x[T][m.k] (BF16) @ W.T
    void project_f32(const LinearMatrix& m, const __nv_bfloat16* x, int T, float* out) {
        if (m.is_bf16) {
            kernels::gemm_bf16_f32(m.rows, T, m.k, m.bf16, x, out, stream);
            return;
        }
        if (T <= gguf::vector_columns(m.ggml)) {
            const bool guard = gguf::vector_activation_f16_sums(m.ggml);
            const __nv_bfloat16* xin = x;
            if (guard) {
                check_cuda(cudaMemcpyAsync(d_guard_bf16.p, x, std::size_t(T) * m.k * 2,
                                           cudaMemcpyDeviceToDevice, stream),
                           "guard copy");
                kernels::guard_columns(static_cast<__nv_bfloat16*>(d_guard_bf16.p), m.k, T,
                                       static_cast<float*>(d_guard_scale.p), stream);
                xin = static_cast<const __nv_bfloat16*>(d_guard_bf16.p);
            }
            const bool trans = gguf::vector_activation_transposed(m.ggml, T);
            gguf::quantize_vector_activation(xin, m.k, T, nullptr, d_mat_act.p, stream, trans);
            gguf::VectorOutput vo;
            vo.f32           = out;
            vo.column_stride = m.rows;
            gguf::vector_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, m.k, d_mat_act.p, T, vo,
                                 stream);
            if (guard) {
                kernels::unscale_columns(out, m.rows, m.rows, T,
                                         static_cast<const float*>(d_guard_scale.p), stream);
            }
            return;
        }
        const int pk = gguf::matrix_padded_k(m.k);
        if (gguf::has_matrix_kernel(m.ggml) && m.rows % 128 == 0 && pk % 512 == 0 &&
            (pk == m.k || m.k % 32 == 0)) {
            const bool tail  = pk != m.k;
            const bool guard = gguf::matrix_activation_f16_sums(m.ggml);
            const __nv_bfloat16* xin = x;
            if (guard) {
                check_cuda(cudaMemcpyAsync(d_guard_bf16.p, x, std::size_t(T) * m.k * 2,
                                           cudaMemcpyDeviceToDevice, stream),
                           "guard copy");
                kernels::guard_columns(static_cast<__nv_bfloat16*>(d_guard_bf16.p), m.k, T,
                                       static_cast<float*>(d_guard_scale.p), stream);
                xin = static_cast<const __nv_bfloat16*>(d_guard_bf16.p);
            }
            if (tail) {
                gguf::quantize_matrix_activation_padded(m.ggml, xin, m.k, T, nullptr, d_mat_act.p,
                                                        stream);
            } else {
                gguf::quantize_matrix_activation(m.ggml, xin, m.k, T, nullptr, d_mat_act.p, stream);
            }
            gguf::matrix_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, pk, d_mat_act.p, T, out,
                                 m.rows, d_mat_fixup.p, stream, tail);
            if (guard) {
                kernels::unscale_columns(out, m.rows, m.rows, T,
                                         static_cast<const float*>(d_guard_scale.p), stream);
            }
            return;
        }
        gguf::dequantized_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, m.k, x, T, out, m.rows,
                                  d_dequant.p, d_dequant.bytes, stream);
    }

    void project_bf16(const LinearMatrix& m, const __nv_bfloat16* x, int T, __nv_bfloat16* out) {
        if (m.is_bf16) {
            kernels::gemm_bf16_bf16(m.rows, T, m.k, m.bf16, x, out, stream);
            return;
        }
        if (T <= gguf::vector_columns(m.ggml)) {
            const bool trans = gguf::vector_activation_transposed(m.ggml, T);
            gguf::quantize_vector_activation(x, m.k, T, nullptr, d_mat_act.p, stream, trans);
            gguf::VectorOutput vo;
            vo.bf16          = out;
            vo.column_stride = m.rows;
            gguf::vector_product(m.ggml, m.w.qdata, m.row_bytes, m.rows, m.k, d_mat_act.p, T, vo,
                                 stream);
            return;
        }
        // Chunked FP32 -> BF16 via preallocated d_logits_tmp (no dynamic GPU allocations).
        for (int off = 0; off < T; off += kLogitTmpChunk) {
            const int n = std::min(kLogitTmpChunk, T - off);
            project_f32(m, x + std::int64_t(off) * m.k, n, static_cast<float*>(d_logits_tmp.p));
            kernels::f32_to_bf16(static_cast<const float*>(d_logits_tmp.p),
                                 out + std::int64_t(off) * m.rows, std::int64_t(n) * m.rows, stream);
        }
    }

    // Dequantize head matrix [heads * rows_per_head, k] to BF16 (or direct pointer if BF16).
    const __nv_bfloat16* head_weights_bf16(const LinearMatrix& m) {
        if (m.is_bf16) { return m.bf16; }
        gguf::dequantize_rows(m.ggml, m.w.qdata, m.row_bytes, m.k, nullptr, m.rows,
                              static_cast<__nv_bfloat16*>(d_dequant.p), m.k, stream);
        return static_cast<const __nv_bfloat16*>(d_dequant.p);
    }

    // Run routed experts on one GPU (ids [T * top_k], weights [T * top_k], tables [4 * E])
    // accumulating weighted latent outputs into `fixed_sums` [T][exp_lat] (2^-32 fixed-point).
    void run_experts_gpu(const PreparedLayer& pl, const void* const* tables,
                         const std::int32_t* ids, const float* weights, const __nv_bfloat16* x_bf16,
                         const float* x_guard, int T, bool is_wide, DeviceBuffer& route_buf,
                         DeviceBuffer& act_buf, DeviceBuffer& gu_buf, DeviceBuffer& mid_buf,
                         DeviceBuffer& dn_buf, unsigned long long* fixed_sums, cudaStream_t st,
                         const ExpertDelivery::Call* split = nullptr) {
        const int E     = int(cfg.num_experts);
        const int K     = int(cfg.top_k_experts);
        const int lat   = int(cfg.expert_latent_size);
        const int width = int(cfg.moe_intermediate);
        const int pairs = T * K;
        const int max_a = std::min(pairs, E);

        gguf::MoeTable t_dn{tables + 3 * E, pl.exp.down_row_bytes, lat, width,
                            true,           options.nvfp4_a4};

        const bool bf16_dn = pl.exp.down_format == QType::BF16;
        const bool use_mat_dn =
            !bf16_dn && is_wide &&
            gguf::moe_matrix_supported(pl.exp.down_type, lat, width, true, options.nvfp4_a4);

        const auto project = [&](const std::int32_t* active_ids) {
            const auto routing = gguf::moe_sort_routes(active_ids, pairs, E, route_buf.p, st);
            const auto* quantized = static_cast<const void*>(nullptr); // the vector activation
            for (const auto& bank : pl.exp.gate_up_products(width, pairs)) {
                const void* const* experts = tables + std::ptrdiff_t(bank.table) * E;
                float* rows                = static_cast<float*>(gu_buf.p) + bank.offset;
                const gguf::MoeTable table{experts, bank.row_bytes, bank.rows,
                                           lat,     true,           options.nvfp4_a4};
                if (bank.format == QType::BF16) {
                    ops::bf16_expert_rows(experts, bank.rows, lat, routing.bounds, routing.sorted,
                                          routing.active, routing.active_count, max_a, pairs,
                                          x_bf16, K, rows, st);
                } else if (is_wide && gguf::moe_matrix_supported(bank.type, bank.rows, lat, true,
                                                                 options.nvfp4_a4)) {
                    const auto plan = gguf::moe_matrix_activation(bank.type, lat, options.nvfp4_a4);
                    gguf::quantize_moe_matrix_activation(plan, x_bf16, routing, pairs, K, act_buf.p,
                                                         st);
                    gguf::moe_matrix_product(bank.type, table, routing, max_a, pairs, true,
                                             act_buf.p, rows, st);
                    quantized = nullptr;
                } else {
                    // Split banks share the vector activation unless one reads it transposed.
                    const bool transposed = gguf::vector_activation_transposed(bank.type, T);
                    if (quantized == nullptr || transposed) {
                        gguf::quantize_vector_activation(x_bf16, lat, T, nullptr, act_buf.p, st,
                                                         transposed);
                    }
                    quantized = transposed ? nullptr : act_buf.p;
                    gguf::MoeOutput mo;
                    mo.f32          = rows;
                    const int chunk = T <= 1 ? 1 : (T <= 2 ? 2 : (T <= 4 ? 4 : 8));
                    gguf::moe_vector_product(bank.type, table, routing, max_a, K, K, act_buf.p, T,
                                             mo, chunk, st);
                }
            }

            if (use_mat_dn) {
                const auto plan = gguf::moe_matrix_activation(pl.exp.down_type, width, options.nvfp4_a4);
                kernels::clamped_swiglu_matrix(static_cast<const float*>(gu_buf.p), pairs, width,
                                               cfg.swiglu_limit, x_guard, K, plan, routing,
                                               act_buf.p, st, pl.exp.split);
                gguf::moe_matrix_product(pl.exp.down_type, t_dn, routing, max_a, pairs, true, act_buf.p,
                                         static_cast<float*>(dn_buf.p), st);
            } else {
                kernels::clamped_swiglu(
                    static_cast<const float*>(gu_buf.p), pl.exp.gate_up_stride(width), pairs, width,
                    cfg.swiglu_limit, x_guard, K, static_cast<__nv_bfloat16*>(mid_buf.p), width, st,
                    pl.exp.split);
                if (bf16_dn) {
                    ops::bf16_expert_rows(tables + 3 * E, lat, width, routing.bounds, routing.sorted,
                                          routing.active, routing.active_count, max_a, pairs,
                                          static_cast<const __nv_bfloat16*>(mid_buf.p), 1,
                                          static_cast<float*>(dn_buf.p), st);
                    return;
                }
                gguf::quantize_vector_activation(
                    static_cast<const __nv_bfloat16*>(mid_buf.p), width, pairs, nullptr, act_buf.p, st,
                    gguf::vector_activation_transposed(pl.exp.down_type, pairs));
                gguf::MoeOutput mo;
                mo.weighted = fixed_sums;
                mo.weights  = weights;
                const int chunk = T <= 1 ? 1 : (T <= 2 ? 2 : (T <= 4 ? 4 : 8));
                gguf::moe_vector_product(pl.exp.down_type, t_dn, routing, max_a, 1, K, act_buf.p, pairs,
                                         mo, chunk, st);
            }
        };
        if (split) {
            project(split->cached_ids);
            delivery->await(st);
            project(split->missing_ids);
        } else {
            project(ids);
        }
        // Matrix and BF16 products write disjoint rows for the two sets. Weigh all routed pairs once.
        if (use_mat_dn || bf16_dn) {
            gguf::moe_weighted_rows(static_cast<const float*>(dn_buf.p), ids, weights, T, K, lat,
                                    fixed_sums, st);
        }
    }

    // Core forward body (runs on already-uploaded d_tokens, d_positions, d_sequences, d_engram_*)
    void execute_body(int T, int single_seq, bool multi_seq, int logit_rows,
                      const std::int32_t* slots_override, bool is_prefill, int logit_dst_row = 0) {
        const int H       = int(cfg.hidden_size);
        const int S       = int(cfg.hc_mult);
        const int kv_l    = int(cfg.kv_lora_rank);
        const int qk_r    = int(cfg.qk_rope_head_dim);
        const int qk_n    = int(cfg.qk_nope_head_dim);
        const int v_dim   = int(cfg.v_head_dim);
        const int idx_h   = int(cfg.index_heads);
        const int idx_d   = int(cfg.index_dim);
        const int kpool   = int(cfg.index_kpool);
        const int lat     = int(cfg.expert_latent_size);
        const int top_k   = int(cfg.top_k_experts);
        const auto* d_pos = static_cast<const std::int32_t*>(d_positions.p);
        const auto* d_seq = multi_seq ? static_cast<const std::int32_t*>(d_sequences.p) : nullptr;
        auto* h_ptr       = static_cast<float*>(d_h.p);

        // 1. Token embeddings -> stream 0, then replicate across S streams
        ops::detail::table_rows(token_embedding.w, static_cast<const std::int32_t*>(d_tokens.p), T,
                                h_ptr, std::int64_t(S) * H, stream);
        kernels::expand_streams(h_ptr, T, S, H, stream);

        // 2. Layers
        const bool offload = delivery != nullptr;
        for (std::uint32_t il = 0; il < cfg.num_hidden_layers; ++il) {
            const auto& pl = layers[il];

            // 2a. Engram
            if (pl.engram_idx >= 0 && engram_reader != nullptr) {
                const int n_cols = int(cfg.engram.columns());
                const int hd     = int(cfg.engram.head_dim);
                const std::size_t blk_stride =
                    std::size_t(cfg.engram.layers.size()) * n_cols * engram_row_bytes;
                // Extract this block's rows from [T][n_e][n_cols] -> contiguous [T][n_cols]
                // Note: for multi-engram layers, pack layer-major in prepare_engram()!
                const std::uint8_t* raw_layer =
                    static_cast<const std::uint8_t*>(d_engram_raw.p) +
                    std::size_t(pl.engram_idx) * T * n_cols * engram_row_bytes;
                (void)blk_stride;
                // d_eng_kv holds the decoded rows until the projection writes it.
                Tensor decoded(d_eng_kv.p, DType::FP32, {n_cols * hd, T});
                ops::ngram_embed_rows(Tensor(const_cast<std::uint8_t*>(raw_layer), DType::U8,
                                             {int(engram_row_bytes), n_cols * T}),
                                      options.engram_format, n_cols, decoded, stream);
                kernels::engram_norm(static_cast<const float*>(d_eng_kv.p), T, n_cols, hd,
                                     pl.eng_lookup_norm,
                                     static_cast<const std::uint8_t*>(d_engram_valid.p),
                                     static_cast<__nv_bfloat16*>(d_eng_rows.p), stream);
                project_f32(pl.eng_kv, static_cast<const __nv_bfloat16*>(d_eng_rows.p), T,
                            static_cast<float*>(d_eng_kv.p));
                kernels::engram_apply(
                    {h_ptr, static_cast<const float*>(d_eng_kv.p), pl.eng_kv_b, pl.eng_gate,
                     pl.eng_pre_gamma, pl.eng_hc_scale,
                     static_cast<const std::uint8_t*>(d_engram_valid.p), T, S, H},
                    stream);
            }

            // 2b. Attention iHC pre + input_norm
            kernels::ihc_mix_split(
                {h_ptr, pl.hc_attn.fn, static_cast<float*>(d_hc_scratch.p), T, S, H,
                 pl.hc_attn.scale, pl.hc_attn.base, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_magnitude,
                 static_cast<float*>(d_pre.p), static_cast<float*>(d_post.p)},
                stream);
            kernels::ihc_pre_norm(h_ptr, static_cast<const float*>(d_pre.p), pl.input_norm, T, S, H,
                                  cfg.rms_norm_eps, static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                  static_cast<float*>(d_norm_f32.p), stream);

            // 2c. Gated MLA + Sinks (SWA or Sparse)
            const auto* cur_bf16 = static_cast<const __nv_bfloat16*>(d_norm_bf16.p);
            const auto* cur_f32  = static_cast<const float*>(d_norm_f32.p);
            const float* freq    = static_cast<const float*>(pl.is_swa ? freq_swa.p : freq_sparse.p);

            project_f32(pl.q_a, cur_bf16, T, static_cast<float*>(d_q_a.p));
            kernels::rms_rows(static_cast<const float*>(d_q_a.p), cfg.q_lora_rank,
                              int(cfg.q_lora_rank), T, pl.q_a_norm, cfg.rms_norm_eps,
                              static_cast<__nv_bfloat16*>(d_q_a_bf16.p), nullptr, stream);
            project_f32(pl.q_b, static_cast<const __nv_bfloat16*>(d_q_a_bf16.p), T,
                        static_cast<float*>(d_q_b.p));
            kernels::split_rotate_q(static_cast<const float*>(d_q_b.p), T, pl.heads, qk_n, qk_r,
                                    d_pos, freq, static_cast<__nv_bfloat16*>(d_q_nope_bf16.p),
                                    static_cast<float*>(d_q_pe.p), stream);

            // Absorbed q_nope: [T][heads][qk_n] @ k_b[heads][kv_l][qk_n].T -> [T][heads][kv_l]
            const __nv_bfloat16* kb_bf16 = head_weights_bf16(pl.k_b);
            kernels::batched_head_gemm_bf16_f32(
                T, pl.heads, kv_l, qk_n, static_cast<const __nv_bfloat16*>(d_q_nope_bf16.p), qk_n,
                pl.heads * qk_n, kb_bf16, static_cast<float*>(d_q_abs.p), kv_l, pl.heads * kv_l,
                stream);
            kernels::pack_absorbed_q(static_cast<const float*>(d_q_abs.p),
                                     static_cast<const float*>(d_q_pe.p), T, pl.heads, kv_l, qk_r,
                                     static_cast<__half*>(d_q_packed.p), stream);

            // KV latent -> cache
            project_f32(pl.kv_a_mqa, cur_bf16, T, static_cast<float*>(d_kv_pe.p));
            __half* kv_cache = static_cast<__half*>(
                pl.is_swa ? swa_caches[pl.swa_idx].p : sparse_caches[pl.sparse_idx].p);
            const std::int64_t kv_seq_stride =
                std::int64_t(pl.is_swa ? swa_ring : int(options.max_context)) * lat_dim;
            kernels::mla_kv_post(
                {static_cast<const float*>(d_kv_pe.p), T, kv_l, qk_r, pl.kv_a_norm,
                 cfg.rms_norm_eps, d_pos, slots_override, freq, kv_cache, kv_seq_stride, d_seq,
                 single_seq, pl.is_swa ? swa_ring : 0},
                stream);

            // Sparse indexer
            if (!pl.is_swa) {
                const int si = pl.sparse_idx;
                project_f32(pl.idx_q_b, static_cast<const __nv_bfloat16*>(d_q_a_bf16.p), T,
                            static_cast<float*>(d_idx_q.p));
                kernels::rotate_heads_f32(static_cast<float*>(d_idx_q.p), T, idx_h, idx_d, qk_r,
                                          d_pos, freq, stream);
                project_f32(pl.idx_k, cur_bf16, T, static_cast<float*>(d_idx_k.p));
                kernels::rms_rows(static_cast<const float*>(d_idx_k.p), idx_d, idx_d, T,
                                  pl.idx_k_norm, cfg.rms_norm_eps, nullptr,
                                  static_cast<float*>(d_idx_k.p), stream);
                kernels::gemm_f32(idx_d, T, idx_d, pl.idx_comp_value,
                                  static_cast<const float*>(d_idx_k.p),
                                  static_cast<float*>(d_idx_iv.p), stream);
                kernels::gemm_f32(idx_d, T, idx_d, pl.idx_comp_gate,
                                  static_cast<const float*>(d_idx_k.p),
                                  static_cast<float*>(d_idx_ig.p), stream);
                kernels::indexer_pool_update(
                    {static_cast<const float*>(d_idx_iv.p), static_cast<const float*>(d_idx_ig.p),
                     T, idx_d, qk_r, kpool, tail_ring, d_pos, d_seq, single_seq, pl.idx_comp_ape,
                     pl.idx_comp_norm, cfg.rms_norm_eps, freq,
                     static_cast<float*>(tail_iv[si].p), static_cast<float*>(tail_ig[si].p),
                     std::int64_t(tail_ring) * idx_d, static_cast<__half*>(pool_caches[si].p),
                     std::int64_t(max_pools) * idx_d},
                    stream);
                kernels::gemm_f32(idx_h, T, H, pl.idx_proj, cur_f32, static_cast<float*>(d_idx_w.p),
                                  stream);
                const float w_scale = 1.0F / std::sqrt(float(idx_d * idx_h));
                kernels::indexer_scores(
                    {static_cast<const float*>(d_idx_q.p), static_cast<const float*>(d_idx_w.p),
                     w_scale, T, idx_h, idx_d, kpool, max_pools, d_pos, d_seq, single_seq,
                     static_cast<const __half*>(pool_caches[si].p),
                     std::int64_t(max_pools) * idx_d, static_cast<float*>(d_idx_scores.p)},
                    stream);
                kernels::indexer_select_pools(
                    static_cast<const float*>(d_idx_scores.p), max_pools, T, d_pos, kpool,
                    int(cfg.index_topk), cfg.index_select_tail,
                    static_cast<std::int32_t*>(d_vis_pos.p),
                    static_cast<std::int32_t*>(d_vis_count.p), stream);
            }

            // Absorbed MLA attention
            const int splits = (T <= 8) ? 4 : 1;
            kernels::mla_attention(
                {static_cast<const __half*>(d_q_packed.p), T, pl.heads, kv_l, qk_r, d_pos, d_seq,
                 single_seq, kv_cache, kv_seq_stride, pl.is_swa ? swa_ring : 0,
                 pl.is_swa ? int(cfg.sliding_window) : 0,
                 pl.is_swa ? nullptr : static_cast<const std::int32_t*>(d_vis_pos.p),
                 pl.is_swa ? nullptr : static_cast<const std::int32_t*>(d_vis_count.p),
                 int(cfg.index_topk), pl.sinks, 1.0F / std::sqrt(float(cfg.qk_head_dim())), splits,
                 static_cast<float*>(d_attn_partial.p), static_cast<__nv_bfloat16*>(d_attn_lat.p)},
                stream);

            // Project latent value output: [T][heads][kv_l] @ v_b[heads][v_dim][kv_l].T -> [T][heads][v_dim]
            const __nv_bfloat16* vb_bf16 = head_weights_bf16(pl.v_b);
            kernels::batched_head_gemm_bf16_f32(
                T, pl.heads, v_dim, kv_l, static_cast<const __nv_bfloat16*>(d_attn_lat.p), kv_l,
                pl.heads * kv_l, vb_bf16, static_cast<float*>(d_attn_v.p), v_dim, pl.heads * v_dim,
                stream);

            // Output gate + projection + sandwich post_attention_norm + iHC post
            project_f32(pl.gate, cur_bf16, T, static_cast<float*>(d_attn_gate.p));
            kernels::mla_gate_mul(static_cast<const float*>(d_attn_v.p),
                                  static_cast<const float*>(d_attn_gate.p), T, pl.heads * v_dim,
                                  static_cast<__nv_bfloat16*>(d_attn_gated.p), stream);
            project_f32(pl.output, static_cast<const __nv_bfloat16*>(d_attn_gated.p), T,
                        static_cast<float*>(d_sub_out.p));
            kernels::rms_rows(static_cast<const float*>(d_sub_out.p), H, H, T,
                              pl.post_attention_norm, cfg.rms_norm_eps, nullptr,
                              static_cast<float*>(d_sub_out.p), stream);
            kernels::ihc_post(h_ptr, static_cast<const float*>(d_sub_out.p),
                              static_cast<const float*>(d_post.p), T, S, H, stream);

            // 2d. FFN iHC pre + ffn_norm
            kernels::ihc_mix_split(
                {h_ptr, pl.hc_ffn.fn, static_cast<float*>(d_hc_scratch.p), T, S, H, pl.hc_ffn.scale,
                 pl.hc_ffn.base, cfg.rms_norm_eps, cfg.hc_eps, cfg.hc_magnitude,
                 static_cast<float*>(d_pre.p), static_cast<float*>(d_post.p)},
                stream);
            kernels::ihc_pre_norm(h_ptr, static_cast<const float*>(d_pre.p), pl.ffn_norm, T, S, H,
                                  cfg.rms_norm_eps, static_cast<__nv_bfloat16*>(d_norm_bf16.p),
                                  static_cast<float*>(d_norm_f32.p), stream);

            // 2e. Dense MLP (layer 0) or Latent MoE (layers 1..N-1)
            if (pl.is_dense) {
                project_f32(pl.mlp_gate, cur_bf16, T, static_cast<float*>(d_mlp_gate.p));
                project_f32(pl.mlp_up, cur_bf16, T, static_cast<float*>(d_mlp_up.p));
                kernels::swiglu(static_cast<const float*>(d_mlp_gate.p),
                                static_cast<const float*>(d_mlp_up.p), T,
                                int(cfg.intermediate_size),
                                static_cast<__nv_bfloat16*>(d_mlp_mid.p), stream);
                project_f32(pl.mlp_down, static_cast<const __nv_bfloat16*>(d_mlp_mid.p), T,
                            static_cast<float*>(d_sub_out.p));
            } else {
                // Router (FP32) + sigmoid + bias + top-16
                kernels::gemm_f32(int(cfg.num_experts), T, H, pl.router, cur_f32,
                                  static_cast<float*>(d_router_lg.p), stream);
                ExpertRouteBias held_bias{};
                if (offload && options.expert_route_bias != 0.0F &&
                    (!is_prefill || options.expert_route_bias_prompts)) {
                    held_bias = delivery->route_bias(std::size_t(pl.moe_idx),
                                                     options.expert_route_bias);
                }
                kernels::route_sigmoid_bias(
                    static_cast<const float*>(d_router_lg.p), pl.router_bias, T,
                    int(cfg.num_experts), top_k, cfg.routed_scaling_factor,
                    static_cast<std::int32_t*>(d_exp_ids.p), static_cast<float*>(d_exp_wt.p),
                    stream, held_bias);

                // Latent down projection: [T][H] -> [T][exp_lat] BF16 (guarded if needed)
                project_f32(pl.routed_down, cur_bf16, T, static_cast<float*>(d_routed_in.p));
                kernels::f32_to_bf16(static_cast<const float*>(d_routed_in.p),
                                     static_cast<__nv_bfloat16*>(d_routed_bf16.p),
                                     std::int64_t(T) * lat, stream);
                bool need_guard = false;
                for (const auto& bank : pl.exp.gate_up_products(1, 1)) {
                    need_guard = need_guard || (bank.format != QType::BF16 &&
                                                (gguf::vector_activation_f16_sums(bank.type) ||
                                                 gguf::matrix_activation_f16_sums(bank.type)));
                }
                float* exp_guard = nullptr;
                if (need_guard) {
                    kernels::guard_columns(static_cast<__nv_bfloat16*>(d_routed_bf16.p), lat, T,
                                           static_cast<float*>(d_guard_scale.p), stream);
                    exp_guard = static_cast<float*>(d_guard_scale.p);
                }

                // Zero fixed-point sums
                check_cuda(cudaMemsetAsync(d_moe_fixed.p, 0, std::size_t(T) * lat * 8, stream),
                           "zero moe_fixed");
                auto* fixed_sums = static_cast<unsigned long long*>(d_moe_fixed.p);
                const bool wide  = T > 8;

                if (offload) {
                    const int pairs = T * top_k;
                    std::vector<ExpertDelivery::Input> cpu_in;
                    if (cpu_experts != nullptr && !pl.exp.bf16_experts() && !wide && T <= CpuExperts::kMaxTokens &&
                        cpu_experts->supports(std::size_t(pl.moe_idx))) {
                        gguf::quantize_vector_activation(
                            static_cast<const __nv_bfloat16*>(d_routed_bf16.p), lat, T, nullptr,
                            d_cpu_input_buf.p, stream,
                            gguf::vector_activation_transposed(pl.exp.gate_up_type, T));
                        cpu_in.push_back({d_cpu_input_buf.p, cpu_experts->activation_bytes(T)});
                        cpu_in.push_back({d_exp_wt.p, cpu_experts->weight_bytes(T)});
                        cpu_in.push_back({exp_guard ? static_cast<void*>(exp_guard) : d_ones.p,
                                          CpuExperts::scale_bytes(T)});
                    }
                    auto call = delivery->begin(std::size_t(pl.moe_idx),
                                                static_cast<const std::int32_t*>(d_exp_ids.p),
                                                std::uint32_t(pairs), stream, cpu_in);
                    const auto* tables = delivery->tables(std::size_t(pl.moe_idx));
                    run_experts_gpu(pl, tables, static_cast<const std::int32_t*>(d_exp_ids.p),
                                    static_cast<const float*>(d_exp_wt.p),
                                    static_cast<const __nv_bfloat16*>(d_routed_bf16.p), exp_guard,
                                    T, wide, d_moe_route, d_mat_act, d_moe_gu_out, d_moe_mid_bf16,
                                    d_moe_dn_out, fixed_sums, stream, &call);
                    if (call.products != nullptr) {
                        kernels::add_fixed(fixed_sums, call.products, call.cpu,
                                           std::int64_t(T) * lat, stream);
                    }
                } else if (model.expert_parallel()) {
                    const std::size_t nr = device.size();
                    const int pairs      = T * top_k;
                    // Sync rank 0 once so peer ranks read ready d_exp_ids / d_exp_wt / d_routed_bf16
                    check_cuda(cudaStreamSynchronize(stream), "ep sync rank0");
                    const int dev0 = device.rank(0).device;
                    for (std::size_t r = 1; r < nr; ++r) {
                        device.activate_rank(r);
                        const int devr   = device.rank(r).device;
                        cudaStream_t rst = device.rank(r).stream;
                        check_cuda(cudaMemcpyPeerAsync(rank_ids[r].p, devr, d_exp_ids.p, dev0,
                                                       std::size_t(pairs) * 4, rst),
                                   "ep ids");
                        check_cuda(cudaMemcpyPeerAsync(rank_wt[r].p, devr, d_exp_wt.p, dev0,
                                                       std::size_t(pairs) * 4, rst),
                                   "ep wt");
                        check_cuda(cudaMemcpyPeerAsync(rank_x[r].p, devr, d_routed_bf16.p, dev0,
                                                       std::size_t(T) * lat * 2, rst),
                                   "ep x");
                        if (exp_guard != nullptr) {
                            check_cuda(cudaMemcpyPeerAsync(rank_guard[r].p, devr, exp_guard, dev0,
                                                           std::size_t(T) * 4, rst),
                                       "ep guard");
                        }
                        check_cuda(cudaMemsetAsync(rank_fixed[r].p, 0,
                                                   std::size_t(T) * lat * 8, rst),
                                   "ep zero");
                        gguf::moe_keep_experts(
                            static_cast<const std::int32_t*>(rank_ids[r].p), pairs,
                            static_cast<const std::int32_t*>(pl.rank_held[r].p),
                            static_cast<std::int32_t*>(rank_ids[r].p), rst);
                        run_experts_gpu(
                            pl, static_cast<const void* const*>(pl.rank_tables[r].p),
                            static_cast<const std::int32_t*>(rank_ids[r].p),
                            static_cast<const float*>(rank_wt[r].p),
                            static_cast<const __nv_bfloat16*>(rank_x[r].p),
                            exp_guard != nullptr ? static_cast<const float*>(rank_guard[r].p)
                                                 : nullptr,
                            T, wide, rank_route[r], rank_act[r], rank_gu[r], rank_mid[r],
                            rank_dn[r], static_cast<unsigned long long*>(rank_fixed[r].p), rst);
                        check_cuda(cudaMemcpyPeerAsync(rank_fixed_recv[r].p, dev0, rank_fixed[r].p,
                                                       devr, std::size_t(T) * lat * 8, rst),
                                   "ep recv");
                    }
                    // Run rank 0 concurrently with peers using filtered rank_ids[0]
                    device.activate_rank(0);
                    gguf::moe_keep_experts(
                        static_cast<const std::int32_t*>(d_exp_ids.p), pairs,
                        static_cast<const std::int32_t*>(pl.rank_held[0].p),
                        static_cast<std::int32_t*>(rank_ids[0].p), stream);
                    run_experts_gpu(
                        pl, static_cast<const void* const*>(pl.rank_tables[0].p),
                        static_cast<const std::int32_t*>(rank_ids[0].p),
                        static_cast<const float*>(d_exp_wt.p),
                        static_cast<const __nv_bfloat16*>(d_routed_bf16.p), exp_guard, T, wide,
                        d_moe_route, d_mat_act, d_moe_gu_out, d_moe_mid_bf16, d_moe_dn_out,
                        fixed_sums, stream);
                    for (std::size_t r = 1; r < nr; ++r) {
                        check_cuda(cudaStreamSynchronize(device.rank(r).stream), "ep peer sync");
                    }
                    gguf::add_fixed_parts(
                        fixed_sums,
                        static_cast<const unsigned long long* const*>(d_ep_parts_ptrs.p),
                        int(nr - 1), std::int64_t(T) * lat, stream);
                } else {
                    run_experts_gpu(pl, static_cast<const void* const*>(pl.exp_tables.p),
                                    static_cast<const std::int32_t*>(d_exp_ids.p),
                                    static_cast<const float*>(d_exp_wt.p),
                                    static_cast<const __nv_bfloat16*>(d_routed_bf16.p), exp_guard,
                                    T, wide, d_moe_route, d_mat_act, d_moe_gu_out, d_moe_mid_bf16,
                                    d_moe_dn_out, fixed_sums, stream);
                }

                // Convert fixed sums -> FP32 -> BF16 -> routed_up
                kernels::moe_combine_replace(static_cast<float*>(d_moe_lat_f32.p), T, lat, nullptr,
                                             nullptr, top_k, fixed_sums, stream);
                kernels::f32_to_bf16(static_cast<const float*>(d_moe_lat_f32.p),
                                     static_cast<__nv_bfloat16*>(d_moe_lat_bf16.p),
                                     std::int64_t(T) * lat, stream);
                project_f32(pl.routed_up, static_cast<const __nv_bfloat16*>(d_moe_lat_bf16.p), T,
                            static_cast<float*>(d_moe_up_f32.p));

                // Shared expert (unclamped SwiGLU)
                project_f32(pl.shared_gate, cur_bf16, T, static_cast<float*>(d_mlp_gate.p));
                project_f32(pl.shared_up, cur_bf16, T, static_cast<float*>(d_mlp_up.p));
                kernels::swiglu(static_cast<const float*>(d_mlp_gate.p),
                                static_cast<const float*>(d_mlp_up.p), T,
                                int(cfg.shared_intermediate()),
                                static_cast<__nv_bfloat16*>(d_mlp_mid.p), stream);
                project_f32(pl.shared_down, static_cast<const __nv_bfloat16*>(d_mlp_mid.p), T,
                            static_cast<float*>(d_shared_f32.p));

                kernels::add_f32(static_cast<float*>(d_moe_up_f32.p),
                                 static_cast<const float*>(d_shared_f32.p), std::int64_t(T) * H,
                                 stream);
                check_cuda(cudaMemcpyAsync(d_sub_out.p, d_moe_up_f32.p,
                                           std::size_t(T) * H * 4, cudaMemcpyDeviceToDevice,
                                           stream),
                           "copy moe out");
            }

            // Sandwich post_ffw_norm + iHC post
            kernels::rms_rows(static_cast<const float*>(d_sub_out.p), H, H, T, pl.post_ffw_norm,
                              cfg.rms_norm_eps, nullptr, static_cast<float*>(d_sub_out.p), stream);
            kernels::ihc_post(h_ptr, static_cast<const float*>(d_sub_out.p),
                              static_cast<const float*>(d_post.p), T, S, H, stream);
        }

        // 3. Output iHC collapse + final norm + output head for the last `logit_rows` tokens
        if (logit_rows > 0) {
            const int first_row = T - logit_rows;
            const float* h_tail = h_ptr + std::int64_t(first_row) * S * H;
            kernels::ihc_head_norm(h_tail, hc_head_fn, hc_head_scale, hc_head_base, final_norm,
                                   static_cast<float*>(d_hc_scratch.p), logit_rows, S, H,
                                   cfg.rms_norm_eps, cfg.hc_eps,
                                   static_cast<__nv_bfloat16*>(d_head_in.p), nullptr, stream);
            project_bf16(output_head, static_cast<const __nv_bfloat16*>(d_head_in.p), logit_rows,
                         static_cast<__nv_bfloat16*>(d_logits_bf16.p) +
                             std::int64_t(logit_dst_row) * cfg.vocab_size);
        }
    }

    // Prepare Engram rows in layer-major [n_e][T][n_cols] layout on device.
    void prepare_engram(std::span<const std::uint32_t> seqs, std::span<const std::int32_t> toks,
                        bool advance) {
        if (engram_reader == nullptr || hasher == nullptr) { return; }
        const std::size_t T      = toks.size();
        const std::size_t n_e    = cfg.engram.layers.size();
        const std::size_t n_cols = cfg.engram.columns();
        std::vector<std::uint64_t> tmp_ids(n_e * n_cols);
        auto* valid_dst = static_cast<std::uint8_t*>(h_engram_valid->data());
        for (std::size_t t = 0; t < T; ++t) {
            const std::uint32_t s = seqs.size() == 1 ? seqs[0] : seqs[t];
            hasher->rows(histories[s], toks.subspan(t, 1), tmp_ids.data(), valid_dst + t, advance);
            if (advance) { compressed_ledger[s].push_back(hasher->compressed(toks[t])); }
            for (std::size_t e = 0; e < n_e; ++e) {
                std::memcpy(h_engram_ids.data() + (e * T + t) * n_cols, tmp_ids.data() + e * n_cols,
                            n_cols * sizeof(std::uint64_t));
            }
        }
        const std::size_t total_rows = n_e * T * n_cols;
        engram_reader->read_rows(std::span<const std::uint64_t>(h_engram_ids.data(), total_rows),
                                 std::span<std::uint8_t>(static_cast<std::uint8_t*>(h_engram_raw->data()),
                                                         total_rows * engram_row_bytes));
        check_cuda(cudaMemcpyAsync(d_engram_raw.p, h_engram_raw->data(),
                                   total_rows * engram_row_bytes, cudaMemcpyHostToDevice, stream),
                   "engram raw H2D");
        check_cuda(cudaMemcpyAsync(d_engram_valid.p, h_engram_valid->data(), T,
                                   cudaMemcpyHostToDevice, stream),
                   "engram valid H2D");
    }

    // Before a call that writes `sequence`'s positions below `end`: the pool's pages behind them.
    // Outside capture.
    void back(std::uint32_t sequence, std::uint32_t end) {
        if (pages && !pages->reserve(sequence, end, stream)) {
            throw DeviceMemoryExhausted("Hy4-Flash: the KV page pool has no pages left for " +
                                        std::to_string(end) + " positions of sequence " +
                                        std::to_string(sequence) + "; raise --kv-page-budget");
        }
    }

    // The pages of `sequence` past `tokens` (never past its own position) go back to the pool
    // once the stream has finished with them.
    void trim_pages(std::uint32_t sequence, std::uint32_t tokens) {
        if (!pages) { return; }
        check_cuda(cudaStreamSynchronize(stream), "trim_pages");
        pages->trim(sequence, std::max(tokens, positions.at(sequence)));
    }

    void forward_into(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                      std::uint32_t logit_rows, int logit_dst_row) {
        if (tokens.empty()) { return; }
        if (tokens.size() > options.prefill_chunk || logit_rows > Executor::kMaxLogitRows ||
            logit_rows > tokens.size()) {
            throw std::invalid_argument("Hy4-Flash forward: invalid token or logit_rows count");
        }
        device.activate_rank(0);
        const std::uint32_t pos0 = positions.at(sequence);
        if (pos0 + tokens.size() > options.max_context) {
            throw std::invalid_argument("Hy4-Flash forward exceeds max_context");
        }
        back(sequence, pos0 + std::uint32_t(tokens.size()));
        const int T = int(tokens.size());
        staged->synchronize();
        auto* h_tok = static_cast<std::int32_t*>(h_meta->data());
        auto* h_pos = h_tok + max_t;
        std::memcpy(h_tok, tokens.data(), std::size_t(T) * 4);
        for (int i = 0; i < T; ++i) { h_pos[i] = int(pos0) + i; }
        check_cuda(cudaMemcpyAsync(d_tokens.p, h_tok, std::size_t(T) * 4, cudaMemcpyHostToDevice,
                                   stream),
                   "forward tokens");
        check_cuda(cudaMemcpyAsync(d_positions.p, h_pos, std::size_t(T) * 4, cudaMemcpyHostToDevice,
                                   stream),
                   "forward pos");
        std::uint32_t seq_arr[1] = {sequence};
        prepare_engram(seq_arr, tokens, true);
        staged->record(stream);
        execute_body(T, int(sequence), false, int(logit_rows), nullptr, true, logit_dst_row);
        positions[sequence]     = pos0 + std::uint32_t(T);
        rewind_floors[sequence] = positions[sequence];
    }

    // The blocks an image at `position` starts with: none where a block would end inside a pool.
    [[nodiscard]] std::uint32_t image_blocks(std::uint32_t position) const noexcept {
        return options.image_blocks && kImageBlockTokens % cfg.index_kpool == 0
                   ? whole_image_blocks(position)
                   : 0;
    }

    // The sparse layers' latent and pool rows of `tokens` positions.
    [[nodiscard]] std::uint64_t sparse_row_bytes(std::uint32_t tokens) const {
        return std::uint64_t(sparse_caches.size()) *
               (std::uint64_t(tokens) * lat_dim * sizeof(__half) +
                std::uint64_t(tokens / cfg.index_kpool) * cfg.index_dim * sizeof(__half));
    }

    // Copies a sequence's image between the device and the host pages from page `first_page` on:
    // its blocks, the windowed layers' rings, then each sparse layer's rows past the blocks below
    // `position` and its tails (rings and tails from its checkpoint with `checkpoint`).
    void copy_image(std::uint32_t sequence, std::uint32_t position,
                    std::span<std::byte* const> pages, std::size_t page_bytes, bool save,
                    bool checkpoint, std::size_t first_page = 0) {
        std::size_t at  = 0;
        const auto copy = [&](const auto& buffer, std::size_t offset, std::size_t bytes) {
            auto* state = static_cast<std::byte*>(buffer.p) + offset;
            while (bytes > 0) {
                const std::size_t piece = std::min(bytes, page_bytes - at % page_bytes);
                std::byte* host         = pages[at / page_bytes] + at % page_bytes;
                if (at / page_bytes < first_page) {
                    // held already
                } else if (save) {
                    check_cuda(cudaMemcpyAsync(host, state, piece, cudaMemcpyDeviceToHost, stream),
                               "save_image d2h");
                } else {
                    check_cuda(cudaMemcpyAsync(state, host, piece, cudaMemcpyHostToDevice, stream),
                               "load_image h2d");
                }
                state += piece;
                at += piece;
                bytes -= piece;
            }
        };
        const std::size_t row_b  = lat_dim * sizeof(__half);
        const std::size_t pool_b = cfg.index_dim * sizeof(__half);
        // Sparse layer i's latent and pool rows of positions [begin, end).
        const auto rows = [&](std::size_t i, std::size_t begin, std::size_t end) {
            copy(sparse_caches[i], (sequence * std::size_t(options.max_context) + begin) * row_b,
                 (end - begin) * row_b);
            const std::size_t first = begin / cfg.index_kpool;
            copy(pool_caches[i], (sequence * std::size_t(max_pools) + first) * pool_b,
                 (end / cfg.index_kpool - first) * pool_b);
        };
        const std::size_t whole = std::size_t(image_blocks(position)) * kImageBlockTokens;
        for (std::size_t begin = 0; begin < whole; begin += kImageBlockTokens) {
            for (std::size_t i = 0; i < sparse_caches.size(); ++i) {
                rows(i, begin, begin + kImageBlockTokens);
            }
        }
        const std::size_t swa_b  = std::size_t(swa_ring) * row_b;
        const std::size_t tail_b = std::size_t(tail_ring) * cfg.index_dim * 4;
        for (const auto& ring : checkpoint ? swa_checkpoints : swa_caches) {
            copy(ring, sequence * swa_b, swa_b);
        }
        for (std::size_t i = 0; i < sparse_caches.size(); ++i) {
            rows(i, whole, position);
            copy((checkpoint ? cp_tail_iv : tail_iv)[i], sequence * tail_b, tail_b);
            copy((checkpoint ? cp_tail_ig : tail_ig)[i], sequence * tail_b, tail_b);
        }
    }
};

Executor::Executor(const Model& model, DeviceContext& device, ExecutorOptions options)
    : impl_(std::make_unique<Impl>(model, device, std::move(options))) {}

Executor::~Executor() = default;

const ExecutorOptions& Executor::options() const noexcept { return impl_->options; }

ExecutorMemory Executor::memory() const noexcept {
    ExecutorMemory m;
    m.kv_bytes              = impl_->kv_bytes_total;
    m.workspace_bytes       = impl_->workspace_bytes_total;
    m.engram_resident_bytes = impl_->engram_reader ? impl_->engram_reader->resident_bytes() : 0;
    if (impl_->pages) {
        m.kv_pages          = impl_->pages->pages();
        m.kv_page_bytes     = impl_->pages->page_bytes();
        m.kv_page_positions = impl_->pages->positions(0);
    }
    if (impl_->delivery) { m.experts = impl_->delivery->memory(); }
    return m;
}

void Executor::reset(std::uint32_t sequence, bool keep_pages) {
    impl_->positions.at(sequence)     = 0;
    impl_->rewind_floors.at(sequence) = 0;
    impl_->image_floors.lower(sequence, 0);
    impl_->histories.at(sequence)     = {};
    impl_->compressed_ledger.at(sequence).clear();
    if (!keep_pages) { impl_->trim_pages(sequence, 0); }
}

bool Executor::paged_kv() const noexcept { return impl_->pages != nullptr; }

std::uint32_t Executor::kv_pool_pages() const noexcept {
    return impl_->pages ? impl_->pages->pages() : 0;
}

std::uint32_t Executor::pages_for(std::uint32_t sequence, std::uint32_t tokens) const {
    return impl_->pages->pages_for(sequence, tokens);
}

std::uint32_t Executor::held_pages(std::uint32_t sequence) const {
    return impl_->pages ? impl_->pages->held(sequence) : 0;
}

bool Executor::reserve_pages(std::uint32_t sequence, std::uint32_t tokens) {
    return impl_->pages->reserve(sequence, tokens, impl_->stream);
}

void Executor::trim_pages(std::uint32_t sequence, std::uint32_t tokens) {
    impl_->trim_pages(sequence, tokens);
}


std::uint32_t Executor::position(std::uint32_t sequence) const {
    return impl_->positions.at(sequence);
}

void Executor::warm_up() {
    if (impl_->delivery) {
        impl_->delivery->prime(impl_->options.expert_profile ? &(*impl_->options.expert_profile)
                                                             : nullptr);
    }
}

void Executor::check_experts() const {
    if (impl_->delivery) { impl_->delivery->check(); }
}

ExpertDeliveryStats Executor::expert_stats() const {
    return impl_->delivery ? impl_->delivery->stats() : ExpertDeliveryStats{};
}

ExpertRouteCounts Executor::expert_totals() const {
    if (impl_->delivery) { return impl_->delivery->totals(); }
    return {};
}

std::optional<NgramTableStats> Executor::engram_stats() const {
    if (!impl_->engram_reader) { return std::nullopt; }
    return impl_->engram_reader->counters();
}

std::string Executor::engram_description() const {
    if (!impl_->engram_reader) { return "disabled"; }
    return std::string(impl_->engram_reader->io_backend());
}

std::string Executor::expert_cpu_description() const {
    return impl_->delivery ? impl_->delivery->cpu_description() : std::string{};
}

std::uint32_t Executor::prompt_step() const noexcept { return impl_->options.prefill_chunk; }

void Executor::score(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                     std::size_t first_row, const LogitRows& take) {
    score_chunks(tokens, std::min(prompt_step(), kMaxLogitRows),
                 ScoreRows{.take = &take, .first = first_row},
                 [&](std::span<const std::int32_t> part, std::uint32_t logit_rows) {
                     forward(sequence, part, logit_rows);
                     return logits(std::uint32_t(part.size()));
                 });
}

void Executor::forward(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                       std::uint32_t logit_rows) {
    impl_->forward_into(sequence, tokens, logit_rows, 0);
}

void Executor::forward_branches(std::uint32_t sequence, std::span<const std::int32_t> tokens,
                                std::span<const std::uint32_t> lengths) {
    if (lengths.empty() || lengths.size() > kMaxLogitRows) {
        throw std::invalid_argument("Hy4-Flash forward_branches: invalid branch count");
    }
    const auto snap = snapshot(sequence);
    std::size_t off = 0;
    for (std::size_t b = 0; b < lengths.size(); ++b) {
        restore(sequence, snap);
        impl_->forward_into(sequence, tokens.subspan(off, lengths[b]), 1, int(b));
        off += lengths[b];
    }
    restore(sequence, snap);
}

void Executor::forward_prompt_branches(std::uint32_t sequence,
                                       std::span<const std::int32_t> prompt,
                                       std::span<const std::int32_t> tokens,
                                       std::span<const std::uint32_t> lengths) {
    if (!prompt.empty()) { forward(sequence, prompt, 0); }
    forward_branches(sequence, tokens, lengths);
}

void Executor::forward_pieces(std::span<const PromptPiece> pieces) {
    if (pieces.empty()) { return; }
    int out_i = 0;
    for (const auto& p : pieces) {
        impl_->forward_into(p.sequence, p.tokens, p.logits ? 1U : 0U, p.logits ? out_i++ : 0);
    }
}

void Executor::decode(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens) {
    if (sequences.empty() || sequences.size() != tokens.size()) {
        throw std::invalid_argument("Hy4-Flash decode: mismatched sequences/tokens");
    }
    impl_->device.activate_rank(0);
    const int T = int(sequences.size());
    impl_->staged->synchronize();
    auto* h_tok = static_cast<std::int32_t*>(impl_->h_meta->data());
    auto* h_pos = h_tok + impl_->max_t;
    auto* h_seq = h_pos + impl_->max_t;
    std::memcpy(h_tok, tokens.data(), std::size_t(T) * 4);
    for (int i = 0; i < T; ++i) {
        const std::uint32_t s = sequences[i];
        const std::uint32_t p = impl_->positions.at(s);
        if (p >= impl_->options.max_context) {
            throw std::invalid_argument("Hy4-Flash decode exceeds max_context");
        }
        impl_->back(s, p + 1);
        h_pos[i] = int(p);
        h_seq[i] = int(s);
    }
    check_cuda(cudaMemcpyAsync(impl_->d_tokens.p, h_tok, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "decode tokens");
    check_cuda(cudaMemcpyAsync(impl_->d_positions.p, h_pos, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "decode pos");
    check_cuda(cudaMemcpyAsync(impl_->d_sequences.p, h_seq, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "decode seqs");
    impl_->prepare_engram(sequences, tokens, true);
    impl_->staged->record(impl_->stream);

    const bool can_graph = impl_->options.cuda_graphs && impl_->delivery == nullptr &&
                           !impl_->model.expert_parallel() && T <= kMaxDecodeGraphT;
    if (can_graph) {
        auto it = impl_->decode_graphs.find(T);
        if (it == impl_->decode_graphs.end()) {
            auto& entry = impl_->decode_graphs[T];
            entry.def.capture(impl_->stream, [&]() {
                impl_->execute_body(T, 0, true, T, nullptr, false);
            });
            entry.exec.instantiate(entry.def);
            entry.exec.launch(impl_->stream);
        } else {
            it->second.exec.launch(impl_->stream);
        }
    } else {
        impl_->execute_body(T, 0, true, T, nullptr, false);
    }
    for (int i = 0; i < T; ++i) { ++impl_->positions[sequences[i]]; }
}

Tensor Executor::logits(std::uint32_t rows) const {
    return Tensor{impl_->d_logits_bf16.p, DType::BF16,
                  {std::int32_t(impl_->cfg.vocab_size), std::int32_t(rows)}};
}

std::uint32_t Executor::draft_tokens() const noexcept { return impl_->options.draft_tokens; }

void Executor::verify(std::span<const std::uint32_t> sequences,
                      std::span<const std::int32_t> tokens,
                      std::span<const std::uint32_t> widths) {
    if (sequences.empty() || tokens.empty()) {
        throw std::invalid_argument("Hy4-Flash verify: empty input");
    }
    impl_->device.activate_rank(0);
    const int T = int(tokens.size());
    std::vector<std::uint32_t> w(sequences.size());
    if (widths.empty()) {
        const std::uint32_t each = std::uint32_t(T / sequences.size());
        std::fill(w.begin(), w.end(), each);
    } else {
        w.assign(widths.begin(), widths.end());
    }
    impl_->verify_seqs.assign(sequences.begin(), sequences.end());
    impl_->verify_widths = w;
    impl_->verify_tokens.assign(tokens.begin(), tokens.end());
    impl_->verify_histories.clear();
    for (std::uint32_t s : sequences) { impl_->verify_histories.push_back(impl_->histories.at(s)); }

    impl_->staged->synchronize();
    auto* h_tok = static_cast<std::int32_t*>(impl_->h_meta->data());
    auto* h_pos = h_tok + impl_->max_t;
    auto* h_seq = h_pos + impl_->max_t;
    std::memcpy(h_tok, tokens.data(), std::size_t(T) * 4);
    std::vector<std::uint32_t> seqs_u32(static_cast<std::size_t>(T));
    int row = 0;
    for (std::size_t j = 0; j < sequences.size(); ++j) {
        const std::uint32_t s  = sequences[j];
        const std::uint32_t p0 = impl_->positions.at(s);
        impl_->back(s, p0 + w[j]);
        for (std::uint32_t k = 0; k < w[j]; ++k) {
            h_pos[row]    = int(p0 + k);
            h_seq[row]    = int(s);
            seqs_u32[row] = s;
            ++row;
        }
    }
    check_cuda(cudaMemcpyAsync(impl_->d_tokens.p, h_tok, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "verify tokens");
    check_cuda(cudaMemcpyAsync(impl_->d_positions.p, h_pos, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "verify pos");
    check_cuda(cudaMemcpyAsync(impl_->d_sequences.p, h_seq, std::size_t(T) * 4,
                               cudaMemcpyHostToDevice, impl_->stream),
               "verify seqs");
    // Advance temporary histories for the verify rows without mutating compressed_ledger;
    // commit() restores and advances only accepted.
    std::vector<std::size_t> ledger_sizes(sequences.size());
    for (std::size_t j = 0; j < sequences.size(); ++j) {
        ledger_sizes[j] = impl_->compressed_ledger[sequences[j]].size();
    }
    impl_->prepare_engram(seqs_u32, tokens, true);
    impl_->staged->record(impl_->stream);
    impl_->execute_body(T, 0, true, T, nullptr, false);
    // Restore histories & ledgers to pre-verify; commit() will finalize.
    for (std::size_t j = 0; j < sequences.size(); ++j) {
        impl_->histories[sequences[j]] = impl_->verify_histories[j];
        impl_->compressed_ledger[sequences[j]].resize(ledger_sizes[j]);
    }
}

void Executor::commit(std::span<const std::uint32_t> sequences,
                      std::span<const std::uint32_t> accepted) {
    if (sequences.size() != accepted.size()) {
        throw std::invalid_argument("Hy4-Flash commit: size mismatch");
    }
    std::size_t off = 0;
    for (std::size_t i = 0; i < sequences.size(); ++i) {
        const std::uint32_t seq = sequences[i];
        impl_->positions.at(seq) += accepted[i];
        if (impl_->hasher != nullptr && i < impl_->verify_widths.size()) {
            const std::uint32_t keep = impl_->cfg.engram.ngram_size - 1;
            for (std::uint32_t k = 0; k < accepted[i] && off + k < impl_->verify_tokens.size(); ++k) {
                const std::int32_t cid = impl_->hasher->compressed(impl_->verify_tokens[off + k]);
                impl_->histories.at(seq).push(cid, keep);
                impl_->compressed_ledger.at(seq).push_back(cid);
            }
            off += impl_->verify_widths[i];
        }
    }
}

SequenceSnapshot Executor::snapshot(std::uint32_t sequence) {
    SequenceSnapshot out;
    snapshot(sequence, out);
    return out;
}

void Executor::snapshot(std::uint32_t sequence, SequenceSnapshot& out) {
    if (!impl_->options.checkpoints) {
        throw std::logic_error("Hy4-Flash checkpoints are disabled");
    }
    impl_->device.activate_rank(0);
    const std::size_t swa_bytes  = std::size_t(impl_->swa_ring) * impl_->lat_dim * sizeof(__half);
    const std::size_t tail_bytes = std::size_t(impl_->tail_ring) * impl_->cfg.index_dim * 4;
    for (std::size_t i = 0; i < impl_->swa_caches.size(); ++i) {
        check_cuda(cudaMemcpyAsync(
                       static_cast<std::byte*>(impl_->swa_checkpoints[i].p) + sequence * swa_bytes,
                       static_cast<const std::byte*>(impl_->swa_caches[i].p) + sequence * swa_bytes,
                       swa_bytes, cudaMemcpyDeviceToDevice, impl_->stream),
                   "snapshot swa");
    }
    for (std::size_t i = 0; i < impl_->tail_iv.size(); ++i) {
        check_cuda(cudaMemcpyAsync(
                       static_cast<std::byte*>(impl_->cp_tail_iv[i].p) + sequence * tail_bytes,
                       static_cast<const std::byte*>(impl_->tail_iv[i].p) + sequence * tail_bytes,
                       tail_bytes, cudaMemcpyDeviceToDevice, impl_->stream),
                   "snapshot tail_iv");
        check_cuda(cudaMemcpyAsync(
                       static_cast<std::byte*>(impl_->cp_tail_ig[i].p) + sequence * tail_bytes,
                       static_cast<const std::byte*>(impl_->tail_ig[i].p) + sequence * tail_bytes,
                       tail_bytes, cudaMemcpyDeviceToDevice, impl_->stream),
                   "snapshot tail_ig");
    }
    out = {impl_->positions.at(sequence), impl_->histories.at(sequence)};
}

void Executor::restore(std::uint32_t sequence, const SequenceSnapshot& snap) {
    if (!impl_->options.checkpoints) {
        throw std::logic_error("Hy4-Flash checkpoints are disabled");
    }
    impl_->device.activate_rank(0);
    const std::size_t swa_bytes  = std::size_t(impl_->swa_ring) * impl_->lat_dim * sizeof(__half);
    const std::size_t tail_bytes = std::size_t(impl_->tail_ring) * impl_->cfg.index_dim * 4;
    for (std::size_t i = 0; i < impl_->swa_caches.size(); ++i) {
        check_cuda(cudaMemcpyAsync(
                       static_cast<std::byte*>(impl_->swa_caches[i].p) + sequence * swa_bytes,
                       static_cast<const std::byte*>(impl_->swa_checkpoints[i].p) +
                           sequence * swa_bytes,
                       swa_bytes, cudaMemcpyDeviceToDevice, impl_->stream),
                   "restore swa");
    }
    for (std::size_t i = 0; i < impl_->tail_iv.size(); ++i) {
        check_cuda(cudaMemcpyAsync(
                       static_cast<std::byte*>(impl_->tail_iv[i].p) + sequence * tail_bytes,
                       static_cast<const std::byte*>(impl_->cp_tail_iv[i].p) +
                           sequence * tail_bytes,
                       tail_bytes, cudaMemcpyDeviceToDevice, impl_->stream),
                   "restore tail_iv");
        check_cuda(cudaMemcpyAsync(
                       static_cast<std::byte*>(impl_->tail_ig[i].p) + sequence * tail_bytes,
                       static_cast<const std::byte*>(impl_->cp_tail_ig[i].p) +
                           sequence * tail_bytes,
                       tail_bytes, cudaMemcpyDeviceToDevice, impl_->stream),
                   "restore tail_ig");
    }
    impl_->positions.at(sequence)     = snap.position;
    impl_->rewind_floors.at(sequence) = snap.position;
    impl_->image_floors.lower(sequence, snap.position);
    impl_->histories.at(sequence)     = snap.history;
    if (impl_->compressed_ledger[sequence].size() > snap.position) {
        impl_->compressed_ledger[sequence].resize(snap.position);
    }
}

std::uint32_t Executor::rewind_reach(std::uint32_t sequence, std::uint32_t position) const {
    if (position < impl_->rewind_floors.at(sequence) || position > impl_->positions.at(sequence)) {
        return 0;
    }
    const std::uint32_t swa_slack =
        std::uint32_t(impl_->swa_ring) > impl_->cfg.sliding_window + impl_->options.draft_tokens
            ? std::uint32_t(impl_->swa_ring) - impl_->cfg.sliding_window -
                  impl_->options.draft_tokens
            : 0;
    const std::uint32_t tail_slack =
        std::uint32_t(impl_->tail_ring) > impl_->cfg.index_kpool + impl_->options.draft_tokens
            ? std::uint32_t(impl_->tail_ring) - impl_->cfg.index_kpool - impl_->options.draft_tokens
            : 0;
    return std::min(swa_slack, tail_slack);
}

bool Executor::rewind(std::uint32_t sequence, std::uint32_t tokens) {
    const std::uint32_t pos = impl_->positions.at(sequence);
    if (tokens == 0) { return true; }
    if (tokens > pos) { return false; }
    const std::uint32_t target = pos - tokens;
    if (tokens > rewind_reach(sequence, target)) { return false; }
    if (impl_->hasher != nullptr) {
        auto& ledger = impl_->compressed_ledger.at(sequence);
        if (ledger.size() < target) { return false; }
        ledger.resize(target);
        EngramHasher::History h{};
        const std::uint32_t keep = impl_->cfg.engram.ngram_size - 1;
        const std::size_t start  = ledger.size() > keep ? ledger.size() - keep : 0;
        for (std::size_t i = start; i < ledger.size(); ++i) { h.push(ledger[i], keep); }
        impl_->histories.at(sequence) = h;
    }
    impl_->positions.at(sequence) = target;
    impl_->image_floors.lower(sequence, target);
    return true;
}

std::uint64_t Executor::image_bytes(std::uint32_t position) const {
    const std::uint64_t swa_b  = std::uint64_t(impl_->swa_caches.size()) *
                                 std::uint64_t(impl_->swa_ring) * impl_->lat_dim * sizeof(__half);
    const std::uint64_t tail_b = std::uint64_t(impl_->sparse_caches.size()) * 2 *
                                 std::uint64_t(impl_->tail_ring) * impl_->cfg.index_dim * 4;
    return swa_b + tail_b + impl_->sparse_row_bytes(position);
}

std::uint64_t Executor::image_stable_bytes(std::uint32_t position) const {
    return impl_->sparse_row_bytes(impl_->image_blocks(position) * kImageBlockTokens);
}

std::uint32_t Executor::take_image_floor(std::uint32_t sequence) {
    return impl_->image_floors.take(sequence);
}

SequenceImage Executor::save_image(std::uint32_t sequence, const SequenceSnapshot* at,
                                   std::span<std::byte* const> pages, std::size_t page_bytes,
                                   std::size_t first_page) {
    const std::uint32_t pos = at != nullptr ? at->position : impl_->positions.at(sequence);
    if (page_bytes == 0 || std::uint64_t(pages.size()) * page_bytes < image_bytes(pos)) {
        throw std::invalid_argument("Hy4-Flash save_image: insufficient page storage");
    }
    impl_->device.activate_rank(0);
    impl_->copy_image(sequence, pos, pages, page_bytes, true, at != nullptr, first_page);
    return {pos, at != nullptr ? at->history : impl_->histories.at(sequence)};
}

void Executor::load_image(std::uint32_t sequence, const SequenceImage& image,
                          std::span<std::byte* const> pages, std::size_t page_bytes) {
    const std::uint32_t pos = image.position;
    if (page_bytes == 0 || std::uint64_t(pages.size()) * page_bytes < image_bytes(pos)) {
        throw std::invalid_argument("Hy4-Flash load_image: truncated page storage");
    }
    impl_->device.activate_rank(0);
    impl_->back(sequence, pos);
    impl_->copy_image(sequence, pos, pages, page_bytes, false, false);
    impl_->positions.at(sequence)     = pos;
    impl_->rewind_floors.at(sequence) = pos;
    impl_->image_floors.loaded(sequence);
    impl_->histories.at(sequence) = image.history;
    impl_->compressed_ledger.at(sequence).clear();
}

cudaStream_t Executor::head_stream() const noexcept { return impl_->stream; }

} // namespace ninfer::models::hy4_flash
