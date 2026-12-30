#include "models/dspine/dspine2.h"

#include "core/device_launch.h"
#include "core/device_buffer.h"
#include "core/nvtx.h"
#include "core/qtype.h"
#include "models/dspine/dspine2_kernels.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/silu_mul.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::dspine {
namespace {

constexpr std::size_t kSlack = 256; // per arena allocation

std::int32_t dim(std::uint64_t value) { return static_cast<std::int32_t>(value); }

std::size_t plane(std::uint64_t rows, std::uint64_t columns, std::size_t element) {
    return rows * columns * element + kSlack;
}

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::invalid_argument("DSpine2 drafter: " + message); }
}

void project(const ops::SingleProjectionWeight& w, const Tensor& x, Tensor& out,
             WorkspaceArena& work, cudaStream_t stream) {
    ops::linear(x, w.weight, out, w.policy, work, stream);
}

// A plain contiguous BF16 matrix [k, n] as the Weight a projection reads (row v of the output
// takes the stored row v).
Weight rows_weight(const Tensor& matrix) {
    require(matrix.dtype == DType::BF16 && matrix.is_contiguous(),
            "a gathered head must be contiguous BF16");
    Weight w;
    w.qdata           = matrix.data;
    w.payload         = matrix.data;
    w.payload_bytes   = std::uint64_t(matrix.ne[0]) * std::uint64_t(matrix.ne[1]) * 2;
    w.qtype           = QType::BF16;
    w.layout          = QuantLayout::Contiguous;
    w.n               = matrix.ne[1];
    w.k               = matrix.ne[0];
    w.ndim            = 2;
    w.shape[0]        = w.n;
    w.shape[1]        = w.k;
    w.padded_shape[0] = w.n;
    w.padded_shape[1] = w.k;
    return w;
}

} // namespace

// Every weight of the artifact the drafter reads, as views of the model's operands: the entry's
// packed matrices, the five layers' QSA, Gated DeltaNet, MLP, convolution and context-injection
// weights, the QSP hops and the Causal Tail Corrector's.
struct DSpine2Runtime::Plan {
    struct GdnWeights {
        ops::SingleProjectionWeight q_proj, in_proj_z, in_proj_a, in_proj_b, kv_proj;
        ops::SingleProjectionWeight out_proj;
        Tensor conv_q, conv_kv, norm, a_log, dt_bias;
    };

    struct ClsmWeights {
        ops::SingleProjectionWeight h_down, gate_up;
        Tensor s_down, s_down_bias, base_scale;
    };

    struct Layer {
        // The dynamic convolutions around the attention and MLP branches.
        ops::SingleProjectionWeight attn_conv_proj, mlp_conv_proj;
        Tensor attn_conv_base, mlp_conv_base;
        Tensor input_norm, post_norm;
        // QSA reader.
        ops::SingleProjectionWeight q_proj, k_proj, v_proj, o_proj, o_adapt_down, o_adapt_up;
        Tensor q_norm, k_norm, q_scale, sink;
        // Context injection of the layer's delta.
        ops::SingleProjectionWeight ctx_inject_proj;
        Tensor ctx_inject_gate;
        // Dense SwiGLU.
        ops::SingleProjectionWeight mlp_gate, mlp_up, mlp_down;
        // CLSM Gated DeltaNet reader (layers with a GDN).
        bool has_gdn           = false;
        std::int32_t bnd_index = 0;
        GdnWeights gdn;
        bool has_clsm = false;
        ClsmWeights clsm;
    };

    struct Hop {
        ops::SingleProjectionWeight read_gate, read_down, read_up, router, write_proj;
        ops::SingleProjectionWeight prefix_q, prefix_k, prefix_v, adj_v, gate_q, gate_e, ctx_mod;
        ops::SingleProjectionWeight steer_e, steer_out;
        // The eight hop operands joined into two projections when their format is grouped RowSplit.
        ops::SingleProjectionWeight q_planes, e_planes;
        bool has_planes = false;
        Tensor read_norm, gate_bias, rec_bias;
        Tensor emb_norm, state_norm;
        float beta = 1.0F, write_scale = 1.0F;
    };

    struct Tail {
        ops::SingleProjectionWeight gate, up, down, pfx_q, pfx_k, pfx_v, pfx_o;
        // The pfx_q / pfx_k / pfx_v rows joined into one matrix when all three share a
        // grouped RowSplit format (one projection and no q/k/v copies per tail step).
        ops::SingleProjectionWeight pfx_qkv;
        bool has_pfx_qkv = false;
        Tensor h_norm, embed_norm, lm_norm, pfx_norm;
    };

    std::vector<Layer> layers;
    std::vector<Hop> hops;
    Tail tail;
    ops::SingleProjectionWeight innov_down, innov_up;
    Tensor innov_norm, spine_norm;
    std::vector<DeviceBuffer> folded;
    std::vector<DeviceBuffer> plane_storage;
    DeviceBuffer pfx_qkv_storage;
    // The QSP bridge's shared tables.
    Tensor cluster_token_ids, cluster_is_novel, core_ids;
    // Entry.
    ops::SingleProjectionWeight aux_down, aux_up, mtp_eh, si_down, context_proj;
    Tensor aux_norms, mtp_gate, si_up, si_embed, context_norm, final_norm, fusion_weights;
    Tensor mtp_ew, mtp_hw, si_ew, si_hw;
    DeviceBuffer aux_norms_storage;
    // The 1 + weight forms and the RoPE frequencies, derived once.
    DeviceBuffer derived_storage;
    Tensor inv_freq;
    std::array<Tensor, 5> q_norm_1p, k_norm_1p, q_scale_1p;
    Tensor qsp_alibi, tail_alibi;

    explicit Plan(const Model& model);
};

DSpine2Runtime::Plan::Plan(const Model& model) {
    const Model::DSpine2Operands& o = *model.dspine2_operands();
    const Config& c                 = model.config();
    const auto t = [&](std::string_view name) -> const Tensor& { return o.tensor(name); };
    const auto w = [&](std::string_view name) -> const ops::SingleProjectionWeight& {
        return o.matrix(name);
    };
    layers.resize(5);
    for (std::uint32_t li = 0; li < 5; ++li) {
        Layer& l            = layers[li];
        const std::string p = "layers." + std::to_string(li) + ".";
        l.attn_conv_proj    = w(p + "attn_conv.kernel_projection.weight");
        l.attn_conv_base    = t(p + "attn_conv.base_kernel");
        l.mlp_conv_proj     = w(p + "mlp_conv.kernel_projection.weight");
        l.mlp_conv_base     = t(p + "mlp_conv.base_kernel");
        l.input_norm        = t(p + "input_layernorm.weight");
        l.post_norm         = t(p + "post_attention_layernorm.weight");
        l.q_proj            = w(p + "qsa_reader.q_proj.weight");
        l.k_proj            = w(p + "qsa_reader.k_proj.weight");
        l.v_proj            = w(p + "qsa_reader.v_proj.weight");
        l.o_proj            = w(p + "qsa_reader.o_proj.weight");
        l.o_adapt_down      = w(p + "qsa_reader.o_adapt_down.weight");
        l.o_adapt_up        = w(p + "qsa_reader.o_adapt_up.weight");
        l.q_norm            = t(p + "qsa_reader.q_norm.weight");
        l.k_norm            = t(p + "qsa_reader.k_norm.weight");
        l.q_scale           = t(p + "qsa_reader.q_scale");
        l.sink              = t(p + "qsa_reader.sink_logits");
        l.ctx_inject_proj   = w(p + "ctx_inject_proj.weight");
        l.ctx_inject_gate   = t(p + "ctx_inject_gate");
        l.mlp_gate          = w(p + "mlp.gate_proj.weight");
        l.mlp_up            = w(p + "mlp.up_proj.weight");
        l.mlp_down          = w(p + "mlp.down_proj.weight");
        if (li >= 2) {
            l.has_gdn     = true;
            GdnWeights& g = l.gdn;
            g.q_proj      = w(p + "gdn_reader.q_proj.weight");
            g.in_proj_z   = w(p + "gdn_reader.in_proj_z.weight");
            g.out_proj    = w(p + "gdn_reader.out_proj.weight");
            g.conv_q      = t(p + "gdn_reader.conv_q_weight");
            g.norm        = t(p + "gdn_reader.norm.weight");
            l.bnd_index   = li == 4 ? 1 : 0;
            if (li >= 3) {
                g.kv_proj   = w(p + "gdn_reader.kv_proj.weight");
                g.in_proj_a = w(p + "gdn_reader.in_proj_a.weight");
                g.in_proj_b = w(p + "gdn_reader.in_proj_b.weight");
                g.conv_kv   = t(p + "gdn_reader.conv_kv_weight");
                g.a_log     = t(p + "gdn_reader.A_log");
                g.dt_bias   = t(p + "gdn_reader.dt_bias");
            }
            l.has_clsm      = true;
            ClsmWeights& g2 = l.clsm;
            g2.h_down       = w(p + "clsm_gate.h_down.weight");
            g2.gate_up      = w(p + "clsm_gate.gate_up.weight");
            g2.s_down       = t(p + "clsm_gate.s_down.weight");
            g2.s_down_bias  = t(p + "clsm_gate.s_down.bias");
            g2.base_scale   = t(p + "clsm_gate.base_scale");
        }
    }
    aux_down       = w("aux_fusion.down.weight");
    aux_up         = w("aux_fusion.up.weight");
    mtp_eh         = w("mtp_slot0.eh_proj.weight");
    si_down        = w("slot_init.down.weight");
    context_proj   = w("context_proj.weight");
    mtp_ew         = t("mtp_slot0.enorm.weight");
    mtp_hw         = t("mtp_slot0.hnorm.weight");
    si_ew          = t("slot_init.enorm.weight");
    si_hw          = t("slot_init.hnorm.weight");
    mtp_gate       = t("mtp_slot0.gate");
    si_up          = t("slot_init.up");
    si_embed       = t("slot_init.slot_embed");
    context_norm   = t("context_norm.weight");
    final_norm     = t("norm.weight");
    fusion_weights = t("layer_fusion_weights");
    // The five auxiliary norms side by side, as the entry kernel reads them.
    const std::int32_t hidden = dim(c.hidden_size);
    aux_norms_storage         = DeviceBuffer(std::size_t(hidden) * 5 * 2);
    for (int tap = 0; tap < 5; ++tap) {
        const Tensor& n = t("aux_fusion.norms." + std::to_string(tap) + ".weight");
        CUDA_CHECK(cudaMemcpyAsync(
            static_cast<std::byte*>(aux_norms_storage.p) + std::size_t(tap) * hidden * 2, n.data,
            std::size_t(hidden) * 2, cudaMemcpyDeviceToDevice, nullptr));
    }
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    aux_norms = Tensor(aux_norms_storage.p, DType::BF16, {hidden, 5});
    // The QSP bridge's hops: the read path, the routers, the spine operands and the write-back.
    cluster_token_ids     = t("bridge.cluster_token_ids");
    cluster_is_novel      = t("bridge.cluster_is_novel");
    core_ids              = t("bridge.core_ids");
    float raw_inv_temp[4] = {};
    CUDA_CHECK(cudaMemcpy(raw_inv_temp, t("bridge.raw_inv_temp").data, 4 * sizeof(float),
                          cudaMemcpyDeviceToHost));
    float write_scales[4] = {};
    CUDA_CHECK(cudaMemcpy(write_scales, t("bridge.write_scales").data, 4 * sizeof(float),
                          cudaMemcpyDeviceToHost));
    hops.resize(4);
    for (int hop = 0; hop < 4; ++hop) {
        Hop& hv             = hops[std::size_t(hop)];
        const std::string n = std::to_string(hop) + ".";
        hv.read_norm        = t("bridge.read_norms." + n + "weight");
        hv.read_gate        = w("bridge.read_gate." + n + "weight");
        hv.read_down        = w("bridge.read_down." + n + "weight");
        hv.read_up          = w("bridge.read_up." + n + "weight");
        hv.router           = w("bridge.cluster_routers." + n + "weight");
        hv.write_proj       = w("bridge.write_projs." + n + "weight");
        hv.prefix_q         = w("bridge.pfx_q.weight");
        hv.prefix_k         = w("bridge.pfx_k.weight");
        hv.prefix_v         = w("bridge.pfx_v.weight");
        hv.adj_v            = w("bridge.adj_v.weight");
        hv.gate_q           = w("bridge.gate_q.weight");
        hv.gate_e           = w("bridge.gate_e.weight");
        hv.ctx_mod          = w("bridge.ctx_mods." + n + "weight");
        hv.steer_e          = w("bridge.steer_e_projs." + n + "weight");
        hv.steer_out        = w("bridge.steer_out_projs." + n + "weight");
        hv.emb_norm         = t("bridge.emb_norms." + n + "weight");
        hv.state_norm       = t("bridge.state_norms." + n + "weight");
        hv.gate_bias        = Tensor(static_cast<std::byte*>(t("bridge.gate_biases").data) +
                                         std::size_t(hop) * 512 * 4,
                                     DType::FP32, {512});
        hv.rec_bias         = Tensor(static_cast<std::byte*>(t("bridge.rec_gate_biases").data) +
                                         std::size_t(std::max(hop - 1, 0)) * 512 * 4,
                                     DType::FP32, {512});
        hv.beta             = 0.5F + 11.5F / (1.0F + std::exp(-raw_inv_temp[hop]));

        hv.write_scale = write_scales[hop];
    }
    const auto q4_weight = [&](const void* codes, const void* scales, int n, int k) {
        Weight q4;
        q4.payload          = codes;
        q4.payload_bytes    = std::size_t(n) * (k / 2) + std::size_t(n) * (k / 64) * 2;
        q4.high_plane_bytes = 0;
        q4.qtype            = QType::Q4_G64_FP16;
        q4.layout           = QuantLayout::RowSplit;
        q4.ndim             = 2;
        q4.n                = q4.shape[0] = q4.padded_shape[0] = n;
        q4.k                = q4.shape[1] = k;
        q4.padded_shape[1]  = k;
        q4.qdata            = codes;
        q4.scales           = scales;
        q4.group_size       = 64;
        q4.group            = 64;
        q4.scale_dtype      = DType::FP16;
        q4.scale_ne[0]      = k / 64;
        q4.scale_ne[1]      = n;
        q4.scale_nb[0]      = 2;
        q4.scale_nb[1]      = (k / 64) * 2;
        q4.scale_nb[2] = q4.scale_nb[3] = q4.scale_nb[1] * n;
        return q4;
    };
    // Round each scaled matrix before its dot products, as in the BF16 checkpoint path; the
    // folded BF16 matrix is quantized to Q4_G64 (RowSplit) on the spot to halve its traffic.
    const auto fold = [&](ops::SingleProjectionWeight& op, const Tensor& scale, int hop = -1) {
        const auto& m = op.weight;
        Tensor src(const_cast<void*>(m.qdata), DType::BF16, {m.k, m.n});
        DeviceBuffer tmp(src.bytes());
        Tensor out(tmp.p, DType::BF16, {m.k, m.n});
        detail::fold_weight(src, scale, hop, out);
        if (m.k % 128 == 0) {
            const int n = m.n, k = m.k;
            DeviceBuffer codes(std::size_t(n) * (k / 2));
            DeviceBuffer scales(std::size_t(n) * (k / 64) * 2);
            detail::quantize_q4_g64(out.data, codes.p, scales.p, n, k, nullptr);
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
            op.weight = q4_weight(codes.p, scales.p, n, k);
            folded.push_back(std::move(codes));
            folded.push_back(std::move(scales));
        } else {
            folded.push_back(std::move(tmp));
            op.weight = rows_weight(out);
        }
    };
    fold(mtp_eh, mtp_gate);
    for (auto& layer : layers) fold(layer.ctx_inject_proj, layer.ctx_inject_gate);
    for (int i = 0; i < 4; ++i) {
        fold(hops[i].read_up, t("bridge.read_res_scales"), i);
        fold(hops[i].steer_out, t("bridge.steer_scales"), i);
    }
    // Join a hop's eight operands into two projections (one for the hidden input, one for the
    // embedding input) when they share a grouped RowSplit format.
    const auto join_planes = [&](std::initializer_list<const Weight*> ws,
                                 ops::SingleProjectionWeight& out) -> bool {
        const Weight* first = *ws.begin();
        const bool q4 = first->layout == QuantLayout::RowSplit &&
                        first->qtype == QType::Q4_G64_FP16;
        const bool q8 = first->layout == QuantLayout::RowSplit &&
                        first->qtype == QType::Q8_G32_FP16;
        if ((!q4 && !q8) || first->n != 512) { return false; }
        for (const Weight* w : ws) {
            if (w->layout != first->layout || w->qtype != first->qtype || w->n != 512 ||
                w->k != first->k) {
                return false;
            }
        }
        const std::size_t n = 512, m = ws.size(), k = std::size_t(first->k);
        const std::size_t code_row  = q4 ? k / 2 : k;
        const std::size_t scale_row = q4 ? (k / 64) * 2 : (k / 32) * 2;
        const std::size_t codes_bytes = m * n * code_row;
        DeviceBuffer buf(codes_bytes + m * n * scale_row);
        auto* base = static_cast<std::byte*>(buf.p);
        std::size_t i = 0;
        for (const Weight* w : ws) {
            CUDA_CHECK(cudaMemcpyAsync(base + i * n * code_row, w->qdata, n * code_row,
                                       cudaMemcpyDeviceToDevice, nullptr));
            CUDA_CHECK(cudaMemcpyAsync(base + codes_bytes + i * n * scale_row, w->scales,
                                       n * scale_row, cudaMemcpyDeviceToDevice, nullptr));
            ++i;
        }
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        Weight joined        = *first;
        joined.payload       = base;
        joined.payload_bytes = buf.bytes;
        joined.qdata         = base;
        joined.scales        = base + codes_bytes;
        joined.n = joined.shape[0] = joined.padded_shape[0] = static_cast<int>(m * n);
        joined.scale_ne[1]   = joined.n;
        joined.scale_nb[2] = joined.scale_nb[3] = joined.scale_nb[1] * joined.n;
        out                  = ops::SingleProjectionWeight{};
        out.weight           = joined;
        out.policy           = ops::LinearPolicy::A16Only;
        plane_storage.push_back(std::move(buf));
        return true;
    };
    for (auto& hv : hops) {
        const bool qa = join_planes(
            {&hv.prefix_q.weight, &hv.gate_q.weight, &hv.ctx_mod.weight}, hv.q_planes);
        const bool ea = join_planes({&hv.prefix_k.weight, &hv.prefix_v.weight, &hv.adj_v.weight,
                                     &hv.gate_e.weight, &hv.steer_e.weight},
                                    hv.e_planes);
        hv.has_planes = qa && ea;
    }
    innov_down = w("bridge.innov_down.weight");
    innov_up   = w("bridge.innov_up.weight");
    innov_norm = t("bridge.innov_norm.weight");
    spine_norm = t("bridge.spine_norm.weight");
    // The Causal Tail Corrector.
    tail.gate       = w("tail_corrector.gate_proj.weight");
    tail.up         = w("tail_corrector.up_proj.weight");
    tail.down       = w("tail_corrector.down_proj.weight");
    tail.pfx_q      = w("tail_corrector.pfx_q.weight");
    tail.pfx_k      = w("tail_corrector.pfx_k.weight");
    tail.pfx_v      = w("tail_corrector.pfx_v.weight");
    tail.pfx_o      = w("tail_corrector.pfx_o.weight");
    tail.h_norm     = t("tail_corrector.h_norm.weight");
    tail.embed_norm = t("tail_corrector.embed_norm.weight");
    tail.lm_norm    = t("tail_corrector.lm_norm.weight");
    tail.pfx_norm   = t("tail_corrector.pfx_norm.weight");
    {
        const auto& w0 = tail.pfx_q.weight;
        const auto& w1 = tail.pfx_k.weight;
        const auto& w2 = tail.pfx_v.weight;
        const bool rowsplit_q4 = w0.layout == QuantLayout::RowSplit &&
                                 w0.qtype == QType::Q4_G64_FP16 &&
                                 w1.qtype == w0.qtype && w2.qtype == w0.qtype;
        const bool rowsplit_q8 = w0.layout == QuantLayout::RowSplit &&
                                 w0.qtype == QType::Q8_G32_FP16 &&
                                 w1.qtype == w0.qtype && w2.qtype == w0.qtype;
        if ((rowsplit_q4 || rowsplit_q8) && w1.layout == w0.layout && w2.layout == w0.layout &&
            w0.n == w1.n && w1.n == w2.n && w0.k == w1.k && w1.k == w2.k) {
            const std::size_t n = std::size_t(w0.n), k = std::size_t(w0.k);
            const std::size_t code_row = rowsplit_q4 ? k / 2 : k;
            const std::size_t scale_row = rowsplit_q4 ? (k / 64) * 2 : (k / 32) * 2;
            const std::size_t codes_bytes = 3 * n * code_row;
            const std::size_t scales_bytes = 3 * n * scale_row;
            pfx_qkv_storage = DeviceBuffer(codes_bytes + scales_bytes);
            auto* base = static_cast<std::byte*>(pfx_qkv_storage.p);
            const Weight* ws[3] = {&w0, &w1, &w2};
            for (int i = 0; i < 3; ++i) {
                CUDA_CHECK(cudaMemcpyAsync(base + std::size_t(i) * n * code_row, ws[i]->qdata,
                                           n * code_row, cudaMemcpyDeviceToDevice, nullptr));
                CUDA_CHECK(cudaMemcpyAsync(base + codes_bytes + std::size_t(i) * n * scale_row,
                                           ws[i]->scales, n * scale_row,
                                           cudaMemcpyDeviceToDevice, nullptr));
            }
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
            Weight joined = w0;
            joined.payload       = base;
            joined.payload_bytes = codes_bytes + scales_bytes;
            joined.qdata         = base;
            joined.scales        = base + codes_bytes;
            joined.n = joined.shape[0] = joined.padded_shape[0] =
                static_cast<std::int32_t>(3 * n);
            joined.scale_ne[1] = static_cast<std::int32_t>(3 * n);
            joined.scale_nb[2] = joined.scale_nb[3] =
                joined.scale_nb[1] * static_cast<std::int64_t>(3 * n);
            tail.pfx_qkv        = tail.pfx_q;
            tail.pfx_qkv.weight = joined;
            tail.has_pfx_qkv    = true;
        }
    }
    // The query/key normalization and scaling weights, and the RoPE frequencies.
    std::array<float, 32> freq{};
    for (int i = 0; i < 32; ++i) {
        freq[std::size_t(i)] = 1.0F / std::pow(float(c.rope_theta), float(i) / 32.0F);
    }
    const std::int64_t floats = 32 + 5 * (256 + 256 + 4096) + 8 * 49 + 16 * 49;
    derived_storage           = DeviceBuffer(std::size_t(floats) * 4);
    auto* base                = static_cast<float*>(derived_storage.p);
    CUDA_CHECK(cudaMemcpyAsync(base, freq.data(), 32 * 4, cudaMemcpyHostToDevice, nullptr));
    inv_freq        = Tensor(base, DType::FP32, {32});
    std::int64_t at = 32;
    for (int li = 0; li < 5; ++li) {
        q_norm_1p[std::size_t(li)] = Tensor(base + at, DType::FP32, {256});
        at += 256;
        k_norm_1p[std::size_t(li)] = Tensor(base + at, DType::FP32, {256});
        at += 256;
        q_scale_1p[std::size_t(li)] = Tensor(base + at, DType::FP32, {256, 16});
        at += 4096;
    }
    // The ALiBi biases: slope_h * max(i - j, 0) over the block's seven columns.
    std::array<float, 8 * 49> alibi_q{};
    for (int head = 0; head < 8; ++head) {
        const float slope = -0.25F * std::pow(2.0F, float(head) / 7.0F);
        for (int i = 0; i < 7; ++i) {
            for (int j = 0; j < 7; ++j) {
                alibi_q[std::size_t(head * 49 + i * 7 + j)] = slope * float(std::max(i - j, 0));
            }
        }
    }
    std::array<float, 16 * 49> alibi_t{};
    for (int head = 0; head < 16; ++head) {
        const float slope = -0.25F * std::pow(2.0F, float(head) / 15.0F);
        for (int i = 0; i < 7; ++i) {
            for (int j = 0; j < 7; ++j) {
                alibi_t[std::size_t(head * 49 + i * 7 + j)] = slope * float(std::max(i - j, 0));
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(base + at, alibi_q.data(), alibi_q.size() * 4,
                               cudaMemcpyHostToDevice, nullptr));
    qsp_alibi = Tensor(base + at, DType::FP32, {49, 8});
    at += 8 * 49;
    CUDA_CHECK(cudaMemcpyAsync(base + at, alibi_t.data(), alibi_t.size() * 4,
                               cudaMemcpyHostToDevice, nullptr));
    tail_alibi = Tensor(base + at, DType::FP32, {49, 16});
    at += 16 * 49;
    for (int li = 0; li < 5; ++li) {
        const std::string p = "layers." + std::to_string(li) + ".qsa_reader.";
        detail::add_one_fp32(t(p + "q_norm.weight"), q_norm_1p[std::size_t(li)], nullptr);
        detail::add_one_fp32(t(p + "k_norm.weight"), k_norm_1p[std::size_t(li)], nullptr);
        detail::add_one_fp32(t(p + "q_scale"), q_scale_1p[std::size_t(li)], nullptr);
    }
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
}

DSpine2Runtime::DSpine2Runtime(const Model& model, DSpine2Target target, std::uint32_t max_context,
                               std::int32_t max_batch, std::int32_t max_width)
    : model_(model), target_(std::move(target)), plan_(std::make_unique<Plan>(model)),
      max_context_(max_context), max_batch_(max_batch), max_width_(max_width) {
    const Config& c = model_.config();
    require(c.version == 2, "the runtime is the version-2 drafter's");
    require(max_batch_ >= 1 && max_batch_ <= 8, "at most eight rows a call");
    require(max_width_ >= 2 && std::uint32_t(max_width_) <= c.block_size,
            "a block of 2..block_size columns");
}

void DSpine2Runtime::bind(DSpine2Target target) {
    const Config& c = model_.config();
    target_         = std::move(target);
    require(target_.hidden == c.hidden_size && target_.vocab == c.vocab_size,
            "the target's hidden width and vocabulary");
    require(target_.embed != nullptr &&
                (target_.lm_head != nullptr ||
                 target_.head_q8.qdata != nullptr || target_.head_q4.qdata != nullptr),
            "the target's token rows and head rows");
    require(target_.domain >= 16 && std::uint32_t(target_.domain) <= target_.vocab,
            "the candidates' vocabulary");
    require(target_.requests == 1 && target_.qsa_layers == 5 &&
                (target_.embed_rows != nullptr || target_.embed_q8.qdata != nullptr ||
                 target_.embed_q4.qdata != nullptr) &&
                target_.selections.data,
            "expected five QSA layers on a single sequence");
    for (int i = 0; i < 2; ++i) {
        const auto& s = target_.gdn[i].recurrent;
        require(s.data && s.dtype == DType::FP32 && s.ne[0] == 128 && s.ne[1] == 128 &&
                    s.ne[2] == 32,
                "expected FP32 GDN state with 32 value heads");
    }
}

DSpine2Runtime::~DSpine2Runtime() = default;

std::size_t DSpine2Runtime::derived_bytes() const noexcept {
    std::size_t bytes = plan_->aux_norms_storage.bytes + plan_->derived_storage.bytes +
                        plan_->pfx_qkv_storage.bytes;
    for (const auto& buffer : plan_->folded) { bytes += buffer.bytes; }
    for (const auto& buffer : plan_->plane_storage) { bytes += buffer.bytes; }
    return bytes;
}

void DSpine2Runtime::materialize(const DSpine2ContextCall& call, WorkspaceArena& work,
                                 cudaStream_t stream) const {
    const std::int32_t w = call.features.ne[1], b = call.features.ne[2];
    require(w > 0 && b > 0 && b <= max_batch_ && call.counts.dtype == DType::I32 &&
                call.lanes.dtype == DType::I32 && call.positions.dtype == DType::I32,
            "the context call's geometry");
    (void)work;
    require(b == 1 && call.features.ne[0] == 8 * 2048 && w <= target_.selections.ne[2],
            "expected a single captured target run");
    detail::commit_target(call.features, call.positions, call.counts, target_.selections,
                          target_.h_prev, target_.aux_prev, target_.bnd_x[0], target_.bnd_x[1],
                          target_.bnd_valid, target_.qsa_slots, target_.qsa_cnts, stream);
}

void DSpine2Runtime::propose(const DSpine2ProposalCall& call, WorkspaceArena& work,
                             cudaStream_t stream) const {
    const Config& c      = model_.config();
    const Plan& p        = *plan_;
    const std::int32_t b = call.batch;
    const std::int32_t h = dim(c.hidden_size);
    const float eps      = c.rms_norm_eps;
    require(b == 1 && call.width >= 2 && call.width <= max_width_ && call.configs &&
                call.candidates.ne[0] == 1024 && call.proposal_q.ne[0] == 1024 &&
                call.confidence.data,
            "the proposal's geometry");
    nvtx::ScopedRange range(nvtx::Name::DFlashProposal, nvtx::Category::DFlash,
                            static_cast<std::uint64_t>(b));
    const bool head_is_q4  = target_.head_q4.qdata != nullptr;
    const bool head_is_q8  = !head_is_q4 && target_.head_q8.qdata != nullptr;
    const bool embed_is_q4 = target_.embed_q4.qdata != nullptr;
    const bool embed_is_q8 = !embed_is_q4 && target_.embed_q8.qdata != nullptr;
    auto scope = work.scope();
    static const bool trace = std::getenv("NINFER_DSPINE_TRACE") != nullptr;
    auto trace_last = std::chrono::steady_clock::now();
    const auto tick = [&](const char* stage) {
        if (!trace) { return; }
        cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &capturing) == cudaSuccess &&
            capturing != cudaStreamCaptureStatusNone) {
            return;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto now = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[dspine-stage] %-8s %6.2f ms\n", stage,
                     std::chrono::duration<double, std::milli>(now - trace_last).count());
        trace_last = now;
    };

    // 1. The entry: the previous round's state and the anchor's token row.
    Tensor valid       = work.alloc(DType::U8, {b});
    Tensor h_prev_rows = work.alloc(DType::BF16, {h, b});
    Tensor aux_rows    = work.alloc(DType::BF16, {5 * h, b});
    detail::entry_stage(call.lanes, call.frontiers, target_.h_prev, target_.aux_prev, h_prev_rows,
                        aux_rows, valid, static_cast<std::int32_t>(target_.requests), stream);
    tick("e0");
    Tensor taps6 = work.alloc(DType::BF16, {6 * h, b});
    CUDA_CHECK(cudaMemcpyAsync(taps6.data, aux_rows.data, aux_rows.bytes(),
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint16_t*>(taps6.data) + 5 * h, h_prev_rows.data,
                               h_prev_rows.bytes(), cudaMemcpyDeviceToDevice, stream));
    Tensor e = work.alloc(DType::BF16, {h, b});
    ops::embedding(call.anchors, *target_.embed, e, stream);
    tick("e1");
    Tensor aux_cat = work.alloc(DType::BF16, {5 * h, b});
    detail::aux5_rmsnorm(aux_rows.view({h, 5, b}), valid, p.aux_norms, eps, aux_cat, stream);
    tick("e2");
    Tensor aux_lat = work.alloc(DType::BF16, {512, b});
    project(p.aux_down, aux_cat, aux_lat, work, stream);
    detail::silu_inplace(aux_lat, stream);
    tick("e3");
    {
        auto branch = work.scope();
        Tensor up   = work.alloc(DType::BF16, {h, b});
        project(p.aux_up, aux_lat, up, work, stream);
        ops::residual_add(up, h_prev_rows, stream);
    }
    tick("EA");
    // The dual normalization and the packed entry projections.
    Tensor mtp_cat = work.alloc(DType::BF16, {2 * h, b});
    Tensor si_cat  = work.alloc(DType::BF16, {2 * h, b});
    Tensor anc_rms = work.alloc(DType::FP32, {b});
    detail::entry_dual_eh_norm(e, h_prev_rows, valid, p.mtp_ew, p.mtp_hw, p.si_ew, p.si_hw, eps,
                               mtp_cat, si_cat, anc_rms, stream);
    Tensor mtp_delta = work.alloc(DType::BF16, {h, b});
    {
        auto branch = work.scope();
        project(p.mtp_eh, mtp_cat, mtp_delta, work, stream);
    }
    Tensor si_lat = work.alloc(DType::BF16, {3072, b});
    {
        auto branch = work.scope();
        project(p.si_down, si_cat, si_lat, work, stream);
        detail::silu_inplace(si_lat, stream);
    }
    tick("e4");
    Tensor tail_delta = work.alloc(DType::BF16, {6 * h, b});
    detail::slot_bmm(si_lat.view({512, 6, b}), p.si_up, tail_delta, stream);
    tick("EB");
    Tensor base_ctx = work.alloc(DType::BF16, {h, b});
    project(p.context_proj, taps6, base_ctx, work, stream);
    Tensor probs = work.alloc(DType::FP32, {6, 5});
    detail::softmax_transpose(p.fusion_weights, probs, stream);
    Tensor raw_ctx = work.alloc(DType::BF16, {h, 5 * b});
    detail::taps6_fusion(taps6.view({h, 6, b}), probs, &base_ctx, raw_ctx, stream);
    Tensor ctx5_n = work.alloc(DType::BF16, {h, 5 * b});
    ops::rmsnorm(raw_ctx, p.context_norm, eps, false, ctx5_n, stream);
    std::array<Tensor, 5> ctx_delta{};
    for (int tap = 0; tap < 5; ++tap) {
        ctx_delta[std::size_t(tap)] = work.alloc(DType::BF16, {h, b});
        auto branch                 = work.scope();
        project(p.layers[std::size_t(tap)].ctx_inject_proj, ctx5_n.slice(1, tap * b, b),
                ctx_delta[std::size_t(tap)], work, stream);
    }
    tick("EC");
    // The block's first hidden and normalized rows.
    Tensor h_rows  = work.alloc(DType::BF16, {h, 7, b});
    Tensor hn_rows = work.alloc(DType::BF16, {h, 7, b});
    detail::slot_init_assemble(e, mtp_delta, tail_delta, p.si_embed, anc_rms, valid, ctx_delta[0],
                               p.layers.front().input_norm, eps, h_rows, hn_rows, stream);

    tick("entry");
    // 2. The five-layer backbone: QSA reader, CLSM GDN reader, dense SwiGLU, QSP bridge hop.
    const std::int32_t rows = 7 * b;
    Tensor state            = h_rows.view({h, rows});
    Tensor normed           = hn_rows.view({h, rows});
    Tensor state_blocks     = state.view({h, 7, b});
    Tensor normed_blocks    = normed.view({h, 7, b});
    Tensor q_steer;   // the QSP hop's steer, empty before the first hop
    Tensor u_spine;   // the QSP spine state, empty before the first hop
    Tensor e_in_last; // the last hop's predicted token rows
    for (int li = 0; li < 5; ++li) {
        const Plan::Layer& l  = p.layers[std::size_t(li)];
        const bool last       = li == 4;
        const bool has_bridge = c.enable_qsp_bridge && !last;
        const auto sub_tick = [&](const char* tag) {
            if (!trace) { return; }
            char sub[16];
            std::snprintf(sub, sizeof(sub), "L%d%s", li, tag);
            tick(sub);
        };
        // 2A. The attention branch's dynamic convolution.
        Tensor ak = work.alloc(DType::BF16, {512, rows});
        project(l.attn_conv_proj, normed, ak, work, stream);
        Tensor ak_blocks      = ak.view({512, 7, b});
        Tensor hn_conv        = work.alloc(DType::BF16, {h, rows});
        Tensor hq             = work.alloc(DType::BF16, {h, rows});
        Tensor hkv            = work.alloc(DType::BF16, {h, rows});
        Tensor hn_conv_blocks = hn_conv.view({h, 7, b});
        Tensor hq_blocks      = hq.view({h, 7, b});
        Tensor hkv_blocks     = hkv.view({h, 7, b});
        const bool has_steer  = q_steer.data != nullptr;
        Tensor steer_blocks;
        if (has_steer) { steer_blocks = q_steer.view({h, 7, b}); }
        detail::conv2_prep(normed_blocks, ak_blocks, l.attn_conv_base, steer_blocks, has_steer,
                           hn_conv_blocks, hq_blocks, hkv_blocks, stream);
        const Tensor& q_source  = has_steer ? hq : hn_conv;
        const Tensor& kv_source = has_steer ? hkv : hn_conv;
        sub_tick("A");
        // 2B. The QSA reader over the target's selected pages.
        require(target_.qsa[std::size_t(li)].k_pages.data != nullptr,
                "the target's QSA pages of drafter layer " + std::to_string(li));
        const auto& qsa = target_.qsa[std::size_t(li)];
        const std::int32_t table_stride =
            qsa.block_table.ne[0] / static_cast<std::int32_t>(target_.requests);
        Tensor qkv_q = work.alloc(DType::BF16, {8192, rows});
        project(l.q_proj, q_source, qkv_q, work, stream);
        Tensor k_buf = work.alloc(DType::BF16, {512, rows});
        project(l.k_proj, kv_source, k_buf, work, stream);
        Tensor v_buf = work.alloc(DType::BF16, {512, rows});
        project(l.v_proj, kv_source, v_buf, work, stream);
        Tensor q_grp = work.alloc(DType::BF16, {b, 2, 56, 256});
        Tensor k_blk = work.alloc(DType::BF16, {b, 2, 7, 256});
        Tensor v_blk = work.alloc(DType::BF16, {b, 2, 7, 256});
        detail::qsa_qkv_exact_prep(qkv_q, k_buf, v_buf, call.frontiers, p.inv_freq,
                                   p.q_norm_1p[std::size_t(li)], p.q_scale_1p[std::size_t(li)],
                                   p.k_norm_1p[std::size_t(li)], q_grp, k_blk, v_blk, eps, stream);
        sub_tick("B1");
        constexpr std::int32_t kSplit = 16;
        Tensor o_part                 = work.alloc(DType::FP32, {b * 2 * kSplit, 56, 256});
        Tensor lse_part               = work.alloc(DType::FP32, {b * 2 * kSplit, 56});
        {
        auto scratch = work.scope();
        Tensor keys = qsa.k_pages, values = qsa.v_pages, table = qsa.block_table;
        if (qsa.k_scale.data) {
            keys = work.alloc(DType::BF16, {256,64,2,32});
            values = work.alloc(DType::BF16, {256,64,2,32});
            detail::gather_rk8v4(qsa.k_pages, qsa.v_pages, qsa.k_scale, qsa.v_scale, table,
                                 target_.qsa_slots, target_.qsa_cnts, li, keys, values, stream);
            table = {};
        }
        detail::qsa_splitk_flash(q_grp, keys, values, table, table_stride,
                                 target_.qsa_slots, target_.qsa_cnts, li,
                                 static_cast<std::int32_t>(target_.requests), call.lanes,
                                  qsa.page_tokens, qsa.kv_heads, o_part, lse_part, kSplit, stream);
        }
        sub_tick("B2");
        Tensor ao_heads  = work.alloc(DType::BF16, {4096, rows});
        Tensor qsa_stats = work.alloc(DType::FP32, {32, rows});
        detail::qsa_combine_blk7_sink_gate(q_grp, k_blk, v_blk, qkv_q, o_part, lse_part, l.sink,
                                           ao_heads, qsa_stats, kSplit, b, 2, 8, 8192, stream);
        Tensor ao = work.alloc(DType::BF16, {h, rows});
        project(l.o_proj, ao_heads, ao, work, stream);
        sub_tick("B");
        // 2C. The CLSM GDN reader (a layer with a GDN), or the reader's output adaptor.
        if (l.has_gdn) {
            const auto& gd = target_.gdn[l.bnd_index];
            require(gd.recurrent.data != nullptr,
                    "the target GDN state of drafter layer " + std::to_string(li));
            constexpr std::int32_t kKeyHeads = 16, kValueHeads = 32;
            const std::int32_t k_dim = kKeyHeads * 128, v_dim = kValueHeads * 128;
            const bool wy = li >= 3;
            Tensor q_d    = work.alloc(DType::BF16, {k_dim, rows});
            project(l.gdn.q_proj, q_source, q_d, work, stream);
            Tensor kv    = work.alloc(DType::BF16, {wy ? k_dim + v_dim : 1, rows});
            Tensor z_buf = work.alloc(DType::BF16, {v_dim, rows});
            Tensor a_buf, b_buf;
            if (wy) {
                project(l.gdn.kv_proj, hn_conv, kv, work, stream);
                project(l.gdn.in_proj_z, hn_conv, z_buf, work, stream);
                a_buf = work.alloc(DType::BF16, {32, rows});
                project(l.gdn.in_proj_a, hn_conv, a_buf, work, stream);
                b_buf = work.alloc(DType::BF16, {32, rows});
                project(l.gdn.in_proj_b, hn_conv, b_buf, work, stream);
            } else {
                project(l.gdn.in_proj_z, hn_conv, z_buf, work, stream);
                a_buf = z_buf.slice(0, 0, 32);
                b_buf = a_buf;
            }
            Tensor q_hv          = work.alloc(DType::FP32, {b, kValueHeads, 7, 128});
            Tensor k_hv          = work.alloc(DType::FP32, {b, kValueHeads, 7, 128});
            Tensor v_hv          = work.alloc(DType::FP32, {b, kValueHeads, 7, 128});
            Tensor g_buf         = work.alloc(DType::FP32, {b, kValueHeads, 7});
            Tensor beta_buf      = work.alloc(DType::FP32, {b, kValueHeads, 7});
            const auto& boundary = target_.bnd_x[l.bnd_index];
            Tensor bq            = work.alloc(DType::BF16, {2048, 3});
            project(l.gdn.q_proj, boundary.view({2048, 3}), bq, work, stream);
            Tensor projected = work.alloc(DType::BF16, {8192, 3});
            CUDA_CHECK(cudaMemcpy2DAsync(projected.data, 8192 * 2, bq.data, 2048 * 2, 2048 * 2, 3,
                                         cudaMemcpyDeviceToDevice, stream));
            if (wy) {
                Tensor bkv = work.alloc(DType::BF16, {6144, 3});
                project(l.gdn.kv_proj, boundary.view({2048, 3}), bkv, work, stream);
                CUDA_CHECK(cudaMemcpy2DAsync(static_cast<std::uint16_t*>(projected.data) + 2048,
                                             8192 * 2, bkv.data, 6144 * 2, 6144 * 2, 3,
                                             cudaMemcpyDeviceToDevice, stream));
            }
            detail::gdn_conv4_prep(q_d, kv, a_buf, b_buf, projected, target_.bnd_valid,
                                   l.gdn.conv_q, l.gdn.conv_kv, l.gdn.dt_bias, l.gdn.a_log, q_hv,
                                   k_hv, v_hv, g_buf, beta_buf, kKeyHeads, kValueHeads, wy, stream);
            Tensor gdn_out = work.alloc(DType::BF16, {v_dim, rows});
            detail::gdn_state_wy7(q_hv, k_hv, v_hv, g_buf, beta_buf, z_buf, gd.recurrent,
                                  call.lanes, valid, l.gdn.norm, gdn_out, 0, wy, stream);
            sub_tick("C1");
            Tensor go = work.alloc(DType::BF16, {h, rows});
            project(l.gdn.out_proj, gdn_out, go, work, stream);
            sub_tick("C2");
            // The context adaptor of the reader's output.
            Tensor adapt = work.alloc(DType::BF16, {256, rows});
            project(l.o_adapt_down, ao, adapt, work, stream);
            detail::silu_inplace(adapt, stream);
            Tensor adapt_up = work.alloc(DType::BF16, {h, rows});
            project(l.o_adapt_up, adapt, adapt_up, work, stream);
            ops::residual_add(adapt_up, ao, stream);
            // The CLSM gate: the selection latent and the dynamic scale of the reader's output.
            Tensor h_proj = work.alloc(DType::BF16, {128, rows});
            ops::linear(hn_conv, l.clsm.h_down.weight, h_proj, l.clsm.h_down.policy, work, stream);
            Tensor lat_g = work.alloc(DType::BF16, {128, rows});
            detail::clsm_latent(qsa_stats, l.clsm.s_down, l.clsm.s_down_bias, h_proj, lat_g,
                                stream);
            Tensor dyn = work.alloc(DType::BF16, {h, rows});
            project(l.clsm.gate_up, lat_g, dyn, work, stream);
            detail::clsm_gate_apply_add(ao, go, dyn, l.clsm.base_scale, stream);
        } else {
            Tensor adapt = work.alloc(DType::BF16, {256, rows});
            project(l.o_adapt_down, ao, adapt, work, stream);
            detail::silu_inplace(adapt, stream);
            Tensor adapt_up = work.alloc(DType::BF16, {h, rows});
            project(l.o_adapt_up, adapt, adapt_up, work, stream);
            ops::residual_add(adapt_up, ao, stream);
        }
        sub_tick("C");
        // 2D. The attention convolution's finish, residual and post-attention norm.
        detail::conv2_finish(ao.view({h, 7, b}), ak_blocks, l.attn_conv_base, state_blocks,
                             Tensor{}, false, l.post_norm, true, eps, state_blocks, normed_blocks,
                             stream);
        sub_tick("D");
        // 2E. The MLP branch's dynamic convolution and dense SwiGLU.
        Tensor mk = work.alloc(DType::BF16, {512, rows});
        project(l.mlp_conv_proj, normed, mk, work, stream);
        Tensor mk_blocks       = mk.view({512, 7, b});
        Tensor hn_conv2        = work.alloc(DType::BF16, {h, rows});
        Tensor hn_conv2_blocks = hn_conv2.view({h, 7, b});
        detail::conv2_prep(normed_blocks, mk_blocks, l.mlp_conv_base, Tensor{}, false,
                           hn_conv2_blocks, hn_conv2_blocks, hn_conv2_blocks, stream);
        sub_tick("E1");
        Tensor gate = work.alloc(DType::BF16, {6144, rows});
        Tensor up   = work.alloc(DType::BF16, {6144, rows});
        project(l.mlp_gate, hn_conv2, gate, work, stream);
        project(l.mlp_up, hn_conv2, up, work, stream);
        Tensor act = work.alloc(DType::BF16, {6144, rows});
        ops::silu_mul(gate, up, act, stream);
        sub_tick("E2");
        Tensor mo = work.alloc(DType::BF16, {h, rows});
        project(l.mlp_down, act, mo, work, stream);
        if (has_bridge) {
            detail::conv2_finish(mo.view({h, 7, b}), mk_blocks, l.mlp_conv_base, state_blocks,
                                 Tensor{}, false, p.final_norm, false, eps, state_blocks,
                                 normed_blocks, stream);
        } else if (!last) {
            detail::conv2_finish(mo.view({h, 7, b}), mk_blocks, l.mlp_conv_base, state_blocks,
                                 ctx_delta[std::size_t(li + 1)], true,
                                 p.layers[std::size_t(li + 1)].input_norm, true, eps, state_blocks,
                                 normed_blocks, stream);
        } else {
            detail::conv2_finish(mo.view({h, 7, b}), mk_blocks, l.mlp_conv_base, state_blocks,
                                 Tensor{}, false, p.final_norm, true, eps, state_blocks,
                                 normed_blocks, stream);
        }
        sub_tick("E");
        // 2F. The QSP bridge hop into the next layer.
        if (has_bridge) {
            const Plan::Hop& hv      = p.hops[std::size_t(li)];
            const std::int32_t cols6 = 6 * b;
            // The hop's read: the first six columns normalized, gated down and up.
            Tensor hq7 = work.alloc(DType::BF16, {h, rows});
            ops::rmsnorm(state, hv.read_norm, eps, false, hq7, stream);
            Tensor hq_n = work.alloc(DType::BF16, {h, cols6});
            detail::take_columns(hq7.view({h, 7, b}), hq_n, 6, stream);
            Tensor read_gate = work.alloc(DType::BF16, {384, cols6});
            project(hv.read_gate, hq_n, read_gate, work, stream);
            Tensor read_up = work.alloc(DType::BF16, {384, cols6});
            project(hv.read_down, hq_n, read_up, work, stream);
            Tensor read_act = work.alloc(DType::BF16, {384, cols6});
            ops::silu_mul(read_gate, read_up, read_act, stream);
            Tensor hq_up = work.alloc(DType::BF16, {h, cols6});
            project(hv.read_up, read_act, hq_up, work, stream);
            ops::residual_add(hq_up, hq_n, stream);
            sub_tick("F0");
            Tensor h_q = hq_n;
            // The core and dynamic cluster logits, the joint softmax and the predicted rows.
            Tensor core_logits = work.alloc(DType::FP32, {8192, cols6});
            if (head_is_q4) {
                detail::gather_dot_2d_q4(h_q, target_.head_q4.qdata, target_.head_q4.scales,
                                         target_.head_q4.n, p.core_ids, core_logits, stream);
            } else if (head_is_q8) {
                detail::gather_dot_2d_q8(h_q, target_.head_q8.qdata, target_.head_q8.scales,
                                         target_.head_q8.n, p.core_ids, core_logits, stream);
            } else {
                detail::gather_dot_2d(h_q, *target_.lm_head, p.core_ids, core_logits, stream);
            }
            sub_tick("G1");
            Tensor router = work.alloc(DType::BF16, {1024, cols6});
            project(hv.router, h_q, router, work, stream);
            Tensor top_c = work.alloc(DType::I32, {2, cols6});
            detail::topk2(router, top_c, stream);
            Tensor dyn_ids = work.alloc(DType::I32, {512, cols6});
            Tensor dyn_nov = work.alloc(DType::U8, {512, cols6});
            detail::dyn_cluster_ids(top_c, p.cluster_token_ids, p.cluster_is_novel, dyn_ids,
                                    dyn_nov, stream);
            Tensor dyn_logits = work.alloc(DType::FP32, {512, cols6});
            if (head_is_q4) {
                detail::gather_dot_2d_q4_masked(h_q, target_.head_q4.qdata, target_.head_q4.scales,
                                                target_.head_q4.n, dyn_ids, dyn_nov, -1.0e9F,
                                                dyn_logits, stream);
            } else if (head_is_q8) {
                detail::gather_dot_2d_q8_masked(h_q, target_.head_q8.qdata, target_.head_q8.scales,
                                                target_.head_q8.n, dyn_ids, dyn_nov, -1.0e9F,
                                                dyn_logits, stream);
            } else {
                detail::gather_dot_2d_masked(h_q, *target_.lm_head, dyn_ids, dyn_nov, -1.0e9F,
                                             dyn_logits, stream);
            }
            Tensor p_core = work.alloc(DType::BF16, {8192, cols6});
            Tensor p_dyn  = work.alloc(DType::BF16, {512, cols6});
            detail::qsp_core_dyn_softmax(core_logits, dyn_logits, hv.beta, p_core, p_dyn, stream);
            sub_tick("G2");
            Tensor e_pred = work.alloc(DType::BF16, {h, cols6});
            Tensor wg_scratch = work.alloc(DType::FP32, {32, cols6, h});
            CUDA_CHECK(cudaMemsetAsync(e_pred.data, 0, e_pred.bytes(), stream));
            if (embed_is_q4) {
                detail::weighted_gather_acc_q4(p_core, target_.embed_q4.qdata,
                                               target_.embed_q4.scales, p.core_ids, e_pred,
                                               wg_scratch, false, stream);
                detail::weighted_gather_acc_q4(p_dyn, target_.embed_q4.qdata,
                                               target_.embed_q4.scales, dyn_ids, e_pred,
                                               wg_scratch, true, stream);
            } else if (embed_is_q8) {
                detail::weighted_gather_acc_q8(p_core, target_.embed_q8.qdata,
                                               target_.embed_q8.scales, p.core_ids, e_pred,
                                               wg_scratch, false, stream);
                detail::weighted_gather_acc_q8(p_dyn, target_.embed_q8.qdata,
                                               target_.embed_q8.scales, dyn_ids, e_pred,
                                               wg_scratch, true, stream);
            } else {
                detail::weighted_gather_acc(p_core, *target_.embed_rows, p.core_ids, e_pred,
                                            wg_scratch, false, stream);
                detail::weighted_gather_acc(p_dyn, *target_.embed_rows, dyn_ids, e_pred,
                                            wg_scratch, true, stream);
            }
            sub_tick("G3");
            Tensor e_in = work.alloc(DType::BF16, {h, 7, b});
            detail::assemble_anchor_columns(e.view({h, b}), e_pred, e_in, stream);
            e_in_last = e_in;
            sub_tick("F1");
            // The spine's operands, one projection a plane.
            Tensor en7 = work.alloc(DType::BF16, {h, rows});
            ops::rmsnorm(e_in.view({h, rows}), hv.emb_norm, eps, false, en7, stream);
            Tensor hn7 = work.alloc(DType::BF16, {h, rows});
            ops::rmsnorm(state, hv.state_norm, eps, false, hn7, stream);
            Tensor u_next        = work.alloc(DType::FP32, {512, 7, b});
            Tensor u_mod         = work.alloc(DType::BF16, {512, 7, b});
            Tensor steer_in      = work.alloc(DType::BF16, {1024, 7, b});
            if (hv.has_planes) {
                Tensor q_planes = work.alloc(DType::BF16, {3 * 512, rows});
                project(hv.q_planes, hn7, q_planes, work, stream);
                Tensor e_planes = work.alloc(DType::BF16, {5 * 512, rows});
                project(hv.e_planes, en7, e_planes, work, stream);
                detail::qsp_spine7_planes(q_planes, e_planes, p.qsp_alibi, hv.gate_bias, hv.rec_bias,
                                          u_spine, u_next, u_mod, &steer_in, li > 0, stream);
            } else {
                const auto plane_out = [&](const ops::SingleProjectionWeight& weight,
                                           const Tensor& x) {
                    Tensor out = work.alloc(DType::BF16, {512, rows});
                    project(weight, x, out, work, stream);
                    return out;
                };
                const Tensor pfx_q   = plane_out(hv.prefix_q, hn7);
                const Tensor gate_q  = plane_out(hv.gate_q, hn7);
                const Tensor ctx     = plane_out(hv.ctx_mod, hn7);
                const Tensor pfx_k   = plane_out(hv.prefix_k, en7);
                const Tensor pfx_v   = plane_out(hv.prefix_v, en7);
                const Tensor adj     = plane_out(hv.adj_v, en7);
                const Tensor gate_e  = plane_out(hv.gate_e, en7);
                const Tensor steer_e = plane_out(hv.steer_e, en7);
                detail::qsp_spine7(pfx_q, gate_q, ctx, pfx_k, pfx_v, adj, gate_e, steer_e,
                                   p.qsp_alibi, hv.gate_bias, hv.rec_bias, u_spine, u_next, u_mod,
                                   &steer_in, li > 0, stream);
            }
            u_spine      = u_next;
            sub_tick("F2");
            Tensor wproj = work.alloc(DType::BF16, {h, rows});
            project(hv.write_proj, u_mod.view({512, rows}), wproj, work, stream);
            detail::qsp_write_back(state, wproj, ctx_delta[std::size_t(li + 1)], valid,
                                   p.layers[std::size_t(li + 1)].input_norm, hv.write_scale, eps,
                                   state, normed, true, true, stream);
            Tensor steer = work.alloc(DType::BF16, {h, rows});
            project(hv.steer_out, steer_in.view({1024, rows}), steer, work, stream);

            q_steer = steer;
            sub_tick("F3");
        }
        {
            char name[16];
            std::snprintf(name, sizeof(name), "layer%d", li);
            tick(name);
        }
    }
    // 3. The pass-1 head and its top-k shortlist.
    const Weight head_weight =
        (head_is_q4 || head_is_q8) ? Weight{} : rows_weight(*target_.lm_head);
    const Weight& pass1_weight =
        head_is_q4 ? target_.head_q4 : (head_is_q8 ? target_.head_q8 : head_weight);
    Tensor p1_logits = work.alloc(DType::BF16, {static_cast<std::int32_t>(target_.vocab), rows});
    ops::linear(normed, pass1_weight, p1_logits, ops::LinearPolicy::A16Only, work, stream);
    tick("p1gemv");
    const std::int32_t k_cand = 1024;
    Tensor p1_ids             = work.alloc(DType::I32, {k_cand, rows});
    Tensor partial            = work.alloc(DType::I64, {243 * 8, rows});
    detail::fast_vocab_topk(p1_logits, p1_ids, partial, target_.domain, stream);
    tick("pass1");
    // 4. The Causal Tail Corrector's seven-step walk: the block's own pfx attention per step,
    // the target head over its 1024 candidates, and the next step's token.
    const std::int32_t tail_heads = 16;
    Tensor k_plane                = work.alloc(DType::FP32, {128 * 7 * tail_heads, b});
    Tensor v_plane                = work.alloc(DType::FP32, {128 * 7 * tail_heads, b});
    Tensor cur_tok                = work.alloc(DType::I32, {b});
    CUDA_CHECK(
        cudaMemcpyAsync(cur_tok.data, call.anchors.data, b * 4, cudaMemcpyDeviceToDevice, stream));

    CUDA_CHECK(cudaMemsetAsync(call.confidence.data, 0, call.confidence.bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(call.proposal_q.data, 0, call.proposal_q.bytes(), stream));
    Tensor temps  = work.alloc(DType::FP32, {b});
    Tensor top_ks = work.alloc(DType::I32, {b});
    Tensor top_ps = work.alloc(DType::FP32, {b});
    Tensor min_ps = work.alloc(DType::FP32, {b});
    Tensor greedy = work.alloc(DType::U8, {b});
    detail::sampling_params(call.configs, temps, top_ks, top_ps, min_ps, greedy, stream);
    for (int step = 0; step < call.width - 1; ++step) {
        auto step_scope = work.scope();
        Tensor h_col    = work.alloc(DType::BF16, {h, b});
        detail::take_column(normed_blocks, h_col, step, stream);
        Tensor e_rows = work.alloc(DType::BF16, {h, b});
        ops::embedding(cur_tok, *target_.embed, e_rows, stream);
        Tensor w_rows = work.alloc(DType::BF16, {h, b});
        if (head_is_q4) {
            detail::embedding_q4_g64(cur_tok, target_.head_q4.qdata, target_.head_q4.scales,
                                     target_.head_q4.n, h, w_rows, stream);
        } else if (head_is_q8) {
            detail::embedding_q8_g32(cur_tok, target_.head_q8.qdata, target_.head_q8.scales,
                                     target_.head_q8.n, h, w_rows, stream);
        } else {
            ops::embedding(cur_tok, head_weight, w_rows, stream);
        }
        Tensor innovation = work.alloc(DType::BF16, {2560, b});
        detail::innovation(e_rows, e_in_last, u_spine, step, p.innov_norm, p.spine_norm, innovation,
                           stream);
        tick("t1");
        Tensor latent = work.alloc(DType::BF16, {384, b});
        project(p.innov_down, innovation, latent, work, stream);
        detail::silu_inplace(latent, stream);
        Tensor delta = work.alloc(DType::BF16, {h, b});
        project(p.innov_up, latent, delta, work, stream);
        ops::residual_add(delta, h_col, stream);
        Tensor cat = work.alloc(DType::BF16, {3 * h, b});
        detail::tail_norm_cat(h_col, e_rows, w_rows, p.tail.h_norm, p.tail.embed_norm,
                              p.tail.lm_norm, eps, cat, stream);
        tick("t2");
        Tensor gate = work.alloc(DType::BF16, {2048, b});
        project(p.tail.gate, cat, gate, work, stream);
        Tensor up = work.alloc(DType::BF16, {2048, b});
        project(p.tail.up, cat, up, work, stream);
        Tensor sw = work.alloc(DType::BF16, {2048, b});
        ops::silu_mul(gate, up, sw, stream);
        tick("t3");
        Tensor sw_delta = work.alloc(DType::BF16, {h, b});
        project(p.tail.down, sw, sw_delta, work, stream);
        Tensor m_buf = work.alloc(DType::BF16, {h, b});
        Tensor mn    = work.alloc(DType::BF16, {h, b});
        detail::add_and_rmsnorm(h_col, sw_delta, p.tail.pfx_norm, eps, m_buf, mn, stream);
        tick("t4");
        Tensor qkv = work.alloc(DType::BF16, {3 * h, b});
        if (p.tail.has_pfx_qkv) {
            project(p.tail.pfx_qkv, mn, qkv, work, stream);
        } else {
            Tensor q     = work.alloc(DType::BF16, {h, b});
            Tensor k_row = work.alloc(DType::BF16, {h, b});
            Tensor v_row = work.alloc(DType::BF16, {h, b});
            project(p.tail.pfx_q, mn, q, work, stream);
            project(p.tail.pfx_k, mn, k_row, work, stream);
            project(p.tail.pfx_v, mn, v_row, work, stream);
            const std::size_t plane_bytes = std::size_t(h) * std::size_t(b) * 2;
            CUDA_CHECK(
                cudaMemcpyAsync(qkv.data, q.data, plane_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(qkv.data) + plane_bytes, k_row.data,
                                       plane_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(qkv.data) + 2 * plane_bytes,
                                       v_row.data, plane_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        tick("t5");
        Tensor ao = work.alloc(DType::BF16, {h, b});
        detail::pfx7_kv_store_and_attn(qkv, k_plane, v_plane, p.tail_alibi, ao, step, stream);
        tick("t6");
        Tensor pfx_delta = work.alloc(DType::BF16, {h, b});
        project(p.tail.pfx_o, ao, pfx_delta, work, stream);
        tick("t7");
        // The step's candidate rows, gathered from the pass-1 shortlist.
        Tensor cand_ids = work.alloc(DType::I32, {k_cand, b});
        CUDA_CHECK(cudaMemcpy2DAsync(cand_ids.data, std::size_t(k_cand) * 4,
                                     static_cast<const std::byte*>(p1_ids.data) +
                                         std::size_t(step) * k_cand * 4,
                                     std::size_t(k_cand) * 7 * 4, std::size_t(k_cand) * 4,
                                     std::size_t(b), cudaMemcpyDeviceToDevice, stream));
        Tensor cand = work.alloc(DType::FP32, {k_cand, b});
        if (head_is_q4) {
            detail::gather_dot_2d_q4_add(m_buf, pfx_delta, target_.head_q4.qdata,
                                         target_.head_q4.scales, target_.head_q4.n, cand_ids,
                                         cand, stream);
        } else {
            ops::residual_add(pfx_delta, m_buf, stream);
            if (head_is_q8) {
                detail::gather_dot_2d_q8(m_buf, target_.head_q8.qdata, target_.head_q8.scales,
                                         target_.head_q8.n, cand_ids, cand, stream);
            } else {
                detail::gather_dot_2d(m_buf, *target_.lm_head, cand_ids, cand, stream);
            }
        }
        tick("t8");
        Tensor probs = work.alloc(DType::FP32, {k_cand, b});
        detail::cand_topk_topp_sample(cand, cand_ids, temps, top_ks, top_ps, min_ps, greedy,
                                      call.configs, call.frontiers, step, probs, cur_tok,
                                      static_cast<float*>(call.confidence.data) + step, stream);
        CUDA_CHECK(
            cudaMemcpyAsync(static_cast<std::int32_t*>(call.drafts.data) + std::size_t(step) * b,
                            cur_tok.data, std::size_t(b) * 4, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(static_cast<int*>(call.candidates.data) + step * k_cand,
                                   cand_ids.data, k_cand * 4, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(call.proposal_q.data) + step * k_cand,
                                   probs.data, k_cand * 4, cudaMemcpyDeviceToDevice, stream));
        {
            char name[16];
            std::snprintf(name, sizeof(name), "tail%d", step);
            tick(name);
        }
    }
}

std::size_t DSpine2Runtime::context_workspace_bytes(const Model& model, std::int32_t width,
                                                    std::int32_t batch) {
    // The commit is one 2-D copy per row plus the small state gather; no arena allocation is
    // needed beyond the alignment slack.
    (void)model;
    (void)width;
    (void)batch;
    return kSlack;
}

std::size_t DSpine2Runtime::proposal_workspace_bytes(const Model& model, std::int32_t width,
                                                     std::int32_t batch) {
    // An upper bound: the widest projection's own transient plus every intermediate plane the
    // forward holds at once, counted generously (the arenas are scoped, so the peak is well
    // below the sum).
    const Config& c            = model.config();
    const std::int32_t h       = dim(c.hidden_size);
    const std::int64_t columns = std::int64_t(7) * batch;
    std::size_t linear         = 0;
    if (const Model::DSpine2Operands* o = model.dspine2_operands(); o != nullptr) {
        for (const auto& entry : o->linear) {
            const ops::SingleProjectionWeight& w = entry.second;
            linear = std::max(linear, ops::linear_workspace_capacity_bytes(
                                          w.weight.qtype, w.weight.n, w.weight.k, w.policy, 1,
                                          dim(std::uint64_t(columns))));
        }
    }
    const std::uint64_t planes = std::uint64_t(columns) * std::uint64_t(h) * 2;
    return std::size_t(1024 * planes) + std::size_t(columns) * 16384 * 2 + linear + kSlack;
}

} // namespace ninfer::models::dspine
