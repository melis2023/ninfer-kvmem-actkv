#include "models/qwen4_exp/dmtp.h"

#include "core/device_launch.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/dmtp.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/rmsnorm.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::qwen4_exp {
namespace {
constexpr int h = 2048, width = DmtpModel::width;
constexpr float eps = 1e-6F;

struct Pass {
    WorkspaceArena& work;
    cudaStream_t stream;

    Tensor project(const DmtpModel::Matrix& m, const Tensor& x) const {
        Tensor y = work.alloc(DType::BF16, {m.weight.n, x.ne[1]});
        ops::linear(x, m.weight, y, m.policy, work, stream);
        return y;
    }

    Tensor norm(const Tensor& x, const Tensor& gain, bool offset = true) const {
        Tensor y = work.alloc(DType::BF16, {gain.ne[0], x.ne[0] * x.ne[1] / gain.ne[0]});
        ops::rmsnorm(x.view({y.ne[0], y.ne[1]}), gain, eps, offset, y, stream);
        return y.view({x.ne[0], x.ne[1]});
    }

    void mix(const DmtpModel::Mixer& m, const Tensor& state, Tensor& mixed, Tensor* inject) const {
        auto scope        = work.scope();
        Tensor normalized = work.alloc(DType::BF16, {4 * h, width});
        ops::dmtp::normalize_streams(state, m.norm, normalized, stream);
        Tensor low = project(m.down, normalized);
        ops::dmtp::activate(low, stream);
        Tensor gates = project(m.up, low);
        ops::dmtp::mix(normalized, gates, mixed, stream);
        if (inject)
            ops::linear(normalized, m.inject.weight, *inject, m.inject.policy, work, stream);
    }
};
} // namespace

void DmtpDrafter::materialize(const DFlash2ContextCall& call, WorkspaceArena& work,
                              cudaStream_t stream) const {
    auto scope        = work.scope();
    const int columns = call.features.ne[1] * call.features.ne[2];
    Pass pass{work, stream};
    const Tensor x       = pass.project(model.features, call.features.view({5 * h, columns}));
    const Tensor context = pass.norm(x, model.context_norm);
    for (std::size_t i = 0; i < model.layers.size(); ++i) {
        auto layer    = work.scope();
        const auto& l = model.layers[i];
        Tensor keys   = pass.norm(pass.project(l.key, context), l.k_norm);
        Tensor values = pass.project(l.value, context);
        ops::dmtp::append(keys, values, call.positions, call.counts, call.lanes, history.at(i),
                          stream);
    }
}

void DmtpDrafter::extend(int* ids, const Tensor& hidden, const int* frontiers, const int* lanes,
                         const ops::SamplingConfig* greedy, int steps, WorkspaceArena& work,
                         cudaStream_t stream) const {
    if (steps < 1 || steps > DmtpModel::masks || history.size() != model.layers.size()) {
        throw std::invalid_argument("DMTP requires one to six continuations and five KV layers");
    }
    const int batch = hidden.ne[1];
    const Pass pass{work, stream};
    for (int row = 0; row < batch; ++row) {
        auto scope    = work.scope();
        Tensor state  = work.alloc(DType::BF16, {4 * h, width});
        Tensor mixed  = work.alloc(DType::BF16, {h, width});
        Tensor tokens = work.alloc(DType::I32, {width});
        ops::dmtp::tokens(ids + row, batch, tokens, stream);
        {
            auto prefix  = work.scope();
            Tensor input = work.alloc(DType::BF16, {h, width});
            ops::embedding(tokens, embedding, input, stream);
            Tensor t1(static_cast<std::uint16_t*>(hidden.data) + row * h, DType::BF16, {h, 1});
            // Only the conditioner uses gamma directly. Every other norm uses 1 + gamma.
            Tensor normalized = pass.norm(t1, model.condition_norm, false);
            Tensor residual =
                pass.project(model.condition_up, pass.project(model.condition_down, normalized));
            ops::dmtp::expand(input, residual, state, stream);
        }
        for (std::size_t i = 0; i < model.layers.size(); ++i) {
            const auto& l = model.layers[i];
            for (bool mlp : {false, true}) {
                auto branch   = work.scope();
                const auto& b = mlp ? l.mlp : l.attention;
                Tensor scales = work.alloc(DType::BF16, {4, width});
                pass.mix(b.mixer, state, mixed, &scales);
                Tensor coeff = pass.project(b.coefficients, mixed);
                Tensor x     = work.alloc(DType::BF16, {h, width});
                ops::dmtp::convolve(mixed, b.kernel, coeff, 0, x, stream);
                Tensor result;
                if (mlp) {
                    Tensor gate = pass.project(l.mlp_gate, x);
                    Tensor up   = pass.project(l.up, x);
                    ops::dmtp::swiglu(gate, up, stream);
                    result = pass.project(l.down, gate);
                } else {
                    Tensor q        = pass.norm(pass.project(l.query, x), l.q_norm);
                    Tensor k        = pass.norm(pass.project(l.key, x), l.k_norm);
                    Tensor v        = pass.project(l.value, x);
                    Tensor gate     = pass.project(l.gate, x);
                    Tensor attended = work.alloc(DType::BF16, {4096, width});
                    ops::dmtp::attention(q, k, v, gate, history[i], frontiers + row, lanes + row,
                                         i + 1 < model.layers.size(), attended, stream);
                    result = pass.project(l.output, attended);
                }
                ops::dmtp::convolve(result, b.kernel, coeff, 1, x, stream);
                ops::dmtp::inject(state, x, scales, mlp, stream);
            }
        }
        pass.mix(model.final, state, mixed, nullptr);
        // Score slot 1 (T1) through slot 6. The last mask provides context only.
        Tensor scored(static_cast<std::uint16_t*>(mixed.data) + h, DType::BF16, {h, steps});
        Tensor candidates = work.alloc(DType::I32, {16, steps, 1});
        Tensor scores     = work.alloc(DType::FP32, {16, steps, 1});
        {
            auto tail     = work.scope();
            Tensor logits = work.alloc(DType::BF16, {head.rows, steps});
            head.project(scored, logits, work, stream);
            ops::candidate_topk(logits, domain, candidates, scores, work, stream);
        }
        Tensor projected = pass.project(model.selector, scored);
        Tensor pred      = work.alloc(DType::I32, {1});
        Tensor base      = work.alloc(DType::I32, {1});
        CUDA_CHECK(
            cudaMemcpyAsync(pred.data, ids + batch + row, 4, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(base.data, frontiers + row, 4, cudaMemcpyDeviceToDevice, stream));
        Tensor drafts        = work.alloc(DType::I32, {steps, 1});
        Tensor probabilities = work.alloc(DType::FP32, {16, steps, 1});
        ops::candidate_selector_path(candidates, scores, projected, pred, model.predecessor,
                                     model.successor, base, greedy, drafts, probabilities, work,
                                     stream);
        ops::dmtp::store(drafts, ids + 2 * batch + row, batch, steps, stream);
    }
}

std::size_t DmtpDrafter::workspace_bytes(const DmtpModel& m, int columns, std::size_t head_bytes) {
    const auto linear = [](const DmtpModel::Matrix& w, int count) {
        return ops::linear_workspace_capacity_bytes(w.weight.qtype, w.weight.n, w.weight.k,
                                                    w.policy, 1, count);
    };
    const auto& l = m.layers.front();
    // Two hidden planes, raw and normalized keys, and values on the context path.
    const std::size_t context =
        std::size_t(columns) * (2 * h + 3 * 512) * 2 +
        std::max({linear(m.features, columns), linear(l.key, columns), linear(l.value, columns)});
    std::size_t branch = 0;
    for (const auto* matrix :
         {&l.attention.mixer.down, &l.attention.mixer.up, &l.attention.mixer.inject,
          &l.attention.coefficients, &l.query, &l.key, &l.output, &l.down, &m.condition_down,
          &m.condition_up, &m.selector}) {
        branch = std::max(branch, linear(*matrix, width));
    }
    const std::size_t tail =
        std::size_t(248320) * DmtpModel::masks * 2 +
        std::max(
            {head_bytes, ops::candidate_topk_workspace_capacity_bytes(DmtpModel::masks),
             ops::candidate_selector_path_workspace_capacity_bytes(1, DmtpModel::masks, 1, 1)});
    // One sequence at a time. At most 24 hidden planes, plus alignment and selector operands.
    return std::max(context, 24 * h * width * 2 + std::max(branch, tail)) + (1U << 16);
}
} // namespace ninfer::models::qwen4_exp
