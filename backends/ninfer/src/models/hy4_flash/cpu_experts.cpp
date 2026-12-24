#include "models/hy4_flash/cpu_experts.h"

#include "core/cpu_spin_pool.h"
#include "core/expert_split.h"
#include "core/qtype.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"
#include "ops/common/fixed_point.cuh"

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace ninfer::models::hy4_flash {
namespace {

namespace gguf = ops::gguf;

constexpr int kRowQuantum = 16;

template <class Job>
void run(CpuSpinPool* pool, std::size_t count, Job&& job) {
    if (pool) { return pool->run(count, job); }
    for (std::size_t i = 0; i < count; ++i) { job(i); }
}

} // namespace

CpuExperts::CpuExperts(std::vector<CpuExpertLayer> layers, int latent, int width, int top_k,
                       float limit)
    : layers_(std::move(layers)), latent_(latent), width_(width), top_k_(top_k), limit_(limit),
      backend_(ops::gguf_cpu_backend_selected(ops::GgufCpuBackend::Automatic)) {
    if (latent <= 0 || width <= 0 || latent % 32 != 0 || width % 32 != 0 || top_k <= 0 ||
        !(limit > 0)) {
        throw std::invalid_argument("Hy4-Flash CPU experts: invalid expert geometry");
    }
}

bool CpuExperts::computes(const CpuExpertLayer& layer, int latent, int width) noexcept {
    const auto fits = [](QType format, int k) {
        return ops::gguf_cpu_supported(format) && k % gguf_block_shape(format).elements == 0;
    };
    return fits(layer.gate_up, latent) && fits(layer.down, width) &&
           (!layer.split || fits(layer.up, latent));
}

std::size_t CpuExperts::activation_bytes(int tokens) const {
    return gguf::vector_activation_bytes(latent_, tokens);
}
std::size_t CpuExperts::weight_bytes(int tokens) const { return std::size_t(tokens) * top_k_ * 4; }
std::size_t CpuExperts::input_bytes() const {
    return activation_bytes(kMaxTokens) + weight_bytes(kMaxTokens) + scale_bytes(kMaxTokens);
}
std::size_t CpuExperts::product_bytes() const { return std::size_t(kMaxTokens) * latent_ * 8; }

bool CpuExperts::supports(std::size_t layer) const {
    return layer < layers_.size() && computes(layers_[layer], latent_, width_);
}

ExpertCpuProducts::Done CpuExperts::compute(const Work& work) {
    using Clock                 = std::chrono::steady_clock;
    const auto started          = Clock::now();
    const CpuExpertLayer& layer = layers_.at(work.layer);
    const int pairs             = int(work.ids.size());
    const int tokens            = pairs / top_k_;
    if (pairs % top_k_ != 0 || tokens < 1 || tokens > kMaxTokens) {
        throw std::invalid_argument("Hy4-Flash CPU experts: a call of 1 to 64 tokens");
    }
    const auto* base    = reinterpret_cast<const std::uint8_t*>(work.inputs);
    const auto* codes   = reinterpret_cast<const std::int8_t*>(base);
    const auto* ds      = reinterpret_cast<const std::uint16_t*>(
        base + gguf::vector_activation_scales_offset(latent_, tokens));
    const auto* weights = reinterpret_cast<const float*>(base + activation_bytes(tokens));
    const auto* scales =
        reinterpret_cast<const float*>(base + activation_bytes(tokens) + weight_bytes(tokens));
    auto* sums = reinterpret_cast<std::uint64_t*>(work.products);
    std::memset(sums, 0, std::size_t(tokens) * latent_ * 8);

    const std::size_t count = work.experts.size();
    if (jobs_.size() < count) { jobs_.resize(count); }
    for (std::size_t i = 0; i < count; ++i) {
        Job& job   = jobs_[i];
        job.expert = work.experts[i];
        job.pairs.clear();
        job.tokens.clear();
        for (int p = 0; p < pairs; ++p) {
            if (work.ids[std::size_t(p)] != job.expert) { continue; }
            job.pairs.push_back(p);
            job.tokens.push_back(p / top_k_);
        }
        if (job.pairs.empty() || work.blobs[i].size() < (layer.split ? 3U : 2U)) {
            throw std::invalid_argument("Hy4-Flash CPU experts: an expert without pairs or blobs");
        }
        job.gate_up = reinterpret_cast<const std::uint8_t*>(work.blobs[i][0]);
        job.up_rows = layer.split ? reinterpret_cast<const std::uint8_t*>(work.blobs[i][1])
                                  : job.gate_up + std::size_t(width_) * layer.gate_up_row_bytes;
        job.down    = reinterpret_cast<const std::uint8_t*>(work.blobs[i][layer.split ? 2 : 1]);
        const std::size_t n = job.pairs.size();
        job.input.fit(int(n), latent_);
        job.middle.fit(int(n), width_);
        job.input.load_q8_1(layer.gate_up, codes, ds, job.tokens);
        if (layer.split) {
            job.up_input.fit(int(n), latent_);
            job.up_input.load_q8_1(layer.up, codes, ds, job.tokens);
        }
        job.middle.reset(layer.down, int(n));
        job.gate.resize(n * width_);
        job.up.resize(n * width_);
        job.middle_bf16.resize(n * width_);
        job.rows.resize(n * latent_);
    }

    std::vector<RowPart> parts;
    double cost = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double one = ExpertSplit::cpu_work(1.0, int(jobs_[i].pairs.size()));
        parts.push_back({width_, one});
        parts.push_back({width_, one});
        cost += one;
    }
    const std::uint32_t threads = work.pool ? work.pool->threads() : 1;
    auto tasks                  = row_tasks(parts, threads, kRowQuantum);
    run(work.pool, tasks.size(), [&](std::size_t index) {
        const RowTask& task = tasks[index];
        Job& job            = jobs_[task.part / 2];
        const bool is_up    = (task.part & 1U) != 0;
        const bool own      = is_up && layer.split;
        const ops::GgufCpuMatrix w{
            own ? layer.up : layer.gate_up, is_up ? job.up_rows : job.gate_up,
            own ? layer.up_row_bytes : layer.gate_up_row_bytes, width_, latent_};
        ops::gguf_cpu_rows(w, own ? job.up_input : job.input, task.begin, task.end,
                           (is_up ? job.up : job.gate).data(), width_, backend_);
    });
    const auto rows_done = work.pool ? work.pool->finished() : Clock::now();
    const auto middle    = Clock::now();
    std::vector<std::pair<std::uint32_t, int>> columns;
    for (std::size_t i = 0; i < count; ++i) {
        for (int j = 0; j < int(jobs_[i].pairs.size()); ++j) { columns.emplace_back(i, j); }
    }
    run(work.pool, columns.size(), [&](std::size_t index) {
        const auto [i, j]    = columns[index];
        Job& job             = jobs_[i];
        const std::size_t at = std::size_t(j) * width_;
        // Hy4-Flash's middle keeps g and u in FP32 (kernels::clamped_swiglu).
        ops::gguf_cpu_clamped_swiglu_bf16(job.gate.data() + at, job.up.data() + at,
                                          std::size_t(width_), scales[job.tokens[std::size_t(j)]],
                                          limit_, false, job.middle_bf16.data() + at, backend_);
        job.middle.quantize_bf16(j, job.middle_bf16.data() + at, 0, job.middle.groups());
    });
    const RowPart down{latent_, cost};
    tasks = row_tasks(std::span(&down, 1), threads, kRowQuantum);
    run(work.pool, tasks.size(), [&](std::size_t index) {
        const int begin = tasks[index].begin;
        const int end   = tasks[index].end;
        for (std::size_t i = 0; i < count; ++i) {
            Job& job = jobs_[i];
            const ops::GgufCpuMatrix w{layer.down, job.down, layer.down_row_bytes, latent_, width_};
            ops::gguf_cpu_rows(w, job.middle, begin, end, job.rows.data(), std::size_t(latent_),
                               backend_);
            for (std::size_t j = 0; j < job.pairs.size(); ++j) {
                const float weight = weights[job.pairs[j]];
                const float* row   = job.rows.data() + j * latent_;
                std::uint64_t* sum = sums + std::size_t(job.tokens[j]) * latent_;
                for (int r = begin; r < end; ++r) {
                    sum[r] += static_cast<std::uint64_t>(ops::fixed_product(row[r], weight));
                }
            }
        }
    });
    const auto done = Clock::now();
    return {
        std::size_t(tokens) * latent_ * 8,
        std::chrono::duration<double, std::micro>(rows_done - started + (done - middle)).count()};
}

} // namespace ninfer::models::hy4_flash
