#include "ninfer/expert_limits.h"
#include "models/qwen4_exp/hybrid_experts.h"

#include "core/arena.h"
#include "core/cuda_host_handshake.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/mapped_host_copy.h"
#include "core/pinned_memory.h"
#include "core/qtype.h"
#include "core/read_pool.h"
#include "ninfer/ops/residual_add.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <thread>

namespace ninfer::models::qwen4_exp {
namespace {
// Size shared buffers for the largest route count across layers and the widest hidden state.
constexpr std::size_t kMaxHidden = 2560, kCpuTokens = 16;
constexpr std::uint64_t kMargin = 1536ULL << 20;
constexpr std::size_t aligned(std::size_t bytes) { return (bytes + 255) & ~std::size_t(255); }

// Native experts' CPU products differ from the GPU's, so only an explicit share moves misses to
// the CPU; unset copies every one.
// A host operand the exchange's stream copies to the device after it waited for the supervisor.
// Where copies can queue behind one another across streams, that copy would sit
// ahead of the supervisor's expert copies, which must land to end the wait; there the operand is
// mapped memory and a kernel copies it.
class ExchangeOperand {
public:
    ExchangeOperand(std::size_t bytes, bool mapped) {
        if (mapped) { mapped_ = std::make_unique<MappedHostBuffer>(bytes); }
        else { pinned_ = std::make_unique<PinnedHostBuffer>(bytes); }
    }
    [[nodiscard]] void* data() const noexcept { return mapped_ ? mapped_->data() : pinned_->data(); }
    [[nodiscard]] std::size_t size() const noexcept { return mapped_ ? mapped_->size() : pinned_->size(); }
    void to_device(void* destination, std::size_t bytes, cudaStream_t stream) const {
        if (mapped_) { mapped_->copy_to_device(destination, bytes, stream); }
        else { CUDA_CHECK(cudaMemcpyAsync(destination, pinned_->data(), bytes, cudaMemcpyHostToDevice, stream)); }
    }

private:
    std::unique_ptr<PinnedHostBuffer> pinned_;
    std::unique_ptr<MappedHostBuffer> mapped_;
};

HybridExpertOptions validated(HybridExpertOptions options) {
    const float share = options.dma_share.value_or(1.0F);
    if (!std::isfinite(share) || share < 0 || share > 1 || options.cpu_threads > 256) {
        throw std::invalid_argument("hybrid experts: DMA share must be 0..1 and CPU threads 0..256");
    }
    options.dma_share = share;
    return options;
}

struct ProjectionBytes {
    std::size_t low, high, scales;
    [[nodiscard]] std::size_t size() const { return aligned(low) + aligned(high) + aligned(scales); }
};

ProjectionBytes planes(const Weight& weight) {
    const auto elements = std::size_t(weight.n) * weight.k;
    switch (weight.qtype) {
    case QType::BF16: return {elements * 2, 0, 0};
    case QType::Q2_G64_FP16: return {elements / 4, 0, elements / 64 * 2};
    case QType::Q4_G64_FP16: return {elements / 2, 0, elements / 64 * 2};
    case QType::Q5_G64_FP16: return {elements / 2, elements / 8, elements / 64 * 2};
    case QType::Q6_G64_FP16: return {elements / 2, elements / 4, elements / 64 * 2};
    case QType::Q8_G32_FP16: return {elements, 0, elements / 32 * 2};
    default: throw std::invalid_argument("hybrid experts: unsupported native format");
    }
}

std::array<const ops::CpuExpertProjection*, 3> projections(const ops::CpuExpertWeights& expert) {
    return {&expert.gate, &expert.up, &expert.down};
}

std::size_t expert_bytes(const ops::CpuExpertWeights& expert) {
    std::size_t bytes = 0;
    for (const auto* projection : projections(expert)) { bytes += planes(projection->weight).size(); }
    return bytes;
}

// Physical copies preserve every code and scale. The CPU and GPU keep the same representation;
// only its addresses change. A stored projection's planes need not be adjacent in the Model.
std::array<Weight, 3> pack(const ops::CpuExpertWeights& expert, std::byte* host,
                           std::byte* device) {
    std::array<Weight, 3> output;
    std::size_t offset = 0;
    const auto inputs = projections(expert);
    for (std::size_t p = 0; p < inputs.size(); ++p) {
        const Weight& source = inputs[p]->weight;
        const auto bytes = planes(source);
        Weight& target = output[p];
        target = source;
        target.payload = device + offset;
        target.payload_bytes = bytes.size();
        target.high_plane_bytes = bytes.high;
        const std::array<const void*, 3> pointers{source.qdata, source.qhigh, source.scales};
        const std::array<std::size_t, 3> sizes{bytes.low, bytes.high, bytes.scales};
        std::array<const void*, 3> relocated{};
        for (std::size_t plane = 0; plane < sizes.size(); ++plane) {
            if (sizes[plane] != 0) {
                if (!pointers[plane]) { throw std::invalid_argument("hybrid experts: missing weight plane"); }
                if (host) { std::memcpy(host + offset, pointers[plane], sizes[plane]); }
                relocated[plane] = device + offset;
                offset += aligned(sizes[plane]);
            }
        }
        target.qdata = relocated[0];
        target.qhigh = relocated[1];
        target.scales = relocated[2];
    }
    return output;
}

std::array<Weight, 3> copy_registered(const ops::CpuExpertWeights& expert, std::byte* device,
                                      cudaStream_t stream, SegmentCopies* list = nullptr) {
    const auto output = pack(expert, nullptr, device);
    const auto source = projections(expert);
    for (std::size_t p = 0; p < source.size(); ++p) {
        const auto bytes = planes(source[p]->weight);
        const std::array<const void*, 3> from{source[p]->weight.qdata, source[p]->weight.qhigh,
                                              source[p]->weight.scales};
        const std::array<const void*, 3> to{output[p].qdata, output[p].qhigh, output[p].scales};
        const std::array<std::size_t, 3> sizes{bytes.low, bytes.high, bytes.scales};
        for (std::size_t plane = 0; plane < sizes.size(); ++plane) {
            if (sizes[plane]) {
                if (list) {
                    list->queue(const_cast<void*>(to[plane]), from[plane], sizes[plane]);
                    continue;
                }
                // Each copy stays within one stored plane and therefore one registration.
                CUDA_CHECK(cudaMemcpyAsync(const_cast<void*>(to[plane]), from[plane], sizes[plane],
                                           cudaMemcpyHostToDevice, stream));
            }
        }
    }
    return output;
}
} // namespace

struct HybridExperts::Impl {
    struct Layer {
        HybridExpertLayer inputs;
        // The device aliases of registered planes are rank-specific. CPU workers retain the
        // original host operands. If a registration has no device alias, stage the live rows.
        std::vector<ops::CpuExpertWeights> aliases;

        bool resolve_aliases() {
            if (!inputs.registered) { return false; }
            auto mapped = inputs.experts;
            for (auto& e : mapped) {
                for (auto* p : {&e.gate, &e.up, &e.down}) {
                    for (auto* a : {&p->weight.qdata, &p->weight.qhigh, &p->weight.scales}) {
                        if (!*a) { continue; }
                        cudaPointerAttributes attributes{};
                        CUDA_CHECK(cudaPointerGetAttributes(&attributes, *a));
                        if (!attributes.devicePointer) { return false; }
                        *a = attributes.devicePointer;
                    }
                }
            }
            aliases = std::move(mapped);
            return true;
        }
        std::size_t hidden = 0, top = 0;
        std::size_t slot_bytes = 0;
        // The slots from the first, then grow's after them.
        DeviceBuffer cache, grown;
        std::vector<std::int32_t> slot_of, expert_of;
        std::vector<double> score;
    };

    struct Rank {
        DeviceBuffer slots, tables, parts, cpu_sum, sequence;
        std::unique_ptr<SegmentCopies> copies;
        std::unique_ptr<PinnedHostBuffer> scratch;
        std::byte* alias = nullptr;

        std::array<Weight, 3> queue(const Layer& layer, int expert, std::byte* to,
                                    std::size_t offset) {
            if (!layer.aliases.empty()) {
                return copy_registered(layer.aliases.at(expert), to, nullptr, copies.get());
            }
            auto weights = pack(layer.inputs.experts[expert],
                                static_cast<std::byte*>(scratch->data()) + offset, to);
            copies->queue(to, alias + offset, layer.slot_bytes);
            return weights;
        }

        std::array<std::unique_ptr<CudaCompletionEvent>, 2> staged;
        std::unique_ptr<CudaHostHandshake> handshake;
        std::atomic<std::uint32_t> served{0};
        std::uint64_t cache_bytes = 0;
        std::size_t slot_bytes = 0;
        std::size_t experts = 0;
    };
    struct Worker {
        ops::CpuExpertWorkspace workspace{static_cast<std::uint32_t>(kCpuTokens)};
        std::vector<std::uint16_t> input = std::vector<std::uint16_t>(kCpuTokens * kMaxHidden);
        std::vector<float> output = std::vector<float>(kCpuTokens * kMaxHidden);
    };

    DeviceContext& device;
    HybridExpertOptions options;
    std::uint32_t capacity;
    std::vector<Layer> layers;
    std::vector<Rank> ranks;
    std::vector<Worker> workers;
    ReadPool pool;
    std::function<void()> before_cpu;
    std::unique_ptr<PinnedHostBuffer> routes, activations, route_weights;
    std::unique_ptr<ExchangeOperand> selection, entries, sum;
    // Two staging blocks alternate; waiting before reuse keeps pageable Windows weights out of
    // large pinned allocations and lets CPU packing overlap the previous block's DMA.
    std::array<std::unique_ptr<PinnedHostBuffer>, 2> staging;
    std::size_t staging_bytes = 0;
    std::size_t max_top = 0;
    std::vector<float> products;
    std::vector<std::int32_t> cpu_jobs, dma_jobs, used;
    std::atomic<std::size_t> next_job{0};
    ExpertCacheStats counters;
    ExpertMaps* maps = nullptr;
    std::atomic<const std::atomic<bool>*> cancellation{nullptr};
    const std::atomic<bool>* cancelled = nullptr; // supervisor's borrow; released before retirement
    mutable std::mutex state_mutex;
    std::mutex failure_mutex;
    std::exception_ptr failure;
    std::atomic<bool> active{false}, observing{false};
    std::atomic<bool> gpu_finished{false};
    std::mutex wake_mutex;
    std::condition_variable wake;
    std::atomic<bool> stopping{false};
    bool grew = false;
    std::thread supervisor;

    void check_cancelled() const {
        if (cancelled && cancelled->load(std::memory_order_relaxed)) { throw ops::CpuExpertCancelled(); }
    }

    Impl(DeviceContext& d, std::vector<HybridExpertLayer> inputs, std::uint32_t tokens,
         std::uint64_t requested_cache, HybridExpertOptions o, std::function<void()> hook,
         bool mapped_exchange)
        : device(d), options(validated(o)), capacity(tokens), ranks(d.size()),
          workers(options.cpu_threads ? options.cpu_threads :
                      std::clamp(std::thread::hardware_concurrency(), 1U, 16U)),
          pool(workers.size()), before_cpu(std::move(hook)) {
        if (tokens == 0 || inputs.empty()) {
            throw std::invalid_argument("hybrid experts: invalid capacity, DMA share or worker count");
        }
        // Each rank's pool can hold one complete layer; cache allocations use only the memory
        // left after these required prefill resources have been allocated.
        std::vector<std::size_t> layer_counts(d.size(), 0);
        std::size_t max_experts = 0, max_slot_bytes = 0;
        for (auto& input : inputs) {
            if (input.rank >= ranks.size() || input.top == 0 || input.top > kMaxExpertsPerToken ||
                input.experts.size() < input.top || input.experts.size() > 512 ||
                input.experts.front().gate.weight.k > std::int64_t(kMaxHidden)) {
                throw std::invalid_argument("hybrid experts: invalid layer, routes or expert count");
            }
            const auto bytes = expert_bytes(input.experts.front());
            if (input.route_counts.empty()) { input.route_counts.resize(input.experts.size()); }
            if (input.route_counts.size() != input.experts.size()) {
                throw std::invalid_argument("hybrid experts: routing profile has the wrong expert count");
            }
            for (const auto& expert : input.experts) {
                if (expert_bytes(expert) != bytes) {
                    throw std::invalid_argument("hybrid experts: a bank must share its stored geometry");
                }
            }
            auto& rank = ranks[input.rank];
            rank.slot_bytes = std::max(rank.slot_bytes, bytes);
            rank.experts = std::max(rank.experts, input.experts.size());
            ++layer_counts[input.rank];
            max_experts = std::max(max_experts, input.experts.size());
            max_slot_bytes = std::max(max_slot_bytes, bytes);
            Layer layer;
            layer.hidden = static_cast<std::size_t>(input.experts.front().gate.weight.k);
            layer.top = input.top;
            max_top = std::max(max_top, std::size_t(input.top));
            layer.slot_bytes = bytes;
            layer.slot_of.assign(input.experts.size(), -1);
            layer.score.assign(input.experts.size(), 0);
            layer.inputs = std::move(input);
            layers.push_back(std::move(layer));
        }
        products.resize(kCpuTokens * max_top * kMaxHidden);
        for (std::size_t r = 0; r < ranks.size(); ++r) {
            RankBinding bind(device, r);
            auto& rank = ranks[r];
            if (rank.experts == 0) { continue; }
            rank.slots = DeviceBuffer(rank.experts * rank.slot_bytes);
            rank.tables = DeviceBuffer(3 * rank.experts * sizeof(Weight));
            rank.parts = DeviceBuffer(max_top * tokens);
            rank.cpu_sum = DeviceBuffer(kCpuTokens * kMaxHidden * sizeof(float));
            rank.sequence = DeviceBuffer(sizeof(std::uint32_t));
            rank.sequence.fill();
            if (mapped_exchange) {
                // Three projections with at most three planes each. The list must never drain
                // from the supervisor while its consumer waits on the compute queue.
                rank.copies       = std::make_unique<SegmentCopies>(device.rank(r).transfer_stream,
                                                                    9 * rank.experts);
                std::size_t bytes = 0;
                for (auto& layer : layers) {
                    if (layer.inputs.rank != r || layer.resolve_aliases()) { continue; }
                    bytes = std::max(bytes,
                                     layer.slot_bytes * std::min(layer.inputs.experts.size(),
                                                                 layer.top * std::size_t(tokens)));
                }
                if (bytes) {
                    rank.scratch = std::make_unique<PinnedHostBuffer>(bytes);
                    void* alias  = nullptr;
                    CUDA_CHECK(cudaHostGetDevicePointer(&alias, rank.scratch->data(), 0));
                    rank.alias = static_cast<std::byte*>(alias);
                }
            }
            rank.handshake = std::make_unique<CudaHostHandshake>(
                device.rank(r), static_cast<std::uint32_t*>(rank.sequence.p),
                "Qwen3.8-Flash-Next host experts");
            for (auto& event : rank.staged) { event = std::make_unique<CudaCompletionEvent>(device.rank(r)); }
        }
        routes = std::make_unique<PinnedHostBuffer>(max_top * tokens * sizeof(std::int32_t));
        activations = std::make_unique<PinnedHostBuffer>(kCpuTokens * kMaxHidden * sizeof(std::uint16_t));
        route_weights = std::make_unique<PinnedHostBuffer>(kCpuTokens * max_top * sizeof(float));
        selection = std::make_unique<ExchangeOperand>(max_top * tokens, mapped_exchange);
        entries = std::make_unique<ExchangeOperand>(3 * max_experts * sizeof(Weight), mapped_exchange);
        sum = std::make_unique<ExchangeOperand>(kCpuTokens * kMaxHidden * sizeof(float), mapped_exchange);
        staging_bytes = std::max<std::size_t>(32U << 20, max_slot_bytes);
        if (std::any_of(layers.begin(), layers.end(), [](const auto& layer) { return !layer.inputs.registered; })) {
            for (auto& block : staging) { block = std::make_unique<PinnedHostBuffer>(staging_bytes); }
        }
        cpu_jobs.reserve(max_experts);
        dma_jobs.reserve(max_experts);
        used.reserve(max_experts);
        for (std::size_t r = 0; r < ranks.size(); ++r) {
            if (!layer_counts[r]) { continue; }
            RankBinding bind(device, r);
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            // The automatic cache starts at half: grow() completes it once startup has
            // allocated the rest.
            const auto available = free > kMargin ? free - kMargin : 0;
            const auto budget = requested_cache == ~std::uint64_t{0} ? available / 2 :
                std::min<std::uint64_t>(available, requested_cache / ranks.size());
            for (auto& layer : layers) {
                if (layer.inputs.rank != r) { continue; }
                const auto slots = std::min<std::uint64_t>(layer.slot_of.size(),
                    budget / layer_counts[r] / layer.slot_bytes);
                std::vector<std::int32_t> order(layer.slot_of.size());
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
                    return layer.inputs.route_counts[a] > layer.inputs.route_counts[b];
                });
                layer.expert_of.assign(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(slots));
                if (slots) { layer.cache = DeviceBuffer(slots * layer.slot_bytes); }
                ranks[r].cache_bytes += slots * layer.slot_bytes;
                counters.slots += static_cast<std::uint32_t>(slots);
                // Equal counts keep ascending expert IDs; the selected placement is frozen
                // unless adaptive caching was requested and is part of the context image key.
                fill_cache(layer, 0);
            }
        }
        supervisor = std::thread([this] { supervise(); });
    }

    ~Impl() {
        try { device.synchronize(); } catch (...) {}
        stopping.store(true, std::memory_order_release);
        wake.notify_one();
        if (supervisor.joinable()) { supervisor.join(); }
    }

    // Slot `slot` of the layer: its first block's, then grow's.
    static std::byte* slot_base(const Layer& layer, std::size_t slot) {
        const std::size_t first = layer.cache.bytes / layer.slot_bytes;
        return slot < first
                   ? static_cast<std::byte*>(layer.cache.p) + slot * layer.slot_bytes
                   : static_cast<std::byte*>(layer.grown.p) + (slot - first) * layer.slot_bytes;
    }

    // Copies the experts of slots [from, end) in, which one block holds.
    void fill_cache(Layer& layer, std::size_t from) {
        auto& rank = ranks[layer.inputs.rank];
        const auto stream = device.rank(layer.inputs.rank).transfer_stream;
        const auto per_batch = std::max<std::size_t>(1, staging_bytes / layer.slot_bytes);
        std::size_t at = from, batch = 0;
        while (at < layer.expert_of.size()) {
            if (layer.inputs.registered) {
                copy_registered(layer.inputs.experts[layer.expert_of[at]], slot_base(layer, at),
                                stream);
                ++at;
                continue;
            }
            const auto ring = batch++ % staging.size();
            if (batch > staging.size()) { rank.staged[ring]->synchronize(); }
            const auto n = std::min(per_batch, layer.expert_of.size() - at);
            auto* host = static_cast<std::byte*>(staging[ring]->data());
            auto* target = slot_base(layer, at);
            for (std::size_t j = 0; j < n; ++j) {
                pack(layer.inputs.experts[layer.expert_of[at + j]], host + j * layer.slot_bytes,
                     target + j * layer.slot_bytes);
            }
            CUDA_CHECK(cudaMemcpyAsync(target, host, n * layer.slot_bytes, cudaMemcpyHostToDevice, stream));
            rank.staged[ring]->record(stream);
            at += n;
        }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        for (std::size_t slot = from; slot < layer.expert_of.size(); ++slot) {
            layer.slot_of[layer.expert_of[slot]] = static_cast<std::int32_t>(slot);
        }
        counters.admitted += layer.expert_of.size() - from;
        counters.copied_bytes += (layer.expert_of.size() - from) * layer.slot_bytes;
    }

    // More slots for every layer, from `bytes_by_rank` shared evenly by a rank's layers as at
    // construction, holding the most routed experts the cache lacks.
    std::vector<std::uint64_t> grow(std::span<const std::uint64_t> bytes_by_rank) {
        const std::lock_guard lock(state_mutex);
        if (grew) { throw std::logic_error("hybrid experts: the cache has grown already"); }
        grew = true;
        std::vector<std::uint64_t> added(ranks.size(), 0);
        std::vector<std::size_t> layer_counts(ranks.size(), 0);
        for (const auto& layer : layers) { ++layer_counts[layer.inputs.rank]; }
        for (auto& layer : layers) {
            const std::size_t r = layer.inputs.rank;
            if (r >= bytes_by_rank.size()) { continue; }
            const std::size_t have = layer.expert_of.size();
            const auto slots = std::min<std::uint64_t>(layer.slot_of.size() - have,
                bytes_by_rank[r] / layer_counts[r] / layer.slot_bytes);
            if (slots == 0) { continue; }
            std::vector<std::int32_t> order;
            for (std::size_t e = 0; e < layer.slot_of.size(); ++e) {
                if (layer.slot_of[e] < 0) { order.push_back(static_cast<std::int32_t>(e)); }
            }
            std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
                return layer.inputs.route_counts[a] > layer.inputs.route_counts[b];
            });
            RankBinding bind(device, r);
            layer.grown = DeviceBuffer(slots * layer.slot_bytes);
            layer.expert_of.insert(layer.expert_of.end(), order.begin(),
                                   order.begin() + static_cast<std::ptrdiff_t>(slots));
            fill_cache(layer, have);
            ranks[r].cache_bytes += layer.grown.bytes;
            added[r] += layer.grown.bytes;
            counters.slots += static_cast<std::uint32_t>(slots);
        }
        return added;
    }

    void admit(Layer& layer, std::int32_t expert, std::size_t slot) {
        auto* target = slot_base(layer, slot);
        auto& rank   = ranks[layer.inputs.rank];
        if (rank.copies) {
            rank.queue(layer, expert, target, 0);
        } else {
            const auto stream = device.rank(layer.inputs.rank).transfer_stream;
            if (layer.inputs.registered) {
                copy_registered(layer.inputs.experts[expert], target, stream);
            } else {
                auto* host = static_cast<std::byte*>(staging[0]->data());
                pack(layer.inputs.experts[expert], host, target);
                CUDA_CHECK(cudaMemcpyAsync(target, host, layer.slot_bytes, cudaMemcpyHostToDevice,
                                           stream));
            }
            CUDA_CHECK(ninfer::wait_for_stream(stream));
        }
        // The old consumer retired. The mapped copy runs before this rank's next request.
        const auto victim = layer.expert_of[slot];
        if (victim >= 0) { layer.slot_of[victim] = -1; }
        layer.expert_of[slot] = expert;
        layer.slot_of[expert] = static_cast<std::int32_t>(slot);
        ++counters.admitted;
        counters.copied_bytes += layer.slot_bytes;
    }

    void stage(Layer& layer, Rank& rank, Weight* tables) {
        if (rank.copies) {
            for (std::size_t i = 0; i < dma_jobs.size(); ++i) {
                check_cancelled();
                const auto e      = dma_jobs[i];
                const auto offset = i * layer.slot_bytes;
                const auto weights =
                    rank.queue(layer, e, static_cast<std::byte*>(rank.slots.p) + offset, offset);
                for (std::size_t p = 0; p < weights.size(); ++p) {
                    tables[p * layer.inputs.experts.size() + e] = weights[p];
                }
                counters.copied_bytes += layer.slot_bytes;
            }
            return;
        }
        const auto stream    = device.rank(layer.inputs.rank).transfer_stream;
        const auto count = layer.inputs.experts.size();
        const auto per_batch = std::max<std::size_t>(1, staging_bytes / layer.slot_bytes);
        std::size_t at = 0, batch = 0;
        while (at < dma_jobs.size()) {
            check_cancelled();
            if (layer.inputs.registered) {
                const auto e = dma_jobs[at];
                const auto copied = copy_registered(layer.inputs.experts[e],
                    static_cast<std::byte*>(rank.slots.p) + at * layer.slot_bytes, stream);
                for (std::size_t p = 0; p < copied.size(); ++p) { tables[p * count + e] = copied[p]; }
                counters.copied_bytes += layer.slot_bytes;
                ++at;
                continue;
            }
            const auto ring = batch++ % staging.size();
            if (batch > staging.size()) { rank.staged[ring]->synchronize(); }
            const auto n = std::min(per_batch, dma_jobs.size() - at);
            auto* host = static_cast<std::byte*>(staging[ring]->data());
            auto* target = static_cast<std::byte*>(rank.slots.p) + at * layer.slot_bytes;
            for (std::size_t j = 0; j < n; ++j) {
                const auto e = dma_jobs[at + j];
                const auto weights = pack(layer.inputs.experts[e], host + j * layer.slot_bytes,
                                          target + j * layer.slot_bytes);
                for (std::size_t p = 0; p < weights.size(); ++p) { tables[p * count + e] = weights[p]; }
            }
            CUDA_CHECK(cudaMemcpyAsync(target, host, n * layer.slot_bytes, cudaMemcpyHostToDevice, stream));
            rank.staged[ring]->record(stream);
            counters.copied_bytes += n * layer.slot_bytes;
            at += n;
        }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
    }

    void cpu(Layer& layer, std::size_t worker, std::size_t tokens) {
        if (before_cpu) { before_cpu(); }
        auto& scratch = workers[worker];
        const auto* input = static_cast<const std::uint16_t*>(activations->data());
        const auto* ids = static_cast<const std::int32_t*>(routes->data());
        const std::size_t hidden = layer.hidden, top = layer.top;
        for (;;) {
            check_cancelled();
            const auto index = next_job.fetch_add(1, std::memory_order_relaxed);
            if (index >= cpu_jobs.size()) { return; }
            const auto expert = cpu_jobs[index];
            std::array<std::size_t, kCpuTokens> positions{};
            std::size_t columns = 0;
            for (std::size_t t = 0; t < tokens; ++t) {
                for (std::size_t k = 0; k < top; ++k) {
                    if (ids[t * top + k] != expert) { continue; }
                    positions[columns] = t * top + k;
                    std::memcpy(scratch.input.data() + columns * hidden, input + t * hidden,
                                hidden * sizeof(std::uint16_t));
                    ++columns;
                    break; // moe_route selects each expert at most once per token.
                }
            }
            ops::moe_expert_cpu(std::span(scratch.input).first(columns * hidden),
                                layer.inputs.experts[expert], scratch.workspace,
                                std::span(scratch.output).first(columns * hidden),
                                ops::CpuExpertBackend::Automatic, cancelled);
            for (std::size_t j = 0; j < columns; ++j) {
                std::memcpy(products.data() + positions[j] * hidden,
                            scratch.output.data() + j * hidden, hidden * sizeof(float));
            }
        }
    }

    void prepare(std::size_t index, std::size_t tokens, bool cpu_allowed, bool observe) {
        Layer& layer = layers.at(index);
        auto* host_ids = static_cast<const std::int32_t*>(routes->data());
        auto* parts = static_cast<std::uint8_t*>(selection->data());
        auto* tables = static_cast<Weight*>(entries->data());
        const auto count = layer.inputs.experts.size();
        std::fill_n(tables, 3 * count, Weight{});
        used.clear(); cpu_jobs.clear(); dma_jobs.clear();
        std::array<bool, 512> routed{};
        for (std::size_t pair = 0; pair < layer.top * tokens; ++pair) {
            const auto e = host_ids[pair];
            if (e < 0 || std::size_t(e) >= count) { throw std::runtime_error("hybrid experts: invalid routed expert"); }
            routed[e] = true;
            if (observe) {
                ++counters.routes;
                if (layer.slot_of[e] >= 0) { ++counters.hits; }
                auto& count = layer.inputs.route_counts[e];
                if (count != std::numeric_limits<std::uint64_t>::max()) { ++count; }
            }
        }
        std::size_t misses = 0;
        for (std::size_t e = 0; e < count; ++e) { misses += routed[e] && layer.slot_of[e] < 0; }
        std::size_t dma_left = cpu_allowed ? static_cast<std::size_t>(std::ceil(misses * *options.dma_share)) : misses;
        std::array<bool, 512> gpu{};
        for (std::size_t e = 0; e < count; ++e) {
            if (!routed[e]) { continue; }
            used.push_back(static_cast<std::int32_t>(e));
            const auto slot = layer.slot_of[e];
            if (slot >= 0) {
                auto* target = slot_base(layer, std::size_t(slot));
                const auto resident = pack(layer.inputs.experts[e], nullptr, target);
                for (std::size_t p = 0; p < resident.size(); ++p) { tables[p * count + e] = resident[p]; }
                gpu[e] = true;
            } else if (dma_left) {
                --dma_left;
                dma_jobs.push_back(static_cast<std::int32_t>(e));
                gpu[e] = true;
            } else { cpu_jobs.push_back(static_cast<std::int32_t>(e)); }
        }
        for (std::size_t pair = 0; pair < layer.top * tokens; ++pair) {
            const auto e = host_ids[pair];
            parts[pair] = gpu[e];
            if (observe && layer.slot_of[e] < 0) {
                if (gpu[e]) { ++counters.dma_routes; } else { ++counters.cpu_routes; }
            }
            if (observe && maps != nullptr) {
                const bool cached = layer.slot_of[e] >= 0;
                maps->add(index, std::size_t(e),
                          cached ? ExpertMap::Served::Cached : ExpertMap::Served::Missed, 1);
                if (!cached && !gpu[e]) {
                    maps->add(index, std::size_t(e), ExpertMap::Served::Cpu, 1);
                }
            }
        }
        if (observe && maps != nullptr) { maps->end_call(index); }
    }

    void reduce(const Layer& layer, std::size_t tokens) {
        auto* total = static_cast<float*>(sum->data());
        const auto* parts = static_cast<const std::uint8_t*>(selection->data());
        const auto* probability = static_cast<const float*>(route_weights->data());
        const std::size_t hidden = layer.hidden, top = layer.top;
        std::fill_n(total, tokens * hidden, 0.0F);
        // Worker completion order never controls the reduction order.
        for (std::size_t pair = 0; pair < tokens * top; ++pair) {
            if (parts[pair]) { continue; }
            for (std::size_t h = 0; h < hidden; ++h) {
                total[pair / top * hidden + h] += products[pair * hidden + h] * probability[pair];
            }
        }
    }

    void adapt(Layer& layer, std::size_t tokens, bool observe) {
        if (observe && options.adaptive_cache && !layer.expert_of.empty()) {
            const auto* host_ids = static_cast<const std::int32_t*>(routes->data());
            const auto decay = std::pow(0.999, double(tokens));
            for (auto& score : layer.score) { score *= decay; }
            for (std::size_t pair = 0; pair < layer.top * tokens; ++pair) { layer.score[host_ids[pair]] += 1; }
            std::int32_t best = -1;
            for (const auto e : used) {
                if (layer.slot_of[e] < 0 && (best < 0 || layer.score[e] > layer.score[best])) { best = e; }
            }
            const auto victim = std::min_element(layer.expert_of.begin(), layer.expert_of.end(), [&](auto a, auto b) {
                return layer.score[a] < layer.score[b];
            });
            if (best >= 0 && layer.score[best] > 1.25 * layer.score[*victim] + 0.5) {
                admit(layer, best, static_cast<std::size_t>(victim - layer.expert_of.begin()));
            }
        }
    }

    void remember_failure() noexcept {
        std::lock_guard lock(failure_mutex);
        if (!failure) { failure = std::current_exception(); }
    }

    void service(Rank& rank, const CudaHostHandshake::Request& request) noexcept {
        auto& handshake = *rank.handshake;
        const auto tokens = request.width;
        const bool cpu_allowed = request.flags & 1U;
        const bool observe = observing.load(std::memory_order_acquire);
        bool computing = false, prepared = false, succeeded = false;
        if (rank.copies) { rank.copies->restart(); }
        handshake.phase("preparing the request");
        const std::lock_guard state_lock(state_mutex);
        try {
            // A failed graph still drains every subsequent exchange with inert operands. Its
            // incomplete output/state is discarded at the executor's transaction boundary.
            {
                const std::lock_guard lock(failure_mutex);
                if (failure) { std::rethrow_exception(failure); }
            }
            auto& layer = layers.at(request.tag);
            RankBinding bind(device, layer.inputs.rank);
            cancelled = cancellation.load(std::memory_order_acquire);
            check_cancelled();
            prepare(request.tag, tokens, cpu_allowed, observe);
            next_job.store(0, std::memory_order_relaxed);
            if (!cpu_jobs.empty()) {
                pool.start(std::min(workers.size(), cpu_jobs.size()),
                           [this, &layer, tokens](std::size_t worker) { cpu(layer, worker, tokens); });
                computing = true;
            }
            if (!dma_jobs.empty()) { stage(layer, rank, static_cast<Weight*>(entries->data())); }
            if (rank.copies) { rank.copies->publish(request.sequence); }
            handshake.prepared(request.sequence);
            handshake.phase("computing the CPU share and reducing it");
            prepared = true;
            if (computing) { pool.finish(); computing = false; }
            check_cancelled();
            if (cpu_allowed) { reduce(layer, tokens); }
            succeeded = true;
        } catch (...) {
            remember_failure();
            if (computing) { try { pool.finish(); } catch (...) {} }
            if (!rank.copies) {
                try {
                    const auto& layer = layers.at(request.tag);
                    RankBinding bind(device, layer.inputs.rank);
                    CUDA_CHECK(
                        ninfer::wait_for_stream(device.rank(layer.inputs.rank).transfer_stream));
                } catch (...) { remember_failure(); }
            }
            // If preparation has already been published, parts/tables belong to the GPU until
            // retirement. Otherwise mask every routed lane before letting the graph proceed.
            if (!prepared) {
                if (rank.copies) {
                    rank.copies->restart();
                    rank.copies->publish(request.sequence);
                }
                std::memset(selection->data(), 0, max_top * tokens);
                std::memset(entries->data(), 0, entries->size());
            }
            if (cpu_allowed) { std::memset(sum->data(), 0, tokens * kMaxHidden * sizeof(float)); }
        }
        cancelled = nullptr;
        handshake.prepared(request.sequence);
        handshake.completed(request.sequence);
        handshake.phase("waiting for the device to retire the request");
        // Never synchronize the compute stream here: its graph may already contain the next
        // request, which only this supervisor can prepare. Retire acknowledges just this layer.
        while (!handshake.retired(request.sequence) && !gpu_finished.load(std::memory_order_acquire) &&
               !stopping.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        if (rank.copies) { rank.copies->restart(); }
        if (succeeded && handshake.retired(request.sequence) && !stopping.load(std::memory_order_acquire)) {
            try {
                auto& layer = layers[request.tag];
                RankBinding bind(device, layer.inputs.rank);
                adapt(layer, tokens, observe);
            } catch (...) { remember_failure(); }
        }
        if (rank.copies && options.adaptive_cache) { rank.copies->publish(request.sequence); }
        handshake.release(request.sequence);
        handshake.phase("waiting for a request");
    }

    void supervise() noexcept {
        while (!stopping.load(std::memory_order_acquire)) {
            if (!active.load(std::memory_order_acquire)) {
                std::unique_lock lock(wake_mutex);
                wake.wait(lock, [this] {
                    return active.load(std::memory_order_acquire) || stopping.load(std::memory_order_acquire);
                });
                continue;
            }
            bool worked = false;
            for (auto& rank : ranks) {
                if (!rank.handshake) { continue; }
                if (const auto request = rank.handshake->pending(rank.served.load(std::memory_order_acquire))) {
                    service(rank, *request);
                    rank.served.store(request->sequence, std::memory_order_release);
                    worked = true;
                }
            }
            if (!worked) { std::this_thread::yield(); }
        }
    }

    void run(std::size_t index, const Tensor& x, const Tensor& ids, const Tensor& weights,
             const Tensor* shared, ops::NativeMoeWeights banks, bool cpu_allowed,
             WorkspaceArena& workspace, Tensor& output) {
        auto& layer = layers.at(index);
        auto& rank = ranks[layer.inputs.rank];
        RankBinding bind(device, layer.inputs.rank);
        const auto stream = device.rank(layer.inputs.rank).stream;
        const auto tokens = static_cast<std::size_t>(x.ne[1]);
        const std::size_t hidden = layer.hidden, top = layer.top;
        if (tokens == 0 || tokens > capacity) { throw std::invalid_argument("hybrid experts: invalid token count"); }
        if (std::size_t(x.ne[0]) != hidden || std::size_t(ids.ne[0]) != top) {
            throw std::invalid_argument("hybrid experts: input width or routes differ from the layer's");
        }
        cpu_allowed = cpu_allowed && tokens <= kCpuTokens;
        CUDA_CHECK(cudaMemcpyAsync(routes->data(), ids.data, top * tokens * sizeof(std::int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        if (cpu_allowed) {
            CUDA_CHECK(cudaMemcpyAsync(activations->data(), x.data, tokens * hidden * 2,
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(route_weights->data(), weights.data, tokens * top * 4,
                                       cudaMemcpyDeviceToHost, stream));
        }
        rank.handshake->publish(static_cast<std::uint32_t>(index), static_cast<std::uint32_t>(tokens),
                                cpu_allowed ? 1U : 0U, stream);
        rank.handshake->wait_prepared(stream);
        if (rank.copies) {
            rank.copies->launch_published(stream,
                                          static_cast<const std::uint32_t*>(rank.sequence.p));
        }
        const auto count = layer.inputs.experts.size();
        entries->to_device(rank.tables.p, 3 * count * sizeof(Weight), stream);
        selection->to_device(rank.parts.p, top * tokens, stream);
        banks.gate.experts = static_cast<const Weight*>(rank.tables.p);
        banks.up.experts = banks.gate.experts + count;
        banks.down.experts = banks.up.experts + count;
        const Tensor mask(rank.parts.p, DType::U8, {static_cast<std::int32_t>(top), static_cast<std::int32_t>(tokens)});
        {
            auto scope = workspace.scope();
            ops::moe_experts_native(x, ids, weights, shared, banks, &mask, workspace, output, stream);
        }
        rank.handshake->wait_completed(stream);
        if (cpu_allowed) {
            sum->to_device(rank.cpu_sum.p, tokens * hidden * 4, stream);
            const Tensor partial(rank.cpu_sum.p, DType::FP32, {static_cast<std::int32_t>(hidden), static_cast<std::int32_t>(tokens)});
            ops::residual_add(partial, output, stream);
        }
        rank.handshake->retire(stream);
        if (rank.copies && options.adaptive_cache) {
            // Release orders this second list after the old slot's last read. A new request
            // cannot reuse the list until this stream has consumed the admission.
            rank.copies->launch_published(stream,
                                          static_cast<const std::uint32_t*>(rank.sequence.p));
        }
    }

    void finish() {
        if (!active.load(std::memory_order_acquire)) { return; }
        std::exception_ptr error;
        try { device.synchronize(); } catch (...) { error = std::current_exception(); }
        // An enqueue failure can leave a published request without a retire kernel. Once all
        // queued GPU work ends, let that request drain too before releasing borrowed pointers.
        gpu_finished.store(true, std::memory_order_release);
        for (auto& rank : ranks) {
            if (!rank.handshake) { continue; }
            while (rank.handshake->pending(rank.served.load(std::memory_order_acquire))) {
                std::this_thread::yield();
            }
        }
        active.store(false, std::memory_order_release);
        cancellation.store(nullptr, std::memory_order_release);
        {
            const std::lock_guard lock(failure_mutex);
            const auto worker_error = std::exchange(failure, nullptr);
            if (!error) { error = worker_error; }
        }
        if (error) { std::rethrow_exception(error); }
    }
};

HybridExperts::HybridExperts(DeviceContext& d, std::vector<HybridExpertLayer> layers,
                             std::uint32_t tokens, std::uint64_t cache_bytes,
                             HybridExpertOptions options, std::function<void()> before_cpu,
                             std::optional<bool> mapped_exchange)
    : impl_(std::make_unique<Impl>(d, std::move(layers), tokens, cache_bytes, options,
                                   std::move(before_cpu),
                                   mapped_exchange.value_or(constrained_expert_copies(d)))) {}
HybridExperts::~HybridExperts() = default;
void HybridExperts::run(std::size_t layer, const Tensor& x, const Tensor& ids, const Tensor& weights,
                         const Tensor* shared, ops::NativeMoeWeights banks, bool cpu_allowed,
                         WorkspaceArena& workspace, Tensor& output) {
    impl_->run(layer, x, ids, weights, shared, banks, cpu_allowed, workspace, output);
}
void HybridExperts::begin(const std::atomic<bool>* cancelled, bool observe) {
    const std::lock_guard lock(impl_->wake_mutex);
    impl_->cancellation.store(cancelled, std::memory_order_release);
    impl_->observing.store(observe, std::memory_order_release);
    impl_->gpu_finished.store(false, std::memory_order_release);
    impl_->active.store(true, std::memory_order_release);
    impl_->wake.notify_one();
}
void HybridExperts::finish() { impl_->finish(); }
void HybridExperts::map_routes(ExpertMaps* maps) {
    const std::lock_guard lock(impl_->state_mutex);
    impl_->maps = maps;
}
ExpertRouteCounts HybridExperts::route_counts() const {
    const std::lock_guard lock(impl_->state_mutex);
    ExpertRouteCounts out;
    out.reserve(impl_->layers.size());
    for (const auto& layer : impl_->layers) { out.push_back(layer.inputs.route_counts); }
    return out;
}
ExpertCacheStats HybridExperts::stats() const noexcept {
    const std::lock_guard lock(impl_->state_mutex);
    return impl_->counters;
}
std::uint64_t HybridExperts::cache_bytes(std::size_t rank) const { return impl_->ranks.at(rank).cache_bytes; }
std::vector<std::uint64_t> HybridExperts::grow(std::span<const std::uint64_t> bytes_by_rank) {
    return impl_->grow(bytes_by_rank);
}
std::uint64_t HybridExperts::working_bytes(std::size_t index) const {
    const auto& r = impl_->ranks.at(index);
    return r.slots.bytes + r.tables.bytes + r.parts.bytes + r.cpu_sum.bytes + r.sequence.bytes;
}
std::string HybridExperts::execution_profile() const {
    const std::lock_guard lock(impl_->state_mutex);
    std::uint64_t hash = 1469598103934665603ULL;
    const auto word = [&](std::uint32_t value) {
        for (int i = 0; i < 4; ++i) { hash = (hash ^ ((value >> (8 * i)) & 255U)) * 1099511628211ULL; }
    };
    word(std::bit_cast<std::uint32_t>(*impl_->options.dma_share));
    word(impl_->options.adaptive_cache);
    for (const auto& layer : impl_->layers) {
        word(static_cast<std::uint32_t>(layer.inputs.rank));
        word(static_cast<std::uint32_t>(layer.slot_of.size()));
        for (const auto slot : layer.slot_of) { word(static_cast<std::uint32_t>(slot)); }
    }
    return "native-hybrid-" + std::string(ops::cpu_expert_backend_name(ops::CpuExpertBackend::Automatic)) +
           "-" + std::to_string(hash);
}

} // namespace ninfer::models::qwen4_exp
