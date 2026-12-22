// A streamed sparse-attention layer (kv_stream.h) against the same layer kept resident: one
// sequence's K and V go through kv_cache_append into a resident identity-layout cache and into the
// streamed layer's host copy, scattered through a page table,; before every narrow call's attention
// kv_stream_resolve makes the call's blocks resident in a small device pool, and
// sparse_softmax_attention over the pool must give the resident attention's output bit for bit,
// since only the addresses differ. After every call the map must be consistent (each slot names the
// block whose table entry names it) and every resident block's bytes must equal the host copy's in
// every plane: no slot is ever stale.
//
// The calls cover single decode steps against a pool of one query's minimum (every step evicts),
// verification widths up to 16 with rejected positions rewritten by the next call, wide prompt
// calls followed by kv_stream_evict, and single steps and KV-only calls replayed from captured
// graphs whose position, inputs and selections change between replays.
#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/paged_kv_storage.h"
#include "core/pinned_memory.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/kv_stream.h"
#include "ninfer/ops/sparse_attention.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kDim = 256, kTop = 512, kPage = 64, kBlock = 4;

const char* storage_name(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::BFloat16: return "bf16";
    case KvCacheStorage::Float16:
        return "fp16";
    case KvCacheStorage::Int8Group64: return "int8";
    case KvCacheStorage::Fp8E4M3Row256: return "fp8";
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64: return "rk8v4";
    case KvCacheStorage::Nvfp4Group16: return "nvfp4";
    default: return "?";
    }
}

// The planes of one storage: data and optional scales of K and V.
struct PlaneSpec {
    std::int32_t leading = 0;
    DType dtype          = DType::U8;
};

std::vector<PlaneSpec> plane_specs(KvCacheStorage storage) {
    const PagedKVStorageLayout layout = paged_kv_storage_layout(storage, kDim);
    std::vector<PlaneSpec> out{{layout.key.data_leading_extent, layout.key.data_dtype},
                               {layout.value.data_leading_extent, layout.value.data_dtype}};
    if (layout.key.has_scale()) {
        out.push_back({layout.key.scale_leading_extent, layout.key.scale_dtype});
    }
    if (layout.value.has_scale()) {
        out.push_back({layout.value.scale_leading_extent, layout.value.scale_dtype});
    }
    return out;
}

std::size_t row_bytes(const PlaneSpec& plane) {
    return std::size_t(plane.leading) * dtype_size(plane.dtype);
}

// One streamed layer beside its resident twin.
struct Layer {
    KvCacheStorage storage;
    int heads, query_heads;
    int pages = 0, slots = 0, blocks = 0;
    std::vector<PlaneSpec> specs;
    std::vector<std::unique_ptr<GuardedDeviceBuffer>> resident, pool;
    std::vector<std::unique_ptr<PinnedHostBuffer>> host;
    // The host copy goes through a page table that reverses its pages after an unused first one
    // (`host_pages`), as a shared context store's would scatter them.
    DeviceBuffer identity, host_table_memory, map_memory, table_memory;
    // The pool's planes: this layer's own, or with a shared pool the first owner's.
    std::vector<void*> pool_data;
    std::vector<std::int32_t> host_table;
    int host_pages = 0;
    ops::KvStreamMap map;
    PagedKVLayerView resident_view{}, host_view{}, pool_view{};

    // With `owners` > 1 the layers share one pool: the first (`first` null) holds it and every
    // other names it as `first`, with its own owner index.
    Layer(KvCacheStorage s, int length, int pool_slots, int kv_heads = 2, int group = 12,
          int owners = 1, int owner = 0, Layer* first = nullptr)
        : storage(s), heads(kv_heads), query_heads(kv_heads * group),
          pages((length + kPage - 1) / kPage), slots(pool_slots), blocks(pages * (kPage / kBlock)),
          specs(plane_specs(s)) {
        for (const PlaneSpec& plane : specs) {
            const std::size_t page_bytes = row_bytes(plane) * kPage * heads;
            resident.push_back(std::make_unique<GuardedDeviceBuffer>(page_bytes * pages));
            resident.back()->fill(0);
            host.push_back(std::make_unique<PinnedHostBuffer>(page_bytes * (pages + 1)));
            std::memset(host.back()->data(), 0, page_bytes * (pages + 1));
            if (first == nullptr) {
                pool.push_back(std::make_unique<GuardedDeviceBuffer>(row_bytes(plane) * kBlock *
                                                                     heads * slots));
                pool.back()->fill(0);
                pool_data.push_back(pool.back()->data());
            } else {
                pool_data.push_back(first->pool_data[pool_data.size()]);
            }
        }
        std::vector<std::int32_t> table(static_cast<std::size_t>(pages));
        std::iota(table.begin(), table.end(), 0);
        identity   = to_device(table);
        host_pages = pages + 1;
        host_table.resize(static_cast<std::size_t>(pages));
        for (int page = 0; page < pages; ++page) { host_table[std::size_t(page)] = pages - page; }
        host_table_memory = to_device(host_table);
        if (owners == 1) {
            map_memory = DeviceBuffer(ops::kv_stream_map_bytes(blocks, slots));
            map        = ops::kv_stream_map(map_memory.p, blocks, slots);
        } else {
            ops::KvStreamMap shared;
            if (first == nullptr) {
                map_memory = DeviceBuffer(ops::kv_stream_shared_bytes(blocks, slots, owners));
                shared     = ops::kv_stream_shared_map(map_memory.p, blocks, slots, owners);
                ops::kv_stream_reset_shared(shared, nullptr);
            } else {
                shared = first->map;
            }
            table_memory = DeviceBuffer(ops::kv_stream_table_bytes(blocks));
            map          = ops::kv_stream_owner_map(shared, table_memory.p, owner);
        }
        ops::kv_stream_reset(map, nullptr);
        const auto view = [&](auto data_of, std::int32_t page_tokens, std::int32_t count,
                              Tensor table_tensor) {
            PagedKVLayerView out{};
            Tensor* targets[4] = {&out.k_pages, &out.v_pages, &out.k_scale_pages,
                                  &out.v_scale_pages};
            const PagedKVStorageLayout layout = paged_kv_storage_layout(storage, kDim);
            std::size_t next                  = 0;
            for (int i = 0; i < 4; ++i) {
                const bool present = i < 2 || (i == 2 && layout.key.has_scale()) ||
                                     (i == 3 && layout.value.has_scale());
                if (!present) { continue; }
                *targets[i] = Tensor(data_of(next), specs[next].dtype,
                                     {specs[next].leading, page_tokens, heads, count});
                ++next;
            }
            out.block_table  = table_tensor;
            out.head_dim     = kDim;
            out.num_kv_heads = heads;
            out.storage      = storage;
            return out;
        };
        const Tensor identity_table(identity.p, DType::I32, {pages});
        resident_view = view([&](std::size_t i) { return resident[i]->data(); }, kPage, pages,
                             identity_table);
        host_view     = view([&](std::size_t i) { return host[i]->data(); }, kPage, host_pages,
                         Tensor(host_table_memory.p, DType::I32, {pages}));
        pool_view     = view([&](std::size_t i) { return pool_data[i]; }, kBlock, slots,
                         Tensor(map.table, DType::I32, {blocks}));
    }

    // Every resident block's bytes against the host copy, and the map's consistency.
    int check(const std::string& label, cudaStream_t stream) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto table      = from_device<std::int32_t>(map.table, std::size_t(blocks));
        const auto slot_block = from_device<std::int32_t>(map.slot_block, std::size_t(slots));
        std::vector<std::vector<std::uint8_t>> slots_bytes;
        for (std::size_t i = 0; i < specs.size(); ++i) {
            slots_bytes.push_back(from_device<std::uint8_t>(
                pool_data[i], row_bytes(specs[i]) * kBlock * heads * slots));
        }
        const int base = map.owner * blocks;
        for (int b = 0; b < blocks; ++b) {
            const int slot = table[std::size_t(b)];
            if (slot == -1) { continue; }
            if (slot < 0 || slot >= slots || slot_block[std::size_t(slot)] != base + b) {
                std::cerr << label << ": block " << b << " maps to slot " << slot
                          << " which does not name it\n";
                return 1;
            }
            for (std::size_t i = 0; i < specs.size(); ++i) {
                const std::size_t row = row_bytes(specs[i]);
                const auto* h         = static_cast<const std::uint8_t*>(host[i]->data());
                for (int head = 0; head < heads; ++head) {
                    const std::size_t source =
                        ((std::size_t(host_table[std::size_t(b / 16)]) * heads + head) * kPage +
                         (b % 16) * kBlock) *
                        row;
                    const std::size_t target = (std::size_t(slot) * heads + head) * kBlock * row;
                    if (std::memcmp(h + source, slots_bytes[i].data() + target, kBlock * row) != 0) {
                        std::cerr << label << ": resident block " << b << " (slot " << slot
                                  << ", plane " << i << ") differs from the host copy\n";
                        return 1;
                    }
                }
            }
        }
        for (int slot = 0; slot < slots; ++slot) {
            const int named = slot_block[std::size_t(slot)];
            if (named < 0 || named / blocks != map.owner) { continue; }
            const int b = named - base;
            if (table[std::size_t(b)] != slot) {
                std::cerr << label << ": slot " << slot << " names block " << b
                          << " whose table entry is " << table[std::size_t(b)] << '\n';
                return 1;
            }
        }
        int failures = 0;
        for (auto& buffer : pool) failures += buffer->verify_guards(label);
        for (auto& buffer : resident) failures += buffer->verify_guards(label);
        return failures;
    }
};

// Device inputs of one call of up to 16 (narrow) or `wide` tokens at fixed addresses.
struct Inputs {
    DeviceBuffer k, v, positions, first, selected, counts, q;

    Inputs(int capacity, int heads, int query_heads)
        : k(std::size_t(capacity) * heads * kDim * sizeof(float)), v(k.bytes),
          positions(std::size_t(capacity) * 4), first(4),
          selected(std::size_t(kTop) * ops::kKvStreamMaxTokens * 4),
          counts(std::size_t(ops::kKvStreamMaxTokens) * 4),
          q(std::size_t(ops::kKvStreamMaxTokens) * query_heads * kDim * 2) {}
};

class Sequence {
public:
    Sequence(Layer& layer, std::uint32_t seed, int wide)
        : layer_(layer), random_(seed), in_(std::max(wide, ops::kKvStreamMaxTokens), layer.heads, layer.query_heads),
          out_stream_(std::size_t(ops::kKvStreamMaxTokens) * layer_.query_heads * kDim * 2),
          out_resident_(out_stream_.bytes),
          workspace_(ops::sparse_softmax_attention_workspace_bytes(ops::kKvStreamMaxTokens)) {}

    int position() const { return position_; }
    void rewind(int to) { position_ = to; }

    // Appends `t` random positions at the current position to both caches.
    void append(int t, cudaStream_t stream) {
        std::vector<float> k(std::size_t(t) * layer_.heads * kDim), v(k.size());
        fill_uniform(k, std::uint32_t(random_()), -1.0f, 1.0f);
        fill_uniform(v, std::uint32_t(random_()), -2.0f, 2.0f);
        std::vector<std::uint16_t> kb(k.size()), vb(v.size());
        for (std::size_t i = 0; i < k.size(); ++i) {
            kb[i] = f32_to_bf16(k[i]);
            vb[i] = f32_to_bf16(v[i]);
        }
        std::vector<std::int32_t> positions(static_cast<std::size_t>(t));
        std::iota(positions.begin(), positions.end(), position_);
        const bool half = layer_.storage == KvCacheStorage::Float16;
        CUDA_CHECK(cudaMemcpyAsync(in_.k.p, half ? static_cast<const void*>(k.data()) : kb.data(),
                                   k.size() * (half ? sizeof(float) : 2), cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(in_.v.p, half ? static_cast<const void*>(v.data()) : vb.data(),
                                   v.size() * (half ? sizeof(float) : 2), cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(in_.positions.p, positions.data(), positions.size() * 4,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(in_.first.p, &position_, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void append_kernels(int t, const PagedKVLayerView& cache, cudaStream_t stream) {
        const auto dtype = layer_.storage == KvCacheStorage::Float16 ? DType::FP32 : DType::BF16;
        const Tensor k(in_.k.p, dtype, {kDim, layer_.heads, t});
        const Tensor v(in_.v.p, dtype, {kDim, layer_.heads, t});
        const Tensor positions(in_.positions.p, DType::I32, {t});
        ops::kv_cache_append(k, v, positions, cache, stream);
    }

    // Random selections and queries for `t` queries at the current position: recent blocks and
    // far ones, ascending and distinct, at most 512.
    void select(int t, cudaStream_t stream) {
        std::vector<std::int32_t> selected(std::size_t(kTop) * t, -1);
        std::vector<std::int32_t> counts(static_cast<std::size_t>(t));
        for (int q = 0; q < t; ++q) {
            const int complete = (position_ + q + 1) / kBlock;
            std::set<int> chosen;
            if (complete <= kTop) {
                for (int b = 0; b < complete; ++b) chosen.insert(b);
            } else {
                const int recent = std::min(complete, 96);
                for (int b = complete - recent; b < complete; ++b) chosen.insert(b);
                std::uniform_int_distribution<int> any(0, complete - 1);
                while (int(chosen.size()) < kTop) chosen.insert(any(random_));
            }
            counts[std::size_t(q)] = int(chosen.size());
            std::copy(chosen.begin(), chosen.end(), selected.begin() + std::ptrdiff_t(q) * kTop);
        }
        std::vector<float> q(std::size_t(t) * layer_.query_heads * kDim);
        fill_uniform(q, std::uint32_t(random_()), -1.0f, 1.0f);
        std::vector<std::uint16_t> qb(q.size());
        for (std::size_t i = 0; i < q.size(); ++i) qb[i] = f32_to_bf16(q[i]);
        CUDA_CHECK(cudaMemcpyAsync(in_.selected.p, selected.data(), selected.size() * 4,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(in_.counts.p, counts.data(), counts.size() * 4,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(in_.q.p, qb.data(), qb.size() * 2, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // The streamed call: append into the host copy, resolve, attend over the pool.
    void streamed(int t, cudaStream_t stream) {
        append_kernels(t, layer_.host_view, stream);
        const Tensor first(in_.first.p, DType::I32, {1});
        const Tensor selected(in_.selected.p, DType::I32, {kTop, t});
        const Tensor counts(in_.counts.p, DType::I32, {t});
        ops::kv_stream_resolve(layer_.map, first, selected, counts, layer_.host_view,
                               layer_.pool_view, stream);
        attend(t, layer_.pool_view, out_stream_.p, stream);
    }

    void attend(int t, const PagedKVLayerView& cache, void* out, cudaStream_t stream) {
        const Tensor q(in_.q.p, DType::BF16, {kDim, layer_.query_heads, t});
        const Tensor first(in_.first.p, DType::I32, {1});
        const Tensor selected(in_.selected.p, DType::I32, {kTop, t});
        const Tensor counts(in_.counts.p, DType::I32, {t});
        Tensor result(out, DType::BF16, {kDim, layer_.query_heads, t});
        ops::sparse_softmax_attention(q, first, selected, counts, cache, 1.0f / 16.0f, workspace_,
                                      result, stream);
    }

    // The resident twin of the call, then the comparison.
    int compare(int t, const std::string& label, cudaStream_t stream) {
        append_kernels(t, layer_.resident_view, stream);
        attend(t, layer_.resident_view, out_resident_.p, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const std::size_t n = std::size_t(t) * layer_.query_heads * kDim;
        return verify_exact(label.c_str(), from_device<std::uint16_t>(out_stream_.p, n),
                            from_device<std::uint16_t>(out_resident_.p, n));
    }

    // A wide call: both caches take its positions; the pool drops the blocks it wrote.
    void wide(int t, cudaStream_t stream) {
        append(t, stream);
        kv_only(t, stream);
        position_ += t;
    }

    // The launches of a call that only appends (a prompt chunk, the MTP cells of a drafted round)
    // after append(): they read its position on the device, so a captured graph replays them at
    // any position.
    void kv_only(int t, cudaStream_t stream) {
        append_kernels(t, layer_.host_view, stream);
        append_kernels(t, layer_.resident_view, stream);
        ops::kv_stream_evict(layer_.map, Tensor(in_.first.p, DType::I32, {1}), t, stream);
    }

    void advance(int t) { position_ += t; }

private:
    Layer& layer_;
    std::mt19937 random_;
    Inputs in_;
    DeviceBuffer out_stream_, out_resident_;
    WorkspaceArena workspace_;
    int position_ = 0;
};

struct Plan {
    const char* name;
    int length, slots, prompt, steps;
    std::vector<int> widths;
    bool rewrites = false, wide_calls = false, graph = false;
    bool kv_graph = false; // every 13th call appends 4 positions only, replayed from a graph
};

int run(KvCacheStorage storage, const Plan& plan, std::uint32_t seed, int heads = 2,
        int group = 12) {
    Layer layer(storage, plan.length, plan.slots, heads, group);
    Sequence sequence(layer, seed, 64);
    std::mt19937 random(seed ^ 0x5bd1e995u);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    int failures = 0;
    const std::string base = std::string("kv_stream ") + storage_name(storage) + " " +
                             plan.name + " heads=" + std::to_string(heads) +
                             " group=" + std::to_string(group);
    for (int done = 0; done < plan.prompt;) {
        const int t = std::min(64, plan.prompt - done);
        sequence.wide(t, stream);
        done += t;
    }
    failures += layer.check(base + " after the prompt", stream);

    cudaGraphExec_t graph = nullptr, kv_graph = nullptr;
    int calls             = 0;
    for (int step = 0; step < plan.steps && failures == 0; ++step) {
        if (plan.wide_calls && step % 17 == 16) {
            sequence.wide(40, stream);
            failures += layer.check(base + " after a wide call", stream);
            continue;
        }
        if (plan.kv_graph && step % 13 == 12) {
            constexpr int kCells = 4;
            sequence.append(kCells, stream);
            if (kv_graph == nullptr) {
                cudaGraph_t captured = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                sequence.kv_only(kCells, stream);
                CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
                CUDA_CHECK(cudaGraphInstantiate(&kv_graph, captured, 0));
                CUDA_CHECK(cudaGraphDestroy(captured));
            }
            CUDA_CHECK(cudaGraphLaunch(kv_graph, stream));
            sequence.advance(kCells);
            failures += layer.check(base + " after a replayed KV-only call at p=" +
                                        std::to_string(sequence.position()),
                                    stream);
            continue;
        }
        const int t = plan.widths[std::size_t(random()) % plan.widths.size()];
        if (sequence.position() + t > plan.length) { break; }
        sequence.append(t, stream);
        sequence.select(t, stream);
        if (plan.graph) {
            if (graph == nullptr) {
                cudaGraph_t captured = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                sequence.streamed(t, stream);
                CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
                CUDA_CHECK(cudaGraphInstantiate(&graph, captured, 0));
                CUDA_CHECK(cudaGraphDestroy(captured));
            }
            CUDA_CHECK(cudaGraphLaunch(graph, stream));
        } else {
            sequence.streamed(t, stream);
        }
        ++calls;
        const std::string label = base + " step " + std::to_string(step) + " p=" +
                                  std::to_string(sequence.position()) + " T=" + std::to_string(t);
        failures += sequence.compare(t, label, stream);
        if (step % 7 == 0) { failures += layer.check(label, stream); }
        // A verification keeps a prefix of its positions; the next call rewrites the rest.
        const int kept = plan.rewrites && t > 1 ? 1 + int(random() % std::uint32_t(t)) : t;
        sequence.advance(kept);
    }
    if (graph != nullptr) { CUDA_CHECK(cudaGraphExecDestroy(graph)); }
    if (kv_graph != nullptr) { CUDA_CHECK(cudaGraphExecDestroy(kv_graph)); }
    failures += layer.check(base + " at the end", stream);
    const ops::KvStreamCounters counters = ops::kv_stream_counters(layer.map, stream);
    if (counters.overflow || counters.calls != std::uint64_t(calls) || counters.copies == 0 ||
        counters.lookups < counters.copies) {
        std::cerr << base << ": counters calls=" << counters.calls << " (expected " << calls
                  << ") lookups=" << counters.lookups << " copies=" << counters.copies
                  << " overflow=" << counters.overflow << '\n';
        ++failures;
    }
    std::cout << base << ": " << calls << " calls, " << counters.lookups << " lookups, "
              << counters.copies << " copies\n";
    CUDA_CHECK(cudaStreamDestroy(stream));
    return failures;
}

// The selective copy keeps the union, not the whole prefix. Every storage is
// checked across two calls with different unions and a repeated selection.
int run_selective_stage(KvCacheStorage storage, std::uint32_t seed, int tokens) {
    Layer layer(storage, 4096, ops::kv_stream_minimum_slots(1));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::mt19937 random(seed);
    for (std::size_t i = 0; i < layer.host.size(); ++i) {
        auto* bytes = static_cast<std::uint8_t*>(layer.host[i]->data());
        const std::size_t size = row_bytes(layer.specs[i]) * kPage * layer.heads * layer.pages;
        for (std::size_t b = 0; b < size; ++b) { bytes[b] = static_cast<std::uint8_t>(random()); }
    }
    DeviceBuffer selected_buf(std::size_t(kTop) * tokens * sizeof(std::int32_t));
    DeviceBuffer count_buf(tokens * sizeof(std::int32_t));
    DeviceBuffer first_buf(sizeof(std::int32_t));
    DeviceBuffer visited(ops::kv_stream_visited_bytes(layer.pages));
    const Tensor selected(selected_buf.p, DType::I32, {kTop, tokens});
    const Tensor counts(count_buf.p, DType::I32, {tokens});
    const Tensor first(first_buf.p, DType::I32, {1});
    int failures = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (auto& plane : layer.resident) { plane->fill(0x5a); }
        const int position = tokens == 3 ? (pass == 0 ? 4030 : 3890) : 3582 + pass * kPage;
        std::vector<std::vector<std::int32_t>> blocks(tokens);
        if (tokens == 3) {
            blocks = {{0, 112, 512, 112}, {1007}, {}};
            if (pass == 1) { blocks = {{16, 31}, {}, {512, 513}}; }
        } else {
            // The first pass collides across all queries at a full selection. The
            // second leaves most pages untouched, including many just visited.
            for (int q = 0; q < tokens; ++q) {
                if (pass == 0) {
                    blocks[q].resize(kTop);
                    std::iota(blocks[q].begin(), blocks[q].end(), q % 7);
                } else if (q % 3 == 0) {
                    blocks[q] = {128, 256, 705};
                }
            }
        }
        std::vector<std::int32_t> selection(std::size_t(kTop) * tokens, 0);
        std::vector<std::int32_t> count(tokens);
        std::set<int> expected;
        for (int q = 0; q < tokens; ++q) {
            count[q] = static_cast<std::int32_t>(blocks[q].size());
            std::copy(blocks[q].begin(), blocks[q].end(), selection.begin() + q * kTop);
            for (int block : blocks[q]) { expected.insert(block * kBlock / kPage); }
            const int p = position + q;
            if ((p + 1) % kBlock != 0) { expected.insert(p / kPage); }
        }
        CUDA_CHECK(cudaMemcpyAsync(selected_buf.p, selection.data(), selected_buf.bytes,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(count_buf.p, count.data(), count_buf.bytes,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(first_buf.p, &position, sizeof(position),
                                   cudaMemcpyHostToDevice, stream));
        ops::kv_stream_stage_selected(first, selected, counts, layer.host_view,
                                      layer.resident_view, visited.p, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (std::size_t i = 0; i < layer.specs.size(); ++i) {
            const std::size_t page_bytes = row_bytes(layer.specs[i]) * kPage * layer.heads;
            const auto staged = from_device<std::uint8_t>(layer.resident[i]->data(),
                                                         page_bytes * layer.pages);
            const auto* host = static_cast<const std::uint8_t*>(layer.host[i]->data());
            for (int page = 0; page < layer.pages; ++page) {
                const std::size_t base = std::size_t(page) * page_bytes;
                const auto source = std::size_t(layer.host_table[std::size_t(page)]) * page_bytes;
                const bool equal = expected.count(page) != 0
                    ? std::memcmp(staged.data() + base, host + source, page_bytes) == 0
                    : std::all_of(staged.begin() + base, staged.begin() + base + page_bytes,
                                  [](std::uint8_t byte) { return byte == 0x5a; });
                if (!equal) {
                    std::cerr << "selective staging " << storage_name(storage)
                              << " pass " << pass << " plane " << i << " page " << page << '\n';
                    ++failures;
                }
            }
            failures += layer.resident[i]->verify_guards("selective staging");
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::cout << "selective staging " << storage_name(storage) << ": "
              << (failures == 0 ? "ok" : "FAILED") << '\n';
    return failures;
}

// Several sequences share one pool (a shared map, one table each): their narrow calls interleave
// on one stream, each against its own resident twin, so a call often takes the slots another
// sequence's blocks held. Midway one owner is reset, as a new request would: its blocks leave the
// pool, the others' stay consistent, and it carries on from an empty table.
int run_shared(KvCacheStorage storage, std::uint32_t seed, int owners, int slots,
               const std::vector<int>& widths) {
    constexpr int kLength = 16000, kPrompt = 9000, kSteps = 90;
    std::vector<std::unique_ptr<Layer>> layers;
    std::vector<std::unique_ptr<Sequence>> sequences;
    for (int o = 0; o < owners; ++o) {
        layers.push_back(std::make_unique<Layer>(storage, kLength, slots, 2, 12, owners, o,
                                                 o == 0 ? nullptr : layers.front().get()));
        sequences.push_back(std::make_unique<Sequence>(*layers.back(), seed + 31u * o, 64));
    }
    std::mt19937 random(seed ^ 0x2545f491u);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const std::string base = std::string("kv_stream shared ") + storage_name(storage) +
                             " owners=" + std::to_string(owners) +
                             " slots=" + std::to_string(slots);
    int failures = 0;
    for (int o = 0; o < owners; ++o) {
        // Different prompt lengths, so the owners' blocks differ in number and position.
        const int prompt = kPrompt - 700 * o;
        for (int done = 0; done < prompt;) {
            const int t = std::min(64, prompt - done);
            sequences[std::size_t(o)]->wide(t, stream);
            done += t;
        }
    }
    int calls = 0;
    for (int step = 0; step < kSteps && failures == 0; ++step) {
        if (step == kSteps / 2) {
            ops::kv_stream_reset(layers.front()->map, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto table = from_device<std::int32_t>(layers.front()->map.table,
                                                         std::size_t(layers.front()->blocks));
            const auto named =
                from_device<std::int32_t>(layers.front()->map.slot_block, std::size_t(slots));
            const bool emptied =
                std::all_of(table.begin(), table.end(), [](int x) { return x == -1; }) &&
                std::none_of(named.begin(), named.end(),
                             [&](int x) { return x >= 0 && x / layers.front()->blocks == 0; });
            if (!emptied) {
                std::cerr << base << ": the reset owner still holds blocks\n";
                ++failures;
            }
            for (int o = 0; o < owners; ++o) {
                failures += layers[std::size_t(o)]->check(base + " after a reset", stream);
            }
        }
        for (int o = 0; o < owners && failures == 0; ++o) {
            Sequence& sequence = *sequences[std::size_t(o)];
            const int t        = widths[std::size_t(random()) % widths.size()];
            if (sequence.position() + t > kLength) { continue; }
            sequence.append(t, stream);
            sequence.select(t, stream);
            sequence.streamed(t, stream);
            ++calls;
            const std::string label = base + " owner " + std::to_string(o) + " step " +
                                      std::to_string(step) + " T=" + std::to_string(t);
            failures += sequence.compare(t, label, stream);
            sequence.advance(t > 1 ? 1 + int(random() % std::uint32_t(t)) : t);
        }
        if (step % 9 == 0) {
            for (int o = 0; o < owners; ++o) {
                failures +=
                    layers[std::size_t(o)]->check(base + " step " + std::to_string(step), stream);
            }
        }
    }
    for (int o = 0; o < owners; ++o) {
        failures += layers[std::size_t(o)]->check(base + " at the end", stream);
    }
    const ops::KvStreamCounters counters = ops::kv_stream_counters(layers.front()->map, stream);
    if (counters.overflow || counters.copies == 0) {
        std::cerr << base << ": overflow=" << counters.overflow << " copies=" << counters.copies
                  << '\n';
        ++failures;
    }
    std::cout << base << ": " << calls << " calls, " << counters.lookups << " lookups, "
              << counters.copies << " copies\n";
    CUDA_CHECK(cudaStreamDestroy(stream));
    return failures;
}

// A pool whose backing grows with its sequence: the resolves take the first `limit` slots, raised
// before the calls that need more, also after a reset that keeps the limit.
int run_limited(KvCacheStorage storage, std::uint32_t seed) {
    constexpr int kLength = 8192, kSteps = 120;
    Layer layer(storage, kLength, kLength / kBlock);
    Sequence sequence(layer, seed, 64);
    std::mt19937 random(seed ^ 0x1b873593u);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const std::string base = std::string("kv_stream limited ") + storage_name(storage);
    int failures = 0, limit = 0;
    const auto raise = [&](int end) {
        const int need = (end + kBlock - 1) / kBlock;
        if (need <= limit) { return; }
        limit = std::min(need + 16, layer.slots);
        ops::kv_stream_limit(layer.map, limit, stream);
    };
    const auto within = [&](const std::string& label) {
        const int wrong  = layer.check(label, stream);
        const auto table = from_device<std::int32_t>(layer.map.table, std::size_t(layer.blocks));
        const int last   = *std::max_element(table.begin(), table.end());
        if (last >= limit) {
            std::cerr << label << ": slot " << last << " lies past the limit " << limit << '\n';
            return wrong + 1;
        }
        return wrong;
    };
    for (int step = 0; step < kSteps && failures == 0; ++step) {
        if (step % 4 == 3) {
            sequence.wide(64, stream);
            continue;
        }
        if (step == kSteps / 2) { ops::kv_stream_reset(layer.map, stream, limit); }
        const int t = 1 + int(random() % 3u); // the pool holds the blocks of three queries
        raise(sequence.position() + t);
        sequence.append(t, stream);
        sequence.select(t, stream);
        sequence.streamed(t, stream);
        const std::string label =
            base + " step " + std::to_string(step) + " limit=" + std::to_string(limit);
        failures += sequence.compare(t, label, stream) + within(label);
        sequence.advance(t);
    }
    const ops::KvStreamCounters counters = ops::kv_stream_counters(layer.map, stream);
    if (counters.overflow || counters.copies == 0 || limit >= layer.slots) {
        std::cerr << base << ": overflow=" << counters.overflow << " copies=" << counters.copies
                  << " limit=" << limit << " of " << layer.slots << '\n';
        ++failures;
    }
    // A reset without a limit gives every slot back.
    ops::kv_stream_reset(layer.map, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::cout << base << ": " << counters.copies << " copies, limit " << limit << " of "
              << layer.slots << '\n';
    CUDA_CHECK(cudaStreamDestroy(stream));
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const std::vector<Plan> plans{
        // One query's minimum pool against a long context: nearly every step evicts.
        {"single", 40000, ops::kv_stream_minimum_slots(1), 30000, 160, {1}},
        // Verification widths with rejected positions rewritten.
        {"verify", 12000, ops::kv_stream_minimum_slots(4), 2600, 160, {1, 2, 3, 4}, true},
        // Every narrow width, wide calls between them.
        {"wide", 26000, ops::kv_stream_minimum_slots(16), 21000, 120, {1, 5, 9, 16}, true, true},
        // Single steps replayed from one captured graph.
        {"graph", 20000, ops::kv_stream_minimum_slots(1), 9000, 120, {1}, false, false, true},
        // Single steps and KV-only calls, each replayed from its own captured graph.
        {"graph-kv", 20000, ops::kv_stream_minimum_slots(4), 9000, 120, {1}, false, false, true,
         true},
    };
    int failures = 0;
    std::uint32_t seed = 7300;
    for (const KvCacheStorage storage :
         {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
          KvCacheStorage::RotatedInt8KeyInt4ValueGroup64, KvCacheStorage::Nvfp4Group16,
          KvCacheStorage::Float16}) {
        for (const int tokens : {3, 64, 257}) {
            failures += run_selective_stage(storage, seed, tokens);
        }
        for (const Plan& plan : plans) { failures += run(storage, plan, seed++); }
        failures += run_limited(storage, seed++);
    }
    // TP2's target attention has one KV head on either rank, while the
    // head rank also runs the unsharded MTP block. A3B uses groups of 8,
    // Flash-Next groups of 12. Exercise both narrow and wide paths.
    for (const int group : {8, 12}) {
        for (const int heads : {1, 2}) {
            failures += run(KvCacheStorage::Int8Group64,
                            {"rank", 8192, ops::kv_stream_minimum_slots(1),
                             4097, 24, {1}, false, true, true},
                            seed++, heads, group);
            failures += run(KvCacheStorage::Int8Group64,
                            {"rank-verify", 8192, ops::kv_stream_minimum_slots(3),
                             4097, 24, {1, 2, 3}, true, true, false},
                            seed++, heads, group);
        }
    }
    // A shared pool: at one call's minimum every call takes the other owners' slots; larger, the
    // owners' blocks live side by side.
    for (const KvCacheStorage storage : {KvCacheStorage::Int8Group64, KvCacheStorage::BFloat16}) {
        failures += run_shared(storage, seed++, 3, ops::kv_stream_minimum_slots(1), {1});
        failures += run_shared(storage, seed++, 4, ops::kv_stream_minimum_slots(4), {1, 2, 3, 4});
        failures += run_shared(storage, seed++, 4, 3 * ops::kv_stream_minimum_slots(4), {1, 4});
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " kv_stream\n";
    return failures == 0 ? 0 : 1;
}
