// The sealed KV cache (--kv-dtype sk4v4, sk4v2, sk2v2). Sealing against a naive FP64 encoder: the
// means and scales of their formulas, and no chain coded worse than the encoder's own path.
// Attention against an FP64 oracle over the rows the cache holds, decoded by the independent host
// decoder (kv_sealed_host.h), on sequences of calls of every width: the edge store's rows, the
// pages a call seals, taps, batches with masked columns, gates, and bytes that do not depend on how
// the rows were cut into calls. The same for kv_cache_append and the sparse attention that follows
// it, over selected blocks, and over selected single positions (Mistral 5: blocks with row masks).

#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/paged_kv_storage.h"
#include "core/paged_kv_view.h"
#include "core/sealed_kv.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/kv_cache_seal.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/sparse_attention.h"
#include "ops/kv_sealed_host.h"
#include "ops/op_tester.h"
#include "ops/softmax_attention/dense/sealed/sealed_attention.h"
#include "ops/sparse_attention/sealed.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kPage    = kPagedKVPageSize;
constexpr float kScale = 0.0625F;
// A row's error over the probabilities' mean of the value rows' norms: against the query as the Op
// rounds it, where FP32 sums and the BF16 output are what is left, and against the query as given.
constexpr double kWorstRow   = 4.0e-3;
constexpr double kWorstQuery = 4.0e-2;

struct Geometry {
    int dim, q_heads, kv_heads;
};

const char* name_of(KvCacheStorage storage) {
    return storage == KvCacheStorage::SealedK4V4   ? "sk4v4"
           : storage == KvCacheStorage::SealedK4V2 ? "sk4v2"
                                                   : "sk2v2";
}

int bits_of(KvCacheStorage storage, bool values) {
    return values ? (storage == KvCacheStorage::SealedK4V4 ? 4 : 2)
                  : (storage == KvCacheStorage::SealedK2V2 ? 2 : 4);
}

std::uint16_t bits16(double value) { return f32_to_bf16(static_cast<float>(value)); }

// ---- Sealing -----------------------------------------------------------------------------------

// The squared error of a chain coded the documented way: a pass over the last eight and first eight
// symbols from equal costs picks the symbol before the first one, and the cheapest path that starts
// and ends there codes the chain.
double chain_error(int bits, const std::vector<double>& z) {
    const int pair = bits == 4 ? 1 : 2, count = 64 / pair;
    const auto advance = [&](std::array<double, 16>& cost, int s,
                             std::vector<std::array<int, 16>>& from) {
        std::array<double, 16> next{};
        std::array<int, 16> chosen{};
        for (int x = 0; x < 16; ++x) {
            double best = INFINITY;
            for (int p = 0; p < 16; ++p) {
                double total = cost[static_cast<std::size_t>(p)];
                for (int e = 0; e < pair; ++e) {
                    const double miss = z[static_cast<std::size_t>(s * pair + e)] -
                                        sealed::symbol_value(bits, x, p, e);
                    total += miss * miss;
                }
                if (total < best) {
                    best                                = total;
                    chosen[static_cast<std::size_t>(x)] = p;
                }
            }
            next[static_cast<std::size_t>(x)] = best;
        }
        cost = next;
        from.push_back(chosen);
    };
    std::array<double, 16> cost{};
    std::vector<std::array<int, 16>> from;
    for (int i = 0; i < 16; ++i) { advance(cost, (count - 8 + i) % count, from); }
    int state = static_cast<int>(std::min_element(cost.begin(), cost.end()) - cost.begin());
    for (int i = 15; i >= 8; --i) {
        state = from[static_cast<std::size_t>(i)][static_cast<std::size_t>(state)];
    }
    cost.fill(1e30);
    cost[static_cast<std::size_t>(state)] = 0.0;
    from.clear();
    for (int s = 0; s < count; ++s) { advance(cost, s, from); }
    return cost[static_cast<std::size_t>(state)];
}

// Chains, their squared errors in units of their scales, and the FP64 encoder's.
struct Chains {
    int count = 0, worse = 0;
    double error = 0.0, encoder = 0.0;
};

int check_sealed_page(const std::string& label, const std::uint8_t* edge, const std::uint8_t* page,
                      bool values, sealed::Layout layout, bool gaussian, Chains& tally) {
    const std::vector<double> rows =
        sealed::decode_edge_page(edge, values, layout.dim, layout.runs);
    const std::size_t dim = static_cast<std::size_t>(layout.dim);
    int failures          = 0;
    const auto fail       = [&](const std::string& what) {
        if (failures++ < 4) { std::cerr << label << ": " << what << '\n'; }
    };
    std::vector<double> residual(rows.size());
    double energy = 0.0;
    for (int block = 0; block < 4; ++block) {
        std::vector<double> mean(dim, 0.0);
        double widest = 0.0;
        for (std::size_t d = 0; d < dim; ++d) {
            for (int t = 0; t < 16; ++t) { mean[d] += rows[(block * 16 + t) * dim + d] / 16.0; }
            widest = std::max(widest, std::abs(mean[d]));
        }
        const double scale = sealed::bf16(page + layout.mean_scales_at(), block);
        if (!(std::abs(scale - widest / 7.0) <= widest / 7.0 * 0x1p-7)) { fail("mean scale"); }
        for (std::size_t d = 0; d < dim; ++d) {
            const double taken = sealed::mean_of(page, values, layout, block, static_cast<int>(d));
            if (!(std::abs(mean[d] - taken) <= 0.5001 * scale + widest * 0x1p-7)) {
                fail("mean code");
            }
            for (int t = 0; t < 16; ++t) {
                const std::size_t i = (block * 16 + t) * dim + d;
                residual[i]         = rows[i] - taken;
                energy += residual[i] * residual[i];
            }
        }
    }
    for (int t = 0; t < kPage; ++t) {
        double squares = 0.0;
        for (std::size_t d = 0; d < dim; ++d) { squares += std::pow(residual[t * dim + d], 2); }
        const double want =
            std::sqrt(squares / layout.dim) * (layout.bits == 4 ? sealed::kStep4 : sealed::kStep2);
        const double got = sealed::bf16(page + layout.row_scales_at(), sealed::scale_index(t));
        if (!(std::abs(want - got) <= want * 0x1p-7)) { fail("row scale"); }
    }
    const int pair = layout.bits == 4 ? 1 : 2;
    double error   = 0.0;
    int chains     = 0;
    sealed::for_each_chain(page, values, layout, [&](const sealed::Chain& chain) {
        ++chains;
        std::vector<double> z(64);
        for (int i = 0; i < 64; ++i) {
            const double scale =
                sealed::bf16(page + layout.row_scales_at(), sealed::scale_index(chain.row[i]));
            const double x =
                residual[chain.row[i] * dim + static_cast<std::size_t>(chain.dimension[i])];
            z[static_cast<std::size_t>(i)] = scale > 0.0 ? x / scale : 0.0;
            error +=
                std::pow(scale * sealed::symbol_value(
                                     layout.bits, chain.symbols[static_cast<std::size_t>(i / pair)],
                                     chain.symbols[(static_cast<std::size_t>(i / pair) +
                                                    chain.symbols.size() - 1) %
                                                   chain.symbols.size()],
                                     i % pair) -
                             x,
                         2);
        }
        double cost = 0.0;
        for (std::size_t s = 0; s < chain.symbols.size(); ++s) {
            const int before = chain.symbols[(s + chain.symbols.size() - 1) % chain.symbols.size()];
            for (int e = 0; e < pair; ++e) {
                cost += std::pow(z[s * pair + static_cast<std::size_t>(e)] -
                                     sealed::symbol_value(layout.bits, chain.symbols[s], before, e),
                                 2);
            }
        }
        const double encoder = chain_error(layout.bits, z);
        ++tally.count;
        tally.error += cost;
        tally.encoder += encoder;
        if (cost > encoder * (1.0 + 1e-4) + 1e-3) { ++tally.worse; }
    });
    if (chains != layout.dim) { fail("chain count"); }
    const double mse = energy > 0.0 ? error / energy : 0.0;
    if (gaussian && mse > (layout.bits == 4 ? 0.0075 : 0.095)) {
        fail("relative squared error " + std::to_string(mse));
    }
    return failures;
}

ops::SealedKVReader reader_of(bool runs) {
    return runs ? ops::SealedKVReader::SelectedBlocks : ops::SealedKVReader::EveryPage;
}

// Pages with ordinary rows, a common offset, outlier dimensions, zero rows and a zero page.
std::vector<std::uint8_t> random_edge_page(bool values, int dim, int kind, bool runs,
                                           std::mt19937& g) {
    std::vector<std::uint8_t> page(static_cast<std::size_t>(sealed_kv_edge_page_bytes(dim)));
    std::normal_distribution<double> normal;
    std::vector<double> offset(static_cast<std::size_t>(dim));
    for (double& x : offset) { x = normal(g); }
    for (int t = 0; t < kPage; ++t) {
        std::vector<double> row(static_cast<std::size_t>(dim));
        double widest = 0.0;
        for (int d = 0; d < dim; ++d) {
            double x = normal(g) * (1.0 + 0.2 * (t % 5));
            if (kind == 1) { x = 0.3 * x + 2.0 * offset[static_cast<std::size_t>(d)]; }
            if (kind == 2 && d % 61 == 3) { x *= 12.0; }
            if ((kind == 3 && t % 7 == 2) || kind == 4) { x = 0.0; }
            row[static_cast<std::size_t>(d)] = x;
            widest                           = std::max(widest, std::abs(x));
        }
        const std::uint16_t scale = bits16(widest / 127.0);
        const double step         = bf16_to_f32(scale);
        std::memcpy(page.data() + kPage * dim + 2 * sealed::scale_index(t), &scale, 2);
        for (int d = 0; d < dim; ++d) {
            const double code =
                step > 0.0 ? std::nearbyint(row[static_cast<std::size_t>(d)] / step) : 0.0;
            page[static_cast<std::size_t>(sealed::edge_byte(values, dim, t, d, runs))] =
                static_cast<std::uint8_t>(std::clamp(code, -127.0, 127.0) + 128.0);
        }
    }
    return page;
}

int seal_case(int dim, int kv_heads, KvCacheStorage storage, std::uint32_t seed,
              bool runs = false) {
    constexpr int kPages = 5;
    std::mt19937 g(seed);
    const std::int64_t stride = sealed_kv_edge_role_bytes(dim, 1);
    const std::int64_t role   = sealed_kv_edge_role_bytes(dim, kv_heads);
    std::vector<std::uint8_t> edges[2];
    for (int values = 0; values < 2; ++values) {
        edges[values].resize(static_cast<std::size_t>(role * kPages));
        for (int p = 0; p < kPages; ++p) {
            for (int h = 0; h < kv_heads; ++h) {
                const auto page = random_edge_page(values != 0, dim, (p + h) % 5, runs, g);
                std::copy(page.begin(), page.end(), edges[values].begin() + role * p + stride * h);
            }
        }
    }
    DeviceBuffer source[2]  = {to_device(edges[0]), to_device(edges[1])};
    const std::string label = std::string("seal ") + name_of(storage) +
                              " D=" + std::to_string(dim) + " Hkv=" + std::to_string(kv_heads) +
                              (runs ? " runs" : "");
    int failures                    = 0;
    const sealed::Layout layouts[2] = {{dim, bits_of(storage, false), runs},
                                       {dim, bits_of(storage, true), runs}};
    GuardedDeviceBuffer sealed[2]   = {
        GuardedDeviceBuffer(static_cast<std::size_t>(layouts[0].bytes()) * kv_heads * kPages),
        GuardedDeviceBuffer(static_cast<std::size_t>(layouts[1].bytes()) * kv_heads * kPages)};
    std::vector<ops::SealedKVPage> pages;
    for (int p = 0; p < kPages; ++p) {
        pages.push_back(
            {.key_edges   = static_cast<const std::uint8_t*>(source[0].p) + role * p,
             .value_edges = static_cast<const std::uint8_t*>(source[1].p) + role * p,
             .key_page    = static_cast<std::uint8_t*>(sealed[0].data()) +
                         static_cast<std::int64_t>(layouts[0].bytes()) * kv_heads * p,
             .value_page = static_cast<std::uint8_t*>(sealed[1].data()) +
                           static_cast<std::int64_t>(layouts[1].bytes()) * kv_heads * p});
    }
    std::vector<std::uint8_t> first[2];
    for (const int pass : {0, 1}) {
        for (auto& plane : sealed) { plane.fill(pass == 0 ? 0x33 : 0xCC); }
        ops::kv_cache_seal(pages, storage, dim, kv_heads, nullptr, reader_of(runs));
        cuda_synchronize();
        for (int values = 0; values < 2; ++values) {
            auto bytes = from_device<std::uint8_t>(sealed[values].data(), sealed[values].bytes());
            // The padding past a page's mean scales is not written.
            const int used = layouts[values].mean_scales_at() + 8;
            for (std::size_t i = 0; i < bytes.size(); ++i) {
                if (static_cast<int>(i % layouts[values].bytes()) >= used) { bytes[i] = 0; }
            }
            if (pass == 0) {
                first[values] = std::move(bytes);
            } else if (bytes != first[values]) {
                std::cerr << label << ": sealing again wrote other bytes\n";
                ++failures;
            }
            failures += sealed[values].verify_guards(label.c_str());
        }
    }
    Chains tally;
    for (int values = 0; values < 2; ++values) {
        for (int p = 0; p < kPages; ++p) {
            for (int h = 0; h < kv_heads; ++h) {
                failures += check_sealed_page(
                    label + (values != 0 ? " V" : " K") + " page " + std::to_string(p) + " head " +
                        std::to_string(h),
                    edges[values].data() + role * p + stride * h,
                    first[values].data() +
                        static_cast<std::size_t>(layouts[values].bytes()) * (kv_heads * p + h),
                    values != 0, layouts[values], (p + h) % 5 == 0, tally);
            }
        }
    }
    // The Op and the FP64 encoder part at ties of the free pass, whose two states then code a chain
    // at different costs.
    if (tally.worse * 200 > tally.count || tally.error > tally.encoder * (1.0 + 1e-3)) {
        std::cerr << label << ": " << tally.worse << " of " << tally.count
                  << " chains coded worse than by the FP64 encoder, squared error " << tally.error
                  << " against " << tally.encoder << '\n';
        ++failures;
    }
    return failures;
}

// ---- Attention ---------------------------------------------------------------------------------

struct Rows {
    int dim, heads;
    std::vector<float> data; // [dim][heads][rows], BF16 values

    [[nodiscard]] int count() const { return static_cast<int>(data.size()) / (dim * heads); }

    [[nodiscard]] const float* row(int position, int head) const {
        return data.data() + (static_cast<std::size_t>(position) * heads + head) * dim;
    }
};

// Rows with a drift every 16 positions share, so block means matter.
Rows random_rows(int dim, int heads, int rows, double spread, std::mt19937& g) {
    Rows out{dim, heads, std::vector<float>(static_cast<std::size_t>(dim) * heads * rows)};
    std::normal_distribution<float> normal;
    std::vector<float> drift(static_cast<std::size_t>(dim) * heads);
    for (int t = 0; t < rows; ++t) {
        if (t % 16 == 0) {
            for (float& x : drift) { x = 0.7F * normal(g); }
        }
        for (std::size_t i = 0; i < drift.size(); ++i) {
            out.data[static_cast<std::size_t>(t) * drift.size() + i] =
                static_cast<float>(spread) * (drift[i] + normal(g));
        }
    }
    round_to_bf16(out.data);
    return out;
}

// What the INT8 edge rows stand for, worked out from the BF16 input in FP64: [dim].
std::vector<double> edge_row(const float* row, int dim) {
    std::vector<double> x(row, row + dim);
    sealed::rotate(x.data(), dim);
    double widest = 0.0;
    for (const double value : x) { widest = std::max(widest, std::abs(value)); }
    const double step = bf16_to_f32(bits16(widest / 127.0));
    for (double& value : x) {
        value = step > 0.0 ? std::clamp(std::nearbyint(value / step), -127.0, 127.0) * step : 0.0;
    }
    return x;
}

// One device cache of several sequences: the pool, the block tables and the edge store.
class Cache {
public:
    Cache(Geometry geometry, KvCacheStorage storage, int sequences, int logical_pages, int slots,
          std::uint32_t seed, bool runs = false)
        : geometry_(geometry), storage_(storage), logical_(logical_pages), slots_(slots),
          physical_(sequences * logical_pages + 1),
          layouts_{{geometry.dim, bits_of(storage, false), runs},
                   {geometry.dim, bits_of(storage, true), runs}},
          table_(static_cast<std::size_t>(sequences) * logical_pages),
          pool_{GuardedDeviceBuffer(plane_bytes(0)), GuardedDeviceBuffer(plane_bytes(1))},
          store_{GuardedDeviceBuffer(store_bytes()), GuardedDeviceBuffer(store_bytes())} {
        std::iota(table_.begin(), table_.end(), 1);
        std::mt19937 g(seed);
        std::shuffle(table_.begin(), table_.end(), g);
        tables_ = to_device(table_);
        for (int role = 0; role < 2; ++role) {
            pool_[role].fill(0x5A);
            store_[role].fill(0xFF); // a stale scale is a NaN
        }
        sequences_ = sequences;
    }

    PagedKVBatchLayerView view() {
        const PagedKVStorageLayout layout = paged_kv_storage_layout(storage_, geometry_.dim);
        PagedKVBatchLayerView out{};
        out.k_pages =
            Tensor(pool_[0].data(), DType::U8,
                   {layout.key.data_leading_extent, kPage, geometry_.kv_heads, physical_});
        out.v_pages =
            Tensor(pool_[1].data(), DType::U8,
                   {layout.value.data_leading_extent, kPage, geometry_.kv_heads, physical_});
        out.block_tables     = Tensor(tables_.p, DType::I32, {logical_, sequences_});
        out.head_dim         = geometry_.dim;
        out.num_kv_heads     = geometry_.kv_heads;
        out.storage          = storage_;
        out.edges.keys       = static_cast<std::uint8_t*>(store_[0].data());
        out.edges.values     = static_cast<std::uint8_t*>(store_[1].data());
        out.edges.slot_bytes = slot_bytes();
        return out;
    }

    // One sequence's cache as kv_cache_append and sparse attention take it.
    PagedKVLayerView layer(int sequence, int slot) {
        const PagedKVBatchLayerView all = view();
        PagedKVLayerView out{};
        out.k_pages      = all.k_pages;
        out.v_pages      = all.v_pages;
        out.block_table  = Tensor(static_cast<std::int32_t*>(tables_.p) +
                                      static_cast<std::ptrdiff_t>(sequence) * logical_,
                                  DType::I32, {logical_});
        out.head_dim     = all.head_dim;
        out.num_kv_heads = all.num_kv_heads;
        out.storage      = all.storage;
        out.edges        = all.edges;
        out.edges.slot   = slot;
        return out;
    }

    // Seals page `page` of a sequence from `slot`, as the owner does after a small call.
    void seal(int sequence, int slot, int page) {
        const ops::SealedKVPage job{
            .key_edges   = edge(0, slot, page),
            .value_edges = edge(1, slot, page),
            .key_page = static_cast<std::uint8_t*>(pool_[0].data()) + page_at(0, sequence, page, 0),
            .value_page =
                static_cast<std::uint8_t*>(pool_[1].data()) + page_at(1, sequence, page, 0)};
        ops::kv_cache_seal({&job, 1}, storage_, geometry_.dim, geometry_.kv_heads, nullptr,
                           reader_of(runs()));
    }

    // The sealed page's rows, [64][dim], in the rotated domain.
    std::vector<double> sealed_rows(bool values, int sequence, int page, int head) {
        const std::vector<std::uint8_t> bytes = sealed_bytes(values, sequence, page, head);
        return sealed::decode_sealed_page(bytes.data(), values, layouts_[values ? 1 : 0]);
    }

    std::vector<std::uint8_t> sealed_bytes(bool values, int sequence, int page, int head) {
        const int role = values ? 1 : 0;
        auto bytes     = from_device<std::uint8_t>(static_cast<std::uint8_t*>(pool_[role].data()) +
                                                       page_at(role, sequence, page, head),
                                                   static_cast<std::size_t>(layouts_[role].bytes()));
        bytes.resize(static_cast<std::size_t>(layouts_[role].mean_scales_at()) + 8);
        return bytes;
    }

    std::vector<std::uint8_t> edge_bytes(bool values, int slot, int page, int head) {
        return from_device<std::uint8_t>(
            edge(values ? 1 : 0, slot, page) + sealed_kv_edge_role_bytes(geometry_.dim, 1) * head,
            static_cast<std::size_t>(sealed_kv_edge_page_bytes(geometry_.dim)));
    }

    int verify_guards(const std::string& label) {
        int failures = 0;
        for (int role = 0; role < 2; ++role) {
            failures += pool_[role].verify_guards(label.c_str());
            failures += store_[role].verify_guards(label.c_str());
        }
        return failures;
    }

    [[nodiscard]] Geometry geometry() const { return geometry_; }

    [[nodiscard]] KvCacheStorage storage() const { return storage_; }

    [[nodiscard]] int logical_pages() const { return logical_; }

    [[nodiscard]] bool runs() const { return layouts_[0].runs; }

private:
    [[nodiscard]] std::size_t plane_bytes(int role) const {
        return static_cast<std::size_t>(layouts_[role].bytes()) * geometry_.kv_heads * physical_;
    }

    [[nodiscard]] std::int64_t slot_bytes() const {
        // As a store of several layers would space them.
        return sealed_kv_edge_role_bytes(geometry_.dim, geometry_.kv_heads) + 4096;
    }

    [[nodiscard]] std::size_t store_bytes() const {
        return static_cast<std::size_t>(slot_bytes()) * slots_;
    }

    [[nodiscard]] std::int64_t page_at(int role, int sequence, int page, int head) const {
        const std::int64_t physical = table_[static_cast<std::size_t>(sequence) * logical_ + page];
        return (physical * geometry_.kv_heads + head) * layouts_[role].bytes();
    }

    [[nodiscard]] std::uint8_t* edge(int role, int slot, int page) {
        return static_cast<std::uint8_t*>(store_[role].data()) + slot_bytes() * slot +
               static_cast<std::int64_t>(sealed_kv_edge_page_bytes(geometry_.dim)) *
                   sealed_kv_edge_index(page);
    }

    Geometry geometry_;
    KvCacheStorage storage_;
    int logical_, slots_, physical_, sequences_ = 0;
    sealed::Layout layouts_[2];
    std::vector<std::int32_t> table_;
    GuardedDeviceBuffer pool_[2];
    GuardedDeviceBuffer store_[2];
    DeviceBuffer tables_;
};

// One sequence's rows, its slot and what is in the cache.
struct Sequence {
    Rows keys, values;
    int slot   = 0;
    int length = 0;
};

struct Worst {
    double row   = 0.0; // against the rounded query
    double query = 0.0; // against the query as given
};

// The query as the Op reads it: rotated, INT8 at one scale.
std::vector<double> query_row(std::vector<double> q) {
    double widest = 0.0;
    for (const double x : q) { widest = std::max(widest, std::abs(x)); }
    for (double& x : q) {
        x = widest > 0.0 ? std::nearbyint(x / widest * 127.0) * widest / 127.0 : 0.0;
    }
    return q;
}

// The output row of a query at `position` over the rows the cache holds for it, in FP64.
// `sink` is the logit of an entry without a value (-inf: none), and a key at distance d below
// bias.size() gains bias[d].
int check_row(const std::string& label, Cache& cache, const Sequence& sequence, int index,
              int position, int q_head, const float* query, double sink,
              const std::vector<double>& bias, const std::uint16_t* got, Worst& worst) {
    const Geometry geometry = cache.geometry();
    const int dim           = geometry.dim;
    const int head          = q_head / (geometry.q_heads / geometry.kv_heads);
    const int window        = std::max(1, position / kPage - 1);
    std::vector<double> q(query, query + dim);
    sealed::rotate(q.data(), dim);
    const std::size_t width = static_cast<std::size_t>(dim);
    std::vector<double> keys(static_cast<std::size_t>(position + 1) * width), values(keys.size());
    for (int page = 0; page * kPage <= position; ++page) {
        const int rows = std::min(kPage, position + 1 - page * kPage);
        for (const bool role : {false, true}) {
            std::vector<double>& into = role ? values : keys;
            const Rows& input         = role ? sequence.values : sequence.keys;
            if (page >= 1 && page < window) {
                const auto from = cache.sealed_rows(role, index, page, head);
                std::copy_n(from.begin(), static_cast<std::size_t>(rows) * width,
                            into.begin() + static_cast<std::ptrdiff_t>(page * kPage * width));
            } else {
                for (int t = 0; t < rows; ++t) {
                    const auto row = edge_row(input.row(page * kPage + t, head), dim);
                    std::copy(row.begin(), row.end(),
                              into.begin() +
                                  static_cast<std::ptrdiff_t>((page * kPage + t) * width));
                }
            }
        }
    }
    const auto error_of = [&](const std::vector<double>& read) {
        std::vector<double> score(static_cast<std::size_t>(position) + 1);
        double top = sink;
        for (int t = 0; t <= position; ++t) {
            double dot = 0.0;
            for (std::size_t d = 0; d < width; ++d) { dot += read[d] * keys[t * width + d]; }
            const auto distance = static_cast<std::size_t>(position - t);
            score[static_cast<std::size_t>(t)] =
                kScale * dot + (distance < bias.size() ? bias[distance] : 0.0);
            top = std::max(top, score[static_cast<std::size_t>(t)]);
        }
        std::vector<double> want(width, 0.0);
        double mass = std::exp(sink - top), norms = 0.0;
        for (int t = 0; t <= position; ++t) {
            const double p = std::exp(score[static_cast<std::size_t>(t)] - top);
            double squares = 0.0;
            for (std::size_t d = 0; d < width; ++d) {
                want[d] += p * values[t * width + d];
                squares += values[t * width + d] * values[t * width + d];
            }
            mass += p;
            norms += p * std::sqrt(squares);
        }
        sealed::rotate(want.data(), dim);
        double miss = 0.0;
        for (std::size_t d = 0; d < width; ++d) {
            miss += std::pow(bf16_to_f32(got[d]) - want[d] / mass, 2);
        }
        return norms > 0.0 ? std::sqrt(miss) / (norms / mass) : std::sqrt(miss);
    };
    const double rounded = error_of(query_row(q)), given = error_of(q);
    worst.row   = std::max(worst.row, rounded);
    worst.query = std::max(worst.query, given);
    if (!(rounded <= kWorstRow && given <= kWorstQuery)) {
        std::cerr << label << ": position " << position << " query head " << q_head << ": error "
                  << rounded << " against the rounded query, " << given << " against the query\n";
        return 1;
    }
    return 0;
}

// The edge rows the store holds for a sequence of `length` rows: pages 0 and the window's.
int check_store(const std::string& label, Cache& cache, const Sequence& sequence) {
    const Geometry geometry = cache.geometry();
    int failures            = 0;
    const int last          = (sequence.length - 1) / kPage;
    for (int page = 0; page <= last; ++page) {
        if (page != 0 && page < std::max(1, sequence.length / kPage - 1)) { continue; }
        for (int head = 0; head < geometry.kv_heads; ++head) {
            for (const bool role : {false, true}) {
                const auto bytes = cache.edge_bytes(role, sequence.slot, page, head);
                const Rows& rows = role ? sequence.values : sequence.keys;
                for (int t = 0; t < std::min(kPage, sequence.length - page * kPage); ++t) {
                    const auto want    = edge_row(rows.row(page * kPage + t, head), geometry.dim);
                    const double scale = sealed::edge_scale(bytes.data(), geometry.dim, t);
                    for (int d = 0; d < geometry.dim; ++d) {
                        const double got =
                            scale *
                            sealed::edge_code(bytes.data(), role, geometry.dim, t, d, cache.runs());
                        // One code apart only at a tie of the FP32 rotation.
                        if (!(std::abs(got - want[static_cast<std::size_t>(d)]) <=
                              1.01 * scale + 1e-30)) {
                            if (failures++ < 4) {
                                std::cerr << label << ": edge row " << page * kPage + t << " head "
                                          << head << " d " << d << " got " << got << " want "
                                          << want[static_cast<std::size_t>(d)] << '\n';
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
    return failures;
}

// The public Op holds the head dimension 256. Flint's and Inkling 2's caches, 128 wide, reach the
// sealed attention from their own Ops, so the calls at 128 enter it directly.
std::size_t attention_bytes(ops::AttentionHeadGeometry heads, KvCacheStorage storage,
                            ops::CausalAttentionExecutionEnvelope envelope, std::int32_t batch,
                            std::int32_t width) {
    return heads.head_dim == 256 ? ops::causal_softmax_attention_workspace_capacity_bytes(
                                       heads, storage, envelope, batch, width, width)
                                 : ops::sealed::attention_workspace_bytes(heads, storage, envelope,
                                                                          batch, width, width);
}

void attend(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
            const Tensor& valid, const Tensor& rows, ops::AttentionHeadGeometry heads,
            const PagedKVBatchLayerView& cache, ops::CausalAttentionExecutionEnvelope envelope,
            WorkspaceArena& workspace, Tensor& out, const Tensor* gate = nullptr) {
    if (heads.head_dim == 256) {
        ops::causal_softmax_attention(q, k, v, positions, valid, rows, heads, kScale, cache,
                                      envelope, workspace, out, nullptr, gate);
        return;
    }
    ops::sealed::AttentionTerms terms;
    if (gate != nullptr) { terms.gate = {.data = gate->data, .type = ops::sealed::RowType::Bf16}; }
    ops::sealed::attention(&q, k, v, positions, valid, rows, heads, kScale, cache, envelope,
                           workspace, &out, terms, nullptr);
}

void append(const Tensor& k, const Tensor& v, const Tensor& positions, const Tensor& rows,
            ops::AttentionHeadGeometry heads, const PagedKVBatchLayerView& cache,
            ops::CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace) {
    if (heads.head_dim == 256) {
        ops::causal_softmax_attention_append(k, v, positions, Tensor{}, rows, heads, cache,
                                             envelope, workspace, nullptr);
        return;
    }
    ops::sealed::attention(nullptr, k, v, positions, Tensor{}, rows, heads, kScale, cache, envelope,
                           workspace, nullptr, {}, nullptr);
}

struct CallOptions {
    int width = 1;
    std::vector<int> valid;        // per row, empty: every column is live
    std::vector<SealedKVTap> taps; // batch 1
    bool device_slots            = false;
    bool gated                   = false;
    std::uint32_t invariant_keys = 0;
    int checked_rows             = 24;
    double peak                  = 0.0; // how strongly queries point at stored keys
    // As the families outside Qwen3.5 call it, with FP32 queries and F16 keys and values: Flint
    // with a sink logit a query head; Inkling 2 with one a column as well, an FP32 gate and a
    // relative bias over the last kBiasExtent positions.
    enum class Family { Qwen, Flint, Inkling } family = Family::Qwen;
};

constexpr int kBiasExtent = 200, kBiasFeatures = 16;

struct CallResult {
    int failures = 0;
    std::vector<std::uint16_t> out;
    std::vector<float> queries;
};

// Runs one attention call that appends the sequences' next rows, checks sampled output rows and
// seals the pages a small call completed.
CallResult attend(const std::string& what, Cache& cache, std::vector<Sequence*> sequences,
                  const std::vector<int>& indices, const CallOptions& options, Worst& worst,
                  std::mt19937& g) {
    const Geometry geometry = cache.geometry();
    const int batch = static_cast<int>(sequences.size()), width = options.width, dim = geometry.dim;
    const std::size_t columns = static_cast<std::size_t>(batch) * width;
    const std::size_t kv_row  = static_cast<std::size_t>(geometry.kv_heads) * dim;
    const std::size_t q_row   = static_cast<std::size_t>(geometry.q_heads) * dim;
    std::normal_distribution<float> normal;
    CallResult result;
    std::vector<float> k(columns * kv_row), v(columns * kv_row);
    result.queries.resize(columns * q_row);
    std::vector<std::int32_t> positions(columns), table_rows, slots, valid = options.valid;
    std::uint32_t most = 0, least = UINT32_MAX;
    for (int b = 0; b < batch; ++b) {
        const Sequence& sequence = *sequences[static_cast<std::size_t>(b)];
        table_rows.push_back(indices[static_cast<std::size_t>(b)]);
        slots.push_back(sequence.slot);
        const int live = valid.empty() ? width : valid[static_cast<std::size_t>(b)];
        for (int w = 0; w < width; ++w) {
            const int position   = sequence.length + w;
            const std::size_t at = static_cast<std::size_t>(b) * width + w;
            positions[at]        = position;
            if (w < live) {
                std::copy_n(sequence.keys.row(position, 0), kv_row,
                            k.begin() + static_cast<std::ptrdiff_t>(at * kv_row));
                std::copy_n(sequence.values.row(position, 0), kv_row,
                            v.begin() + static_cast<std::ptrdiff_t>(at * kv_row));
            } else {
                // A masked column holds rows no cache may keep.
                std::fill_n(k.begin() + static_cast<std::ptrdiff_t>(at * kv_row), kv_row, 1e3F);
                std::fill_n(v.begin() + static_cast<std::ptrdiff_t>(at * kv_row), kv_row, 1e3F);
            }
            for (int h = 0; h < geometry.q_heads; ++h) {
                float* q = result.queries.data() + at * q_row + static_cast<std::size_t>(h) * dim;
                const int target = static_cast<int>(
                    g() % static_cast<unsigned>(std::min(position, sequence.keys.count() - 1) + 1));
                const float* key =
                    sequence.keys.row(target, h / (geometry.q_heads / geometry.kv_heads));
                const float pull = static_cast<float>(options.peak * (h % 3));
                for (int d = 0; d < dim; ++d) { q[d] = normal(g) + pull * key[d]; }
            }
        }
        most  = std::max(most, static_cast<std::uint32_t>(sequence.length + live));
        least = std::min(least, static_cast<std::uint32_t>(sequence.length + live));
    }
    round_to_bf16(result.queries);
    using Family = CallOptions::Family;
    std::vector<float> gate(options.gated ? columns * q_row : 0);
    for (float& x : gate) { x = 2.0F * normal(g); }
    round_to_bf16(gate);

    DeviceBuffer dq = to_device_bf16(result.queries), dk = to_device_bf16(k),
                 dv = to_device_bf16(v);
    DeviceBuffer dp = to_device(positions), drows = to_device(table_rows),
                 dslots = to_device(slots);
    DeviceBuffer dvalid, dgate;
    if (!valid.empty()) { dvalid = to_device(valid); }
    if (options.gated) { dgate = to_device_bf16(gate); }
    const Tensor tq(dq.p, DType::BF16, {dim, geometry.q_heads, width, batch});
    const Tensor tk(dk.p, DType::BF16, {dim, geometry.kv_heads, width, batch});
    const Tensor tv(dv.p, DType::BF16, {dim, geometry.kv_heads, width, batch});
    const Tensor tp(dp.p, DType::I32, {width, batch});
    const Tensor trows(drows.p, DType::I32, {batch});
    const Tensor tvalid = valid.empty() ? Tensor{} : Tensor(dvalid.p, DType::I32, {batch});
    const Tensor tgate(dgate.p, DType::BF16, {dim, geometry.q_heads, width, batch});
    const ops::AttentionHeadGeometry heads{dim, geometry.q_heads, geometry.kv_heads};
    ops::CausalAttentionExecutionEnvelope envelope{};
    envelope.min_visible_keys       = std::max(1U, least);
    envelope.max_visible_keys       = std::max(1U, most);
    envelope.invariant_segment_keys = options.invariant_keys;
    const std::size_t bytes = attention_bytes(heads, cache.storage(), envelope, batch, width);
    GuardedDeviceBuffer workspace_memory(std::max<std::size_t>(bytes, 256));
    workspace_memory.fill(0xFF);
    WorkspaceArena workspace(DeviceSpan{workspace_memory.data(), workspace_memory.bytes()});
    GuardedDeviceBuffer out(columns * q_row * 2);
    out.fill(0x77);
    Tensor tout(out.data(), DType::BF16, {dim, geometry.q_heads, width, batch});
    PagedKVBatchLayerView view = cache.view();
    if (options.device_slots) {
        view.edges.slots = static_cast<const std::int32_t*>(dslots.p);
        view.edges.slot  = -1;
    } else {
        view.edges.slot = slots.front();
    }
    view.edges.taps = options.taps;
    std::vector<float> sinks, features, table;
    const bool inkling          = options.family == Family::Inkling;
    const std::size_t sink_step = inkling ? static_cast<std::size_t>(geometry.q_heads) : 0;
    if (options.family != Family::Qwen) {
        for (std::size_t i = 0;
             i < (inkling ? columns : 1) * static_cast<std::size_t>(geometry.q_heads); ++i) {
            sinks.push_back(static_cast<float>(i % 4) * 3.0F - 2.0F);
        }
        if (inkling) {
            features.resize(columns * static_cast<std::size_t>(geometry.q_heads) * kBiasFeatures);
            table.resize(static_cast<std::size_t>(kBiasExtent) * kBiasFeatures);
            for (float& x : features) { x = normal(g); }
            for (float& x : table) { x = 0.5F * normal(g); }
        }
        std::vector<__half> k16(k.size()), v16(v.size());
        std::transform(k.begin(), k.end(), k16.begin(), [](float x) { return __float2half(x); });
        std::transform(v.begin(), v.end(), v16.begin(), [](float x) { return __float2half(x); });
        DeviceBuffer q32 = to_device(result.queries), dk16 = to_device(k16), dv16 = to_device(v16),
                     dsinks = to_device(sinks), dgate32, dfeatures, dtable;
        ops::sealed::AttentionTerms terms;
        terms.sinks       = static_cast<const float*>(dsinks.p);
        terms.sink_stride = static_cast<std::int64_t>(sink_step);
        if (inkling) {
            dfeatures  = to_device(features);
            dtable     = to_device(table);
            terms.bias = {.rows   = static_cast<const float*>(dfeatures.p),
                          .table  = static_cast<const float*>(dtable.p),
                          .extent = kBiasExtent};
        }
        if (options.gated) {
            dgate32    = to_device(gate);
            terms.gate = {.data   = dgate32.p,
                          .type   = ops::sealed::RowType::Fp32,
                          .stride = static_cast<std::int64_t>(q_row)};
        }
        const Tensor fq(q32.p, DType::FP32, {dim, geometry.q_heads, width, batch});
        ops::sealed::attention(
            &fq, Tensor(dk16.p, DType::FP16, {dim, geometry.kv_heads, width, batch}),
            Tensor(dv16.p, DType::FP16, {dim, geometry.kv_heads, width, batch}), tp, tvalid, trows,
            heads, kScale, view, envelope, workspace, &tout, terms, nullptr);
        cuda_synchronize();
    } else {
        attend(tq, tk, tv, tp, tvalid, trows, heads, view, envelope, workspace, tout,
               options.gated ? &tgate : nullptr);
        cuda_synchronize();
    }

    std::string label = what + " " + name_of(cache.storage()) + " D" + std::to_string(dim) + " h" +
                        std::to_string(geometry.q_heads) + "kv" +
                        std::to_string(geometry.kv_heads) + " W=" + std::to_string(width) +
                        " B=" + std::to_string(batch) + " at " +
                        std::to_string(sequences.front()->length);
    result.failures += out.verify_guards((label + " out").c_str());
    result.failures += workspace_memory.verify_guards((label + " workspace").c_str());
    result.out = from_device<std::uint16_t>(out.data(), columns * q_row);
    for (int b = 0; b < batch; ++b) {
        Sequence& sequence = *sequences[static_cast<std::size_t>(b)];
        const int live     = valid.empty() ? width : valid[static_cast<std::size_t>(b)];
        // The pages the call completed are sealed before its rows are read back.
        const int before = sequence.length;
        sequence.length += live;
        if (width <= kPage) {
            for (int page = std::max(1, before / kPage); page < sequence.length / kPage; ++page) {
                cache.seal(indices[static_cast<std::size_t>(b)], sequence.slot, page);
            }
        }
        for (int w = live; w < width; ++w) {
            const auto* row = result.out.data() + (static_cast<std::size_t>(b) * width + w) * q_row;
            if (std::any_of(row, row + q_row, [](std::uint16_t x) { return (x & 0x7FFF) != 0; })) {
                std::cerr << label << ": a masked column's output is not zero\n";
                ++result.failures;
                break;
            }
        }
        const int cells = live * geometry.q_heads;
        for (int i = 0; i < std::min(options.checked_rows, cells) && result.failures < 8; ++i) {
            // The first and last columns, then random ones.
            const int cell =
                i < 2 ? i * (cells - 1) : static_cast<int>(g() % static_cast<unsigned>(cells));
            const int w = cell / geometry.q_heads, h = cell % geometry.q_heads;
            const std::size_t at = (static_cast<std::size_t>(b) * width + w) * q_row +
                                   static_cast<std::size_t>(h) * dim;
            std::vector<std::uint16_t> row(result.out.begin() + static_cast<std::ptrdiff_t>(at),
                                           result.out.begin() +
                                               static_cast<std::ptrdiff_t>(at + dim));
            if (options.gated) {
                // Divided out again where the gate leaves precision enough.
                for (int d = 0; d < dim; ++d) {
                    const float x = bf16_to_f32(row[static_cast<std::size_t>(d)]) *
                                    (1.0F + std::exp(-gate[at + static_cast<std::size_t>(d)]));
                    row[static_cast<std::size_t>(d)] = f32_to_bf16(x);
                }
            }
            const std::size_t column = static_cast<std::size_t>(b) * width + w;
            const double sink =
                sinks.empty()
                    ? -INFINITY
                    : static_cast<double>(sinks[column * sink_step + static_cast<std::size_t>(h)]);
            std::vector<double> bias(table.size() / kBiasFeatures);
            for (std::size_t d = 0; d < bias.size(); ++d) {
                for (int c = 0; c < kBiasFeatures; ++c) {
                    bias[d] += static_cast<double>(
                                   features[(column * static_cast<std::size_t>(geometry.q_heads) +
                                             static_cast<std::size_t>(h)) *
                                                kBiasFeatures +
                                            c]) *
                               table[d * kBiasFeatures + c];
                }
            }
            result.failures +=
                check_row(label, cache, sequence, indices[static_cast<std::size_t>(b)], before + w,
                          h, result.queries.data() + at, sink, bias, row.data(), worst);
        }
        result.failures += check_store(label, cache, sequence);
    }
    return result;
}

Sequence make_sequence(Geometry geometry, int rows, int slot, std::mt19937& g) {
    return {random_rows(geometry.dim, geometry.kv_heads, rows, 1.0, g),
            random_rows(geometry.dim, geometry.kv_heads, rows, 2.0, g), slot, 0};
}

// One sequence through calls of `widths`; then the same rows through `again`: the same pool bytes.
int sequence_case(Geometry geometry, KvCacheStorage storage, const std::vector<int>& widths,
                  const std::vector<int>& again, double peak, std::uint32_t seed, Worst& worst,
                  CallOptions::Family family = CallOptions::Family::Qwen) {
    const int rows = std::accumulate(widths.begin(), widths.end(), 0);
    if (std::accumulate(again.begin(), again.end(), 0) != rows) {
        throw std::logic_error("widths");
    }
    std::mt19937 g(seed);
    const int pages   = (rows + kPage - 1) / kPage;
    Sequence sequence = make_sequence(geometry, rows, 2, g);
    int failures      = 0;
    std::vector<std::vector<std::uint8_t>> bytes[2];
    for (const int pass : {0, 1}) {
        Cache cache(geometry, storage, 1, pages, 4, seed + 1);
        sequence.length = 0;
        sequence.slot   = 2 - pass;
        for (const int width : pass == 0 ? widths : again) {
            CallOptions options;
            options.width        = width;
            options.peak         = peak;
            options.gated        = width % 2 == 1 && family != CallOptions::Family::Flint;
            options.device_slots = width % 3 == 0;
            options.family       = family;
            options.checked_rows = pass == 0 ? 24 : 4;
            failures += attend("sequence", cache, {&sequence}, {0}, options, worst, g).failures;
            if (failures != 0) { return failures; }
        }
        for (int page = 1; page < rows / kPage; ++page) {
            for (int head = 0; head < geometry.kv_heads; ++head) {
                for (const bool role : {false, true}) {
                    bytes[pass].push_back(cache.sealed_bytes(role, 0, page, head));
                }
            }
        }
        failures += cache.verify_guards("sequence");
    }
    if (bytes[0] != bytes[1]) {
        std::cerr << "sequence " << name_of(storage) << " D" << geometry.dim << " kv"
                  << geometry.kv_heads << ": the sealed bytes depend on the calls' widths\n";
        ++failures;
    }
    return failures;
}

// Sequences of different lengths in one batch, each in its own slot and table row.
int batch_case(Geometry geometry, KvCacheStorage storage, std::uint32_t seed, Worst& worst) {
    std::mt19937 g(seed);
    const std::vector<int> lengths{700, 63, 190};
    std::vector<Sequence> sequences;
    Cache cache(geometry, storage, 3, 14, 6, seed + 1);
    int failures = 0;
    for (int i = 0; i < 3; ++i) {
        sequences.push_back(make_sequence(geometry, 850, 5 - 2 * i, g));
        CallOptions fill;
        fill.width        = lengths[static_cast<std::size_t>(i)];
        fill.checked_rows = 4;
        failures += attend("fill", cache, {&sequences.back()}, {i}, fill, worst, g).failures;
    }
    for (const int width : {1, 4, 9, 16, 1, 2}) {
        CallOptions options;
        options.width        = width;
        options.device_slots = true;
        if (width > 2) { options.valid = {width, width - 1, (width + 1) / 2}; }
        options.gated = width == 4;
        options.peak  = 0.2;
        failures += attend("batch", cache, {&sequences[2], &sequences[0], &sequences[1]}, {2, 0, 1},
                           options, worst, g)
                        .failures;
        if (failures != 0) { return failures; }
    }
    return failures + cache.verify_guards("batch");
}

// Taps inside a prompt call and after a small one: a sequence stopped there goes on from its slot.
int tap_case(Geometry geometry, KvCacheStorage storage, int start, int width,
             const std::vector<int>& frontiers, std::uint32_t seed, Worst& worst) {
    std::mt19937 g(seed);
    const int rows    = start + width + 8;
    Sequence sequence = make_sequence(geometry, rows, 0, g);
    Cache cache(geometry, storage, 1, (rows + kPage - 1) / kPage, 5, seed + 1);
    int failures = 0;
    if (start > 0) {
        CallOptions fill;
        fill.width        = start;
        fill.checked_rows = 2;
        failures += attend("tap fill", cache, {&sequence}, {0}, fill, worst, g).failures;
    }
    CallOptions call;
    call.width        = width;
    call.checked_rows = 2;
    for (std::size_t i = 0; i < frontiers.size(); ++i) {
        call.taps.push_back({frontiers[i], static_cast<std::int32_t>(i) + 1});
    }
    failures += attend("tapped", cache, {&sequence}, {0}, call, worst, g).failures;
    for (std::size_t i = 0; i < frontiers.size(); ++i) {
        Sequence stopped = sequence;
        stopped.slot     = static_cast<int>(i) + 1;
        stopped.length   = frontiers[i];
        failures += check_store("tap " + std::to_string(frontiers[i]), cache, stopped);
        CallOptions next;
        next.width = 3;
        // The rows of the call after the tap are the sequence's own, so the pages stay valid.
        failures += attend("after tap", cache, {&stopped}, {0}, next, worst, g).failures;
    }
    return failures;
}

// The append alone leaves the bytes of the attention call.
int append_case(Geometry geometry, KvCacheStorage storage, int start, int width, std::uint32_t seed,
                Worst& worst) {
    std::mt19937 g(seed);
    const int rows    = start + width;
    Sequence sequence = make_sequence(geometry, rows, 0, g);
    int failures      = 0;
    std::vector<std::vector<std::uint8_t>> bytes[2];
    for (const int pass : {0, 1}) {
        Cache cache(geometry, storage, 1, (rows + kPage - 1) / kPage, 2, seed + 1);
        sequence.length = 0;
        CallOptions fill;
        fill.width        = start;
        fill.checked_rows = 2;
        failures += attend("append fill", cache, {&sequence}, {0}, fill, worst, g).failures;
        if (pass == 0) {
            fill.width = width;
            failures += attend("append", cache, {&sequence}, {0}, fill, worst, g).failures;
        } else {
            const std::size_t row = static_cast<std::size_t>(geometry.dim) * geometry.kv_heads;
            const auto tail       = [&](const Rows& from) {
                return std::vector<float>(
                    from.data.begin() + static_cast<std::ptrdiff_t>(start * row), from.data.end());
            };
            DeviceBuffer dk = to_device_bf16(tail(sequence.keys)),
                         dv = to_device_bf16(tail(sequence.values));
            std::vector<std::int32_t> positions(static_cast<std::size_t>(width)), zero{0};
            std::iota(positions.begin(), positions.end(), start);
            DeviceBuffer dp = to_device(positions), drow = to_device(zero);
            const ops::AttentionHeadGeometry heads{geometry.dim, geometry.q_heads,
                                                   geometry.kv_heads};
            ops::CausalAttentionExecutionEnvelope envelope{};
            envelope.min_visible_keys = envelope.max_visible_keys =
                static_cast<std::uint32_t>(rows);
            GuardedDeviceBuffer memory(attention_bytes(heads, storage, envelope, 1, width));
            WorkspaceArena workspace(DeviceSpan{memory.data(), memory.bytes()});
            append(Tensor(dk.p, DType::BF16, {geometry.dim, geometry.kv_heads, width, 1}),
                   Tensor(dv.p, DType::BF16, {geometry.dim, geometry.kv_heads, width, 1}),
                   Tensor(dp.p, DType::I32, {width, 1}), Tensor(drow.p, DType::I32, {1}), heads,
                   cache.view(), envelope, workspace);
            cuda_synchronize();
            failures += memory.verify_guards("append workspace");
            sequence.length = rows;
            failures += check_store("append", cache, sequence);
        }
        for (int page = 1; page < rows / kPage; ++page) {
            for (int head = 0; head < geometry.kv_heads; ++head) {
                for (const bool role : {false, true}) {
                    bytes[pass].push_back(cache.sealed_bytes(role, 0, page, head));
                }
            }
        }
    }
    if (bytes[0] != bytes[1]) {
        std::cerr << "append " << name_of(storage) << ": the append sealed other bytes\n";
        ++failures;
    }
    return failures;
}

// With invariant segments a row's output bits do not depend on the call's width.
int invariant_case(Geometry geometry, KvCacheStorage storage, std::uint32_t seed, Worst& worst) {
    constexpr int kStart = 1100, kWidth = 12;
    std::mt19937 g(seed);
    Sequence sequence = make_sequence(geometry, kStart + kWidth, 0, g);
    std::vector<std::uint16_t> wide;
    std::vector<float> queries;
    int failures            = 0;
    const std::size_t q_row = static_cast<std::size_t>(geometry.dim) * geometry.q_heads;
    for (const int pass : {0, 1}) {
        Cache cache(geometry, storage, 1, (kStart + kWidth + kPage - 1) / kPage, 2, seed + 1);
        sequence.length = 0;
        CallOptions fill;
        fill.width        = kStart;
        fill.checked_rows = 2;
        failures += attend("invariant fill", cache, {&sequence}, {0}, fill, worst, g).failures;
        for (int done = 0; done < kWidth;) {
            CallOptions options;
            options.width          = pass == 0 ? kWidth : 1 + done % 3;
            options.width          = std::min(options.width, kWidth - done);
            options.invariant_keys = 256;
            options.checked_rows   = 4;
            CallResult result;
            if (pass == 0) {
                result  = attend("invariant", cache, {&sequence}, {0}, options, worst, g);
                wide    = result.out;
                queries = result.queries;
            } else {
                // attend() draws its queries, so the narrow calls run the Op on the wide call's.
                const std::size_t at = static_cast<std::size_t>(done) * q_row;
                const std::size_t n  = static_cast<std::size_t>(options.width);
                const std::size_t kv = static_cast<std::size_t>(geometry.dim) * geometry.kv_heads;
                const auto part      = [&](const std::vector<float>& from, std::size_t begin,
                                      std::size_t count) {
                    return std::vector<float>(from.begin() + static_cast<std::ptrdiff_t>(begin),
                                                   from.begin() +
                                                       static_cast<std::ptrdiff_t>(begin + count));
                };
                DeviceBuffer dq = to_device_bf16(part(queries, at, n * q_row));
                DeviceBuffer dk =
                    to_device_bf16(part(sequence.keys.data, (kStart + done) * kv, n * kv));
                DeviceBuffer dv =
                    to_device_bf16(part(sequence.values.data, (kStart + done) * kv, n * kv));
                std::vector<std::int32_t> positions(n), zero{0};
                std::iota(positions.begin(), positions.end(), kStart + done);
                DeviceBuffer dp = to_device(positions), drow = to_device(zero);
                const ops::AttentionHeadGeometry heads{geometry.dim, geometry.q_heads,
                                                       geometry.kv_heads};
                ops::CausalAttentionExecutionEnvelope envelope{};
                envelope.min_visible_keys = envelope.max_visible_keys =
                    static_cast<std::uint32_t>(kStart + kWidth);
                envelope.invariant_segment_keys = options.invariant_keys;
                GuardedDeviceBuffer memory(
                    attention_bytes(heads, storage, envelope, 1, options.width));
                WorkspaceArena workspace(DeviceSpan{memory.data(), memory.bytes()});
                GuardedDeviceBuffer out(n * q_row * 2);
                Tensor tout(out.data(), DType::BF16,
                            {geometry.dim, geometry.q_heads, options.width, 1});
                attend(
                    Tensor(dq.p, DType::BF16, {geometry.dim, geometry.q_heads, options.width, 1}),
                    Tensor(dk.p, DType::BF16, {geometry.dim, geometry.kv_heads, options.width, 1}),
                    Tensor(dv.p, DType::BF16, {geometry.dim, geometry.kv_heads, options.width, 1}),
                    Tensor(dp.p, DType::I32, {options.width, 1}), Tensor{},
                    Tensor(drow.p, DType::I32, {1}), heads, cache.view(), envelope, workspace,
                    tout);
                cuda_synchronize();
                const auto got = from_device<std::uint16_t>(out.data(), n * q_row);
                if (!std::equal(got.begin(), got.end(),
                                wide.begin() + static_cast<std::ptrdiff_t>(at))) {
                    std::cerr << "invariant " << name_of(storage) << " D" << geometry.dim
                              << ": columns " << done << ".. differ from the wide call's\n";
                    ++failures;
                }
            }
            failures += result.failures;
            done += options.width;
        }
    }
    return failures;
}

// ---- Sparse attention --------------------------------------------------------------------------

constexpr int kTopBlocks = 512;

// Calls of `widths` new rows, each an append and the sparse attention of its queries, whose lists
// hold `share` of the visible blocks, at most 512. Every second call has frontiers to tap.
int sparse_case(Geometry geometry, KvCacheStorage storage, const std::vector<int>& widths,
                double share, double peak, std::uint32_t seed, Worst& worst) {
    const int rows = std::accumulate(widths.begin(), widths.end(), 0), dim = geometry.dim;
    const int group = geometry.q_heads / geometry.kv_heads;
    std::mt19937 g(seed);
    Sequence sequence = make_sequence(geometry, rows, 1, g);
    Cache cache(geometry, storage, 2, (rows + kPage - 1) / kPage, 5, seed + 1, true);
    const std::size_t width_kv = static_cast<std::size_t>(geometry.kv_heads) * dim;
    const std::size_t q_row    = static_cast<std::size_t>(geometry.q_heads) * dim;
    // The sealed pages' rows by role, page and head, decoded at their first use.
    std::map<std::array<int, 3>, std::vector<double>> decoded;
    const auto stored = [&](bool role, int position, int head, int window) {
        const int page = position / kPage;
        if (page == 0 || page >= window) {
            return edge_row((role ? sequence.values : sequence.keys).row(position, head), dim);
        }
        auto [at, fresh] = decoded.try_emplace({role ? 1 : 0, page, head});
        if (fresh) { at->second = cache.sealed_rows(role, 1, page, head); }
        const auto row = at->second.begin() + static_cast<std::ptrdiff_t>(position % kPage) * dim;
        return std::vector<double>(row, row + dim);
    };
    int failures = 0, call = 0;
    for (const int width : widths) {
        const int first = sequence.length;
        const std::string label =
            std::string("sparse ") + name_of(storage) + " h" + std::to_string(geometry.q_heads) +
            "kv" + std::to_string(geometry.kv_heads) + " T=" + std::to_string(width) + " at " +
            std::to_string(first) + " share " + std::to_string(share);
        const auto part = [&](const Rows& from) {
            const auto begin = from.data.begin() + static_cast<std::ptrdiff_t>(first * width_kv);
            return std::vector<float>(begin, begin + static_cast<std::ptrdiff_t>(width * width_kv));
        };
        std::vector<float> queries(static_cast<std::size_t>(width) * q_row), gate;
        std::normal_distribution<float> normal;
        std::vector<std::int32_t> positions(static_cast<std::size_t>(width)), counts, selected;
        for (int w = 0; w < width; ++w) {
            const int position = first + w, blocks = (position + 1) / 4;
            positions[static_cast<std::size_t>(w)] = position;
            std::vector<std::int32_t> all(static_cast<std::size_t>(blocks));
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.end(), g);
            const int taken = std::min(kTopBlocks, static_cast<int>(std::ceil(blocks * share)));
            all.resize(static_cast<std::size_t>(taken));
            std::sort(all.begin(), all.end());
            counts.push_back(taken);
            all.resize(kTopBlocks, -1);
            selected.insert(selected.end(), all.begin(), all.end());
            for (int h = 0; h < geometry.q_heads; ++h) {
                float* q = queries.data() + static_cast<std::size_t>(w) * q_row +
                           static_cast<std::size_t>(h) * dim;
                // Pulled towards a selected row of the KV head.
                const int block  = taken > 0 ? selected[selected.size() - kTopBlocks +
                                                       g() % static_cast<unsigned>(taken)]
                                             : 0;
                const float* key = sequence.keys.row(std::min(4 * block, position), h / group);
                for (int d = 0; d < dim; ++d) {
                    q[d] = normal(g) + static_cast<float>(peak * (h % 3)) * key[d];
                }
            }
        }
        round_to_bf16(queries);
        DeviceBuffer dk = to_device_bf16(part(sequence.keys)), dq = to_device_bf16(queries),
                     dv = to_device_bf16(part(sequence.values)), dp = to_device(positions),
                     dn = to_device(counts), ds = to_device(selected), dgate;
        PagedKVLayerView view = cache.layer(1, sequence.slot);
        std::vector<SealedKVTap> taps;
        if (++call % 2 == 0) {
            taps.push_back({first + width, 3});
            if (width > kPage) { taps.push_back({first + width / 2, 4}); }
        }
        view.edges.taps         = taps;
        const auto window_bytes = static_cast<std::size_t>(
            std::max<std::int64_t>(64, sealed_kv_window_bytes(dim, geometry.kv_heads, width)));
        GuardedDeviceBuffer window[2] = {GuardedDeviceBuffer(window_bytes),
                                         GuardedDeviceBuffer(window_bytes)};
        for (auto& plane : window) { plane.fill(0xFF); }
        if (width > kSealedKVStoreColumns) {
            view.edges.key_window   = static_cast<std::uint8_t*>(window[0].data());
            view.edges.value_window = static_cast<std::uint8_t*>(window[1].data());
        }
        ops::kv_cache_append(Tensor(dk.p, DType::BF16, {dim, geometry.kv_heads, width}),
                             Tensor(dv.p, DType::BF16, {dim, geometry.kv_heads, width}),
                             Tensor(dp.p, DType::I32, {width}), view, nullptr);
        GuardedDeviceBuffer memory(ops::sparse_softmax_attention_workspace_bytes(width, storage));
        GuardedDeviceBuffer out(queries.size() * 2);
        memory.fill(0xFF);
        out.fill(0x77);
        WorkspaceArena workspace(DeviceSpan{memory.data(), memory.bytes()});
        Tensor tout(out.data(), DType::BF16, {dim, geometry.q_heads, width});
        ops::AttentionGate output_gate{};
        if (width <= 8 && call % 3 == 0) {
            gate.resize(queries.size());
            for (float& x : gate) { x = 2.0F * normal(g); }
            round_to_bf16(gate);
            dgate            = to_device_bf16(gate);
            output_gate.data = dgate.p;
        }
        ops::sparse_softmax_attention(
            Tensor(dq.p, DType::BF16, {dim, geometry.q_heads, width}),
            Tensor(dp.p, DType::I32, {1}), Tensor(ds.p, DType::I32, {kTopBlocks, width}),
            Tensor(dn.p, DType::I32, {width}), view, kScale, workspace, tout, nullptr, output_gate);
        cuda_synchronize();
        const auto got = from_device<std::uint16_t>(out.data(), queries.size());
        sequence.length += width;
        if (width <= kSealedKVStoreColumns) {
            for (int page = std::max(1, first / kPage); page < sequence.length / kPage; ++page) {
                cache.seal(1, sequence.slot, page);
            }
        }
        failures += out.verify_guards(label.c_str()) + memory.verify_guards(label.c_str()) +
                    window[0].verify_guards(label.c_str()) + window[1].verify_guards(label.c_str());
        failures += check_store(label, cache, sequence);
        for (const SealedKVTap& tap : taps) {
            Sequence stopped = sequence;
            stopped.slot     = tap.slot;
            stopped.length   = tap.frontier;
            failures += check_store(label + " tap " + std::to_string(tap.frontier), cache, stopped);
        }
        const int cells = width * geometry.q_heads;
        for (int i = 0; i < 24 && failures < 8; ++i) {
            const int cell =
                i < 2 ? i * (cells - 1) : static_cast<int>(g() % static_cast<unsigned>(cells));
            const int w = cell / geometry.q_heads, h = cell % geometry.q_heads,
                      position = first + w;
            const int edge     = std::max(1, position / kPage - 1);
            const float* row   = queries.data() + static_cast<std::size_t>(cell) * dim;
            std::vector<double> q(row, row + dim);
            sealed::rotate(q.data(), dim);
            std::vector<int> visible;
            for (int b = 0; b < counts[static_cast<std::size_t>(w)]; ++b) {
                for (int j = 0; j < 4; ++j) {
                    visible.push_back(4 * selected[static_cast<std::size_t>(w) * kTopBlocks + b] +
                                      j);
                }
            }
            for (int t = (position + 1) / 4 * 4; t <= position; ++t) { visible.push_back(t); }
            std::vector<std::vector<double>> keys, values;
            for (const int t : visible) {
                keys.push_back(stored(false, t, h / group, edge));
                values.push_back(stored(true, t, h / group, edge));
            }
            const auto error_of = [&](const std::vector<double>& read) {
                std::vector<double> score, want(static_cast<std::size_t>(dim), 0.0);
                for (const auto& key : keys) {
                    score.push_back(kScale *
                                    std::inner_product(key.begin(), key.end(), read.begin(), 0.0));
                }
                const double top = *std::max_element(score.begin(), score.end());
                double mass = 0.0, norms = 0.0;
                for (std::size_t t = 0; t < values.size(); ++t) {
                    const double p = std::exp(score[t] - top);
                    for (std::size_t d = 0; d < want.size(); ++d) { want[d] += p * values[t][d]; }
                    mass += p;
                    norms += p * std::sqrt(std::inner_product(values[t].begin(), values[t].end(),
                                                              values[t].begin(), 0.0));
                }
                sealed::rotate(want.data(), dim);
                double miss = 0.0;
                for (std::size_t d = 0; d < want.size(); ++d) {
                    const std::size_t at = static_cast<std::size_t>(cell) * dim + d;
                    double value         = bf16_to_f32(got[at]);
                    if (!gate.empty()) { value *= 1.0 + std::exp(-static_cast<double>(gate[at])); }
                    miss += std::pow(value - want[d] / mass, 2);
                }
                return std::sqrt(miss) / (norms / mass);
            };
            const double rounded = error_of(query_row(q)), given = error_of(q);
            worst.row   = std::max(worst.row, rounded);
            worst.query = std::max(worst.query, given);
            if (!(rounded <= kWorstRow && given <= kWorstQuery)) {
                std::cerr << label << ": position " << position << " query head " << h << ": error "
                          << rounded << " against the rounded query, " << given
                          << " against the query\n";
                ++failures;
            }
        }
        if (failures != 0) { break; }
    }
    return failures + cache.verify_guards("sparse");
}

// Mistral 5's lists: each query reads `share` of the positions up to its own, at most 2048, as the
// blocks that hold them with a mask of their rows and no own block apart, `group` query heads a CTA.
int positions_case(Geometry geometry, KvCacheStorage storage, const std::vector<int>& widths,
                   double share, double peak, std::uint32_t seed, Worst& worst) {
    constexpr int kMost = ops::sealed::kSparseMostEntries;
    const int rows = std::accumulate(widths.begin(), widths.end(), 0), dim = geometry.dim;
    const int group = std::min(16, geometry.q_heads / geometry.kv_heads);
    const int head_groups = geometry.q_heads / geometry.kv_heads / group;
    std::mt19937 g(seed);
    Sequence sequence = make_sequence(geometry, rows, 1, g);
    Cache cache(geometry, storage, 2, (rows + kPage - 1) / kPage, 5, seed + 1, true);
    const std::size_t width_kv = static_cast<std::size_t>(geometry.kv_heads) * dim;
    const std::size_t q_row    = static_cast<std::size_t>(geometry.q_heads) * dim;
    std::map<std::array<int, 3>, std::vector<double>> decoded;
    const auto stored = [&](bool role, int position, int head, int window) {
        const int page = position / kPage;
        if (page == 0 || page >= window) {
            return edge_row((role ? sequence.values : sequence.keys).row(position, head), dim);
        }
        auto [at, fresh] = decoded.try_emplace({role ? 1 : 0, page, head});
        if (fresh) { at->second = cache.sealed_rows(role, 1, page, head); }
        const auto row = at->second.begin() + static_cast<std::ptrdiff_t>(position % kPage) * dim;
        return std::vector<double>(row, row + dim);
    };
    int failures = 0;
    for (const int width : widths) {
        const int first = sequence.length;
        const std::string label =
            std::string("positions ") + name_of(storage) + " h" + std::to_string(geometry.q_heads) +
            "kv" + std::to_string(geometry.kv_heads) + " T=" + std::to_string(width) + " at " +
            std::to_string(first) + " share " + std::to_string(share);
        const auto part = [&](const Rows& from) {
            const auto begin = from.data.begin() + static_cast<std::ptrdiff_t>(first * width_kv);
            return std::vector<float>(begin, begin + static_cast<std::ptrdiff_t>(width * width_kv));
        };
        std::vector<float> queries(static_cast<std::size_t>(width) * q_row);
        std::normal_distribution<float> normal;
        std::vector<std::int32_t> positions(static_cast<std::size_t>(width)), counts, blocks;
        std::vector<std::uint8_t> masks;
        std::vector<std::vector<int>> chosen;
        for (int w = 0; w < width; ++w) {
            const int position = first + w;
            positions[static_cast<std::size_t>(w)] = position;
            std::vector<int> all(static_cast<std::size_t>(position + 1));
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.end(), g);
            const int taken = std::clamp(static_cast<int>(std::ceil((position + 1) * share)), 1,
                                         std::min(kMost, position + 1));
            all.resize(static_cast<std::size_t>(taken));
            std::sort(all.begin(), all.end());
            std::vector<std::int32_t> list;
            std::vector<std::uint8_t> rows_of;
            for (const int t : all) {
                if (list.empty() || list.back() != t / 4) {
                    list.push_back(t / 4);
                    rows_of.push_back(0);
                }
                rows_of.back() = static_cast<std::uint8_t>(rows_of.back() | 1U << (t % 4));
            }
            counts.push_back(static_cast<std::int32_t>(list.size()));
            list.resize(kMost, -1);
            rows_of.resize(kMost, 0);
            blocks.insert(blocks.end(), list.begin(), list.end());
            masks.insert(masks.end(), rows_of.begin(), rows_of.end());
            for (int h = 0; h < geometry.q_heads; ++h) {
                float* q = queries.data() + static_cast<std::size_t>(w) * q_row +
                           static_cast<std::size_t>(h) * dim;
                // Pulled towards a chosen row of the KV head.
                const int toward = all[g() % all.size()];
                const float* key = sequence.keys.row(toward, h / (group * head_groups));
                for (int d = 0; d < dim; ++d) {
                    q[d] = normal(g) + static_cast<float>(peak * (h % 3)) * key[d];
                }
            }
            chosen.push_back(std::move(all));
        }
        round_to_bf16(queries);
        DeviceBuffer dk = to_device_bf16(part(sequence.keys)), dq = to_device_bf16(queries),
                     dv = to_device_bf16(part(sequence.values)), dp = to_device(positions),
                     dn = to_device(counts), ds = to_device(blocks), dm = to_device(masks);
        PagedKVLayerView view   = cache.layer(1, sequence.slot);
        const auto window_bytes = static_cast<std::size_t>(
            std::max<std::int64_t>(64, sealed_kv_window_bytes(dim, geometry.kv_heads, width)));
        GuardedDeviceBuffer window[2] = {GuardedDeviceBuffer(window_bytes),
                                         GuardedDeviceBuffer(window_bytes)};
        for (auto& plane : window) { plane.fill(0xFF); }
        const bool windowed = width > kSealedKVStoreColumns;
        if (windowed) {
            view.edges.key_window   = static_cast<std::uint8_t*>(window[0].data());
            view.edges.value_window = static_cast<std::uint8_t*>(window[1].data());
        }
        ops::kv_cache_append(Tensor(dk.p, DType::BF16, {dim, geometry.kv_heads, width}),
                             Tensor(dv.p, DType::BF16, {dim, geometry.kv_heads, width}),
                             Tensor(dp.p, DType::I32, {width}), view, nullptr);
        GuardedDeviceBuffer memory(
            std::max<std::size_t>(64, ops::sealed::sparse_attention_workspace_bytes(geometry.q_heads, width)));
        GuardedDeviceBuffer out(queries.size() * 2);
        memory.fill(0xFF);
        out.fill(0x77);
        WorkspaceArena workspace(DeviceSpan{memory.data(), memory.bytes()});
        const ops::sealed::SparseCache own{
            .first       = static_cast<const int*>(dp.p),
            .key_pages   = static_cast<const std::uint8_t*>(view.k_pages.data),
            .value_pages = static_cast<const std::uint8_t*>(view.v_pages.data),
            .table       = static_cast<const std::int32_t*>(view.block_table.data),
            .key_store   = view.edges.keys + view.edges.slot_bytes * view.edges.slot,
            .value_store = view.edges.values + view.edges.slot_bytes * view.edges.slot};
        ops::sealed::sparse_attention({.q            = static_cast<const __nv_bfloat16*>(dq.p),
                                  .selected     = static_cast<const int*>(ds.p),
                                  .counts       = static_cast<const int*>(dn.p),
                                  .masks        = static_cast<const std::uint8_t*>(dm.p),
                                  .stride       = kMost,
                                  .own          = false,
                                  .key_window   = windowed ? view.edges.key_window : nullptr,
                                  .value_window = windowed ? view.edges.value_window : nullptr,
                                  .window_pages = sealed_kv_window_pages(width),
                                  .scale        = kScale,
                                  .tokens       = width,
                                  .kv_heads     = geometry.kv_heads,
                                  .group        = group,
                                  .head_groups  = head_groups,
                                  .format = ops::sealed::format_of(storage, ops::sealed::ValueOrder::Runs)},
                                 std::span(&own, 1), workspace,
                                 static_cast<__nv_bfloat16*>(out.data()), {}, nullptr);
        cuda_synchronize();
        const auto got = from_device<std::uint16_t>(out.data(), queries.size());
        sequence.length += width;
        if (!windowed) {
            for (int page = std::max(1, first / kPage); page < sequence.length / kPage; ++page) {
                cache.seal(1, sequence.slot, page);
            }
        }
        failures += out.verify_guards(label.c_str()) + memory.verify_guards(label.c_str()) +
                    window[0].verify_guards(label.c_str()) + window[1].verify_guards(label.c_str());
        failures += check_store(label, cache, sequence);
        const int cells = width * geometry.q_heads;
        for (int i = 0; i < 24 && failures < 8; ++i) {
            const int cell =
                i < 2 ? i * (cells - 1) : static_cast<int>(g() % static_cast<unsigned>(cells));
            const int w = cell / geometry.q_heads, h = cell % geometry.q_heads,
                      position = first + w;
            const int edge     = std::max(1, position / kPage - 1);
            const int head     = h / (group * head_groups);
            const float* row   = queries.data() + static_cast<std::size_t>(cell) * dim;
            std::vector<double> q(row, row + dim);
            sealed::rotate(q.data(), dim);
            std::vector<std::vector<double>> keys, values;
            for (const int t : chosen[static_cast<std::size_t>(w)]) {
                keys.push_back(stored(false, t, head, edge));
                values.push_back(stored(true, t, head, edge));
            }
            const auto error_of = [&](const std::vector<double>& read) {
                std::vector<double> score, want(static_cast<std::size_t>(dim), 0.0);
                for (const auto& key : keys) {
                    score.push_back(kScale *
                                    std::inner_product(key.begin(), key.end(), read.begin(), 0.0));
                }
                const double top = *std::max_element(score.begin(), score.end());
                double mass = 0.0, norms = 0.0;
                for (std::size_t t = 0; t < values.size(); ++t) {
                    const double p = std::exp(score[t] - top);
                    for (std::size_t d = 0; d < want.size(); ++d) { want[d] += p * values[t][d]; }
                    mass += p;
                    norms += p * std::sqrt(std::inner_product(values[t].begin(), values[t].end(),
                                                              values[t].begin(), 0.0));
                }
                sealed::rotate(want.data(), dim);
                double miss = 0.0;
                for (std::size_t d = 0; d < want.size(); ++d) {
                    const std::size_t at = static_cast<std::size_t>(cell) * dim + d;
                    miss += std::pow(bf16_to_f32(got[at]) - want[d] / mass, 2);
                }
                return std::sqrt(miss) / (norms / mass);
            };
            const double rounded = error_of(query_row(q)), given = error_of(q);
            worst.row   = std::max(worst.row, rounded);
            worst.query = std::max(worst.query, given);
            if (!(rounded <= kWorstRow && given <= kWorstQuery)) {
                std::cerr << label << ": position " << position << " query head " << h << ": error "
                          << rounded << " against the rounded query, " << given
                          << " against the query\n";
                ++failures;
            }
        }
        if (failures != 0) { break; }
    }
    return failures + cache.verify_guards("positions");
}

// A decode group: the sequences of `lengths` rows attend each with one query, in one call with the
// bytes of their own calls.
int group_case(Geometry geometry, KvCacheStorage storage, const std::vector<int>& lengths,
               std::uint32_t seed) {
    const int n = static_cast<int>(lengths.size()), dim = geometry.dim;
    const int longest = *std::max_element(lengths.begin(), lengths.end());
    std::mt19937 g(seed);
    Cache cache(geometry, storage, n, (longest + kPage - 1) / kPage, n + 1, seed + 1, true);
    std::vector<PagedKVLayerView> views;
    std::vector<std::int32_t> positions, counts, selected;
    for (int i = 0; i < n; ++i) {
        const int length = lengths[static_cast<std::size_t>(i)], slot = n - i;
        const Rows keys   = random_rows(dim, geometry.kv_heads, length, 1.0, g),
                   values = random_rows(dim, geometry.kv_heads, length, 1.0, g);
        std::vector<std::int32_t> at(static_cast<std::size_t>(length));
        std::iota(at.begin(), at.end(), 0);
        const DeviceBuffer dk = to_device_bf16(keys.data), dv = to_device_bf16(values.data),
                           dp        = to_device(at);
        const std::size_t row        = static_cast<std::size_t>(dim) * geometry.kv_heads * 2;
        const PagedKVLayerView layer = cache.layer(i, slot);
        for (int first = 0; first < length; first += kPage) {
            const int width = std::min(kPage, length - first);
            const auto rows = [&](void* base) {
                return Tensor(static_cast<std::uint8_t*>(base) + row * first, DType::BF16,
                              {dim, geometry.kv_heads, width});
            };
            ops::kv_cache_append(
                rows(dk.p), rows(dv.p),
                Tensor(static_cast<std::int32_t*>(dp.p) + first, DType::I32, {width}), layer,
                nullptr);
            if (first != 0 && width == kPage) { cache.seal(i, slot, first / kPage); }
        }
        cuda_synchronize();
        views.push_back(layer);
        positions.push_back(length - 1);
        std::vector<std::int32_t> all(static_cast<std::size_t>(length / 4));
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin(), all.end(), g);
        all.resize(std::min(all.size(), static_cast<std::size_t>(kTopBlocks)));
        std::sort(all.begin(), all.end());
        counts.push_back(static_cast<std::int32_t>(all.size()));
        all.resize(kTopBlocks, -1);
        selected.insert(selected.end(), all.begin(), all.end());
    }
    const std::size_t cells = static_cast<std::size_t>(dim) * geometry.q_heads;
    const DeviceBuffer dq   = to_device_bf16(random_rows(dim, geometry.q_heads, n, 1.0, g).data);
    const DeviceBuffer dp = to_device(positions), dn = to_device(counts), ds = to_device(selected);
    const Tensor q(dq.p, DType::BF16, {dim, geometry.q_heads, n}), at(dp.p, DType::I32, {n}),
        lists(ds.p, DType::I32, {kTopBlocks, n}), count(dn.p, DType::I32, {n});
    GuardedDeviceBuffer memory(ops::sparse_softmax_attention_workspace_bytes(n, storage));
    GuardedDeviceBuffer together(cells * n * 2), alone(cells * n * 2);
    WorkspaceArena workspace(DeviceSpan{memory.data(), memory.bytes()});
    for (int i = 0; i < n; ++i) {
        Tensor out(static_cast<std::uint16_t*>(alone.data()) + cells * i, DType::BF16,
                   {dim, geometry.q_heads, 1});
        ops::sparse_softmax_attention(q.slice(2, i, 1), at.slice(0, i, 1), lists.slice(1, i, 1),
                                      count.slice(0, i, 1), views[static_cast<std::size_t>(i)],
                                      kScale, workspace, out, nullptr);
    }
    memory.fill(0xFF);
    together.fill(0x77);
    Tensor out(together.data(), DType::BF16, {dim, geometry.q_heads, n});
    ops::sparse_decode_rows(q, at, lists, count, views, kScale, workspace, out, nullptr);
    cuda_synchronize();
    const std::string label = std::string("group ") + name_of(storage) + " h" +
                              std::to_string(geometry.q_heads) + "kv" +
                              std::to_string(geometry.kv_heads) + " n=" + std::to_string(n);
    return verify_exact(label.c_str(), from_device<std::uint16_t>(together.data(), cells * n),
                        from_device<std::uint16_t>(alone.data(), cells * n)) +
           memory.verify_guards(label.c_str()) + together.verify_guards(label.c_str()) +
           alone.verify_guards(label.c_str()) + cache.verify_guards(label);
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures       = 0;
    std::uint32_t seed = 1;
    Worst worst;
    const KvCacheStorage storages[] = {KvCacheStorage::SealedK4V4, KvCacheStorage::SealedK4V2,
                                       KvCacheStorage::SealedK2V2};
    for (const KvCacheStorage storage : storages) {
        for (const int dim : {256, 128}) {
            for (const int kv_heads : {1, 4}) {
                failures += seal_case(dim, kv_heads, storage, ++seed);
            }
        }
        failures += seal_case(256, 2, storage, ++seed, true);
    }
    std::cout << "sealing failures=" << failures << '\n';
    for (const KvCacheStorage storage : storages) {
        // Qwen3.8-Flash-Next, Qwen4-35B-A3B, dense Qwen4, and shares of them on a device.
        for (const Geometry& geometry : {Geometry{256, 24, 2}, Geometry{256, 16, 2},
                                         Geometry{256, 24, 4}, Geometry{256, 12, 1}}) {
            failures +=
                sparse_case(geometry, storage, {1, 2, 5, 300, 1, 8, 3, 9, 64, 33, 2, 200, 1, 70},
                            1.0, 0.2, ++seed, worst);
            failures += sparse_case(geometry, storage, {2100, 1, 1024, 4, 2, 1, 60, 500, 1}, 0.45,
                                    0.4, ++seed, worst);
            failures += sparse_case(geometry, storage, {1500, 7, 130, 1}, 0.02, 0.0, ++seed, worst);
            failures += group_case(geometry, storage, {900, 3, 64, 2700, 130, 193, 1, 77}, ++seed);
            failures += group_case(geometry, storage, {2048, 1}, ++seed);
        }
        // Mistral 5 Nano and Flash: one KV head of 16 and of 32 query heads.
        for (const Geometry& geometry : {Geometry{256, 16, 1}, Geometry{256, 32, 1}}) {
            failures +=
                positions_case(geometry, storage, {1, 2, 5, 300, 1, 8, 3, 9, 64, 33, 2, 200, 1, 70},
                               1.0, 0.2, ++seed, worst);
            failures += positions_case(geometry, storage, {2100, 1, 1024, 4, 2, 1, 60, 500, 1},
                                       0.45, 0.4, ++seed, worst);
            failures +=
                positions_case(geometry, storage, {1500, 7, 130, 1}, 0.02, 0.0, ++seed, worst);
        }
        std::cout << name_of(storage) << " sparse failures=" << failures << " worst row error "
                  << worst.row << " against the rounded query, " << worst.query
                  << " against the query\n";
    }
    worst                       = {};
    const Geometry geometries[] = {{256, 24, 4}, {256, 16, 2}, {256, 6, 1},
                                   {128, 32, 4}, {128, 48, 8}, {128, 24, 8}};
    for (const KvCacheStorage storage : storages) {
        for (const Geometry& geometry : geometries) {
            failures += sequence_case(geometry, storage,
                                      {200, 1, 1, 1, 5, 64, 37, 130, 2, 16, 700, 1, 9, 33, 64, 10},
                                      {65, 63, 64, 1, 63, 520, 8, 490}, 0.0, ++seed, worst);
            failures += sequence_case(geometry, storage, {1, 70, 3, 60, 129, 1},
                                      {16, 48, 8, 100, 92}, 0.4, ++seed, worst);
            failures += sequence_case(geometry, storage, {130, 1, 7, 64, 1, 300, 8}, {64, 447}, 0.2,
                                      ++seed, worst, CallOptions::Family::Flint);
            if (geometry.dim == 128) {
                failures += sequence_case(geometry, storage, {130, 1, 7, 64, 1, 300, 1, 25, 600, 3},
                                          {64, 447, 1, 620}, 0.2, ++seed, worst,
                                          CallOptions::Family::Inkling);
            }
            failures += batch_case(geometry, storage, ++seed, worst);
            failures += tap_case(geometry, storage, 0, 900, {64, 130, 511, 897}, ++seed, worst);
            failures += tap_case(geometry, storage, 333, 260, {400, 448, 593}, ++seed, worst);
            failures += tap_case(geometry, storage, 333, 40, {373}, ++seed, worst);
            failures += append_case(geometry, storage, 100, 500, ++seed, worst);
            failures += invariant_case(geometry, storage, ++seed, worst);
        }
        std::cout << name_of(storage) << " failures=" << failures << " worst row error "
                  << worst.row << " against the rounded query, " << worst.query
                  << " against the query\n";
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " kv_sealed failures=" << failures << '\n';
    return failures == 0 ? 0 : 1;
}
