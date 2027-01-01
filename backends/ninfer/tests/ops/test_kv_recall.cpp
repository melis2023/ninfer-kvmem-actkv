#include "core/arena.h"
#include "core/device_launch.h"
#include "largest_error.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/kv_recall.h"
#include "ops/kv_cache/d256_profile.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kDim = 256, kPage = 64, kBlock = 16, kRows = 5;

// Keys whose blocks of 16 share a direction, so means carry a signal and variances differ.
std::vector<float> clustered_keys(int pages, int heads, std::uint32_t seed) {
    std::mt19937 random(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> keys(std::size_t(pages) * kPage * heads * kDim), center(kDim);
    for (int block = 0; block < pages * kPage / kBlock; ++block) {
        for (int head = 0; head < heads; ++head) {
            for (float& value : center) { value = normal(random); }
            const float spread = 0.2F + 0.1F * float(block % 7);
            for (int i = 0; i < kBlock; ++i) {
                for (int d = 0; d < kDim; ++d) {
                    keys[((std::size_t(block) * kBlock + i) * heads + head) * kDim + d] =
                        center[d] + spread * normal(random);
                }
            }
        }
    }
    round_to_bf16(keys);
    return keys;
}

struct Cache {
    std::vector<GuardedDeviceBuffer> planes;
    DeviceBuffer tables;
    PagedKVBatchLayerView view;
};

// A cache of `tables.size() / logical` rows over `physical` pages, one row filled with `keys`.
Cache filled_cache(KvCacheStorage storage, int heads, int physical, int logical,
                   const std::vector<std::int32_t>& tables, int row, const std::vector<float>& keys,
                   int tokens) {
    const ops::D256KVCacheProfile profile = ops::d256_kv_cache_profile(storage);
    const auto bytes                      = [&](DType dtype, int extent) {
        return std::size_t(dtype_size(dtype)) * std::size_t(extent) * kPage * std::size_t(heads) *
               std::size_t(physical);
    };
    const bool scaled = storage != KvCacheStorage::BFloat16;
    Cache out{.planes = {}, .tables = to_device(tables), .view = {}};
    out.planes.reserve(4);
    const std::size_t sizes[4] = {
        bytes(profile.key_code_dtype, profile.key_leading_extent),
        bytes(profile.value_code_dtype, profile.value_leading_extent),
        scaled ? bytes(profile.key_scale_dtype, profile.scale_leading_extent) : 4,
        scaled ? bytes(profile.value_scale_dtype, profile.value_scale_leading_extent) : 4};
    for (const std::size_t size : sizes) {
        out.planes.emplace_back(size);
        out.planes.back().fill(0);
    }
    PagedKVBatchLayerView& view = out.view;
    view.k_pages                = Tensor(out.planes[0].data(), profile.key_code_dtype,
                                         {profile.key_leading_extent, kPage, heads, physical});
    view.v_pages                = Tensor(out.planes[1].data(), profile.value_code_dtype,
                                         {profile.value_leading_extent, kPage, heads, physical});
    if (scaled) {
        view.k_scale_pages = Tensor(out.planes[2].data(), profile.key_scale_dtype,
                                    {profile.scale_leading_extent, kPage, heads, physical});
        view.v_scale_pages = Tensor(out.planes[3].data(), profile.value_scale_dtype,
                                    {profile.value_scale_leading_extent, kPage, heads, physical});
    }
    view.block_tables =
        Tensor(out.tables.p, DType::I32, {logical, std::int32_t(tables.size()) / logical});
    view.head_dim     = kDim;
    view.num_kv_heads = heads;
    view.storage      = storage;

    std::vector<std::uint16_t> source(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) { source[i] = f32_to_bf16(keys[i]); }
    std::vector<std::int32_t> positions(tokens);
    std::iota(positions.begin(), positions.end(), 0);
    DeviceBuffer d_keys = to_device(source), d_positions = to_device(positions),
                 d_row = to_device(std::vector<std::int32_t>{row});
    for (int at = 0; at < tokens; at += kPage) {
        const int width = std::min(kPage, tokens - at);
        Tensor k(static_cast<std::uint16_t*>(d_keys.p) + std::size_t(at) * heads * kDim,
                 DType::BF16, {kDim, heads, width, 1});
        ops::kv_cache_append(
            k, k, Tensor(static_cast<std::int32_t*>(d_positions.p) + at, DType::I32, {width, 1}),
            Tensor{}, Tensor(d_row.p, DType::I32, {1}), view, nullptr);
    }
    cuda_synchronize();
    return out;
}

struct Index {
    std::vector<std::uint8_t> bytes;
    int heads = 0;

    const std::int8_t* codes(int page, int head, int row) const {
        return reinterpret_cast<const std::int8_t*>(bytes.data() +
                                                    ops::kv_recall_page_bytes(heads) * page) +
               (std::size_t(head) * kRows + row) * kDim;
    }

    double scale(int page, int head, int row) const {
        float value = 0.0F;
        std::memcpy(&value,
                    bytes.data() + ops::kv_recall_page_bytes(heads) * page +
                        std::size_t(heads) * kRows * kDim + (head * kRows + row) * sizeof(float),
                    sizeof(float));
        return value;
    }
};

// The means and the variance of a page of keys, in FP64.
void page_rows(const std::vector<float>& keys, int heads, int page, int head,
               std::vector<double> (&rows)[kRows]) {
    for (auto& row : rows) { row.assign(kDim, 0.0); }
    const auto key = [&](int i, int d) {
        return double(keys[((std::size_t(page) * kPage + i) * heads + head) * kDim + d]);
    };
    for (int d = 0; d < kDim; ++d) {
        for (int i = 0; i < kPage; ++i) { rows[i / kBlock][d] += key(i, d) / kBlock; }
        for (int i = 0; i < kPage; ++i) {
            const double off = key(i, d) - rows[i / kBlock][d];
            rows[kRows - 1][d] += off * off / kPage;
        }
    }
}

int build_case(KvCacheStorage storage, int heads, double tolerance, const char* name) {
    constexpr int kPages = 5, kPhysical = 9;
    const std::vector<std::int32_t> tables{0, 0, 0, 0, 0, 0, 7, 2, 8, 4, 1, 0};
    const auto keys = clustered_keys(kPages, heads, 11U + unsigned(heads));
    Cache cache     = filled_cache(storage, heads, kPhysical, 6, tables, 1, keys, kPages * kPage);

    GuardedDeviceBuffer d_index(ops::kv_recall_page_bytes(heads) * kPhysical);
    d_index.fill(0x5b);
    const std::vector<std::int32_t> built{8, 7, 1, 2}; // physical page 4 stays out
    DeviceBuffer d_built = to_device(built);
    ops::kv_recall_build(cache.view, Tensor(d_built.p, DType::I32, {4}),
                         static_cast<std::uint8_t*>(d_index.data()), nullptr);
    cuda_synchronize();
    Index index{from_device<std::uint8_t>(d_index.data(), d_index.bytes()), heads};

    int failures = d_index.verify_guards(name);
    double worst = 0.0;
    for (int page = 0; page < kPages; ++page) {
        const int physical = tables[6 + page];
        for (int head = 0; head < heads; ++head) {
            if (std::find(built.begin(), built.end(), physical) == built.end()) {
                if (index.codes(physical, head, 0)[3] != 0x5b) { ++failures; }
                continue;
            }
            std::vector<double> expected[kRows];
            page_rows(keys, heads, page, head, expected);
            // A variance's error counts against the keys' mean square, which bounds what the
            // format's rounding adds to it.
            double square = 0.0;
            for (int d = 0; d < kDim; ++d) {
                double mean = expected[kRows - 1][d];
                for (int row = 0; row < kRows - 1; ++row) {
                    mean += expected[row][d] * expected[row][d] / (kRows - 1);
                }
                square += mean * mean;
            }
            for (int row = 0; row < kRows; ++row) {
                const double scale = index.scale(physical, head, row);
                double error = 0.0, norm = 0.0, largest = 0.0;
                for (int d = 0; d < kDim; ++d) {
                    const double got = index.codes(physical, head, row)[d] * scale;
                    error += (got - expected[row][d]) * (got - expected[row][d]);
                    norm += expected[row][d] * expected[row][d];
                    largest = std::max(largest, std::fabs(expected[row][d]));
                }
                // The codes themselves: at most half a step a value.
                const double codec = 0.5 * largest / 127.0 * std::sqrt(double(kDim));
                ninfer::test::keep_largest(worst, (std::sqrt(error) - 1.02 * codec) /
                                                      std::sqrt(row < kRows - 1 ? norm : square));
            }
        }
    }
    std::cout << "kv_recall_build " << name << " heads=" << heads
              << " error past the index's own codes " << worst << " (at most " << tolerance
              << ")\n";
    if (!(worst <= tolerance)) {
        std::cerr << "kv_recall_build " << name << " does not hold the cache's block means\n";
        ++failures;
    }
    for (GuardedDeviceBuffer& plane : cache.planes) { failures += plane.verify_guards(name); }
    return failures;
}

// Every row against an FP64 evaluation of the contract over the index as built. A page whose score
// lies within the arithmetic's error of the last chosen one may take either side.
int select_case(int heads, int group, int width, const std::vector<int>& frontiers,
                const std::vector<std::int32_t>& valid, int recent, int select, const char* name) {
    const int batch   = int(frontiers.size()),
              deepest = *std::max_element(frontiers.begin(), frontiers.end());
    const int logical = (deepest + width) / kPage + 2, tables_count = 3, q_heads = heads * group;
    const int physical = logical + 3;
    std::vector<std::int32_t> tables(std::size_t(logical) * tables_count);
    int step = 5;
    while (std::gcd(step, physical) != 1) { ++step; }
    for (int t = 0; t < tables_count; ++t) {
        for (int p = 0; p < logical; ++p) {
            tables[std::size_t(t) * logical + p] = (p * step + t) % physical;
        }
    }
    // The content is written through table 1; the other tables read the same pages in another
    // order.
    const int complete = deepest / kPage;
    const auto keys    = clustered_keys(complete, heads, 77U + unsigned(width));
    std::vector<std::int32_t> table_rows, positions;
    for (int b = 0; b < batch; ++b) {
        table_rows.push_back((b + 1) % tables_count);
        for (int c = 0; c < width; ++c) { positions.push_back(frontiers[b] + c); }
    }
    Cache cache = filled_cache(KvCacheStorage::BFloat16, heads, physical, logical, tables, 1, keys,
                               complete * kPage);
    std::vector<std::int32_t> built;
    for (const std::int32_t row : table_rows) {
        for (int p = 0; p < complete; ++p) {
            const std::int32_t page = tables[std::size_t(row) * logical + p];
            if (std::ranges::find(built, page) == built.end()) { built.push_back(page); }
        }
    }
    DeviceBuffer d_built = to_device(built);
    GuardedDeviceBuffer d_index(ops::kv_recall_page_bytes(heads) * physical);
    d_index.fill(0x7f); // an unbuilt record would win every page it stood for
    ops::kv_recall_build(cache.view, Tensor(d_built.p, DType::I32, {std::int32_t(built.size())}),
                         static_cast<std::uint8_t*>(d_index.data()), nullptr);

    // Queries near some block's mean, one block a head and column.
    std::mt19937 random(5U + unsigned(batch));
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> q(std::size_t(batch) * width * q_heads * kDim);
    for (std::size_t i = 0; i < q.size(); i += kDim) {
        const int head = int(i / kDim) % q_heads / group;
        const int at   = int(random() % unsigned(complete * kPage));
        for (int d = 0; d < kDim; ++d) {
            q[i + d] =
                0.6F * keys[(std::size_t(at) * heads + head) * kDim + d] + 0.8F * normal(random);
        }
    }
    round_to_bf16(q);
    std::vector<std::uint16_t> q_bits(q.size());
    for (std::size_t i = 0; i < q.size(); ++i) { q_bits[i] = f32_to_bf16(q[i]); }
    DeviceBuffer d_q = to_device(q_bits), d_positions = to_device(positions),
                 d_rows  = to_device(table_rows);
    DeviceBuffer d_valid = to_device(valid.empty() ? std::vector<std::int32_t>{0} : valid);
    GuardedDeviceBuffer out_tables(std::size_t(logical) * batch * 4),
        out_rows(std::size_t(batch) * 4), out_positions(positions.size() * 4);
    WorkspaceArena workspace(ops::kv_recall_workspace_bytes(logical, q_heads, width, batch));
    Tensor t(out_tables.data(), DType::I32, {logical, batch}),
        r(out_rows.data(), DType::I32, {batch}),
        s(out_positions.data(), DType::I32, {width, batch});
    constexpr float kScale = 1.0F / 16.0F;
    ops::kv_recall_select(Tensor(d_q.p, DType::BF16, {kDim, q_heads, width, batch}),
                          Tensor(d_positions.p, DType::I32, {width, batch}),
                          valid.empty() ? Tensor{} : Tensor(d_valid.p, DType::I32, {batch}),
                          Tensor(d_rows.p, DType::I32, {batch}), cache.view,
                          static_cast<const std::uint8_t*>(d_index.data()), kScale, recent, select,
                          workspace, t, r, s, nullptr);
    cuda_synchronize();
    const auto got_tables =
        from_device<std::int32_t>(out_tables.data(), std::size_t(logical) * batch);
    const auto got_rows      = from_device<std::int32_t>(out_rows.data(), std::size_t(batch));
    const auto got_positions = from_device<std::int32_t>(out_positions.data(), positions.size());
    Index index{from_device<std::uint8_t>(d_index.data(), d_index.bytes()), heads};

    int failures = 0, compacted = 0;
    const auto fail = [&](int b, const std::string& what) {
        if (failures++ < 8) {
            std::cerr << "kv_recall_select " << name << " row " << b << ": " << what << '\n';
        }
    };
    for (int b = 0; b < batch; ++b) {
        const std::int32_t* table = tables.data() + std::size_t(table_rows[b]) * logical;
        const std::int32_t* out   = got_tables.data() + std::size_t(b) * logical;
        const int live = valid.empty() ? width : valid[b], c = frontiers[b] / kPage;
        const int old   = live <= 0 || c - recent <= select ? 0 : c - recent;
        const int moved = old == 0 ? 0 : old - select, kept = old == 0 ? 0 : select;
        if (got_rows[b] != b) { fail(b, "row number"); }
        for (int i = 0; i < width; ++i) {
            const int p = positions[std::size_t(b) * width + i];
            if (got_positions[std::size_t(b) * width + i] != p - moved * kPage) {
                fail(b, "position");
            }
        }
        for (int j = kept; j + moved < logical; ++j) {
            if (out[j] != table[j + moved]) {
                fail(b, "page after the chosen ones");
                break;
            }
        }
        if (old == 0) { continue; }
        ++compacted;
        std::vector<double> score(old, 0.0);
        const int columns = std::min(width, 4);
        for (int h = 0; h < q_heads; ++h) {
            for (int i = 0; i < columns; ++i) {
                const int column =
                    live <= columns ? std::min(i, live - 1) : i * (live - 1) / (columns - 1);
                const float* query =
                    q.data() + ((std::size_t(b) * width + column) * q_heads + h) * kDim;
                std::vector<double> mass(c);
                double top = -std::numeric_limits<double>::infinity();
                for (int a = 0; a < c; ++a) {
                    double dot[kRows]{};
                    for (int row = 0; row < kRows; ++row) {
                        const std::int8_t* codes = index.codes(table[a], h / group, row);
                        for (int d = 0; d < kDim; ++d) {
                            const double v =
                                row < 4 ? double(query[d]) : double(query[d]) * query[d];
                            dot[row] += v * codes[d];
                        }
                        dot[row] *= index.scale(table[a], h / group, row);
                    }
                    double sum = 0.0;
                    for (int row = 0; row < 4; ++row) { sum += std::exp(dot[row] * kScale); }
                    mass[a] = std::log(sum) + 0.5 * kScale * kScale * dot[4];
                    top     = std::max(top, mass[a]);
                }
                double total = 0.0;
                for (const double m : mass) { total += std::exp(m - top); }
                for (int a = 0; a < old; ++a) {
                    score[a] = std::max(score[a], std::exp(mass[a] - top) / total);
                }
            }
        }
        std::vector<double> sorted = score;
        std::sort(sorted.begin(), sorted.end(), std::greater<>());
        const double last = sorted[select - 1];
        int previous      = -1;
        std::vector<char> chosen(old, 0);
        for (int j = 0; j < select; ++j) {
            const auto at = std::find(table, table + old, out[j]);
            if (at == table + old) {
                fail(b, "a chosen page is not an old page");
                break;
            }
            const int a = int(at - table);
            if (a <= previous) { fail(b, "chosen pages out of order"); }
            previous  = a;
            chosen[a] = 1;
            if (score[a] < last * (1.0 - 1e-4)) { fail(b, "a chosen page scores below the last"); }
        }
        for (int a = 0; a < old; ++a) {
            if (!chosen[a] && score[a] > last * (1.0 + 1e-4)) {
                fail(b, "a better page was left out");
            }
        }
    }
    std::cout << "kv_recall_select " << name << ": " << compacted << " of " << batch
              << " rows compacted, " << (failures == 0 ? "exact" : "wrong") << '\n';
    for (GuardedDeviceBuffer* buffer : {&out_tables, &out_rows, &out_positions, &d_index}) {
        failures += buffer->verify_guards(name);
    }
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    // What a format's keys lose, over the means of sixteen: exact for the BF16 forms.
    failures += build_case(KvCacheStorage::BFloat16, 2, 1e-5, "bf16");
    failures += build_case(KvCacheStorage::BFloat16, 1, 1e-5, "bf16");
    failures += build_case(KvCacheStorage::Bf16Packed, 2, 1e-5, "bf16p");
    failures += build_case(KvCacheStorage::Int8Group64, 4, 0.02, "int8");
    failures += build_case(KvCacheStorage::RotatedInt8KeyInt4ValueGroup64, 2, 0.02, "rk8v4");
    failures += build_case(KvCacheStorage::RotatedLloyd4KeyInt4Value, 2, 0.12, "rk4v4");
    failures += build_case(KvCacheStorage::RotatedInt4KeyInt4ValueE8, 2, 0.12, "rk4v4-e8");
    failures += build_case(KvCacheStorage::RotatedE8RootKeyInt4Value, 2, 0.35, "rk2v4-e8");
    failures += build_case(KvCacheStorage::Fp8E4M3Row256, 2, 0.03, "fp8");
    failures += build_case(KvCacheStorage::Fp8KeyNvfp4Value, 2, 0.03, "k8v4");
    failures += build_case(KvCacheStorage::Nvfp4Group16, 2, 0.15, "nvfp4");

    failures += select_case(2, 8, 1, {200 * 64 + 17}, {}, 64, 16, "one deep row");
    failures += select_case(2, 8, 1, {150 * 64}, {}, 8, 142, "every old page chosen");
    failures += select_case(2, 8, 1, {150 * 64}, {}, 8, 141, "all but one");
    failures += select_case(4, 6, 1, {700 * 64 + 63}, {}, 64, 32, "24 heads over 700 pages");
    failures += select_case(2, 8, 8, {300 * 64 + 60, 20 * 64, 90 * 64 + 5, 299 * 64, 180 * 64 + 1},
                            {8, 8, 3, 0, 1}, 16, 7, "a masked batch");
    failures += select_case(1, 16, 3, {100 * 64 + 62, 99 * 64 + 63}, {}, 4, 1, "one page each");
    return failures == 0 ? 0 : 1;
}
