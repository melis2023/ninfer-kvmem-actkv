// RankTeam::exchange with FP32 and rounded partials: every rank's output against the same sum on
// the host, each partial rounded first where the exchange rounds, whole and in runs of rows that
// cross on the side streams (RankTeam::exchange_piece); the sum rounded once to BF16; and
// RankTeam::gather, eagerly and in one graph over the ranks' streams. The ranks share device 0,
// and run on two devices where the machine has them.

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/decode_graph.h"
#include "core/tensor_parallel.h"
#include "models/muse_glimmer/rank_team.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using ninfer::TensorParallelPartials;
using ninfer::models::muse_glimmer::RankTeam;

void check(cudaError_t status) {
    if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}

constexpr std::int64_t kHidden = 6656;

float rounded(float value) { return __bfloat162float(__float2bfloat16(value)); }

// Two exchanges in a row, so both slots run: one as `partials` asks, then one in FP32. In runs of
// `run_rows` rows (0: whole; 8-bit partials take runs, against a whole exchange of them), both store into the same output, the second's partials written once
// the first's run is back, as a prompt block's two exchanges do.
int run_case(const std::vector<int>& devices, std::int64_t rows, TensorParallelPartials partials,
             std::int64_t run_rows) {
    const std::int64_t values = rows * kHidden;
    ninfer::DeviceContext context(std::span<const int>(devices.data(), devices.size()));
    ninfer::TensorParallelExchangeOptions options;
    options.slot_bytes       = std::size_t(values) * sizeof(float);
    options.rounded_partials = partials;
    options.stage_pieces     = run_rows != 0;
    RankTeam team(context, options);

    const std::size_t ranks = devices.size();
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> range(-3.0F, 3.0F);
    std::vector<std::vector<float>> in(ranks, std::vector<float>(std::size_t(values)));
    for (auto& rank : in) {
        for (float& value : rank) { value = range(rng); }
    }
    std::vector<std::vector<float>> first(ranks, std::vector<float>(std::size_t(values)));
    auto second = first;
    auto whole  = first;
    team.run([&](std::size_t r) {
        const std::size_t bytes = std::size_t(values) * sizeof(float);
        float* out              = nullptr;
        check(cudaMalloc(reinterpret_cast<void**>(&out), bytes));
        const cudaStream_t stream = context.rank(r).stream;
        const auto load = [&](std::int64_t at, std::int64_t count) {
            check(cudaMemcpyAsync(team.partial(r) + at, in[r].data() + at,
                                  std::size_t(count) * sizeof(float), cudaMemcpyHostToDevice,
                                  stream));
        };
        const auto keep = [&](std::vector<float>& to, std::int64_t at, std::int64_t count) {
            check(cudaMemcpyAsync(to.data() + at, out + at, std::size_t(count) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
        };
        const bool int8 = partials == TensorParallelPartials::Int8;
        if (int8) {
            load(0, values);
            team.exchange(r, out, values, ranks, partials);
            keep(whole[r], 0, values);
        }
        if (run_rows == 0) {
            load(0, values);
            team.exchange(r, out, values, ranks, partials);
            keep(first[r], 0, values);
            load(0, values);
            team.exchange(r, out, values, ranks);
            keep(second[r], 0, values);
        } else {
            const std::int64_t step = run_rows * kHidden;
            const auto each         = [&](const auto& run) {
                for (std::int64_t at = 0; at < values; at += step) {
                    run(std::size_t(at / step), at, std::min(step, values - at));
                }
            };
            each([&](std::size_t i, std::int64_t at, std::int64_t count) {
                load(at, count);
                team.exchange_piece(r, {.index = i, .offset = at}, out + at, count, ranks, partials,
                                    at + count == values);
            });
            each([&](std::size_t i, std::int64_t at, std::int64_t count) {
                team.take_back(r, i);
                keep(first[r], at, count);
                load(at, count);
                team.exchange_piece(r, {.index = i, .offset = at}, out + at, count, ranks,
                                    TensorParallelPartials::Fp32, at + count == values);
            });
            each([&](std::size_t i, std::int64_t at, std::int64_t count) {
                team.take_back(r, i);
                keep(second[r], at, count);
            });
        }
        check(cudaStreamSynchronize(stream));
        check(cudaFree(out));
    });
    const bool rounds = partials == TensorParallelPartials::Bf16;
    const char* name  = partials == TensorParallelPartials::Fp32 ? "fp32" : rounds ? "bf16" : "int8";
    std::size_t wrong = 0, differs = 0;
    for (std::size_t i = 0; i < std::size_t(values); ++i) {
        float exact = in[0][i], want = rounds ? rounded(in[0][i]) : in[0][i];
        for (std::size_t r = 1; r < ranks; ++r) {
            exact += in[r][i];
            want += rounds ? rounded(in[r][i]) : in[r][i];
        }
        if (partials == TensorParallelPartials::Int8) {
            want = whole[0][i];
            // Half a code of each partial's 32-value block, whose largest magnitude is below 3.
            wrong += !(std::abs(want - exact) <= float(ranks) * 3.01F / 254.0F);
        }
        differs += want != exact;
        for (std::size_t r = 0; r < ranks; ++r) {
            wrong += first[r][i] != want;
            wrong += second[r][i] != exact;
        }
    }
    if (wrong != 0 || (rounds && differs == 0)) {
        std::cerr << "rank team on device " << devices.back() << ", " << values << " values, "
                  << name << " partials, runs of " << run_rows
                  << " rows: " << wrong << " wrong values\n";
        return 1;
    }
    return 0;
}

// The columns a divided drafter and a divided head exchange: a sum rounded to BF16 on every rank,
// then each other rank's own number of bytes on rank 0, four times eagerly (each slot twice) and
// four times from one captured graph.
int run_shares(const std::vector<int>& devices, std::int64_t rows) {
    const std::int64_t values = rows * kHidden;
    const std::size_t ranks   = devices.size();
    const auto part_bytes     = [&](std::size_t r) { return std::size_t(values) * 2 - 64 * r; };
    ninfer::DeviceContext context(std::span<const int>(devices.data(), devices.size()));
    ninfer::TensorParallelExchangeOptions options;
    options.slot_bytes = std::size_t(values) * sizeof(float);
    RankTeam team(context, options, std::size_t(values) * 2);
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> range(-3.0F, 3.0F);
    std::vector<std::vector<float>> in(ranks, std::vector<float>(std::size_t(values)));
    for (auto& rank : in) {
        for (float& value : rank) { value = range(rng); }
    }
    std::vector<std::vector<std::uint16_t>> sums(
        ranks, std::vector<std::uint16_t>(std::size_t(values)));
    std::vector<std::vector<std::uint8_t>> gathered(ranks);
    ninfer::DecodeGraphDefinition definition;
    ninfer::DecodeGraphExecutable graph;
    std::size_t wrong = 0;
    for (int pass = 0; pass < 8; ++pass) {
        const bool captured = pass >= 4;
        for (auto& rank : sums) { std::fill(rank.begin(), rank.end(), std::uint16_t(0)); }
        team.run([&](std::size_t r) {
            const cudaStream_t stream = context.rank(r).stream;
            static thread_local ninfer::DeviceBuffer source, sum, arrived;
            if (pass == 0) {
                source  = ninfer::DeviceBuffer(std::size_t(values) * sizeof(float));
                sum     = ninfer::DeviceBuffer(std::size_t(values) * 2);
                arrived = ninfer::DeviceBuffer(ranks * std::size_t(values) * 2);
                source.copy_from_host(in[r].data(), source.bytes);
            }
            arrived.fill(0);
            sum.fill(0);
            std::vector<void*> into(ranks);
            for (std::size_t i = 0; i < ranks; ++i) {
                into[i] = static_cast<std::uint8_t*>(arrived.p) + i * std::size_t(values) * 2;
            }
            const auto body = [&] {
                check(cudaMemcpyAsync(team.partial(r), source.p, source.bytes,
                                      cudaMemcpyDeviceToDevice, stream));
                team.exchange(r, static_cast<__nv_bfloat16*>(sum.p), values, ranks);
                team.gather(r, sum.p, part_bytes(r), into);
            };
            if (!captured) {
                body();
            } else {
                if (pass == 4) {
                    const auto ranked = [&] {
                        team.fork(r);
                        body();
                        team.join(r);
                    };
                    if (r == 0) {
                        definition.capture(stream, ranked);
                        graph.instantiate(definition);
                    } else {
                        ranked();
                    }
                    team.meet(r);
                }
                team.join(r);
                if (r == 0) { graph.launch(stream); }
                team.fork(r);
            }
            check(cudaMemcpyAsync(sums[r].data(), sum.p, sum.bytes, cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            if (r == 0) {
                for (std::size_t i = 1; i < ranks; ++i) {
                    gathered[i].assign(std::size_t(values) * 2, 0);
                    check(cudaMemcpyAsync(gathered[i].data(), into[i], gathered[i].size(),
                                          cudaMemcpyDeviceToHost, stream));
                }
                check(cudaStreamSynchronize(stream));
            }
            if (pass == 7) { source = {}, sum = {}, arrived = {}; }
        });
        for (std::size_t i = 0; i < std::size_t(values); ++i) {
            float exact = in[0][i];
            for (std::size_t r = 1; r < ranks; ++r) { exact += in[r][i]; }
            const __nv_bfloat16 want = __float2bfloat16(exact);
            std::uint16_t bits       = 0;
            std::memcpy(&bits, &want, 2);
            for (std::size_t r = 0; r < ranks; ++r) { wrong += sums[r][i] != bits; }
        }
        for (std::size_t r = 1; r < ranks; ++r) {
            wrong += std::memcmp(gathered[r].data(), sums[r].data(), part_bytes(r)) != 0;
            // Nothing past what the rank brought.
            wrong += std::any_of(gathered[r].begin() + std::ptrdiff_t(part_bytes(r)),
                                 gathered[r].end(), [](std::uint8_t b) { return b != 0; });
        }
    }
    if (wrong != 0) {
        std::cerr << "rank team on device " << devices.back() << ", " << rows
                  << " rows: " << wrong << " wrong BF16 sums or gathered parts\n";
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        std::vector<std::vector<int>> teams{{0, 0}};
        if (devices > 1) { teams.push_back({0, 1}); }
        int failures = 0;
        for (const auto& team : teams) {
            for (const auto partials :
                 {TensorParallelPartials::Fp32, TensorParallelPartials::Bf16}) {
                failures += run_case(team, 65, partials, 0);
                failures += run_case(team, 2048, partials, 0);
                failures += run_case(team, 2048, partials, 512);
                failures += run_case(team, 1500, partials, 384); // a short last run
            }
            failures += run_case(team, 2048, TensorParallelPartials::Int8, 512);
            failures += run_case(team, 1500, TensorParallelPartials::Int8, 384);
            for (const std::int64_t rows : {1, 8, 32, 128}) { failures += run_shares(team, rows); }
        }
        if (failures == 0) { std::cout << "Muse Glimmer rank team: ok\n"; }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
