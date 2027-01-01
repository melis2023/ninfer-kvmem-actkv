#include "calibration/device_calibration.h"

#include "calibration/route_catalog.h"

#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/device_launch.h"
#include "core/device_wait.h"
#include "core/dtype.h"
#include "core/paged_kv_view.h"
#include "core/paged_kv_storage.h"
#include "core/pdl_arch.cuh"
#include "core/qtype.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/moe_route.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/attn_input_proj/q4_q5/q4_q5_attn_input_plan.h"
#include "ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.h"
#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_plan.h"
#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.h"
#include "ops/linear/common/route_table.h"
#include "ops/linear/gguf/projection_shapes.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/grouped_q5.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_general_routes.h"
#include "ops/linear/q4/fractional.h"
#include "ops/linear/t2/t2_a8.h"
#include "ops/linear_add/nvfp4/nvfp4_linear_add_plan.h"
#include "ops/linear_add/q4/q4_linear_add_dispatch.h"
#include "ops/linear_add/q5/q5_linear_add_plan.h"
#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_plan.h"
#include "ops/linear_swiglu/q4/q4_linear_swiglu_plan.h"
#include "ops/linear_swiglu/q4cublas/cublas_prefill_gate.h"
#include "ops/moe_experts/dense_rows.h"
#include "ops/softmax_attention/dense/causal_cache/prompt_policy.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::calibration {
namespace {

__global__ void fill_u16_kernel(std::uint16_t* values, std::uint64_t count, std::uint16_t bits) {
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        values[index] = bits;
    }
}

__global__ void fill_f32_kernel(float* values, std::uint64_t count, float value) {
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        values[index] = value;
    }
}

__global__ void fill_bf16_ramp_kernel(std::uint16_t* values, std::uint64_t count) {
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        // bf16 values in [-0.5, 0.5): exact magnitudes are irrelevant to timing.
        const float value = 0.5f - static_cast<float>(index % 251) / 250.0f;
        values[index]     = static_cast<std::uint16_t>(__float_as_uint(value) >> 16);
    }
}

__global__ void fill_random_kernel(std::uint32_t* words, std::uint64_t count, std::uint32_t seed) {
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        std::uint32_t x = static_cast<std::uint32_t>(index) * 0x9E3779B9u ^ seed;
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        words[index] = x;
    }
}

int fill_grid(std::uint64_t count) {
    return static_cast<int>(std::min<std::uint64_t>(65535, std::max<std::uint64_t>(1, (count + 255) / 256)));
}

void fill_random(void* data, std::size_t bytes, std::uint32_t seed) {
    const std::uint64_t words = bytes / 4;
    fill_random_kernel<<<fill_grid(words), 256>>>(static_cast<std::uint32_t*>(data), words, seed);
    CUDA_CHECK(cudaGetLastError());
}

DeviceBuffer bf16_buffer(std::size_t elements) {
    DeviceBuffer buffer(std::max<std::size_t>(elements * 2, 256));
    fill_bf16_ramp_kernel<<<fill_grid(elements), 256>>>(static_cast<std::uint16_t*>(buffer.p),
                                                        elements);
    CUDA_CHECK(cudaGetLastError());
    return buffer;
}

// A row-split weight with the layout the artifacts use: code plane, optional high plane, FP16
// scales. Codes are a fixed byte pattern that every format decodes to valid values.
struct SyntheticWeight {
    DeviceBuffer storage;
    Weight weight{};
};

SyntheticWeight row_split_weight(QType qtype, std::int32_t n, std::int32_t k) {
    std::int32_t group      = 64;
    std::int32_t high_bytes = 0;
    switch (qtype) {
    case QType::Q4_G64_FP16:
        break;
    case QType::Q5_G64_FP16:
        high_bytes = 8;
        break;
    case QType::Q6_G64_FP16:
        high_bytes = 16;
        break;
    case QType::Q8_G32_FP16:
        group = 32;
        break;
    case QType::T2_G128_FP16:
        group = 128;
        break;
    default:
        throw std::invalid_argument("calibration: unsupported synthetic weight format");
    }
    const auto align    = [](std::uint64_t value) { return (value + 255) / 256 * 256; };
    const std::uint64_t groups =
        static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k / group);
    const std::uint64_t low_bytes    = groups * 32;
    const std::uint64_t high_total   = groups * static_cast<std::uint64_t>(high_bytes);
    const std::uint64_t high_offset  = align(low_bytes);
    const std::uint64_t scale_offset = high_offset + align(high_total);
    const std::uint64_t total        = scale_offset + groups * 2;

    SyntheticWeight result{DeviceBuffer(static_cast<std::size_t>(total)), {}};
    auto* base = static_cast<std::uint8_t*>(result.storage.p);
    fill_random(base, low_bytes, 0x5eedu + static_cast<std::uint32_t>(n));
    if (high_total != 0) { fill_random(base + high_offset, high_total, 0xbeefu + static_cast<std::uint32_t>(k)); }
    fill_u16_kernel<<<fill_grid(groups), 256>>>(
        reinterpret_cast<std::uint16_t*>(base + scale_offset), groups, 0x3c00);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(ninfer::wait_for_device());

    Weight& w           = result.weight;
    w.payload           = base;
    w.payload_bytes     = total;
    w.high_plane_bytes  = high_total;
    w.qtype             = qtype;
    w.group_size        = static_cast<std::uint32_t>(group);
    w.shape[0]          = n;
    w.shape[1]          = k;
    w.padded_shape[0]   = n;
    w.padded_shape[1]   = k;
    w.ndim              = 2;
    w.qdata             = base;
    w.qhigh             = high_total == 0 ? nullptr : base + high_offset;
    w.scales            = base + scale_offset;
    w.n                 = n;
    w.k                 = k;
    w.group             = group;
    w.layout            = QuantLayout::RowSplit;
    w.scale_dtype       = DType::FP16;
    return result;
}

// Muse Glimmer's packed INT4 weight for the tensor cores: blocks of 256 codes, an FP16 scale and an
// FP16 offset.
SyntheticWeight fractional_q4_weight(std::int32_t n, std::int32_t k) {
    constexpr std::size_t kBlock = 132;
    std::vector<std::uint8_t> bytes(std::size_t(n) * (std::size_t(k) / 256) * kBlock);
    std::mt19937 random(0xf4u);
    for (std::size_t at = 0; at < bytes.size(); at += kBlock) {
        for (std::size_t word = 0; word < 128; word += 4) {
            const std::uint32_t codes = random();
            std::memcpy(bytes.data() + at + word, &codes, 4);
        }
        const std::uint16_t params[2] = {0x1400, 0xc780}; // 2^-10 and -7.5
        std::memcpy(bytes.data() + at + 128, params, 4);
    }
    SyntheticWeight result{DeviceBuffer(bytes.size()), {}};
    CUDA_CHECK(ninfer::copy_and_wait(result.storage.p, bytes.data(), bytes.size(),
                                     cudaMemcpyHostToDevice));
    Weight& w       = result.weight;
    w.payload       = result.storage.p;
    w.payload_bytes = bytes.size();
    w.qtype         = QType::FRACTIONAL_Q4_G256_MMA;
    w.shape[0]      = n;
    w.shape[1]      = k;
    w.ndim          = 2;
    w.qdata         = result.storage.p;
    w.n             = n;
    w.k             = k;
    w.group         = 256;
    w.layout        = QuantLayout::RowBlocks;
    return result;
}

// An NVFP4 weight in the layout the artifacts use: an E2M1 code plane, one E4M3 block scale per
// 16 elements of a 128x4 tile, and one weight divisor past the scale plane. The field list is
// exactly what ops::detail::validate_nvfp4_weight requires, including N%128, K%64, the 16-byte
// plane alignment and the divisor row count.
SyntheticWeight block_scale_nvfp4_weight(std::int32_t n, std::int32_t k) {
    const auto align = [](std::uint64_t value) { return (value + 255) / 256 * 256; };
    const std::uint64_t elements = static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k);
    const std::uint64_t code_plane_bytes   = elements / 2;
    const std::uint64_t scale_plane_offset = align(code_plane_bytes);
    const std::uint64_t scale_plane_bytes  = elements / 16;
    const std::uint64_t divisor_offset     = scale_plane_offset + scale_plane_bytes;
    const std::uint64_t total              = divisor_offset + sizeof(float);

    SyntheticWeight result{DeviceBuffer(static_cast<std::size_t>(total)), {}};
    auto* base = static_cast<std::uint8_t*>(result.storage.p);
    fill_random(base, code_plane_bytes, 0x4e56u + static_cast<std::uint32_t>(n));
    // E4M3 1.0 is 0x38: a finite scale of one keeps the chains' products comparable, where a
    // non-finite scale would make the output check reject every candidate.
    CUDA_CHECK(cudaMemsetAsync(base + scale_plane_offset, 0x38, scale_plane_bytes, nullptr));
    fill_f32_kernel<<<fill_grid(1), 256>>>(reinterpret_cast<float*>(base + divisor_offset), 1, 1.0f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(ninfer::wait_for_device());

    Weight& w              = result.weight;
    w.payload              = base;
    w.payload_bytes        = total;
    w.high_plane_bytes     = 0;
    w.qtype                = QType::NVFP4;
    w.group_size           = 16;
    w.shape[0]             = n;
    w.shape[1]             = k;
    w.padded_shape[0]      = n;
    w.padded_shape[1]      = k;
    w.ndim                 = 2;
    w.qdata                = base;
    w.qhigh                = nullptr;
    w.scales               = base + scale_plane_offset;
    w.n                    = n;
    w.k                    = k;
    w.group                = 16;
    w.layout               = QuantLayout::BlockScaleK16M128x4;
    w.scale_dtype          = DType::FP8_E4M3FN;
    w.weight_scale_divisor = 1.0F;
    w.input_scale_divisor  = 1.0F;
    w.weight_divisors      = base + divisor_offset;
    w.weight_divisor_rows  = n;
    return result;
}

class Timer {
public:
    explicit Timer(const CalibrationOptions& options)
        : options_(options), flush_(flush_bytes()) {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    ~Timer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    Timer(const Timer&)            = delete;
    Timer& operator=(const Timer&) = delete;

    // Median microseconds of `launch` with L2 flushed before each sample, or infinity when the
    // launch throws (a candidate outside its domain or an unsupported shape).
    double median_us(const std::function<void(cudaStream_t)>& launch) {
        try {
            for (int index = 0; index < options_.warmup; ++index) {
                flush();
                launch(nullptr);
            }
            CUDA_CHECK(ninfer::wait_for_device());
            std::vector<float> samples;
            samples.reserve(static_cast<std::size_t>(options_.repeat));
            for (int index = 0; index < options_.repeat; ++index) {
                flush();
                CUDA_CHECK(cudaEventRecord(start_, nullptr));
                launch(nullptr);
                CUDA_CHECK(cudaEventRecord(stop_, nullptr));
                CUDA_CHECK(ninfer::wait_for_event(stop_));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
                samples.push_back(ms);
            }
            std::sort(samples.begin(), samples.end());
            return 1000.0 * samples[samples.size() / 2];
        } catch (const std::exception&) {
            cudaGetLastError();
            ninfer::wait_for_device();
            return std::numeric_limits<double>::infinity();
        }
    }

private:
    static std::size_t flush_bytes() {
        int device = 0;
        int l2     = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));
        return std::max<std::size_t>(64ULL << 20, static_cast<std::size_t>(l2) * 4);
    }
    void flush() { CUDA_CHECK(cudaMemsetAsync(flush_.p, 0xa5, flush_.bytes, nullptr)); }

    const CalibrationOptions& options_;
    DeviceBuffer flush_;
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_  = nullptr;
};

// One route key's measurement; its candidate schedules come from the route catalog.
struct Family {
    std::string key;
    std::vector<std::int32_t> widths;
    std::function<void(std::int32_t, cudaStream_t)> run;
    // Compare the BF16 (or exact FP32) output between the compiled route and each
    // candidate. A schedule that computes something else must never win on speed.
    std::function<std::pair<const void*, std::size_t>(std::int32_t)> output;
    // Restores any state a run accumulates into (a residual) before a checked run.
    std::function<void()> reset;
    bool exact_f32 = false;
    bool exact_bf16 = false;
};

std::vector<float> checked_output(const Family& family, std::int32_t width) {
    const auto output = family.output(width);
    if (family.exact_f32) {
        std::vector<float> values(output.second);
        CUDA_CHECK(ninfer::copy_and_wait(values.data(), output.first, values.size() * sizeof(float),
                                         cudaMemcpyDeviceToHost));
        return values;
    }
    std::vector<std::uint16_t> raw(output.second);
    CUDA_CHECK(
        ninfer::copy_and_wait(raw.data(), output.first, raw.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> values(raw.size());
    for (std::size_t index = 0; index < raw.size(); ++index) {
        const std::uint32_t bits = static_cast<std::uint32_t>(raw[index]) << 16;
        float value              = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        values[index] = value;
    }
    return values;
}

// Largest element difference over the reference's largest magnitude; infinity for non-finite.
double relative_difference(const std::vector<float>& reference, const std::vector<float>& other) {
    double scale = 1e-6;
    double worst = 0.0;
    for (std::size_t index = 0; index < reference.size(); ++index) {
        if (!std::isfinite(other[index])) { return std::numeric_limits<double>::infinity(); }
        scale = std::max(scale, static_cast<double>(std::fabs(reference[index])));
        worst = std::max(worst, static_cast<double>(std::fabs(reference[index] - other[index])));
    }
    return worst / scale;
}

void report(const CalibrationOptions& options, const std::string& line) {
    if (options.log) { options.log(line); }
}

// Times the compiled choice and every catalog candidate at each width and turns the winners into
// bands. An empty schedule is the compiled route; a candidate replaces it only when faster by
// `margin`. A key whose every width keeps the compiled route is still returned (one compiled band):
// the stored entry then records that this device measured the compiled route best, which overrides
// a built-in profile's choice for the key. Empty only when `only` excludes the key.
std::vector<ops::DeviceRouteBand> sweep(const Family& family, Timer& timer,
                                        const CalibrationOptions& options) {
    std::vector<ops::DeviceRouteBand> bands;
    if (!options.only.empty() && family.key.rfind(options.only, 0) != 0) { return bands; }
    for (const std::int32_t width : family.widths) {
        const double compiled = timer.median_us([&](cudaStream_t stream) { family.run(width, stream); });
        std::vector<float> reference;
        if (family.output) {
            if (family.reset) { family.reset(); }
            family.run(width, nullptr);
            CUDA_CHECK(ninfer::wait_for_device());
            reference = checked_output(family, width);
        }
        double best_us = compiled;
        std::string best;
        for (const std::string& candidate :
             calibration_candidates(family.key, ops::current_device_tier())) {
            const ops::DeviceRouteForce force(family.key, candidate);
            if (family.output) {
                try {
                    if (family.reset) { family.reset(); }
                    family.run(width, nullptr);
                    CUDA_CHECK(ninfer::wait_for_device());
                } catch (const std::exception&) {
                    cudaGetLastError();
                    continue;
                }
                const auto result = checked_output(family, width);
                if ((family.exact_f32 || family.exact_bf16) &&
                    std::memcmp(reference.data(), result.data(), reference.size() * sizeof(float)) != 0) {
                    report(options, family.key + " " + candidate + " rejected on " +
                                        (family.exact_f32 ? "FP32" : "BF16") + " mismatch");
                    continue;
                }
                const double difference = relative_difference(reference, result);
                if (!(difference <= 0.05)) {
                    char line[256];
                    std::snprintf(line, sizeof(line), "%s w=%d %s rejected: output differs by %.3g",
                                  family.key.c_str(), width, candidate.c_str(), difference);
                    report(options, line);
                    continue;
                }
            }
            const double us = timer.median_us([&](cudaStream_t stream) { family.run(width, stream); });
            if (options.detail) {
                char line[256];
                std::snprintf(line, sizeof(line), "%s w=%d %s %.1f us (compiled %.1f us)",
                              family.key.c_str(), width, candidate.c_str(), us, compiled);
                report(options, line);
            }
            if (std::isfinite(us) && us < compiled * (1.0 - options.margin) && us < best_us) {
                best_us = us;
                best    = candidate;
            }
        }
        // A win must survive a second, interleaved measurement of both routes.
        if (!best.empty()) {
            double again_compiled = 0.0;
            double again_best     = 0.0;
            for (int round = 0; round < 2; ++round) {
                again_compiled += timer.median_us([&](cudaStream_t stream) { family.run(width, stream); });
                const ops::DeviceRouteForce force(family.key, best);
                again_best += timer.median_us([&](cudaStream_t stream) { family.run(width, stream); });
            }
            if (!(again_best < again_compiled * (1.0 - options.margin / 2))) { best.clear(); }
        }
        char line[256];
        std::snprintf(line, sizeof(line), "%s w=%d compiled %.1f us -> %s %.1f us", family.key.c_str(),
                      width, compiled, best.empty() ? "compiled" : best.c_str(),
                      best.empty() ? compiled : best_us);
        report(options, line);
        if (!bands.empty() && bands.back().schedule == best) {
            bands.back().last = width;
        } else {
            bands.push_back({width, best});
        }
    }
    return bands;
}

// The bands where both sweeps chose `schedule`, compiled elsewhere.
std::vector<ops::DeviceRouteBand> common_bands(
    const std::vector<std::int32_t>& widths, const std::vector<ops::DeviceRouteBand>& first,
    const std::vector<ops::DeviceRouteBand>& second, std::string_view chosen = "cooperative") {
    const auto schedule_at = [](const std::vector<ops::DeviceRouteBand>& bands,
                                std::int32_t width) -> std::string_view {
        for (const auto& band : bands) {
            if (width <= band.last) { return band.schedule; }
        }
        return {};
    };
    std::vector<ops::DeviceRouteBand> result;
    for (const std::int32_t width : widths) {
        const std::string schedule =
            schedule_at(first, width) == chosen && schedule_at(second, width) == chosen
                ? std::string(chosen)
                : "";
        if (!result.empty() && result.back().schedule == schedule) {
            result.back().last = width;
        } else {
            result.push_back({width, schedule});
        }
    }
    return result;
}

std::vector<std::int32_t> decode_widths() {
    return {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32};
}

SyntheticWeight gguf_vector_weight(QType qtype, std::int32_t n, std::int32_t k,
                                   std::uint32_t seed = 0) {
    const GgufBlockShape block = gguf_block_shape(qtype);
    const bool known = qtype == QType::GGUF_Q4_K || qtype == QType::GGUF_Q6_K ||
                       qtype == QType::GGUF_Q5_K || qtype == QType::GGUF_Q4_0 ||
                       qtype == QType::GGUF_Q5_0 || qtype == QType::GGUF_Q8_0 ||
                       qtype == QType::GGUF_IQ4_NL || qtype == QType::GGUF_IQ4_XS ||
                       qtype == QType::GGUF_Q2_0 || qtype == QType::GGUF_IQ1_M ||
                       qtype == QType::GGUF_NVFP4 || qtype == QType::GGUF_Q2_K ||
                       qtype == QType::GGUF_Q3_K || qtype == QType::GGUF_IQ2_XXS ||
                       qtype == QType::GGUF_IQ2_XS || qtype == QType::GGUF_IQ2_S ||
                       qtype == QType::GGUF_IQ3_XXS || qtype == QType::GGUF_IQ3_S ||
                       qtype == QType::GGUF_IQ1_S || qtype == QType::GGUF_MXFP4 ||
                       qtype == QType::GGUF_PTQ1_0 || qtype == QType::GGUF_Q1_0 ||
                       qtype == QType::GGUF_Q4_1 || qtype == QType::GGUF_Q5_1;
    if (!known || block.elements == 0 || k % block.elements != 0) {
        throw std::invalid_argument("calibration: unsupported GGUF vector weight format");
    }
    const std::uint64_t blocks = static_cast<std::uint64_t>(n) * (k / block.elements);
    const std::uint64_t bytes  = blocks * block.bytes;
    std::vector<std::uint8_t> host(static_cast<std::size_t>(bytes));
    std::uint64_t state = 0x9e3779b97f4a7c15ULL ^ seed;
    for (auto& value : host) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        value = static_cast<std::uint8_t>(state >> 56);
    }
    for (std::uint64_t index = 0; index < blocks; ++index) {
        const std::size_t base = static_cast<std::size_t>(index) * block.bytes;
        const std::uint16_t d = 0x3c00;
        if (qtype == QType::GGUF_IQ1_M) {
            // IQ1_M spreads its FP16 scale over the top nibbles of its four scale words (bytes 48
            // to 55): nibble i of d tops word i.
            for (int i = 0; i < 4; ++i) {
                std::uint8_t& high = host[base + 48 + 2 * i + 1];
                high = static_cast<std::uint8_t>((high & 0x0f) | (((d >> (4 * i)) & 0xf) << 4));
            }
            continue;
        }
        if (qtype == QType::GGUF_NVFP4) {
            // Four UE4M3 scales of 1.0, one per 16 values.
            std::memset(host.data() + base, 0x38, 4);
            continue;
        }
        if (qtype == QType::GGUF_MXFP4) {
            host[base] = 0x7f; // an E8M0 scale of 2^0
            continue;
        }
        // The FP16 d: after Q6_K's quants and scales, Q2_K's scales and quants, Q3_K's high bits,
        // quants and scales, PTQ1_0's trits; first elsewhere.
        const std::size_t at = qtype == QType::GGUF_Q6_K     ? 208
                               : qtype == QType::GGUF_Q2_K   ? 80
                               : qtype == QType::GGUF_Q3_K   ? 108
                               : qtype == QType::GGUF_PTQ1_0 ? 26
                                                             : 0;
        std::memcpy(host.data() + base + at, &d, sizeof(d));
        if (qtype == QType::GGUF_Q2_K) {
            const std::uint16_t dmin = 0x3800;
            std::memcpy(host.data() + base + 82, &dmin, sizeof(dmin));
        }
        if (qtype == QType::GGUF_Q4_K || qtype == QType::GGUF_Q5_K || qtype == QType::GGUF_Q4_1 ||
            qtype == QType::GGUF_Q5_1) {
            const std::uint16_t dmin = 0x3800;
            std::memcpy(host.data() + base + 2, &dmin, sizeof(dmin));
        }
    }
    SyntheticWeight result{DeviceBuffer(static_cast<std::size_t>(bytes)), {}};
    result.storage.copy_from_host(host.data(), host.size());
    Weight& weight         = result.weight;
    weight.payload         = result.storage.p;
    weight.payload_bytes   = bytes;
    weight.qtype           = qtype;
    weight.group_size      = static_cast<std::uint32_t>(block.elements);
    weight.shape[0]        = n;
    weight.shape[1]        = k;
    weight.padded_shape[0] = n;
    weight.padded_shape[1] = k;
    weight.ndim            = 2;
    weight.qdata           = result.storage.p;
    weight.n                = n;
    weight.k                = k;
    weight.group            = block.elements;
    weight.layout           = QuantLayout::GgufBlocks;
    weight.scale_dtype      = DType::FP16;
    return result;
}

// Calibrate the single GGUF products separately from the grouped and fused launch paths.
void calibrate_gguf_projection(ops::DeviceRouteProfile& profile, Timer& timer,
                               const CalibrationOptions& options, QType type, int rows, int k) {
    const std::string key = std::string("gguf_projection/") +
                            (type == QType::GGUF_Q5_K ? "q5_k/" : "q8_0/") + std::to_string(rows) +
                            "x" + std::to_string(k);
    if (!key.starts_with(options.only)) { return; }
    constexpr int width          = 8;
    SyntheticWeight weight       = gguf_vector_weight(type, rows, k);
    auto input                   = bf16_buffer(width * k);
    auto out                     = bf16_buffer(width * rows);
    const auto block             = gguf_block_shape(type);
    const std::int64_t row_bytes = std::int64_t(k / block.elements) * block.bytes;
    const auto format =
        type == QType::GGUF_Q5_K ? ops::gguf::GgmlType::Q5_K : ops::gguf::GgmlType::Q8_0;
    std::vector<DeviceBuffer> activations;
    for (int cols = 1; cols <= width; ++cols) {
        activations.emplace_back(ops::gguf::vector_activation_bytes(k, cols));
        ops::gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(input.p), k, cols,
                                              nullptr, activations.back().p, nullptr);
    }
    const Family family{
        key,
        {3, 4, 5, 6, 7, 8},
        [&](int cols, cudaStream_t stream) {
            ops::gguf::vector_product(
                format, weight.weight.qdata, row_bytes, rows, k, activations[cols - 1].p, cols,
                {.bf16 = static_cast<__nv_bfloat16*>(out.p), .column_stride = rows}, stream);
        },
        [&](int cols) {
            return std::pair<const void*, std::size_t>{out.p, std::size_t(rows) * cols};
        },
        {}};
    auto bands = sweep(family, timer, options);
    if (!bands.empty()) { profile.routes[key] = std::move(bands); }
}

// A format route has to work across shapes. Time the sum, but veto a schedule that
// loses more than 3% on any individual projection in the interleaved recheck.
void calibrate_q8_vector(ops::DeviceRouteProfile& profile, Timer& timer,
                         const CalibrationOptions& options) {
    namespace g           = ops::gguf;
    const std::string key = "gguf_vector/q8_0";
    if (!key.starts_with(options.only)) { return; }

    struct Probe {
        int rows, k;
        DeviceBuffer activation;
    };

    // Q8_0 blocks are independent of row length. Reuse the largest projection's
    // packed blocks for every shape, keeping only the activations separate.
    constexpr int kVocab = 129280;
    const auto weight    = gguf_vector_weight(QType::GGUF_Q8_0, kVocab, 4096);
    std::vector<Probe> probes;
    constexpr std::pair<int, int> shapes[] = {{1792, 5120},  {4608, 5120},  {5120, 8192},
                                              {14336, 5120}, {12288, 2048}, {kVocab, 4096}};
    for (const auto& [rows, k] : shapes) {
        probes.push_back({rows, k, DeviceBuffer(g::vector_activation_bytes(k, 8))});
    }
    auto input = bf16_buffer(8192 * 8);
    DeviceBuffer output(kVocab * 8 * sizeof(float));
    auto& bands = profile.routes[key];
    for (int t = 1; t <= 8; ++t) {
        for (auto& p : probes) {
            g::quantize_vector_activation(static_cast<const __nv_bfloat16*>(input.p), p.k, t,
                                          nullptr, p.activation.p, nullptr);
        }
        const auto run = [&](const Probe& p, cudaStream_t stream) {
            g::vector_product(
                g::GgmlType::Q8_0, weight.weight.qdata, p.k / 32 * 34, p.rows, p.k, p.activation.p,
                t, {.f32 = static_cast<float*>(output.p), .column_stride = p.rows}, stream);
        };
        const auto measure = [&](const std::string& name, const auto& launch) {
            const ops::DeviceRouteForce force(key, name);
            return timer.median_us(launch);
        };
        const auto all = [&](cudaStream_t stream) {
            for (const auto& p : probes) { run(p, stream); }
        };
        const double base = measure("", all);
        std::string best;
        double fastest = base;
        for (const auto& candidate : calibration_candidates(key, ops::current_device_tier())) {
            const double us = measure(candidate, all);
            if (options.detail) {
                char line[160];
                std::snprintf(line, sizeof(line), "%s w=%d %s %.2f us (compiled %.2f us)",
                              key.c_str(), t, candidate.c_str(), us, base);
                report(options, line);
            }
            if (!std::isfinite(base) || !(us < base * (1.0 - options.margin) && us < fastest)) {
                continue;
            }
            double compiled = 0, trial = 0;
            bool valid = true;
            for (const auto& p : probes) {
                const auto single = [&](cudaStream_t stream) { run(p, stream); };
                const auto result = [&](const std::string& name) {
                    const ops::DeviceRouteForce force(key, name);
                    single(nullptr);
                    std::vector<float> values(t * p.rows);
                    CUDA_CHECK(ninfer::copy_and_wait(values.data(), output.p,
                                                     values.size() * sizeof(float),
                                                     cudaMemcpyDeviceToHost));
                    return values;
                };
                const auto reference = result("");
                const auto actual    = result(candidate);
                if (std::memcmp(reference.data(), actual.data(),
                                reference.size() * sizeof(float)) != 0) {
                    report(options, key + " " + candidate + " rejected on FP32 mismatch");
                    valid = false;
                    break;
                }
                const double a0 = measure("", single);
                const double b0 = measure(candidate, single);
                const double b1 = measure(candidate, single);
                const double a1 = measure("", single);
                if (!std::isfinite(a0 + a1 + b0 + b1) || b0 + b1 > (a0 + a1) * 1.03) {
                    valid = false;
                    break;
                }
                compiled += a0 + a1;
                trial += b0 + b1;
            }
            if (valid && trial < compiled * (1.0 - options.margin / 2)) {
                best    = candidate;
                fastest = us;
            }
        }
        char line[160];
        std::snprintf(line, sizeof(line), "%s w=%d compiled %.2f us -> %s %.2f us", key.c_str(), t,
                      base, best.empty() ? "compiled" : best.c_str(), fastest);
        report(options, line);
        if (!bands.empty() && bands.back().schedule == best) {
            bands.back().last = t;
        } else {
            bands.push_back({t, best});
        }
    }
}

void calibrate_q8_vector_fused(ops::DeviceRouteProfile& profile, Timer& timer,
                               const CalibrationOptions& options) {
    namespace g           = ops::gguf;
    const std::string key = "gguf_vector_fused/q8_0";
    if (!key.starts_with(options.only)) { return; }

    struct Probe {
        int rows, k;
        DeviceBuffer activation;
    };

    constexpr int kMaxRows = 17408;
    const auto weight      = gguf_vector_weight(QType::GGUF_Q8_0, kMaxRows * 2, 5120);
    std::vector<Probe> probes;
    constexpr std::pair<int, int> shapes[] = {
        {6144, 2048}, {11008, 4096}, {14336, 5120}, {kMaxRows, 5120}};
    for (const auto& [rows, k] : shapes) {
        probes.push_back({rows, k, DeviceBuffer(g::vector_activation_bytes(k, 8))});
    }
    auto input = bf16_buffer(5120 * 8);
    DeviceBuffer output(static_cast<std::size_t>(kMaxRows) * 8 * sizeof(std::uint16_t));
    auto& bands = profile.routes[key];
    for (int t = 1; t <= 8; ++t) {
        for (auto& p : probes) {
            g::quantize_vector_activation(static_cast<const __nv_bfloat16*>(input.p), p.k, t,
                                          nullptr, p.activation.p, nullptr);
        }
        const auto run = [&](const Probe& p, cudaStream_t stream) {
            g::vector_swiglu(g::GgmlType::Q8_0, weight.weight.qdata, p.k / 32 * 34, p.rows, p.k,
                             p.activation.p, t, static_cast<__nv_bfloat16*>(output.p), p.rows,
                             stream);
        };
        const auto measure = [&](const std::string& name, const auto& launch) {
            const ops::DeviceRouteForce force(key, name);
            return timer.median_us(launch);
        };
        const auto all = [&](cudaStream_t stream) {
            for (const auto& p : probes) { run(p, stream); }
        };
        const double base = measure("", all);
        std::string best;
        double fastest = base;
        for (const auto& candidate : calibration_candidates(key, ops::current_device_tier())) {
            const double us = measure(candidate, all);
            if (options.detail) {
                char line[160];
                std::snprintf(line, sizeof(line), "%s w=%d %s %.2f us (compiled %.2f us)",
                              key.c_str(), t, candidate.c_str(), us, base);
                report(options, line);
            }
            if (!std::isfinite(base) || !(us < base * (1.0 - options.margin) && us < fastest)) {
                continue;
            }
            double compiled = 0, trial = 0;
            bool valid = true;
            for (const auto& p : probes) {
                const auto single = [&](cudaStream_t stream) { run(p, stream); };
                const auto result = [&](const std::string& name) {
                    const ops::DeviceRouteForce force(key, name);
                    single(nullptr);
                    std::vector<std::uint16_t> values(static_cast<std::size_t>(t) * p.rows);
                    CUDA_CHECK(ninfer::copy_and_wait(values.data(), output.p,
                                                     values.size() * sizeof(std::uint16_t),
                                                     cudaMemcpyDeviceToHost));
                    return values;
                };
                const auto reference = result("");
                const auto actual    = result(candidate);
                if (std::memcmp(reference.data(), actual.data(),
                                reference.size() * sizeof(std::uint16_t)) != 0) {
                    report(options, key + " " + candidate + " rejected on BF16 mismatch");
                    valid = false;
                    break;
                }
                const double a0 = measure("", single);
                const double b0 = measure(candidate, single);
                const double b1 = measure(candidate, single);
                const double a1 = measure("", single);
                if (!std::isfinite(a0 + a1 + b0 + b1) || b0 + b1 > (a0 + a1) * 1.03) {
                    valid = false;
                    break;
                }
                compiled += a0 + a1;
                trial += b0 + b1;
            }
            if (valid && trial < compiled * (1.0 - options.margin / 2)) {
                best    = candidate;
                fastest = us;
            }
        }
        char line[160];
        std::snprintf(line, sizeof(line), "%s w=%d compiled %.2f us -> %s %.2f us", key.c_str(), t,
                      base, best.empty() ? "compiled" : best.c_str(), fastest);
        report(options, line);
        if (!bands.empty() && bands.back().schedule == best) {
            bands.back().last = t;
        } else {
            bands.push_back({t, best});
        }
    }
}

void calibrate_gguf_vector(ops::DeviceRouteProfile& profile, Timer& timer,
                           const CalibrationOptions& options) {
    using ops::gguf::GgmlType;
    for (const auto& format : {std::pair{QType::GGUF_Q4_K, std::string("q4_k")},
                               std::pair{QType::GGUF_Q5_K, std::string("q5_k")},
                               std::pair{QType::GGUF_Q6_K, std::string("q6_k")},
                               std::pair{QType::GGUF_PTQ1_0, std::string("ptq1_0")}}) {
        const std::string key = "gguf_vector/" + format.second;
        if (!key.starts_with(options.only)) { continue; }
        const bool ptq = format.first == QType::GGUF_PTQ1_0;
        const bool q5  = format.first == QType::GGUF_Q5_K;
        if (ptq && (ops::current_device_pre_turing() || ops::turing_shapes_here())) { continue; }
        const auto type = ptq                                ? GgmlType::PTQ1_0
                          : format.first == QType::GGUF_Q4_K ? GgmlType::Q4_K
                          : q5                               ? GgmlType::Q5_K
                                                             : GgmlType::Q6_K;
        const int max_tokens = ptq ? 20 : 8;
        std::vector<std::int32_t> widths;
        for (int t = 1; t <= max_tokens; ++t) { widths.push_back(t); }
        SyntheticWeight wide       = gguf_vector_weight(format.first, 17408, 5120);
        SyntheticWeight tall       = gguf_vector_weight(format.first, 5120, 17408);
        DeviceBuffer wide_input    = bf16_buffer(static_cast<std::size_t>(5120) * max_tokens);
        DeviceBuffer tall_input    = bf16_buffer(static_cast<std::size_t>(17408) * max_tokens);
        DeviceBuffer output        = bf16_buffer(static_cast<std::size_t>(17408 + 5120) * max_tokens);
        WorkspaceArena workspace(std::max<std::size_t>({
            ops::linear_workspace_capacity_bytes(format.first, 17408, 5120,
                                                   ops::LinearPolicy::A16Only, 1, max_tokens),
            ops::linear_workspace_capacity_bytes(format.first, 5120, 17408,
                                                   ops::LinearPolicy::A16Only, 1, max_tokens),
            256}));
        SyntheticWeight gate_up = gguf_vector_weight(format.first, 34816, 5120);
        DeviceBuffer fused_input = bf16_buffer(static_cast<std::size_t>(5120) * max_tokens);
        std::vector<DeviceBuffer> fused_activations;
        fused_activations.reserve(max_tokens);
        for (std::int32_t tokens = 1; tokens <= max_tokens; ++tokens) {
            fused_activations.emplace_back(ops::gguf::vector_activation_bytes(5120, tokens));
            ops::gguf::quantize_vector_activation(
                static_cast<const __nv_bfloat16*>(fused_input.p), 5120, tokens, nullptr,
                fused_activations.back().p, nullptr,
                ops::gguf::vector_activation_transposed(type, tokens));
        }
        DeviceBuffer fused_output = bf16_buffer(static_cast<std::size_t>(17408) * max_tokens);
        const std::int64_t row_bytes =
            static_cast<std::int64_t>(5120 / gguf_block_shape(format.first).elements) *
            gguf_block_shape(format.first).bytes;
        const Family family{
            key,
            widths,
            [&](std::int32_t tokens, cudaStream_t stream) {
                const Tensor wide_x(wide_input.p, DType::BF16, {5120, tokens});
                const Tensor tall_x(tall_input.p, DType::BF16, {17408, tokens});
                Tensor wide_out(output.p, DType::BF16, {17408, tokens});
                Tensor tall_out(static_cast<std::uint8_t*>(output.p) +
                                    static_cast<std::size_t>(17408) * tokens * sizeof(std::uint16_t),
                                DType::BF16, {5120, tokens});
                ops::linear(wide_x, wide.weight, wide_out, ops::LinearPolicy::A16Only, workspace, stream);
                ops::linear(tall_x, tall.weight, tall_out, ops::LinearPolicy::A16Only, workspace, stream);
            },
            [&](std::int32_t tokens) {
                return std::pair<const void*, std::size_t>{
                    output.p, static_cast<std::size_t>(17408 + 5120) * tokens};
            },
            {}, false, ptq};
        const Family fused_family{
            key,
            widths,
            [&](std::int32_t tokens, cudaStream_t stream) {
                ops::gguf::vector_swiglu(
                    type, gate_up.weight.qdata, row_bytes, 17408, 5120,
                    fused_activations[static_cast<std::size_t>(tokens - 1)].p, tokens,
                    static_cast<__nv_bfloat16*>(fused_output.p), 17408, stream);
            },
            [&](std::int32_t tokens) {
                return std::pair<const void*, std::size_t>{
                    fused_output.p, static_cast<std::size_t>(17408) * tokens};
            },
            {}, false, ptq};
        auto bands = q5 ? sweep(family, timer, options)
                        : common_bands(widths, sweep(family, timer, options),
                                       sweep(fused_family, timer, options),
                                       ptq ? "staged" : "cooperative");
        if (!bands.empty()) {
            profile.routes[family.key] = std::move(bands);
            ops::install_device_route_profile(std::make_shared<const ops::DeviceRouteProfile>(profile));
        }
    }
}

// The formats whose matrix products have the asynchronous tile loop (ggml_bridge_mmq.cuh
// async_matrix_key), with their key suffixes and bridge types.
struct AsyncMatrixFormat {
    QType qtype;
    const char* name;
    ops::gguf::GgmlType ggml;
    bool dense = true; // false: the routed-expert matrix kernel only (IQ1_M)
    bool moe   = true; // false: the dense products only (PTQ1_0)
};
constexpr AsyncMatrixFormat kAsyncMatrixFormats[] = {
    {QType::GGUF_Q4_K, "q4_k", ops::gguf::GgmlType::Q4_K},
    {QType::GGUF_Q5_K, "q5_k", ops::gguf::GgmlType::Q5_K},
    {QType::GGUF_Q4_0, "q4_0", ops::gguf::GgmlType::Q4_0},
    {QType::GGUF_Q4_1, "q4_1", ops::gguf::GgmlType::Q4_1},
    {QType::GGUF_Q5_0, "q5_0", ops::gguf::GgmlType::Q5_0},
    {QType::GGUF_Q5_1, "q5_1", ops::gguf::GgmlType::Q5_1},
    {QType::GGUF_Q8_0, "q8_0", ops::gguf::GgmlType::Q8_0},
    {QType::GGUF_IQ4_NL, "iq4_nl", ops::gguf::GgmlType::IQ4_NL},
    {QType::GGUF_Q2_0, "q2_0", ops::gguf::GgmlType::Q2_0},
    {QType::GGUF_IQ4_XS, "iq4_xs", ops::gguf::GgmlType::IQ4_XS},
    {QType::GGUF_NVFP4, "nvfp4", ops::gguf::GgmlType::NVFP4},
    {QType::GGUF_PTQ1_0, "ptq1_0", ops::gguf::GgmlType::PTQ1_0, true, false},
    {QType::GGUF_IQ1_M, "iq1_m", ops::gguf::GgmlType::IQ1_M, false},
};

void calibrate_gguf_matrix(ops::DeviceRouteProfile& profile, Timer& timer,
                           const CalibrationOptions& options, const AsyncMatrixFormat& format) {
    constexpr std::int32_t max_tokens = 4096;
    const std::vector<std::int32_t> widths = {9,    16,   17,   32,   33,   64,   65,   128, 129,
                                              256,  512,  768,  1024, 1280, 1536, 2048, 3072, 4096};
    const std::string key = std::string("gguf_matrix/") + format.name;
    if (!format.dense || (!options.only.empty() && key.rfind(options.only, 0) != 0)) { return; }
    SyntheticWeight wide    = gguf_vector_weight(format.qtype, 17408, 5120);
    SyntheticWeight tall    = gguf_vector_weight(format.qtype, 5120, 17408);
    DeviceBuffer wide_input = bf16_buffer(static_cast<std::size_t>(5120) * max_tokens);
    DeviceBuffer tall_input = bf16_buffer(static_cast<std::size_t>(17408) * max_tokens);
    DeviceBuffer output     = bf16_buffer(static_cast<std::size_t>(17408 + 5120) * max_tokens);
    WorkspaceArena workspace(std::max<std::size_t>({
        ops::linear_workspace_capacity_bytes(format.qtype, 17408, 5120,
                                             ops::LinearPolicy::A16Only, widths.front(),
                                             max_tokens),
        ops::linear_workspace_capacity_bytes(format.qtype, 5120, 17408,
                                             ops::LinearPolicy::A16Only, widths.front(),
                                             max_tokens),
        256}));
    const Family family{
        key,
        widths,
        [&](std::int32_t tokens, cudaStream_t stream) {
            const Tensor wide_x(wide_input.p, DType::BF16, {5120, tokens});
            const Tensor tall_x(tall_input.p, DType::BF16, {17408, tokens});
            Tensor wide_out(output.p, DType::BF16, {17408, tokens});
            Tensor tall_out(static_cast<std::uint8_t*>(output.p) +
                                static_cast<std::size_t>(17408) * tokens * sizeof(std::uint16_t),
                            DType::BF16, {5120, tokens});
            ops::linear(wide_x, wide.weight, wide_out, ops::LinearPolicy::A16Only, workspace,
                        stream);
            ops::linear(tall_x, tall.weight, tall_out, ops::LinearPolicy::A16Only, workspace,
                        stream);
        },
        [&](std::int32_t tokens) {
            return std::pair<const void*, std::size_t>{
                output.p, static_cast<std::size_t>(17408 + 5120) * tokens};
        },
        {}};
    auto bands = sweep(family, timer, options);
    if (!bands.empty()) {
        profile.routes[family.key] = std::move(bands);
        ops::install_device_route_profile(std::make_shared<const ops::DeviceRouteProfile>(profile));
    }
}

__global__ void cast_f32_to_bf16_kernel(const float* __restrict__ in,
                                        __nv_bfloat16* __restrict__ out, std::size_t count) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) { out[i] = __float2bfloat16(in[i]); }
}

void calibrate_gguf_moe_matrix(ops::DeviceRouteProfile& profile, Timer& timer,
                               const CalibrationOptions& options, const AsyncMatrixFormat& format) {
    constexpr std::int32_t rows = 640;
    constexpr std::int32_t k = 2560;
    constexpr int experts = 64;
    constexpr int per_token = 2;
    const std::vector<std::int32_t> widths = {8, 16, 17, 32, 33, 48, 64, 65, 128, 256, 512, 1024};
    const std::string key = std::string("gguf_moe_matrix/") + format.name;
    if (!format.moe || (!options.only.empty() && key.rfind(options.only, 0) != 0)) { return; }
    const GgufBlockShape block = gguf_block_shape(format.qtype);
    std::vector<SyntheticWeight> weights;
    std::vector<const void*> pointers;
    weights.reserve(experts);
    for (int expert = 0; expert < experts; ++expert) {
        weights.push_back(gguf_vector_weight(format.qtype, rows, k,
                                             0x2f6b91c3U + static_cast<std::uint32_t>(expert)));
        pointers.push_back(weights.back().storage.p);
    }
    DeviceBuffer table_storage(experts * sizeof(const void*));
    table_storage.copy_from_host(pointers.data(), table_storage.bytes);
    const std::int32_t max_pairs = widths.back() * experts;
    std::vector<std::int32_t> ids(max_pairs);
    for (int p = 0; p < max_pairs; ++p) { ids[p] = p % experts; }
    DeviceBuffer ids_device(ids.size() * sizeof(std::int32_t));
    ids_device.copy_from_host(ids.data(), ids_device.bytes);
    DeviceBuffer input = bf16_buffer(static_cast<std::size_t>(k) * (max_pairs / per_token));
    DeviceBuffer plane(static_cast<std::size_t>(rows) * max_pairs * sizeof(float));
    DeviceBuffer output = bf16_buffer(static_cast<std::size_t>(rows) * max_pairs);
    struct Prepared {
        DeviceBuffer routing_workspace;
        ops::gguf::MoeRouting routing;
        DeviceBuffer activation;
    };
    std::map<std::int32_t, Prepared> prepared;
    for (const std::int32_t columns : widths) {
        const std::int32_t pairs = columns * experts;
        Prepared entry{DeviceBuffer(ops::gguf::moe_routing_bytes(experts, pairs)), {},
                       DeviceBuffer(ops::gguf::moe_matrix_activation_bytes(k, pairs))};
        entry.routing = ops::gguf::moe_sort_routes(
            static_cast<const std::int32_t*>(ids_device.p), pairs, experts,
            entry.routing_workspace.p, nullptr);
        // The integer kernel's q8_1 activations: the profile's matrix routes are its own.
        ops::gguf::quantize_moe_matrix_activation(
            ops::gguf::moe_matrix_activation(format.ggml, k, false),
            static_cast<const __nv_bfloat16*>(input.p), entry.routing, pairs, per_token,
            entry.activation.p, nullptr);
        prepared.emplace(columns, std::move(entry));
    }
    CUDA_CHECK(ninfer::wait_for_device());
    const ops::gguf::MoeTable table{
        reinterpret_cast<const void* const*>(table_storage.p),
        static_cast<std::int64_t>(k / block.elements) * block.bytes, rows, k, true};
    const Family family{
        key,
        widths,
        [&](std::int32_t columns, cudaStream_t stream) {
            const std::int32_t pairs = columns * experts;
            const Prepared& entry = prepared.at(columns);
            ops::gguf::moe_matrix_product(format.ggml, table, entry.routing,
                                          experts, pairs, true, entry.activation.p,
                                          static_cast<float*>(plane.p), stream);
            const std::size_t count = static_cast<std::size_t>(rows) * pairs;
            cast_f32_to_bf16_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0,
                                      stream>>>(static_cast<const float*>(plane.p),
                                                static_cast<__nv_bfloat16*>(output.p), count);
        },
        [&](std::int32_t columns) {
            return std::pair<const void*, std::size_t>{
                output.p, static_cast<std::size_t>(rows) * columns * experts};
        },
        {}};
    auto bands = sweep(family, timer, options);
    if (!bands.empty()) {
        profile.routes[family.key] = std::move(bands);
        ops::install_device_route_profile(std::make_shared<const ops::DeviceRouteProfile>(profile));
    }
}

// Route two columns per block when they reproduce every router output word.
void calibrate_router(ops::DeviceRouteProfile& profile, Timer& timer,
                      const CalibrationOptions& options, int hidden) {
    const std::string key = "moe_route/bf16/" + std::to_string(hidden);
    if (!key.starts_with(options.only)) { return; }
    constexpr int width = 8;
    const int experts = hidden == 2048 ? 256 : 512, top = hidden == 2048 ? 8 : 10;
    auto input = bf16_buffer(width * hidden);
    auto bank  = bf16_buffer((experts + 1) * hidden);
    const Tensor router(bank.p, DType::BF16, {hidden, experts});
    const Tensor gate(static_cast<std::uint16_t*>(bank.p) + experts * hidden, DType::BF16,
                      {hidden});
    DeviceBuffer output((2 * top + 1) * width * sizeof(std::uint32_t));
    DeviceBuffer counter(sizeof(std::uint32_t));
    CUDA_CHECK(cudaMemset(counter.p, 0, counter.bytes));
    WorkspaceArena work(ops::moe_route_workspace_bytes(width, experts, hidden));
    const auto run = [&](int t, cudaStream_t stream) {
        const Tensor x(input.p, DType::BF16, {hidden, t});
        auto* base = static_cast<std::uint32_t*>(output.p);
        Tensor ids(base, DType::I32, {top, t});
        Tensor weights(base + top * t, DType::FP32, {top, t});
        Tensor shared(base + 2 * top * t, DType::FP32, {t});
        ops::moe_route(x, router, gate, work, ids, weights, shared, stream,
                       static_cast<std::uint32_t*>(counter.p));
    };
    const Family family{key, {3, 4, 5, 6, 7, 8}, run, {}, {}};
    for (const int t : family.widths) {
        const auto result = [&] {
            std::vector<std::uint32_t> bits((2 * top + 1) * t);
            run(t, nullptr);
            CUDA_CHECK(cudaMemcpy(bits.data(), output.p, bits.size() * sizeof(bits[0]),
                                  cudaMemcpyDeviceToHost));
            return bits;
        };
        const auto reference = result();
        const ops::DeviceRouteForce force(key, "two_columns");
        if (result() != reference) { throw std::runtime_error(key + ": router outputs differ"); }
    }
    auto bands = sweep(family, timer, options);
    if (!bands.empty()) { profile.routes[key] = std::move(bands); }
}

// The fused hyper-connection write and read of a Qwen4 layer at a decode or verification call of one
// to eight tokens. As in the Engine, the calls replay from a CUDA Graph captured inside an ArchScope,
// where the kernels start early. `warm`: 64 reads of one weight set (16 at hidden 5120), which the
// L2 cache then holds where it fits, as behind the Engine's weight read-ahead; otherwise 16 (four)
// reads of as many sets from DRAM, as in a call that reads nothing ahead (a verification call with
// host-resident experts). The narrow launches must win both.
void calibrate_hyper_connection(ops::DeviceRouteProfile& profile, Timer& timer,
                                const CalibrationOptions& options, bool q8, std::int32_t hidden) {
    constexpr std::int32_t streams = 4, max_tokens = 8;
    const int sets = hidden == 5120 ? 4 : 16, warm_calls = 4 * sets;
    const std::vector<std::int32_t> widths = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::string key =
        std::string("hyper_connection/") + (q8 ? "q8_0/" : "bf16/") + std::to_string(hidden);
    if (!options.only.empty() && key.rfind(options.only, 0) != 0) { return; }
    const std::int32_t lowrank = hidden / 8, width = streams * hidden;
    // Each set: down, up, then the inject rows, as Q8_0 blocks (binary16 scale 2^-12 and 32 codes)
    // or BF16 words, values within 2^-5.
    const auto matrix_bytes = [&](std::int32_t rows) {
        const std::size_t values = static_cast<std::size_t>(rows) * width;
        return q8 ? values / 32 * 34 : values * 2;
    };
    const std::size_t matrix = matrix_bytes(lowrank), set_bytes = 2 * matrix + matrix_bytes(streams);
    std::vector<std::uint8_t> host(set_bytes);
    std::uint64_t state = 0x9e3779b97f4a7c15ULL;
    const auto next     = [&state] {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::int8_t>(state >> 56);
    };
    if (q8) {
        const std::uint16_t scale = 0x0c00;
        for (std::size_t at = 0; at < set_bytes; at += 34) {
            std::memcpy(host.data() + at, &scale, sizeof(scale));
            for (int code = 2; code < 34; ++code) { host[at + code] = static_cast<std::uint8_t>(next()); }
        }
    } else {
        for (std::size_t at = 0; at < set_bytes; at += 2) {
            const float value = static_cast<float>(next()) / 4096.0f;
            std::uint32_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            const auto word = static_cast<std::uint16_t>(bits >> 16);
            std::memcpy(host.data() + at, &word, sizeof(word));
        }
    }
    std::vector<DeviceBuffer> weights;
    for (int set = 0; set < sets; ++set) {
        weights.emplace_back(set_bytes);
        weights.back().copy_from_host(host.data(), set_bytes);
    }
    DeviceBuffer norm(static_cast<std::size_t>(width) * 2);
    CUDA_CHECK(cudaMemset(norm.p, 0, norm.bytes));
    const Tensor gamma(norm.p, DType::BF16, {width});
    const auto format = q8 ? ops::HyperConnectionMatrix::Format::Q8_0
                           : ops::HyperConnectionMatrix::Format::BF16;
    const auto set_weights = [&](int set) {
        const auto* base = static_cast<const std::uint8_t*>(weights[static_cast<std::size_t>(set)].p);
        return ops::HyperConnectionWeights{
            &gamma, {base, format}, {base + matrix, format}, {base + 2 * matrix, format}};
    };
    const std::size_t stack_values = static_cast<std::size_t>(width) * max_tokens;
    DeviceBuffer initial = bf16_buffer(stack_values * 2); // its words as FP32: magnitudes near 0.5
    DeviceBuffer stack(stack_values * sizeof(float));
    DeviceBuffer inject(static_cast<std::size_t>(streams) * max_tokens * sizeof(float));
    DeviceBuffer y      = bf16_buffer(static_cast<std::size_t>(hidden) * max_tokens);
    DeviceBuffer output = bf16_buffer(static_cast<std::size_t>(hidden) * max_tokens);
    WorkspaceArena workspace(
        ops::hyper_connection_read_workspace_bytes(streams, hidden, lowrank, max_tokens));
    const auto reset = [&] {
        CUDA_CHECK(cudaMemcpyAsync(stack.p, initial.p, stack.bytes, cudaMemcpyDeviceToDevice, nullptr));
        CUDA_CHECK(cudaMemsetAsync(inject.p, 0, inject.bytes, nullptr));
    };
    reset();
    cudaStream_t capture = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&capture, cudaStreamNonBlocking));
    const std::unique_ptr<CUstream_st, decltype(&cudaStreamDestroy)> capture_owner(
        capture, &cudaStreamDestroy);
    using Graph = std::unique_ptr<CUgraphExec_st, decltype(&cudaGraphExecDestroy)>;
    const auto family = [&](bool warm) {
        // One graph per width and schedule the route lookup answers while it is captured.
        auto graphs = std::make_shared<std::map<std::pair<std::int32_t, std::string>, Graph>>();
        return Family{
            key,
            widths,
            [&, warm, graphs](std::int32_t tokens, cudaStream_t stream) {
                const std::pair id(tokens, std::string(ops::device_route_schedule(key, tokens)));
                auto found = graphs->find(id);
                if (found == graphs->end()) {
                    Tensor xs(stack.p, DType::FP32, {hidden, streams, tokens});
                    Tensor iw(inject.p, DType::FP32, {streams, tokens});
                    const Tensor block(y.p, DType::BF16, {hidden, tokens});
                    Tensor mixed(output.p, DType::BF16, {hidden, tokens});
                    const ninfer::pdl::ArchScope scope;
                    cudaGraph_t graph   = nullptr;
                    cudaGraphExec_t run = nullptr;
                    CUDA_CHECK(cudaStreamBeginCapture(capture, cudaStreamCaptureModeThreadLocal));
                    for (int call = 0; call < (warm ? warm_calls : sets); ++call) {
                        ops::hyper_connection_write_read(xs, block, iw, set_weights(warm ? 0 : call),
                                                         1e-6f, workspace, mixed, &iw, capture);
                    }
                    CUDA_CHECK(cudaStreamEndCapture(capture, &graph));
                    CUDA_CHECK(cudaGraphInstantiate(&run, graph, nullptr, nullptr, 0));
                    CUDA_CHECK(cudaGraphDestroy(graph));
                    found = graphs->emplace(id, Graph(run, &cudaGraphExecDestroy)).first;
                }
                CUDA_CHECK(cudaGraphLaunch(found->second.get(), stream));
            },
            [&](std::int32_t tokens) {
                return std::pair<const void*, std::size_t>{output.p,
                                                           static_cast<std::size_t>(hidden) * tokens};
            },
            reset};
    };
    const auto warm = sweep(family(true), timer, options);
    const auto cold = sweep(family(false), timer, options);
    auto bands      = common_bands(widths, warm, cold, "narrow");
    if (!bands.empty()) {
        profile.routes[key] = std::move(bands);
        ops::install_device_route_profile(std::make_shared<const ops::DeviceRouteProfile>(profile));
    }
}

// E4M3 codes without the NaN pattern (S.1111.111): random bytes otherwise.
__global__ void finite_e4m3_kernel(std::uint8_t* codes, std::uint64_t count) {
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        if ((codes[index] & 0x7F) == 0x7F) { codes[index] ^= 1; }
    }
}

// The routed-expert products over BF16 or MXFP8 rows (ops/moe_experts/dense_rows.h) of an Inkling 2
// layer: 128 experts, each token routing eight, the [gate; up] product (2304 rows over 2304
// columns, a token's input) and the down product (2304 rows over 1152, a pair's own), per call
// width in pairs. Token t routes experts 17 j + 5 t (mod 128), j < 8.
void calibrate_dense_rows(ops::DeviceRouteProfile& profile, Timer& timer,
                          const CalibrationOptions& options, bool mxfp8) {
    constexpr int experts = 128, per_token = 8, hidden = 2304, width = 1152;
    const std::vector<std::int32_t> widths = {64, 128, 256, 512, 1024, 2048, 4096, 16384};
    const std::string key = std::string("moe_dense_rows/") + (mxfp8 ? "mxfp8" : "bf16");
    if (!options.only.empty() && key.rfind(options.only, 0) != 0) { return; }
    // Each bank: the [gate; up] rows of every expert, then the down rows (values, or codes and a
    // scale byte per 32 of them).
    const std::size_t up_values   = static_cast<std::size_t>(2 * width) * hidden;
    const std::size_t down_values = static_cast<std::size_t>(hidden) * width;
    const std::size_t values      = experts * (up_values + down_values);
    DeviceBuffer bank = mxfp8 ? DeviceBuffer(values) : bf16_buffer(values);
    DeviceBuffer scales(mxfp8 ? values / 32 : 256);
    if (mxfp8) {
        fill_random(bank.p, values, 0x510e527fU);
        finite_e4m3_kernel<<<fill_grid(values), 256>>>(static_cast<std::uint8_t*>(bank.p), values);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemset(scales.p, 120, scales.bytes)); // 2^-7
    }
    const std::size_t value_bytes = mxfp8 ? 1 : 2;
    std::vector<const void*> pointers(4 * static_cast<std::size_t>(experts));
    for (int expert = 0; expert < experts; ++expert) {
        const std::size_t up   = expert * up_values;
        const std::size_t down = experts * up_values + expert * down_values;
        pointers[expert]               = static_cast<const std::uint8_t*>(bank.p) + up * value_bytes;
        pointers[experts + expert]     = static_cast<const std::uint8_t*>(bank.p) + down * value_bytes;
        pointers[2 * experts + expert] = static_cast<const std::uint8_t*>(scales.p) + up / 32;
        pointers[3 * experts + expert] = static_cast<const std::uint8_t*>(scales.p) + down / 32;
    }
    DeviceBuffer table(pointers.size() * sizeof(const void*));
    table.copy_from_host(pointers.data(), table.bytes);
    const auto* tables = reinterpret_cast<const void* const*>(table.p);
    const std::int32_t max_pairs = widths.back();
    std::vector<std::int32_t> ids(max_pairs);
    for (int p = 0; p < max_pairs; ++p) {
        ids[p] = (17 * (p % per_token) + 5 * (p / per_token)) % experts;
    }
    DeviceBuffer ids_device(ids.size() * sizeof(std::int32_t));
    ids_device.copy_from_host(ids.data(), ids_device.bytes);
    DeviceBuffer input  = bf16_buffer(static_cast<std::size_t>(hidden) * (max_pairs / per_token));
    DeviceBuffer middle = bf16_buffer(static_cast<std::size_t>(width) * max_pairs);
    DeviceBuffer gate_up(static_cast<std::size_t>(2 * width) * max_pairs * sizeof(float));
    DeviceBuffer rows(static_cast<std::size_t>(hidden) * max_pairs * sizeof(float));
    DeviceBuffer output = bf16_buffer(static_cast<std::size_t>(hidden) * max_pairs);
    struct Prepared {
        DeviceBuffer workspace;
        ops::gguf::MoeRouting routing;
    };
    std::map<std::int32_t, Prepared> prepared;
    for (const std::int32_t pairs : widths) {
        Prepared entry{DeviceBuffer(ops::gguf::moe_routing_bytes(experts, pairs)), {}};
        entry.routing = ops::gguf::moe_sort_routes(static_cast<const std::int32_t*>(ids_device.p),
                                                   pairs, experts, entry.workspace.p, nullptr);
        prepared.emplace(pairs, std::move(entry));
    }
    CUDA_CHECK(ninfer::wait_for_device());
    const Family family{
        key,
        widths,
        [&](std::int32_t pairs, cudaStream_t stream) {
            const ops::gguf::MoeRouting& r = prepared.at(pairs).routing;
            const int active = std::min(pairs, experts);
            const auto* x = static_cast<const __nv_bfloat16*>(input.p);
            const auto* m = static_cast<const __nv_bfloat16*>(middle.p);
            if (mxfp8) {
                ops::mxfp8_expert_rows(tables, tables + 2 * experts, 2 * width, hidden, r.bounds,
                                       r.sorted, r.active, r.active_count, active, pairs, x,
                                       per_token, static_cast<float*>(gate_up.p), stream);
                ops::mxfp8_expert_rows(tables + experts, tables + 3 * experts, hidden, width,
                                       r.bounds, r.sorted, r.active, r.active_count, active, pairs,
                                       m, 1, static_cast<float*>(rows.p), stream);
            } else {
                ops::bf16_expert_rows(tables, 2 * width, hidden, r.bounds, r.sorted, r.active,
                                      r.active_count, active, pairs, x, per_token,
                                      static_cast<float*>(gate_up.p), stream);
                ops::bf16_expert_rows(tables + experts, hidden, width, r.bounds, r.sorted,
                                      r.active, r.active_count, active, pairs, m, 1,
                                      static_cast<float*>(rows.p), stream);
            }
            const std::size_t count = static_cast<std::size_t>(hidden) * pairs;
            cast_f32_to_bf16_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0,
                                      stream>>>(static_cast<const float*>(rows.p),
                                                static_cast<__nv_bfloat16*>(output.p), count);
        },
        [&](std::int32_t pairs) {
            return std::pair<const void*, std::size_t>{
                output.p, static_cast<std::size_t>(hidden) * pairs};
        },
        {}};
    auto bands = sweep(family, timer, options);
    if (!bands.empty()) {
        profile.routes[family.key] = std::move(bands);
        ops::install_device_route_profile(std::make_shared<const ops::DeviceRouteProfile>(profile));
    }
}

void calibrate_gguf_moe_vector(ops::DeviceRouteProfile& profile, Timer& timer,
                               const CalibrationOptions& options) {
    constexpr std::int32_t rows = 640;
    constexpr std::int32_t k = 2560;
    constexpr int experts = 3;
    constexpr int columns = 8;
    constexpr int per_token = 2;
    constexpr int pairs = columns * per_token;
    const std::vector<std::int32_t> chunks = {1, 2, 4, 8};
    const std::array<std::int32_t, pairs> ids = {2, 0, 1, 2, 1, 0, 2, 1,
                                                 0, 2, 1, 0, 2, 1, 0, 2};
    for (const auto& format : {std::pair{QType::GGUF_Q4_K, std::string("q4_k")},
                               std::pair{QType::GGUF_Q6_K, std::string("q6_k")}}) {
        const std::string key = "gguf_moe_vector/" + format.second;
        if (!options.only.empty() && key.rfind(options.only, 0) != 0) { continue; }
        const GgufBlockShape block = gguf_block_shape(format.first);
        std::vector<SyntheticWeight> weights;
        std::vector<const void*> expert_pointers;
        weights.reserve(experts);
        expert_pointers.reserve(experts);
        for (int expert = 0; expert < experts; ++expert) {
            weights.push_back(gguf_vector_weight(format.first, rows, k,
                                                 0x51ed270bU + static_cast<std::uint32_t>(expert)));
            expert_pointers.push_back(weights.back().storage.p);
        }
        DeviceBuffer table_storage(experts * sizeof(const void*));
        table_storage.copy_from_host(expert_pointers.data(), table_storage.bytes);
        std::vector<SyntheticWeight> gate_weights;
        std::vector<SyntheticWeight> up_weights;
        std::vector<const void*> gate_pointers;
        std::vector<const void*> up_pointers;
        gate_weights.reserve(experts);
        up_weights.reserve(experts);
        gate_pointers.reserve(experts);
        up_pointers.reserve(experts);
        for (int expert = 0; expert < experts; ++expert) {
            gate_weights.push_back(gguf_vector_weight(
                format.first, rows, k, 0x9135a2cdU + static_cast<std::uint32_t>(expert)));
            up_weights.push_back(gguf_vector_weight(
                format.first, rows, k, 0x7b2d15f3U + static_cast<std::uint32_t>(expert)));
            gate_pointers.push_back(gate_weights.back().storage.p);
            up_pointers.push_back(up_weights.back().storage.p);
        }
        DeviceBuffer gate_table_storage(experts * sizeof(const void*));
        DeviceBuffer up_table_storage(experts * sizeof(const void*));
        gate_table_storage.copy_from_host(gate_pointers.data(), gate_table_storage.bytes);
        up_table_storage.copy_from_host(up_pointers.data(), up_table_storage.bytes);
        DeviceBuffer input = bf16_buffer(static_cast<std::size_t>(k) * columns);
        DeviceBuffer activation(ops::gguf::vector_activation_bytes(k, columns));
        ops::gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(input.p), k,
                                             columns, nullptr, activation.p, nullptr);
        DeviceBuffer ids_device(sizeof(ids));
        ids_device.copy_from_host(ids.data(), sizeof(ids));
        DeviceBuffer routing_workspace(ops::gguf::moe_routing_bytes(experts, pairs));
        const ops::gguf::MoeRouting routing = ops::gguf::moe_sort_routes(
            static_cast<const std::int32_t*>(ids_device.p), pairs, experts, routing_workspace.p,
            nullptr);
        DeviceBuffer output = bf16_buffer(static_cast<std::size_t>(rows) * pairs);
        CUDA_CHECK(ninfer::wait_for_device());
        const ops::gguf::MoeTable table{
            reinterpret_cast<const void* const*>(table_storage.p),
            static_cast<std::int64_t>(k / block.elements) * block.bytes, rows, k};
        const ops::gguf::MoeTable gate_table{
            reinterpret_cast<const void* const*>(gate_table_storage.p),
            static_cast<std::int64_t>(k / block.elements) * block.bytes, rows, k};
        const ops::gguf::MoeTable up_table{
            reinterpret_cast<const void* const*>(up_table_storage.p),
            static_cast<std::int64_t>(k / block.elements) * block.bytes, rows, k};
        ops::gguf::MoeOutput result{};
        result.bf16 = static_cast<__nv_bfloat16*>(output.p);
        DeviceBuffer fused_output = bf16_buffer(static_cast<std::size_t>(rows) * pairs);
        const Family family{
            key,
            chunks,
            [&](std::int32_t chunk, cudaStream_t stream) {
                ops::gguf::moe_vector_product(
                    format.first == QType::GGUF_Q4_K ? ops::gguf::GgmlType::Q4_K
                                                      : ops::gguf::GgmlType::Q6_K,
                    table, routing, experts, per_token, per_token, activation.p, columns, result,
                    chunk, stream);
            },
            [&](std::int32_t) {
                return std::pair<const void*, std::size_t>{output.p,
                                                          static_cast<std::size_t>(rows) * pairs};
            },
            {}};
        const Family fused_family{
            key,
            chunks,
            [&](std::int32_t chunk, cudaStream_t stream) {
                ops::gguf::moe_vector_swiglu(
                    format.first == QType::GGUF_Q4_K ? ops::gguf::GgmlType::Q4_K
                                                      : ops::gguf::GgmlType::Q6_K,
                    gate_table, up_table, routing, experts, per_token, per_token, activation.p,
                    columns, static_cast<__nv_bfloat16*>(fused_output.p), chunk, stream);
            },
            [&](std::int32_t) {
                return std::pair<const void*, std::size_t>{fused_output.p,
                                                          static_cast<std::size_t>(rows) * pairs};
            },
            {}};
        auto bands = common_bands(chunks, sweep(family, timer, options),
                                              sweep(fused_family, timer, options));
        if (!bands.empty()) {
            profile.routes[family.key] = std::move(bands);
            ops::install_device_route_profile(std::make_shared<const ops::DeviceRouteProfile>(profile));
        }
    }
}

void calibrate_gguf_moe_up(ops::DeviceRouteProfile& profile, Timer& timer,
                           const CalibrationOptions& options) {
    constexpr std::int32_t rows = 640;
    constexpr std::int32_t k = 2560;
    constexpr int experts = 3;
    constexpr int slots = 8;
    const std::vector<std::int32_t> chunks = {1, 2, 4};
    const std::array<std::int32_t, slots> ids = {2, 0, 1, 2, 1, 0, 2, 1};
    for (const auto& format : {std::pair{QType::GGUF_Q4_K, std::string("q4_k")},
                               std::pair{QType::GGUF_Q6_K, std::string("q6_k")}}) {
        const std::string key = "gguf_moe_up/" + format.second;
        if (!options.only.empty() && key.rfind(options.only, 0) != 0) { continue; }
        const GgufBlockShape block = gguf_block_shape(format.first);
        std::vector<SyntheticWeight> gate_weights;
        std::vector<SyntheticWeight> up_weights;
        std::vector<const void*> gate_pointers;
        std::vector<const void*> up_pointers;
        gate_weights.reserve(experts);
        up_weights.reserve(experts);
        gate_pointers.reserve(experts);
        up_pointers.reserve(experts);
        for (int expert = 0; expert < experts; ++expert) {
            gate_weights.push_back(gguf_vector_weight(
                format.first, rows, k, 0x51ed270bU + static_cast<std::uint32_t>(expert)));
            up_weights.push_back(gguf_vector_weight(
                format.first, rows, k, 0x9e3779b9U + static_cast<std::uint32_t>(expert)));
            gate_pointers.push_back(gate_weights.back().storage.p);
            up_pointers.push_back(up_weights.back().storage.p);
        }
        DeviceBuffer gate_table(experts * sizeof(const void*));
        DeviceBuffer up_table(experts * sizeof(const void*));
        gate_table.copy_from_host(gate_pointers.data(), gate_table.bytes);
        up_table.copy_from_host(up_pointers.data(), up_table.bytes);
        DeviceBuffer input = bf16_buffer(static_cast<std::size_t>(k) * slots);
        DeviceBuffer ids_device(sizeof(ids));
        ids_device.copy_from_host(ids.data(), sizeof(ids));
        DeviceBuffer output = bf16_buffer(static_cast<std::size_t>(rows) * slots);
        CUDA_CHECK(ninfer::wait_for_device());
        ops::gguf::MoeDecodeUpArgs args{};
        args.m = static_cast<const __nv_bfloat16*>(input.p);
        args.k = k;
        args.rows = rows;
        args.ids = static_cast<const std::int32_t*>(ids_device.p);
        args.slots = slots;
        args.per_token = 1;
        args.gate = reinterpret_cast<const std::uint8_t* const*>(gate_table.p);
        args.up = reinterpret_cast<const std::uint8_t* const*>(up_table.p);
        args.row_bytes = static_cast<std::int64_t>(k / block.elements) * block.bytes;
        args.middle = static_cast<__nv_bfloat16*>(output.p);
        const Family family{
            key,
            chunks,
            [&](std::int32_t chunk, cudaStream_t stream) {
                ops::gguf::moe_decode_up(
                    format.first == QType::GGUF_Q4_K ? ops::gguf::GgmlType::Q4_K
                                                      : ops::gguf::GgmlType::Q6_K,
                    args, chunk, stream);
            },
            [&](std::int32_t) {
                return std::pair<const void*, std::size_t>{output.p,
                                                          static_cast<std::size_t>(rows) * slots};
            },
            {}};
        auto bands = sweep(family, timer, options);
        if (!bands.empty()) {
            profile.routes[family.key] = std::move(bands);
            ops::install_device_route_profile(std::make_shared<const ops::DeviceRouteProfile>(profile));
        }
    }
}

// Every block type of the MoE vector products (route_catalog.cpp's gguf_moe_columns keys).
struct MoeColumnsFormat {
    QType qtype;
    const char* name;
    ops::gguf::GgmlType ggml;
};
constexpr MoeColumnsFormat kMoeColumnsFormats[] = {
    {QType::GGUF_Q8_0, "q8_0", ops::gguf::GgmlType::Q8_0},
    {QType::GGUF_Q4_0, "q4_0", ops::gguf::GgmlType::Q4_0},
    {QType::GGUF_Q5_0, "q5_0", ops::gguf::GgmlType::Q5_0},
    {QType::GGUF_Q1_0, "q1_0", ops::gguf::GgmlType::Q1_0},
    {QType::GGUF_Q4_1, "q4_1", ops::gguf::GgmlType::Q4_1},
    {QType::GGUF_Q5_1, "q5_1", ops::gguf::GgmlType::Q5_1},
    {QType::GGUF_Q2_0, "q2_0", ops::gguf::GgmlType::Q2_0},
    {QType::GGUF_Q2_K, "q2_k", ops::gguf::GgmlType::Q2_K},
    {QType::GGUF_Q3_K, "q3_k", ops::gguf::GgmlType::Q3_K},
    {QType::GGUF_Q4_K, "q4_k", ops::gguf::GgmlType::Q4_K},
    {QType::GGUF_Q5_K, "q5_k", ops::gguf::GgmlType::Q5_K},
    {QType::GGUF_Q6_K, "q6_k", ops::gguf::GgmlType::Q6_K},
    {QType::GGUF_IQ2_XXS, "iq2_xxs", ops::gguf::GgmlType::IQ2_XXS},
    {QType::GGUF_IQ2_XS, "iq2_xs", ops::gguf::GgmlType::IQ2_XS},
    {QType::GGUF_IQ2_S, "iq2_s", ops::gguf::GgmlType::IQ2_S},
    {QType::GGUF_IQ3_XXS, "iq3_xxs", ops::gguf::GgmlType::IQ3_XXS},
    {QType::GGUF_IQ3_S, "iq3_s", ops::gguf::GgmlType::IQ3_S},
    {QType::GGUF_IQ1_S, "iq1_s", ops::gguf::GgmlType::IQ1_S},
    {QType::GGUF_IQ1_M, "iq1_m", ops::gguf::GgmlType::IQ1_M},
    {QType::GGUF_IQ4_NL, "iq4_nl", ops::gguf::GgmlType::IQ4_NL},
    {QType::GGUF_IQ4_XS, "iq4_xs", ops::gguf::GgmlType::IQ4_XS},
    {QType::GGUF_MXFP4, "mxfp4", ops::gguf::GgmlType::MXFP4},
    {QType::GGUF_NVFP4, "nvfp4", ops::gguf::GgmlType::NVFP4},
};

// One column a pass against the requested chunk of the MoE vector products, which compute the same
// bits either way, at a decode or verification call of 2, 4 or 8 tokens, for each row form: Inkling
// 2's widths (2304 hidden; 1280 per expert, whole K-quant blocks) leave a remainder of 32-value
// slices past whole warps (`spread`), 2048 and 1024 do not (`whole`). 48 experts, each token routing
// eight of them and six tokens' sets distinct, so a call of eight tokens routes 32 experts once and
// 16 twice, as a decode round about does; the timer's L2 flush streams the weights from DRAM. A
// [gate; up] product with the down product (Inkling 2, Edge0) and a fused gate and up product with
// the down product (Gemma 4, Flint, DeepSeek) must both run faster.
void calibrate_gguf_moe_columns(ops::DeviceRouteProfile& profile, Timer& timer,
                                const CalibrationOptions& options, const MoeColumnsFormat& format,
                                const char* form, std::int32_t hidden, std::int32_t width) {
    constexpr int experts = 48;
    constexpr int per_token = 8;
    const std::vector<std::int32_t> chunks = {2, 4, 8};
    const std::string key = std::string("gguf_moe_columns/") + format.name + "/" + form;
    if (!options.only.empty() && key.rfind(options.only, 0) != 0) { return; }
    const GgufBlockShape block = gguf_block_shape(format.qtype);
    const std::int64_t up_row_bytes = static_cast<std::int64_t>(hidden / block.elements) * block.bytes;
    const std::int64_t down_row_bytes = static_cast<std::int64_t>(width / block.elements) * block.bytes;
    std::vector<SyntheticWeight> weights;
    weights.reserve(2 * experts);
    std::vector<const void*> gate_up(experts), up(experts), down(experts);
    for (int expert = 0; expert < experts; ++expert) {
        weights.push_back(gguf_vector_weight(format.qtype, 2 * width, hidden,
                                             0x6a09e667U + static_cast<std::uint32_t>(expert)));
        gate_up[expert] = weights.back().storage.p;
        up[expert] = static_cast<const std::uint8_t*>(gate_up[expert]) + width * up_row_bytes;
        weights.push_back(gguf_vector_weight(format.qtype, hidden, width,
                                             0xbb67ae85U + static_cast<std::uint32_t>(expert)));
        down[expert] = weights.back().storage.p;
    }
    DeviceBuffer gate_up_storage(experts * sizeof(const void*));
    DeviceBuffer up_storage(experts * sizeof(const void*));
    DeviceBuffer down_storage(experts * sizeof(const void*));
    gate_up_storage.copy_from_host(gate_up.data(), gate_up_storage.bytes);
    up_storage.copy_from_host(up.data(), up_storage.bytes);
    down_storage.copy_from_host(down.data(), down_storage.bytes);
    const auto table = [](const DeviceBuffer& storage, std::int64_t row_bytes, int rows, int k) {
        return ops::gguf::MoeTable{reinterpret_cast<const void* const*>(storage.p), row_bytes, rows, k};
    };
    const ops::gguf::MoeTable gate_up_table = table(gate_up_storage, up_row_bytes, 2 * width, hidden);
    const ops::gguf::MoeTable gate_table = table(gate_up_storage, up_row_bytes, width, hidden);
    const ops::gguf::MoeTable up_table = table(up_storage, up_row_bytes, width, hidden);
    const ops::gguf::MoeTable down_table = table(down_storage, down_row_bytes, hidden, width);
    // Token t of a call routes experts 6 j + 5 t (mod 48), j < 8: tokens six apart route the same
    // set. Each width's quantized inputs (their scales follow all of a width's values).
    struct Call {
        DeviceBuffer workspace;
        ops::gguf::MoeRouting routing;
        DeviceBuffer x;
        DeviceBuffer middle;
    };
    std::map<std::int32_t, Call> calls;
    const int max_pairs = chunks.back() * per_token;
    DeviceBuffer ids_device(static_cast<std::size_t>(max_pairs) * sizeof(std::int32_t));
    DeviceBuffer x = bf16_buffer(static_cast<std::size_t>(hidden) * chunks.back());
    DeviceBuffer middle = bf16_buffer(static_cast<std::size_t>(width) * max_pairs);
    for (const std::int32_t tokens : chunks) {
        const int pairs = tokens * per_token;
        std::vector<std::int32_t> ids(pairs);
        for (int t = 0; t < tokens; ++t) {
            for (int j = 0; j < per_token; ++j) { ids[t * per_token + j] = (6 * j + 5 * t) % experts; }
        }
        ids_device.copy_from_host(ids.data(), ids.size() * sizeof(std::int32_t));
        Call call{DeviceBuffer(ops::gguf::moe_routing_bytes(experts, pairs)), {},
                  DeviceBuffer(ops::gguf::vector_activation_bytes(hidden, tokens)),
                  DeviceBuffer(ops::gguf::vector_activation_bytes(width, pairs))};
        call.routing = ops::gguf::moe_sort_routes(static_cast<const std::int32_t*>(ids_device.p),
                                                  pairs, experts, call.workspace.p, nullptr);
        ops::gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(x.p), hidden, tokens,
                                             nullptr, call.x.p, nullptr);
        ops::gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(middle.p), width,
                                             pairs, nullptr, call.middle.p, nullptr);
        CUDA_CHECK(ninfer::wait_for_device());
        calls.emplace(tokens, std::move(call));
    }
    // Each output: the first product's rows, then the down product's.
    const std::size_t down_rows = static_cast<std::size_t>(hidden) * max_pairs;
    DeviceBuffer output = bf16_buffer(static_cast<std::size_t>(2 * width) * max_pairs + down_rows);
    DeviceBuffer fused_output = bf16_buffer(static_cast<std::size_t>(width) * max_pairs + down_rows);
    const auto run = [&](std::int32_t chunk, bool fused, cudaStream_t stream) {
        const int pairs = chunk * per_token;
        const Call& call = calls.at(chunk);
        auto* first = static_cast<__nv_bfloat16*>(fused ? fused_output.p : output.p);
        if (fused) {
            ops::gguf::moe_vector_swiglu(format.ggml, gate_table, up_table, call.routing, pairs,
                                         per_token, per_token, call.x.p, chunk, first, chunk,
                                         stream);
        } else {
            ops::gguf::MoeOutput rows{};
            rows.bf16 = first;
            ops::gguf::moe_vector_product(format.ggml, gate_up_table, call.routing, pairs, per_token,
                                          per_token, call.x.p, chunk, rows, chunk, stream);
        }
        ops::gguf::MoeOutput rows{};
        rows.bf16 = first + static_cast<std::size_t>(fused ? width : 2 * width) * max_pairs;
        ops::gguf::moe_vector_product(format.ggml, down_table, call.routing, pairs, 1, per_token,
                                      call.middle.p, pairs, rows, chunk, stream);
    };
    const auto family = [&](bool fused) {
        return Family{
            key,
            chunks,
            [&run, fused](std::int32_t chunk, cudaStream_t stream) { run(chunk, fused, stream); },
            [&, fused](std::int32_t) {
                return std::pair<const void*, std::size_t>{
                    fused ? fused_output.p : output.p,
                    static_cast<std::size_t>(fused ? width : 2 * width) * max_pairs + down_rows};
            },
            {}};
    };
    auto bands = common_bands(chunks, sweep(family(false), timer, options),
                              sweep(family(true), timer, options), "one");
    if (!bands.empty()) {
        profile.routes[key] = std::move(bands);
        ops::install_device_route_profile(std::make_shared<const ops::DeviceRouteProfile>(profile));
    }
}

// DeepSeek-V4.1 output_a. Every group sees every token, unlike the sparse column sweep.
void calibrate_grouped_q5(ops::DeviceRouteProfile& profile, Timer& timer,
                          const CalibrationOptions& options) {
    namespace gguf        = ops::gguf;
    const std::string key = gguf::kGroupedQ5Key;
    if (!key.starts_with(options.only)) { return; }
    constexpr int groups = 8, rows = 1024, k = 4096, max_pairs = groups * 8;
    const auto block = gguf_block_shape(QType::GGUF_Q5_K);
    const int stride = k / block.elements * block.bytes;
    // Time a short sequence of projections over distinct weights. A single launch just after
    // the timer's L2 flush can rank the two tiles differently from a decode step.
    constexpr int layers = 6;
    auto weight = gguf_vector_weight(QType::GGUF_Q5_K, layers * groups * rows, k, 0x6a09e667U);
    const void* bases[layers * groups];
    for (int g = 0; g < layers * groups; ++g) {
        bases[g] = static_cast<const std::uint8_t*>(weight.storage.p) + g * rows * stride;
    }
    DeviceBuffer pointers(sizeof(bases));
    pointers.copy_from_host(bases, sizeof(bases));

    auto x = bf16_buffer(k * max_pairs);
    DeviceBuffer output(layers * rows * max_pairs * sizeof(float));

    struct Call {
        DeviceBuffer routes, activation;
        gguf::MoeRouting routing;
    };

    Call calls[9];
    const std::vector<std::int32_t> widths = {2, 3, 4, 5, 6, 7, 8};
    for (const int t : widths) {
        const int pairs = groups * t;
        auto& call      = calls[t];
        call.activation = DeviceBuffer(gguf::vector_activation_bytes(k, pairs));
        gguf::quantize_vector_activation(static_cast<const __nv_bfloat16*>(x.p), k, pairs, nullptr,
                                         call.activation.p, nullptr);
        std::vector<std::int32_t> routes(groups + 1 + pairs + groups + 1);
        for (int g = 0; g < groups; ++g) {
            routes[g] = g * t;
            for (int j = 0; j < t; ++j) { routes[groups + 1 + g * t + j] = j * groups + g; }
            routes[groups + 1 + pairs + g] = g;
        }
        routes[groups] = pairs;
        routes.back()  = groups;
        call.routes    = DeviceBuffer(routes.size() * sizeof(std::int32_t));
        call.routes.copy_from_host(routes.data(), call.routes.bytes);
        auto& r        = call.routing;
        r.bounds       = static_cast<const std::int32_t*>(call.routes.p);
        r.sorted       = r.bounds + groups + 1;
        r.active       = r.sorted + pairs;
        r.active_count = r.active + groups;
    }
    const Family family{
        key,
        widths,
        [&](int t, cudaStream_t stream) {
            const auto& call = calls[t];
            for (int step = 0; step < layers * 4; ++step) {
                const int l = step % layers;
                const gguf::MoeTable table{static_cast<const void* const*>(pointers.p) + l * groups,
                                           stride, rows, k};
                gguf::MoeOutput out;
                out.f32 = static_cast<float*>(output.p) + l * rows * groups * t;
                if (!gguf::try_grouped_q5(table, groups, t, call.activation.p, out.f32, stream)) {
                    const int chunk = t <= 2 ? 2 : t <= 4 ? 4 : 8;
                    gguf::moe_vector_product(gguf::GgmlType::Q5_K, table, call.routing, groups, 1,
                                             1, call.activation.p, groups * t, out, chunk, stream);
                }
            }
        },
        [&](int t) {
            return std::pair<const void*, std::size_t>{output.p,
                                                       std::size_t(layers) * rows * groups * t};
        },
        [&] { output.fill(0xff); },
        true};
    profile.routes[key] = sweep(family, timer, options);
}

// Ternary Bonsai 2 27B projections, in the launches the model makes: the GDN and attention input
// pairs, the output and down projections with their residual adds, the gate/up and the LM head.
void calibrate_ternary(ops::DeviceRouteProfile& profile, Timer& timer,
                       const CalibrationOptions& options) {
    constexpr std::int32_t hidden = 5120;
    constexpr std::int32_t max_tokens = 192;
    SyntheticWeight gdn_qk      = row_split_weight(QType::T2_G128_FP16, 4096, hidden);
    SyntheticWeight gdn_vz      = row_split_weight(QType::T2_G128_FP16, 12288, hidden);
    SyntheticWeight attn_qk     = row_split_weight(QType::T2_G128_FP16, 7168, hidden);
    SyntheticWeight attn_gv     = row_split_weight(QType::T2_G128_FP16, 7168, hidden);
    SyntheticWeight out_proj    = row_split_weight(QType::T2_G128_FP16, hidden, 6144);
    SyntheticWeight gate_up     = row_split_weight(QType::T2_G128_FP16, 34816, hidden);
    SyntheticWeight down        = row_split_weight(QType::T2_G128_FP16, hidden, 17408);
    SyntheticWeight head        = row_split_weight(QType::T2_G128_FP16, 248320, hidden);
    DeviceBuffer x_hidden       = bf16_buffer(static_cast<std::size_t>(hidden) * max_tokens);
    DeviceBuffer x_mixer        = bf16_buffer(static_cast<std::size_t>(6144) * max_tokens);
    DeviceBuffer x_intermediate = bf16_buffer(static_cast<std::size_t>(17408) * max_tokens);
    DeviceBuffer qkv            = bf16_buffer(static_cast<std::size_t>(10240) * max_tokens);
    DeviceBuffer z              = bf16_buffer(static_cast<std::size_t>(6144) * max_tokens);
    DeviceBuffer q              = bf16_buffer(static_cast<std::size_t>(6144) * max_tokens);
    DeviceBuffer gate           = bf16_buffer(static_cast<std::size_t>(6144) * max_tokens);
    DeviceBuffer k              = bf16_buffer(static_cast<std::size_t>(1024) * max_tokens);
    DeviceBuffer v              = bf16_buffer(static_cast<std::size_t>(1024) * max_tokens);
    DeviceBuffer residual       = bf16_buffer(static_cast<std::size_t>(hidden) * max_tokens);
    DeviceBuffer wide           = bf16_buffer(static_cast<std::size_t>(34816) * max_tokens);
    DeviceBuffer logits         = bf16_buffer(static_cast<std::size_t>(248320) * 16);
    WorkspaceArena workspace(256ULL << 20);

    const auto tensor = [](DeviceBuffer& buffer, std::int32_t rows, std::int32_t cols) {
        return Tensor(buffer.p, DType::BF16, {rows, cols});
    };
    const auto gdn_pair = [&](std::int32_t cols, cudaStream_t stream) {
        auto scope        = workspace.scope();
        Tensor x          = tensor(x_hidden, hidden, cols);
        Tensor qkv_plane  = tensor(qkv, 10240, cols);
        Tensor z_plane    = tensor(z, 6144, cols);
        const auto active = ops::detail::t2_a8_quantize(x, workspace, stream);
        ops::detail::t2_a8_project_split_pair(active, {gdn_qk.weight, qkv_plane, 0, 4096, qkv_plane, 0},
                                              {gdn_vz.weight, qkv_plane, 4096, 6144, z_plane, 0},
                                              stream);
    };
    const auto attn_pair = [&](std::int32_t cols, cudaStream_t stream) {
        auto scope        = workspace.scope();
        Tensor x          = tensor(x_hidden, hidden, cols);
        Tensor q_plane    = tensor(q, 6144, cols);
        Tensor gate_plane = tensor(gate, 6144, cols);
        Tensor k_plane    = tensor(k, 1024, cols);
        Tensor v_plane    = tensor(v, 1024, cols);
        const auto active = ops::detail::t2_a8_quantize(x, workspace, stream);
        ops::detail::t2_a8_project_split_pair(active, {attn_qk.weight, q_plane, 0, 6144, k_plane, 0},
                                              {attn_gv.weight, gate_plane, 0, 6144, v_plane, 0},
                                              stream);
    };
    const auto out_add = [&](std::int32_t cols, cudaStream_t stream) {
        Tensor x   = tensor(x_mixer, 6144, cols);
        Tensor res = tensor(residual, hidden, cols);
        ops::detail::t2_a8_linear_add(x, out_proj.weight, res, workspace, stream);
    };
    const auto gate_up_linear = [&](std::int32_t cols, cudaStream_t stream) {
        Tensor x   = tensor(x_hidden, hidden, cols);
        Tensor out = tensor(wide, 34816, cols);
        ops::detail::t2_a8_linear(x, gate_up.weight, out, workspace, stream);
    };
    const auto down_add = [&](std::int32_t cols, cudaStream_t stream) {
        Tensor x   = tensor(x_intermediate, 17408, cols);
        Tensor res = tensor(residual, hidden, cols);
        ops::detail::t2_a8_linear_add(x, down.weight, res, workspace, stream);
    };
    const auto head_linear = [&](std::int32_t cols, cudaStream_t stream) {
        Tensor x   = tensor(x_hidden, hidden, cols);
        Tensor out = tensor(logits, 248320, cols);
        ops::detail::t2_a8_linear(x, head.weight, out, workspace, stream);
    };

    DeviceBuffer residual_pristine = bf16_buffer(static_cast<std::size_t>(hidden) * max_tokens);
    const auto view = [](DeviceBuffer& buffer, std::size_t rows) {
        return [&buffer, rows](std::int32_t cols) {
            return std::pair<const void*, std::size_t>{buffer.p, rows * static_cast<std::size_t>(cols)};
        };
    };
    const auto reset_residual = [&]() {
        CUDA_CHECK(ninfer::copy_and_wait(residual.p, residual_pristine.p, residual.bytes,
                                         cudaMemcpyDeviceToDevice));
    };
    // The decode widths of up to 64 requests: past 32 the candidates are the 64-column schedules.
    std::vector<std::int32_t> widths = decode_widths();
    widths.insert(widths.end(), {40, 48, 56, 64});
    const std::vector<Family> families = {
        {"t2_i8_small/4096+12288x5120", widths, gdn_pair, view(qkv, 10240), {}},
        {"t2_i8_small/7168+7168x5120", widths, attn_pair, view(q, 6144), {}},
        {"t2_i8_small/5120x6144", widths, out_add, view(residual, hidden), reset_residual},
        {"t2_i8_small/34816x5120", widths, gate_up_linear, view(wide, 34816), {}},
        {"t2_i8_small/5120x17408", widths, down_add, view(residual, hidden), reset_residual},
        {"t2_i8_small/248320x5120", {1, 2, 3, 4, 5, 6, 7, 8, 12, 16}, head_linear,
         view(logits, 248320), {}},
        {"t2_i8_route",
         {16, 24, 32, 48, 64, 96, 128, 160, 192},
         [&](std::int32_t cols, cudaStream_t stream) {
             gdn_pair(cols, stream);
             out_add(cols, stream);
             gate_up_linear(cols, stream);
             down_add(cols, stream);
         },
         view(wide, 34816),
         reset_residual},
    };
    for (const Family& family : families) {
        auto bands = sweep(family, timer, options);
        if (!bands.empty()) {
            profile.routes[family.key] = std::move(bands);
            ops::install_device_route_profile(std::make_shared<const ops::DeviceRouteProfile>(profile));
        }
    }
}

// Qwen3.6/3.8-27B groupwise-int fused projections at their registered shapes.
void calibrate_groupwise(ops::DeviceRouteProfile& profile, Timer& timer,
                         const CalibrationOptions& options) {
    constexpr std::int32_t hidden     = 5120;
    constexpr std::int32_t max_tokens = 64;
    SyntheticWeight attn_qk = row_split_weight(QType::Q4_G64_FP16, 7168, hidden);
    SyntheticWeight attn_gv = row_split_weight(QType::Q5_G64_FP16, 7168, hidden);
    SyntheticWeight gdn_qk  = row_split_weight(QType::Q4_G64_FP16, 4096, hidden);
    SyntheticWeight gdn_vz  = row_split_weight(QType::Q5_G64_FP16, 12288, hidden);
    SyntheticWeight out     = row_split_weight(QType::Q5_G64_FP16, hidden, 6144);
    SyntheticWeight down    = row_split_weight(QType::Q5_G64_FP16, hidden, 17408);
    SyntheticWeight gate_up = row_split_weight(QType::Q4_G64_FP16, 34816, hidden);
    SyntheticWeight out_q4            = row_split_weight(QType::Q4_G64_FP16, hidden, 6144);
    SyntheticWeight down_q4           = row_split_weight(QType::Q4_G64_FP16, hidden, 17408);
    SyntheticWeight head_q6           = row_split_weight(QType::Q6_G64_FP16, 248320, hidden);
    DeviceBuffer x_hidden       = bf16_buffer(static_cast<std::size_t>(hidden) * max_tokens);
    DeviceBuffer x_mixer        = bf16_buffer(static_cast<std::size_t>(6144) * max_tokens);
    DeviceBuffer x_intermediate = bf16_buffer(static_cast<std::size_t>(17408) * max_tokens);
    DeviceBuffer q              = bf16_buffer(static_cast<std::size_t>(6144) * max_tokens);
    DeviceBuffer gate           = bf16_buffer(static_cast<std::size_t>(6144) * max_tokens);
    DeviceBuffer k              = bf16_buffer(static_cast<std::size_t>(1024) * max_tokens);
    DeviceBuffer v              = bf16_buffer(static_cast<std::size_t>(1024) * max_tokens);
    DeviceBuffer qkv            = bf16_buffer(static_cast<std::size_t>(10240) * max_tokens);
    DeviceBuffer z              = bf16_buffer(static_cast<std::size_t>(6144) * max_tokens);
    DeviceBuffer residual       = bf16_buffer(static_cast<std::size_t>(hidden) * max_tokens);
    DeviceBuffer swiglu_out     = bf16_buffer(static_cast<std::size_t>(17408) * max_tokens);
    DeviceBuffer logits         = bf16_buffer(static_cast<std::size_t>(248320) * 32);
    WorkspaceArena workspace(256ULL << 20);
    const auto tensor = [](DeviceBuffer& buffer, std::int32_t rows, std::int32_t cols) {
        return Tensor(buffer.p, DType::BF16, {rows, cols});
    };
    std::vector<std::int32_t> widths = decode_widths();
    widths.insert(widths.end(), {40, 48, 56, 64});
    DeviceBuffer residual_pristine = bf16_buffer(static_cast<std::size_t>(hidden) * max_tokens);
    const auto view = [](DeviceBuffer& buffer, std::size_t rows) {
        return [&buffer, rows](std::int32_t cols) {
            return std::pair<const void*, std::size_t>{buffer.p, rows * static_cast<std::size_t>(cols)};
        };
    };
    const auto reset_residual = [&]() {
        CUDA_CHECK(ninfer::copy_and_wait(residual.p, residual_pristine.p, residual.bytes,
                                         cudaMemcpyDeviceToDevice));
    };

    const std::vector<Family> families = {
        {"q4_q5_attn_input/5120x6144x1024",
         widths,
         [&](std::int32_t cols, cudaStream_t stream) {
             Tensor x = tensor(x_hidden, hidden, cols);
             Tensor qp = tensor(q, 6144, cols), gp = tensor(gate, 6144, cols);
             Tensor kp = tensor(k, 1024, cols), vp = tensor(v, 1024, cols);
             ops::detail::q4_q5_attn_input_dispatch(x, attn_qk.weight, attn_gv.weight, qp, gp, kp, vp,
                                                    stream);
         },
         view(q, 6144),
         {}},
        {"q4_q5_gdn_input/5120x4096x12288",
         widths,
         [&](std::int32_t cols, cudaStream_t stream) {
             Tensor x  = tensor(x_hidden, hidden, cols);
             Tensor qp = tensor(qkv, 10240, cols), zp = tensor(z, 6144, cols);
             ops::detail::q4_q5_gdn_input_dispatch(x, gdn_qk.weight, gdn_vz.weight, qp, zp, stream);
         },
         view(qkv, 10240),
         {}},
        {"q5_linear_add/5120x6144",
         widths,
         [&](std::int32_t cols, cudaStream_t stream) {
             Tensor x = tensor(x_mixer, 6144, cols), res = tensor(residual, hidden, cols);
             ops::detail::q5_linear_add_dispatch(x, out.weight, res, workspace, stream);
         },
         view(residual, hidden),
         reset_residual},
        {"q5_linear_add/5120x17408",
         widths,
         [&](std::int32_t cols, cudaStream_t stream) {
             Tensor x = tensor(x_intermediate, 17408, cols), res = tensor(residual, hidden, cols);
             ops::detail::q5_linear_add_dispatch(x, down.weight, res, workspace, stream);
         },
         view(residual, hidden),
         reset_residual},
        {"q4_linear_swiglu/34816x17408x5120",
         widths,
         [&](std::int32_t cols, cudaStream_t stream) {
             Tensor x = tensor(x_hidden, hidden, cols), o = tensor(swiglu_out, 17408, cols);
             ops::detail::q4_linear_swiglu_dispatch(x, gate_up.weight, o, workspace, stream);
         },
         view(swiglu_out, 17408),
         {}},
        {"q4_linear_add/5120x6144",
         decode_widths(),
         [&](std::int32_t cols, cudaStream_t stream) {
             Tensor x = tensor(x_mixer, 6144, cols), res = tensor(residual, hidden, cols);
             ops::detail::select_q4_linear_add(hidden, 6144, cols)(x, out_q4.weight, res, stream);
         },
         view(residual, hidden),
         reset_residual},
        {"q4_linear_add/5120x17408",
         decode_widths(),
         [&](std::int32_t cols, cudaStream_t stream) {
             Tensor x = tensor(x_intermediate, 17408, cols), res = tensor(residual, hidden, cols);
             ops::detail::select_q4_linear_add(hidden, 17408, cols)(x, down_q4.weight, res, stream);
         },
         view(residual, hidden),
         reset_residual},
        {"q6_head/248320x5120",
         decode_widths(),
         [&](std::int32_t cols, cudaStream_t stream) {
             Tensor x = tensor(x_hidden, hidden, cols), o = tensor(logits, 248320, cols);
             ops::linear(x, head_q6.weight, o, stream);
         },
         view(logits, 248320),
         {}},
    };
    // Upstream's move of these projections onto the unified templates, against the routes the
    // families above left: one switch per Op, measured over the widths its fused launches serve.
    const auto widths_to = [&](std::int32_t last) {
        std::vector<std::int32_t> out;
        for (const std::int32_t width : widths) {
            if (width <= last) { out.push_back(width); }
        }
        return out;
    };
    const std::vector<Family> unified_families = {
        {"unified/q4_q5_attn_input",
         widths_to(12),
         families[0].run,
         families[0].output,
         {}},
        {"unified/q4_q5_gdn_input",
         widths_to(15),
         families[1].run,
         families[1].output,
         {}},
        {"unified/q5_linear_add/5120x6144",
         widths,
         families[2].run,
         families[2].output,
         families[2].reset},
        {"unified/q5_linear_add/5120x17408",
         widths,
         families[3].run,
         families[3].output,
         families[3].reset},
        {"unified/q4_linear_swiglu",
         widths_to(32),
         families[4].run,
         families[4].output,
         {}},
        {"unified/q4_linear_add",
         widths,
         [&](std::int32_t cols, cudaStream_t stream) {
             Tensor x = tensor(x_mixer, 6144, cols), res = tensor(residual, hidden, cols);
             ops::detail::select_q4_linear_add(hidden, 6144, cols)(x, out_q4.weight, res, stream);
         },
         view(residual, hidden),
         reset_residual},
    };
    for (const auto* set : {&families, &unified_families}) {
        // A card that cannot select the unified table has no switch onto it to measure.
        if (set == &unified_families && !ops::detail::unified_linear_routes_here()) { continue; }
        for (const Family& family : *set) {
            auto bands = sweep(family, timer, options);
            if (!bands.empty()) {
                profile.routes[family.key] = std::move(bands);
                ops::install_device_route_profile(
                    std::make_shared<const ops::DeviceRouteProfile>(profile));
            }
        }
    }
}

// The narrow native Q6 head of Qwen4-35B-A3B. Allocate its weights after the 5120-wide sweep.
void calibrate_q6_head_2048(ops::DeviceRouteProfile& profile, Timer& timer,
                            const CalibrationOptions& options) {
    constexpr std::string_view key = "q6_head/248320x2048";
    if (!key.starts_with(options.only)) { return; }
    constexpr int rows = 248320, k = 2048, width = 8;
    SyntheticWeight weight = row_split_weight(QType::Q6_G64_FP16, rows, k);
    DeviceBuffer x         = bf16_buffer(k * width);
    DeviceBuffer out       = bf16_buffer(rows * width);
    const Family family{std::string(key),
                        {1, 2, 3, 4, 5, 6, 7, 8},
                        [&](std::int32_t cols, cudaStream_t stream) {
                            const Tensor input(x.p, DType::BF16, {k, cols});
                            Tensor output(out.p, DType::BF16, {rows, cols});
                            ops::linear(input, weight.weight, output, stream);
                        },
                        [&](std::int32_t cols) {
                            return std::pair<const void*, std::size_t>{out.p,
                                                                       std::size_t(rows) * cols};
                        },
                        {}};
    auto bands = sweep(family, timer, options);
    if (!bands.empty()) {
        profile.routes[family.key] = std::move(bands);
        ops::install_device_route_profile(std::make_shared<const ops::DeviceRouteProfile>(profile));
    }
}

// The NVFP4 fused projections: the A16 chain choice under the four `unified/nvfp4_*` keys, and the
// mainloop choice of the int8 family under the four `nvfp4_int8_*` keys (--nvfp4-w4a8-int). Both
// families are measured through the same dispatch the serving call takes, so the route table under
// test decides the kernel in both arms.
//
// Under A16Only every chain is registered at every width a fused launch serves, so the A16 keys
// are a W4A16 chain choice and nothing else: the own chain's per-width kernels against the unified
// chain's own, which is a 32-token tiling loop against one launch at prefill widths and two
// distinct small-T kernel families below them. Past 16 columns both chains resolve to the same wide
// fused A16 MMA kernel, so the SwiGLU A16 key stops there: above it there is no switch to measure.
// The int8 keys cover every width -- that family pads rather than stopping at 16.
void calibrate_nvfp4_fused(ops::DeviceRouteProfile& profile, Timer& timer,
                           const CalibrationOptions& options) {
    // A card that cannot select the unified table has no switch onto it to measure.
    if (!ops::detail::unified_linear_routes_here()) { return; }
    constexpr std::int32_t hidden     = 5120;
    constexpr std::int32_t max_tokens = 1024;
    SyntheticWeight attn     = block_scale_nvfp4_weight(14336, hidden);
    SyntheticWeight gdn      = block_scale_nvfp4_weight(16384, hidden);
    SyntheticWeight out_proj = block_scale_nvfp4_weight(hidden, 6144);
    SyntheticWeight down     = block_scale_nvfp4_weight(hidden, 17408);
    SyntheticWeight gate_up  = block_scale_nvfp4_weight(34816, hidden);
    DeviceBuffer x_hidden   = bf16_buffer(static_cast<std::size_t>(hidden) * max_tokens);
    DeviceBuffer x_mixer    = bf16_buffer(static_cast<std::size_t>(6144) * max_tokens);
    DeviceBuffer x_inter    = bf16_buffer(static_cast<std::size_t>(17408) * max_tokens);
    DeviceBuffer q          = bf16_buffer(static_cast<std::size_t>(6144) * max_tokens);
    DeviceBuffer gate       = bf16_buffer(static_cast<std::size_t>(6144) * max_tokens);
    DeviceBuffer k_plane    = bf16_buffer(static_cast<std::size_t>(1024) * max_tokens);
    DeviceBuffer v_plane    = bf16_buffer(static_cast<std::size_t>(1024) * max_tokens);
    DeviceBuffer qkv        = bf16_buffer(static_cast<std::size_t>(10240) * max_tokens);
    DeviceBuffer z_plane    = bf16_buffer(static_cast<std::size_t>(6144) * max_tokens);
    DeviceBuffer residual   = bf16_buffer(static_cast<std::size_t>(hidden) * max_tokens);
    DeviceBuffer swiglu_out = bf16_buffer(static_cast<std::size_t>(17408) * max_tokens);
    // The row feeding an input projection is the RMSNorm of the residual, and the int8 route can
    // fold that norm into its own quantise pass. Both halves of the comparison therefore need the
    // norm's weight and the BF16 row the non-folding arm writes.
    DeviceBuffer norm_weight        = bf16_buffer(static_cast<std::size_t>(hidden));
    DeviceBuffer x_normed           = bf16_buffer(static_cast<std::size_t>(hidden) * max_tokens);
    constexpr float kNormEps        = 1e-6F;
    WorkspaceArena workspace(256ULL << 20);

    const auto tensor = [](DeviceBuffer& buffer, std::int32_t rows, std::int32_t cols) {
        return Tensor(buffer.p, DType::BF16, {rows, cols});
    };
    const auto view = [](DeviceBuffer& buffer, std::size_t rows) {
        return [&buffer, rows](std::int32_t cols) {
            return std::pair<const void*, std::size_t>{buffer.p,
                                                       rows * static_cast<std::size_t>(cols)};
        };
    };
    DeviceBuffer residual_pristine = bf16_buffer(static_cast<std::size_t>(hidden) * max_tokens);
    const auto reset_residual      = [&]() {
        CUDA_CHECK(ninfer::copy_and_wait(residual.p, residual_pristine.p, residual.bytes,
                                         cudaMemcpyDeviceToDevice));
    };

    const auto attn_run = [&](ops::LinearPolicy policy, std::int32_t cols, cudaStream_t stream) {
        auto scope      = workspace.scope();
        Tensor q_out    = tensor(q, 6144, cols);
        Tensor gate_out = tensor(gate, 6144, cols);
        Tensor k_out    = tensor(k_plane, 1024, cols);
        Tensor v_out    = tensor(v_plane, 1024, cols);
        // Under the int8 policy the timed region is the edge: if the fused entry is eligible under
        // the route state this candidate is timed in it runs, otherwise the standalone rmsnorm is
        // issued first. Both arms are charged for what they really pay, and an A16 arm is a bare
        // projection because both of its sides pay the same norm.
        if (policy == ops::LinearPolicy::AllowNvfp4Int8) {
            Tensor normed = tensor(x_normed, hidden, cols);
            if (ops::attn_input_proj_fused_rmsnorm_int8_eligible(attn.weight, policy, cols)) {
                ops::attn_input_proj_fused_rmsnorm_int8(tensor(residual, hidden, cols),
                                                        tensor(norm_weight, hidden, 1), kNormEps,
                                                        attn.weight, q_out, gate_out, k_out, v_out,
                                                        policy, workspace, stream);
                return;
            }
            ops::rmsnorm(tensor(residual, hidden, cols), tensor(norm_weight, hidden, 1), kNormEps,
                         true, normed, stream);
            ops::detail::nvfp4_attn_input_dispatch(normed, attn.weight, q_out, gate_out, k_out,
                                                   v_out, policy, &workspace, stream);
            return;
        }
        ops::detail::nvfp4_attn_input_dispatch(tensor(x_hidden, hidden, cols), attn.weight, q_out,
                                               gate_out, k_out, v_out, policy, &workspace, stream);
    };
    const auto gdn_run = [&](ops::LinearPolicy policy, std::int32_t cols, cudaStream_t stream) {
        auto scope     = workspace.scope();
        Tensor x       = tensor(x_hidden, hidden, cols);
        Tensor qkv_out = tensor(qkv, 10240, cols);
        Tensor z_out   = tensor(z_plane, 6144, cols);
        ops::detail::nvfp4_gdn_input_dispatch(x, gdn.weight, qkv_out, z_out, policy, &workspace,
                                              stream);
    };
    // One key steers both residual adds, so a run exercises the pair the way a layer does.
    const auto add_run = [&](ops::LinearPolicy policy, std::int32_t cols, cudaStream_t stream) {
        auto scope = workspace.scope();
        Tensor x   = tensor(x_mixer, 6144, cols);
        Tensor res = tensor(residual, hidden, cols);
        ops::detail::nvfp4_linear_add_dispatch(x, out_proj.weight, res, policy, workspace, stream);
        Tensor x2   = tensor(x_inter, 17408, cols);
        Tensor res2 = tensor(residual, hidden, cols);
        ops::detail::nvfp4_linear_add_dispatch(x2, down.weight, res2, policy, workspace, stream);
    };
    const auto swiglu_run = [&](ops::LinearPolicy policy, std::int32_t cols,
                                cudaStream_t stream) {
        auto scope = workspace.scope();
        Tensor o   = tensor(swiglu_out, 17408, cols);
        if (policy == ops::LinearPolicy::AllowNvfp4Int8) {
            Tensor normed = tensor(x_normed, hidden, cols);
            if (ops::linear_swiglu_fused_rmsnorm_int8_eligible(gate_up.weight, policy, cols)) {
                ops::linear_swiglu_fused_rmsnorm_int8(tensor(residual, hidden, cols),
                                                      tensor(norm_weight, hidden, 1), kNormEps,
                                                      gate_up.weight, o, policy, workspace, stream);
                return;
            }
            ops::rmsnorm(tensor(residual, hidden, cols), tensor(norm_weight, hidden, 1), kNormEps,
                         true, normed, stream);
            ops::detail::nvfp4_linear_swiglu_dispatch(normed, gate_up.weight, o, policy, workspace,
                                                      stream);
            return;
        }
        ops::detail::nvfp4_linear_swiglu_dispatch(tensor(x_hidden, hidden, cols), gate_up.weight, o,
                                                  policy, workspace, stream);
    };

    // The decode step, the speculative verify widths, the small-T band, and the prefill chunks a
    // 27B serves: the bands a profile stores have to answer all of them.
    const std::vector<std::int32_t> widths = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 12, 14,
                                              16, 20, 24, 28, 32, 48, 64, 96, 128, 256, 512, 1024};
    const std::vector<std::int32_t> small_t_widths = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16};
    const auto bind_policy = [](const auto& run, ops::LinearPolicy policy) {
        return std::function<void(std::int32_t, cudaStream_t)>(
            [&run, policy](std::int32_t cols, cudaStream_t stream) { run(policy, cols, stream); });
    };
    const std::vector<Family> families = {
        {"unified/nvfp4_attn_input", widths, bind_policy(attn_run, ops::LinearPolicy::A16Only),
         view(q, 6144), {}},
        {"unified/nvfp4_gdn_input", widths, bind_policy(gdn_run, ops::LinearPolicy::A16Only),
         view(qkv, 10240), {}},
        {"unified/nvfp4_linear_add", widths, bind_policy(add_run, ops::LinearPolicy::A16Only),
         view(residual, hidden), reset_residual},
        {"unified/nvfp4_linear_swiglu", small_t_widths,
         bind_policy(swiglu_run, ops::LinearPolicy::A16Only), view(swiglu_out, 17408), {}},
    };
    // The int8 family's own four keys: the same weights and buffers, only the policy differs, so
    // the sweep measures which chain's int8 mainloop answers at each width.
    const std::vector<Family> int8_families = {
        {"nvfp4_int8/attn_input", widths,
         bind_policy(attn_run, ops::LinearPolicy::AllowNvfp4Int8), view(q, 6144), {}},
        {"nvfp4_int8/gdn_input", widths,
         bind_policy(gdn_run, ops::LinearPolicy::AllowNvfp4Int8), view(qkv, 10240), {}},
        {"nvfp4_int8/linear_add", widths,
         bind_policy(add_run, ops::LinearPolicy::AllowNvfp4Int8), view(residual, hidden),
         reset_residual},
        {"nvfp4_int8/linear_swiglu", widths,
         bind_policy(swiglu_run, ops::LinearPolicy::AllowNvfp4Int8), view(swiglu_out, 17408), {}},
    };
    for (const auto* set : {&families, &int8_families}) {
        for (const Family& family : *set) {
            auto bands = sweep(family, timer, options);
            if (!bands.empty()) {
                profile.routes[family.key] = std::move(bands);
                ops::install_device_route_profile(
                    std::make_shared<const ops::DeviceRouteProfile>(profile));
            }
        }
    }
}

// The runtime-shape NVFP4 products (ops/linear/nvfp4/nvfp4_general_routes.h) with the FP32 output
// their callers read. A candidate must give the compiled route's bits.
void calibrate_nvfp4_general(ops::DeviceRouteProfile& profile, Timer& timer,
                             const CalibrationOptions& options) {
    const auto wanted = [&](std::string_view key) { return key.starts_with(options.only); };
    for (const auto& shape : ops::detail::kNvfp4GeneralShapes) {
        const bool prefill = ops::detail::nvfp4_general_measures_prefill(shape);
        if (!wanted(shape.mid) && !(prefill && wanted(shape.prefill))) { continue; }
        const int most           = prefill ? 4096 : 64;
        SyntheticWeight weight   = block_scale_nvfp4_weight(shape.rows, shape.k);
        const DeviceBuffer input = bf16_buffer(std::size_t(shape.k) * most);
        const DeviceBuffer output(std::size_t(shape.rows) * most * sizeof(float));
        const auto run = [&](std::int32_t cols, cudaStream_t stream) {
            const Tensor x(input.p, DType::BF16, {shape.k, cols});
            Tensor out(output.p, DType::FP32, {shape.rows, cols});
            ops::detail::nvfp4_general_a16(x, weight.weight, out, stream);
        };
        const auto result = [&](std::int32_t cols) {
            return std::pair<const void*, std::size_t>{output.p, std::size_t(shape.rows) * cols};
        };
        std::vector<Family> families = {{std::string(shape.mid), {24, 32, 40, 48, 56, 64}, run,
                                         result, {}, true}};
        if (prefill) {
            families.push_back({std::string(shape.prefill), {256, 512, 1024, 2048, 4096}, run,
                                result, {}, true});
        }
        for (const Family& family : families) {
            auto bands = sweep(family, timer, options);
            if (bands.empty()) { continue; }
            profile.routes[family.key] = std::move(bands);
            ops::install_device_route_profile(
                std::make_shared<const ops::DeviceRouteProfile>(profile));
        }
    }
}

// The packed INT4 products (ops/linear/q4/fractional.h) at the gate/up projection of Muse Glimmer.
// A candidate must give the compiled route's bits.
void calibrate_fractional_q4(ops::DeviceRouteProfile& profile, Timer& timer,
                             const CalibrationOptions& options) {
    const auto wanted = [&](std::string_view key) { return key.starts_with(options.only); };
    if (!wanted(ops::detail::kFractionalQ4VectorRoute) &&
        !wanted(ops::detail::kFractionalQ4MatrixRoute)) {
        return;
    }
    constexpr std::int32_t rows = 39936, k = 6656, most = 16;
    SyntheticWeight weight = fractional_q4_weight(rows, k);
    const DeviceBuffer input = bf16_buffer(std::size_t(k) * most);
    const DeviceBuffer output(std::size_t(rows) * most * sizeof(float));
    const auto run = [&](std::int32_t cols, cudaStream_t stream) {
        const Tensor x(input.p, DType::BF16, {k, cols});
        Tensor out(output.p, DType::FP32, {rows, cols});
        ops::linear(x, weight.weight, out, stream);
    };
    const auto result = [&](std::int32_t cols) {
        return std::pair<const void*, std::size_t>{output.p, std::size_t(rows) * cols};
    };
    const bool tensor_cores = ops::current_device_compute_capability() >= 80;
    std::vector<Family> families = {
        {std::string(ops::detail::kFractionalQ4VectorRoute),
         tensor_cores ? std::vector<std::int32_t>{1} : std::vector<std::int32_t>{1, 8, 16}, run,
         result, {}, true}};
    if (tensor_cores) {
        families.push_back({std::string(ops::detail::kFractionalQ4MatrixRoute), {4, 8, 12, 16}, run,
                            result, {}, true});
    }
    for (const Family& family : families) {
        auto bands = sweep(family, timer, options);
        if (bands.empty()) { continue; }
        profile.routes[family.key] = std::move(bands);
        ops::install_device_route_profile(std::make_shared<const ops::DeviceRouteProfile>(profile));
    }
}

// The cuBLAS prefill route's width gate (--prefill-cublas) per Op, through the public Ops under
// AllowPrefillCublas, at the 27B's registered shapes. Each Op is timed twice: at widths the integer
// A8 mainloop cannot take, where the A16 mainloop is the alternative, and at multiples of its
// 128-column tile under the `/a8` key. Widths start past the decode floor
// (kCublasPrefillFloorTokens) and stop where the route wins on every card measured; past them the
// compiled gate answers. One width sits just below that gate, so no band of compiled answers
// spans it: such a band would hand the widths before the gate the answer measured past it.
void calibrate_cublas_prefill(ops::DeviceRouteProfile& profile, Timer& timer,
                              const CalibrationOptions& options) {
    constexpr ops::LinearPolicy policy             = ops::LinearPolicy::AllowPrefillCublas;
    constexpr std::int32_t hidden                  = 5120;
    const std::vector<std::int32_t> other_widths   = {
        136, 200, 264, 328, 400, 464, ops::kCublasPrefillMinTokens - 1, 600, 776, 1000, 1500};
    const std::vector<std::int32_t> aligned_widths = {256, 384, 512, 640, 768, 1024, 1536, 2048};
    const std::int32_t max_tokens                  = aligned_widths.back();
    const std::int32_t first_tokens                = ops::kCublasPrefillFloorTokens + 1;
    if (!options.only.empty() && std::string_view("w4_cublas/").rfind(options.only, 0) != 0 &&
        options.only.rfind("w4_cublas/", 0) != 0) {
        return;
    }
    SyntheticWeight gate_up = row_split_weight(QType::Q4_G64_FP16, 34816, hidden);
    SyntheticWeight down    = row_split_weight(QType::Q5_G64_FP16, hidden, 17408);
    SyntheticWeight out     = row_split_weight(QType::Q5_G64_FP16, hidden, 6144);
    SyntheticWeight gdn_qk  = row_split_weight(QType::Q4_G64_FP16, 4096, hidden);
    SyntheticWeight gdn_vz  = row_split_weight(QType::Q5_G64_FP16, 12288, hidden);
    SyntheticWeight attn_qk = row_split_weight(QType::Q4_G64_FP16, 7168, hidden);
    SyntheticWeight attn_gv = row_split_weight(QType::Q5_G64_FP16, 7168, hidden);
    const auto columns      = [&](std::int32_t rows) {
        return bf16_buffer(static_cast<std::size_t>(rows) * max_tokens);
    };
    DeviceBuffer x_hidden          = columns(hidden);
    DeviceBuffer x_mixer           = columns(6144);
    DeviceBuffer x_intermediate    = columns(17408);
    DeviceBuffer swiglu_out        = columns(17408);
    DeviceBuffer residual          = columns(hidden);
    DeviceBuffer residual_pristine = columns(hidden);
    DeviceBuffer qkv               = columns(10240);
    DeviceBuffer z                 = columns(6144);
    DeviceBuffer q                 = columns(6144);
    DeviceBuffer gate              = columns(6144);
    DeviceBuffer k                 = columns(1024);
    DeviceBuffer v                 = columns(1024);
    // Every family's widest claimant over the measured widths, the route forced on from the floor.
    std::size_t workspace_bytes = 256;
    const auto reserve = [&](const ops::detail::CublasPrefillFamily& family, auto capacity) {
        const ops::DeviceRouteForce force(std::string(family.key), "on");
        workspace_bytes = std::max(workspace_bytes, capacity(first_tokens, max_tokens));
    };
    reserve(ops::detail::kCublasGateUp, [&](std::int32_t lo, std::int32_t hi) {
        return ops::linear_swiglu_workspace_capacity_bytes(QType::Q4_G64_FP16, 34816, hidden,
                                                           policy, lo, hi);
    });
    reserve(ops::detail::kCublasDown, [&](std::int32_t lo, std::int32_t hi) {
        return ops::linear_add_workspace_capacity_bytes(QType::Q5_G64_FP16, hidden, 17408, policy,
                                                        lo, hi);
    });
    reserve(ops::detail::kCublasOut, [&](std::int32_t lo, std::int32_t hi) {
        return ops::linear_add_workspace_capacity_bytes(QType::Q5_G64_FP16, hidden, 6144, policy,
                                                        lo, hi);
    });
    reserve(ops::detail::kCublasGdnInput, [&](std::int32_t lo, std::int32_t hi) {
        return ops::gdn_input_proj_split_workspace_capacity_bytes(
            QType::Q4_G64_FP16, 4096, QType::Q5_G64_FP16, 12288, hidden, policy, lo, hi);
    });
    reserve(ops::detail::kCublasAttnInput, [&](std::int32_t lo, std::int32_t hi) {
        return ops::attn_input_proj_split_workspace_capacity_bytes(
            QType::Q4_G64_FP16, 7168, QType::Q5_G64_FP16, 7168, hidden, policy, lo, hi);
    });
    WorkspaceArena workspace(workspace_bytes);
    const auto tensor = [](DeviceBuffer& buffer, std::int32_t rows, std::int32_t cols) {
        return Tensor(buffer.p, DType::BF16, {rows, cols});
    };
    const auto view = [](DeviceBuffer& buffer, std::size_t rows) {
        return [&buffer, rows](std::int32_t cols) {
            return std::pair<const void*, std::size_t>{buffer.p,
                                                       rows * static_cast<std::size_t>(cols)};
        };
    };
    const auto reset_residual = [&]() {
        CUDA_CHECK(ninfer::copy_and_wait(residual.p, residual_pristine.p, residual.bytes,
                                         cudaMemcpyDeviceToDevice));
    };
    const auto run_gate_up = [&](std::int32_t cols, cudaStream_t stream) {
        Tensor x = tensor(x_hidden, hidden, cols), o = tensor(swiglu_out, 17408, cols);
        ops::linear_swiglu(x, gate_up.weight, o, policy, workspace, stream);
    };
    const auto run_add = [&](DeviceBuffer& input, std::int32_t k_rows, SyntheticWeight& weight) {
        return [&, k_rows](std::int32_t cols, cudaStream_t stream) {
            Tensor x = tensor(input, k_rows, cols), res = tensor(residual, hidden, cols);
            ops::linear_add(x, weight.weight, res, policy, workspace, stream);
        };
    };
    const auto run_gdn = [&](std::int32_t cols, cudaStream_t stream) {
        Tensor x  = tensor(x_hidden, hidden, cols);
        Tensor qp = tensor(qkv, 10240, cols), zp = tensor(z, 6144, cols);
        ops::gdn_input_proj(x, gdn_qk.weight, gdn_vz.weight, qp, zp, policy, workspace, stream);
    };
    const auto run_attn = [&](std::int32_t cols, cudaStream_t stream) {
        Tensor x  = tensor(x_hidden, hidden, cols);
        Tensor qp = tensor(q, 6144, cols), gp = tensor(gate, 6144, cols);
        Tensor kp = tensor(k, 1024, cols), vp = tensor(v, 1024, cols);
        ops::attn_input_proj(x, attn_qk.weight, attn_gv.weight, qp, gp, kp, vp, policy, workspace,
                             stream);
    };

    struct Op {
        const ops::detail::CublasPrefillFamily& family;
        std::function<void(std::int32_t, cudaStream_t)> run;
        std::function<std::pair<const void*, std::size_t>(std::int32_t)> output;
        std::function<void()> reset;
    };

    const std::vector<Op> op_list = {
        {ops::detail::kCublasGateUp, run_gate_up, view(swiglu_out, 17408), {}},
        {ops::detail::kCublasDown, run_add(x_intermediate, 17408, down), view(residual, hidden),
         reset_residual},
        {ops::detail::kCublasOut, run_add(x_mixer, 6144, out), view(residual, hidden),
         reset_residual},
        {ops::detail::kCublasGdnInput, run_gdn, view(qkv, 10240), {}},
        {ops::detail::kCublasAttnInput, run_attn, view(q, 6144), {}},
    };
    for (const Op& op : op_list) {
        for (const bool aligned : {false, true}) {
            const Family family{std::string(aligned ? op.family.integer_key : op.family.key),
                                aligned ? aligned_widths : other_widths, op.run, op.output,
                                op.reset};
            auto bands = sweep(family, timer, options);
            if (!bands.empty()) {
                profile.routes[family.key] = std::move(bands);
                ops::install_device_route_profile(
                    std::make_shared<const ops::DeviceRouteProfile>(profile));
            }
        }
    }
}

// The Q8 G32 K-split contractions' 8-column tiles on their four-K-warp form, at every registered
// geometry and decode width, through the Linear Op an MTP head, a DFlash2 drafter or an official
// artifact's head runs. One synthetic weight at a time bounds the memory this takes.
void calibrate_q8_ksplit(ops::DeviceRouteProfile& profile, Timer& timer,
                         const CalibrationOptions& options) {
    constexpr std::int32_t max_tokens      = 8;
    const std::vector<std::int32_t> widths = {1, 2, 3, 4, 5, 6, 7, 8};
    for (const auto& shape :
         {std::pair{6144, 5120}, std::pair{14336, 5120}, std::pair{17408, 5120},
          std::pair{34816, 5120}, std::pair{248320, 5120}, std::pair{5120, 6144},
          std::pair{5120, 10240}, std::pair{5120, 17408}, std::pair{5120, 25600},
          std::pair{2048, 4096}, std::pair{2048, 16384}}) {
        const std::int32_t rows = shape.first;
        const std::int32_t k    = shape.second;
        const std::string key   = "q8_ksplit/" + std::to_string(rows) + "x" + std::to_string(k);
        if (!options.only.empty() && key.rfind(options.only, 0) != 0) { continue; }
        SyntheticWeight weight = row_split_weight(QType::Q8_G32_FP16, rows, k);
        DeviceBuffer x         = bf16_buffer(static_cast<std::size_t>(k) * max_tokens);
        DeviceBuffer out       = bf16_buffer(static_cast<std::size_t>(rows) * max_tokens);
        const Family family{key,
                            widths,
                            [&](std::int32_t cols, cudaStream_t stream) {
                                const Tensor input(x.p, DType::BF16, {k, cols});
                                Tensor output(out.p, DType::BF16, {rows, cols});
                                ops::linear(input, weight.weight, output, stream);
                            },
                            [&](std::int32_t cols) {
                                return std::pair<const void*, std::size_t>{
                                    out.p, static_cast<std::size_t>(rows) *
                                               static_cast<std::size_t>(cols)};
                            },
                            {}};
        auto bands = sweep(family, timer, options);
        if (!bands.empty()) {
            profile.routes[family.key] = std::move(bands);
            ops::install_device_route_profile(
                std::make_shared<const ops::DeviceRouteProfile>(profile));
        }
    }
}

// The INT8-family small-T partial kernel's tiers. A serving process captures its graphs over an
// envelope as wide as the KV capacity, so the tier is chosen per envelope and has to serve every
// depth below it: each envelope is timed at its full depth and at a sixteenth of it.
// The two-stage GDN prefill against the WY/state-passing pipeline at the prompt widths prefill
// takes, for the 27B's 48 value heads and the 35B-A3B's 32 (16 query/key heads each).
void calibrate_linear_attention(ops::DeviceRouteProfile& profile, Timer& timer,
                                const CalibrationOptions& options) {
    constexpr std::int32_t state_dim       = 128;
    constexpr std::int32_t qk_heads        = 16;
    const std::vector<std::int32_t> widths = {16,  32,  48,   64,   96,   128,
                                              256, 512, 1024, 2048, 4096, 8192};
    const std::int32_t max_tokens          = widths.back();
    const float scale                      = 1.0f / std::sqrt(static_cast<float>(state_dim));
    for (const std::int32_t value_heads : {48, 32}) {
        const auto f32_buffer = [](std::size_t elements, float value) {
            DeviceBuffer buffer(std::max<std::size_t>(elements * 4, 256));
            fill_f32_kernel<<<fill_grid(elements), 256>>>(static_cast<float*>(buffer.p), elements,
                                                          value);
            CUDA_CHECK(cudaGetLastError());
            return buffer;
        };
        const std::size_t qk_elements = static_cast<std::size_t>(state_dim) * qk_heads * max_tokens;
        const std::size_t value_elements =
            static_cast<std::size_t>(state_dim) * value_heads * max_tokens;
        const std::size_t gate_elements = static_cast<std::size_t>(value_heads) * max_tokens;
        const std::size_t state_elements =
            static_cast<std::size_t>(state_dim) * state_dim * value_heads;
        DeviceBuffer q         = bf16_buffer(qk_elements);
        DeviceBuffer k         = bf16_buffer(qk_elements);
        DeviceBuffer v         = bf16_buffer(value_elements);
        DeviceBuffer out       = bf16_buffer(value_elements);
        DeviceBuffer g         = f32_buffer(gate_elements, -0.05f);
        DeviceBuffer beta      = f32_buffer(gate_elements, 0.5f);
        DeviceBuffer state_in  = f32_buffer(state_elements, 0.0f);
        DeviceBuffer state_out = f32_buffer(state_elements, 0.0f);
        WorkspaceArena workspace(
            std::max<std::size_t>(ops::gated_delta_net_workspace_capacity_bytes(
                                      qk_heads, value_heads, true, 1, max_tokens),
                                  256));
        const auto run = [&](std::int32_t tokens, cudaStream_t stream) {
            const Tensor qt(q.p, DType::BF16, {state_dim, qk_heads, tokens});
            const Tensor kt(k.p, DType::BF16, {state_dim, qk_heads, tokens});
            const Tensor vt(v.p, DType::BF16, {state_dim, value_heads, tokens});
            const Tensor gt(g.p, DType::FP32, {value_heads, tokens});
            const Tensor bt(beta.p, DType::FP32, {value_heads, tokens});
            const Tensor st_in(state_in.p, DType::FP32, {state_dim, state_dim, value_heads});
            Tensor st_out(state_out.p, DType::FP32, {state_dim, state_dim, value_heads});
            Tensor ot(out.p, DType::BF16, {state_dim, value_heads, tokens});
            ops::gated_delta_net(qt, kt, vt, gt, bt, scale, true, workspace, st_in, st_out, ot,
                                 stream);
        };
        const Family family{"gdn_two_stage/h" + std::to_string(value_heads),
                            widths,
                            run,
                            [&](std::int32_t tokens) {
                                return std::pair<const void*, std::size_t>{
                                    out.p,
                                    static_cast<std::size_t>(state_dim) * value_heads * tokens};
                            },
                            {}};
        auto bands = sweep(family, timer, options);
        if (!bands.empty()) {
            // Past the widest measured prompt both algorithms scale linearly in its chunks.
            bands.back().last          = std::numeric_limits<std::int32_t>::max();
            profile.routes[family.key] = std::move(bands);
            ops::install_device_route_profile(
                std::make_shared<const ops::DeviceRouteProfile>(profile));
        }
    }
}

void calibrate_attention(ops::DeviceRouteProfile& profile, Timer& timer,
                         const CalibrationOptions& options, KvCacheStorage storage,
                         const char* coding) {
    constexpr std::int32_t kLongestEnvelope = 4 * 262144;
    constexpr std::int32_t head_dim = 256;
    constexpr std::int32_t q_heads  = 24;
    constexpr std::int32_t kv_heads = 4;
    const std::vector<std::int32_t> envelopes = {8192, 65536, 262144};
    const std::int32_t max_window            = envelopes.back();
    const PagedKVStorageLayout layout        = paged_kv_storage_layout(storage, head_dim);
    const std::int32_t pages                 = max_window / kPagedKVPageSize;
    const auto plane_bytes = [&](std::int32_t leading, DType dtype) {
        return static_cast<std::size_t>(leading) * kv_heads * kPagedKVPageSize * pages * dtype_size(dtype);
    };
    DeviceBuffer k_pages(plane_bytes(layout.key.data_leading_extent, layout.key.data_dtype));
    DeviceBuffer v_pages(plane_bytes(layout.value.data_leading_extent, layout.value.data_dtype));
    DeviceBuffer k_scale(layout.key.has_scale()
                             ? plane_bytes(layout.key.scale_leading_extent, layout.key.scale_dtype)
                             : 256);
    DeviceBuffer v_scale(layout.value.has_scale()
                             ? plane_bytes(layout.value.scale_leading_extent, layout.value.scale_dtype)
                             : 256);
    fill_random(k_pages.p, k_pages.bytes, 0x1234u);
    fill_random(v_pages.p, v_pages.bytes, 0x5678u);
    // Scales of about 1/64 keep the scores and values in a realistic range.
    fill_u16_kernel<<<fill_grid(k_scale.bytes / 2), 256>>>(static_cast<std::uint16_t*>(k_scale.p),
                                                           k_scale.bytes / 2, 0x2400);
    fill_u16_kernel<<<fill_grid(v_scale.bytes / 2), 256>>>(static_cast<std::uint16_t*>(v_scale.p),
                                                           v_scale.bytes / 2, 0x2400);
    CUDA_CHECK(cudaGetLastError());
    std::vector<std::int32_t> identity(static_cast<std::size_t>(pages));
    for (std::int32_t page = 0; page < pages; ++page) { identity[static_cast<std::size_t>(page)] = page; }
    DeviceBuffer block_table(identity.size() * sizeof(std::int32_t));
    block_table.copy_from_host(identity.data(), block_table.bytes);
    DeviceBuffer q = bf16_buffer(static_cast<std::size_t>(head_dim) * q_heads * 8);
    DeviceBuffer out = bf16_buffer(static_cast<std::size_t>(head_dim) * q_heads * 8);
    DeviceBuffer positions(8 * sizeof(std::int32_t));

    const ops::AttentionHeadGeometry geometry{head_dim, q_heads, kv_heads};
    const auto cache_view = [&](std::int32_t window) {
        const std::int32_t logical = window / kPagedKVPageSize;
        return PagedKVLayerView{
            .k_pages = Tensor(k_pages.p, layout.key.data_dtype,
                              {layout.key.data_leading_extent, kPagedKVPageSize, kv_heads, pages}),
            .v_pages = Tensor(v_pages.p, layout.value.data_dtype,
                              {layout.value.data_leading_extent, kPagedKVPageSize, kv_heads, pages}),
            .k_scale_pages = layout.key.has_scale()
                                 ? Tensor(k_scale.p, layout.key.scale_dtype,
                                          {layout.key.scale_leading_extent, kPagedKVPageSize, kv_heads,
                                           pages})
                                 : Tensor(),
            .v_scale_pages = layout.value.has_scale()
                                 ? Tensor(v_scale.p, layout.value.scale_dtype,
                                          {layout.value.scale_leading_extent, kPagedKVPageSize,
                                           kv_heads, pages})
                                 : Tensor(),
            .block_table  = Tensor(block_table.p, DType::I32, {logical}),
            .head_dim     = head_dim,
            .num_kv_heads = kv_heads,
            .storage      = storage,
        };
    };

    // FP16-accumulated PV per key tile: one 1024-token prompt chunk at 32K and a decode step at 131K.
    if (storage == KvCacheStorage::RotatedInt8KeyInt4ValueGroup64) {
        constexpr std::int32_t chunk = 1024;
        // The fast-kernel comparison runs the chunk the planner aligns to the fast kernel's waves:
        // whole waves of 128-row CTAs are whole waves of the standard kernel's 64-row ones too.
        const std::int32_t wave_chunk =
            ops::causal_softmax_attention_prompt_aligned_chunk(geometry, storage, true, chunk);
        const std::int32_t max_chunk = std::max(chunk, wave_chunk);
        DeviceBuffer prompt_q   = bf16_buffer(static_cast<std::size_t>(head_dim) * q_heads * max_chunk);
        DeviceBuffer prompt_out = bf16_buffer(static_cast<std::size_t>(head_dim) * q_heads * max_chunk);
        DeviceBuffer prompt_positions(max_chunk * sizeof(std::int32_t));
        // The fast kernel's key splits take workspace; size it for the fast kernel too, which the
        // "attn_prompt_fast" sweep below may select.
        const auto prompt_capacity = [&] {
            return ops::causal_softmax_attention_workspace_capacity_bytes(
                geometry, storage, {1, static_cast<std::uint32_t>(max_window)}, 1, 1, max_chunk);
        };
        std::size_t workspace_bytes = prompt_capacity();
        {
            const ops::DeviceRouteForce fast_prompt("attn_prompt_fast", "on");
            workspace_bytes = std::max(workspace_bytes, prompt_capacity());
        }
        WorkspaceArena workspace(std::max<std::size_t>(workspace_bytes, 256));
        const auto run = [&](std::int32_t tokens, std::int32_t depth, cudaStream_t stream) {
            std::vector<std::int32_t> host(static_cast<std::size_t>(tokens));
            for (std::int32_t token = 0; token < tokens; ++token) {
                host[static_cast<std::size_t>(token)] = depth - tokens + token;
            }
            CUDA_CHECK(cudaMemcpyAsync(prompt_positions.p, host.data(),
                                       host.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                       stream));
            Tensor qt(prompt_q.p, DType::BF16, {head_dim, q_heads, tokens});
            Tensor ot(prompt_out.p, DType::BF16, {head_dim, q_heads, tokens});
            Tensor pt(prompt_positions.p, DType::I32, {tokens});
            auto scope = workspace.scope();
            ops::causal_softmax_attention_cached(qt, pt, geometry, 0.0625f, cache_view(max_window),
                                                 {1, static_cast<std::uint32_t>(max_window)},
                                                 workspace, ot, stream);
        };
        const Family family{"attn_pv_f16",
                            {1},
                            [&](std::int32_t, cudaStream_t stream) {
                                run(chunk, 32768, stream);
                                run(1, 131072, stream);
                            },
                            [&](std::int32_t) {
                                return std::pair<const void*, std::size_t>{
                                    prompt_out.p, static_cast<std::size_t>(head_dim) * q_heads};
                            },
                            {}};
        auto bands = sweep(family, timer, options);
        if (!bands.empty()) {
            profile.routes[family.key] = std::move(bands);
            ops::install_device_route_profile(std::make_shared<const ops::DeviceRouteProfile>(profile));
        }
        // A card without the standard INT8 prompt kernel (causal_prompt_i8_standard) runs every
        // INT8-family prompt on the fast one and has neither switch.
        if (ops::detail::causal_prompt_i8_standard_here()) {
            // The standard prompt kernel with each KV head's query heads packed into its tiles, as
            // the PV choice above left it: one 1024-token chunk at 32K and one at 131K of context.
            const Family pack{"attn_pack_gqa",
                              {1},
                              [&](std::int32_t, cudaStream_t stream) {
                                  run(chunk, 32768, stream);
                                  run(chunk, 131072, stream);
                              },
                              [&](std::int32_t) {
                                  return std::pair<const void*, std::size_t>{
                                      prompt_out.p, static_cast<std::size_t>(head_dim) * q_heads};
                              },
                              {}};
            auto pack_bands = sweep(pack, timer, options);
            if (!pack_bands.empty()) {
                profile.routes[pack.key] = std::move(pack_bands);
                ops::install_device_route_profile(
                    std::make_shared<const ops::DeviceRouteProfile>(profile));
            }
            // The fast prompt kernel against the standard one (as the PV and packing choices above
            // left it): one wave-aligned chunk at 32K and one at 131K of context.
            const Family fast{"attn_prompt_fast",
                              {1},
                              [&](std::int32_t, cudaStream_t stream) {
                                  run(wave_chunk, 32768, stream);
                                  run(wave_chunk, 131072, stream);
                              },
                              [&](std::int32_t) {
                                  return std::pair<const void*, std::size_t>{
                                      prompt_out.p, static_cast<std::size_t>(head_dim) * q_heads};
                              },
                              {}};
            auto fast_bands = sweep(fast, timer, options);
            if (!fast_bands.empty()) {
                profile.routes[fast.key] = std::move(fast_bands);
                ops::install_device_route_profile(
                    std::make_shared<const ops::DeviceRouteProfile>(profile));
            }
        }
        // Key splits of the fast prompt kernel (int8/prompt_fast_plan.h) against unsplit launches,
        // where the fast kernel now serves prompts: a 256-token continuation at 32K and 131K of
        // context, where few row blocks leave SMs idle, and a wave-aligned chunk at 131K. The
        // split partials need their own workspace, sized with the fast kernel selected.
        if (ops::detail::causal_attention_prompt_fast_kernel(storage, false)) {
            constexpr std::int32_t kContinuation = 256;
            const ops::CausalAttentionExecutionEnvelope split_envelope{
                1, static_cast<std::uint32_t>(max_window)};
            WorkspaceArena split_workspace(std::max<std::size_t>(
                ops::causal_softmax_attention_workspace_capacity_bytes(
                    geometry, storage, split_envelope, 1, kContinuation, max_chunk),
                256));
            const auto attend = [&](std::int32_t tokens, std::int32_t depth, cudaStream_t stream) {
                std::vector<std::int32_t> host(static_cast<std::size_t>(tokens));
                for (std::int32_t token = 0; token < tokens; ++token) {
                    host[static_cast<std::size_t>(token)] = depth - tokens + token;
                }
                CUDA_CHECK(cudaMemcpyAsync(prompt_positions.p, host.data(),
                                           host.size() * sizeof(std::int32_t),
                                           cudaMemcpyHostToDevice, stream));
                Tensor qt(prompt_q.p, DType::BF16, {head_dim, q_heads, tokens});
                Tensor ot(prompt_out.p, DType::BF16, {head_dim, q_heads, tokens});
                Tensor pt(prompt_positions.p, DType::I32, {tokens});
                auto scope = split_workspace.scope();
                ops::causal_softmax_attention_cached(qt, pt, geometry, 0.0625f,
                                                     cache_view(max_window), split_envelope,
                                                     split_workspace, ot, stream);
            };
            const Family split{"attn_prompt_split",
                               {1},
                               [&](std::int32_t, cudaStream_t stream) {
                                   attend(kContinuation, 32768, stream);
                                   attend(kContinuation, 131072, stream);
                                   attend(wave_chunk, 131072, stream);
                               },
                               [&](std::int32_t) {
                                   return std::pair<const void*, std::size_t>{
                                       prompt_out.p, static_cast<std::size_t>(head_dim) * q_heads};
                               },
                               {}};
            auto split_bands = sweep(split, timer, options);
            if (!split_bands.empty()) {
                profile.routes[split.key] = std::move(split_bands);
                ops::install_device_route_profile(
                    std::make_shared<const ops::DeviceRouteProfile>(profile));
            }
        }
        // Parallel query tiles against the serial chunks for single-row verification: 16 and 32
        // columns (two and four 8-column tiles) at 32K and 131K of context. The serial and the
        // tiled workspaces differ, so the arena takes the larger of the two.
        constexpr std::int32_t kTiledWidth = 32;
        const ops::CausalAttentionExecutionEnvelope verify_envelope{
            .min_visible_keys = 1,
            .max_visible_keys = static_cast<std::uint32_t>(max_window),
            .wide_verification = true,
        };
        const auto verify_capacity = [&] {
            return ops::causal_softmax_attention_workspace_capacity_bytes(
                geometry, storage, verify_envelope, 1, 1, kTiledWidth);
        };
        std::size_t tiled_bytes = verify_capacity();
        {
            auto probe = std::make_shared<ops::DeviceRouteProfile>(profile);
            probe->routes["attn_parallel_tiles"] = {ops::DeviceRouteBand{1, "on"}};
            ops::install_device_route_profile(probe);
            tiled_bytes = std::max(tiled_bytes, verify_capacity());
            ops::install_device_route_profile(
                std::make_shared<const ops::DeviceRouteProfile>(profile));
        }
        WorkspaceArena tiled_workspace(tiled_bytes);
        const auto verify = [&](std::int32_t tokens, std::int32_t depth, cudaStream_t stream) {
            std::vector<std::int32_t> host(static_cast<std::size_t>(tokens));
            for (std::int32_t token = 0; token < tokens; ++token) {
                host[static_cast<std::size_t>(token)] = depth - tokens + token;
            }
            CUDA_CHECK(cudaMemcpyAsync(prompt_positions.p, host.data(),
                                       host.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                       stream));
            Tensor qt(prompt_q.p, DType::BF16, {head_dim, q_heads, tokens});
            Tensor ot(prompt_out.p, DType::BF16, {head_dim, q_heads, tokens});
            Tensor pt(prompt_positions.p, DType::I32, {tokens});
            auto scope = tiled_workspace.scope();
            ops::causal_softmax_attention_cached(qt, pt, geometry, 0.0625f, cache_view(max_window),
                                                 verify_envelope, tiled_workspace, ot, stream);
        };
        const Family tiles{"attn_parallel_tiles",
                           {1},
                           [&](std::int32_t, cudaStream_t stream) {
                               verify(16, 32768, stream);
                               verify(kTiledWidth, 32768, stream);
                               verify(16, 131072, stream);
                               verify(kTiledWidth, 131072, stream);
                           },
                           [&](std::int32_t) {
                               return std::pair<const void*, std::size_t>{
                                   prompt_out.p,
                                   static_cast<std::size_t>(head_dim) * q_heads * kTiledWidth};
                           },
                           {}};
        auto tile_bands = sweep(tiles, timer, options);
        if (!tile_bands.empty()) {
            profile.routes[tiles.key] = std::move(tile_bands);
            ops::install_device_route_profile(std::make_shared<const ops::DeviceRouteProfile>(profile));
        }
    }

    for (std::int32_t width = 1; width <= 8; ++width) {
        const std::size_t workspace_bytes = ops::causal_softmax_attention_workspace_capacity_bytes(
            geometry, storage, {1, static_cast<std::uint32_t>(max_window)}, 1, width, width);
        WorkspaceArena workspace(std::max<std::size_t>(workspace_bytes, 256));
        const auto attend = [&](std::int32_t envelope, std::int32_t depth, cudaStream_t stream) {
            std::vector<std::int32_t> host(static_cast<std::size_t>(width));
            for (std::int32_t token = 0; token < width; ++token) {
                host[static_cast<std::size_t>(token)] = depth - width + token;
            }
            CUDA_CHECK(cudaMemcpyAsync(positions.p, host.data(), host.size() * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice, stream));
            Tensor qt(q.p, DType::BF16, {head_dim, q_heads, width});
            Tensor ot(out.p, DType::BF16, {head_dim, q_heads, width});
            Tensor pt(positions.p, DType::I32, {width});
            const PagedKVLayerView cache = cache_view(envelope);
            auto scope                   = workspace.scope();
            ops::causal_softmax_attention_cached(
                qt, pt, geometry, 0.0625f, cache,
                {1, static_cast<std::uint32_t>(envelope)}, workspace, ot, stream);
        };
        const Family family{
            "attn_i8_small/h24/" + std::string(coding) + "/w" + std::to_string(width), envelopes,
            [&](std::int32_t envelope, cudaStream_t stream) {
                attend(envelope, envelope, stream);
                attend(envelope, std::max(width + 1, envelope / 16), stream);
            },
            [&](std::int32_t) {
                return std::pair<const void*, std::size_t>{
                    out.p, static_cast<std::size_t>(head_dim) * q_heads * width};
            },
            {}};
        auto bands = sweep(family, timer, options);
        if (!bands.empty()) {
            // Past the native window (YaRN, up to four times it) the kernel is as memory-bound as at
            // the widest measured envelope, so that envelope's tier serves those windows too.
            if (bands.back().last == max_window) { bands.back().last = kLongestEnvelope; }
            profile.routes[family.key] = std::move(bands);
            ops::install_device_route_profile(std::make_shared<const ops::DeviceRouteProfile>(profile));
        }
    }
}

} // namespace

ops::DeviceRouteProfile calibrate_device_routes(const CalibrationOptions& options) {
    const auto started = std::chrono::steady_clock::now();
    ops::DeviceRouteProfile profile;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    ops::install_device_route_profile(device, nullptr);
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    profile.multiprocessors = properties.multiProcessorCount;
    profile.origin          = "calibration";
    Timer timer(options);
    // The families outside a pre-Turing card's catalog (calibration/route_catalog.cpp) steer
    // routes it never takes.
    const bool projections = !ops::current_device_pre_turing();
    const bool gguf_only   = options.only.rfind("gguf_", 0) == 0;
    const bool attention   = projections && options.attention && !gguf_only;
    if (projections && options.ternary && !gguf_only) {
        calibrate_ternary(profile, timer, options);
    }
    if (options.groupwise) {
        if (projections && !gguf_only) {
            calibrate_groupwise(profile, timer, options);
            calibrate_q6_head_2048(profile, timer, options);
            calibrate_cublas_prefill(profile, timer, options);
            calibrate_q8_ksplit(profile, timer, options);
        }
        if (!gguf_only) {
            for (int hidden : {2048, 2560}) { calibrate_router(profile, timer, options, hidden); }
        }
        calibrate_gguf_projection(profile, timer, options, QType::GGUF_Q5_K, 12288, 2048);
        for (const auto& shape : ops::gguf::kQ8Projections) {
            calibrate_gguf_projection(profile, timer, options, QType::GGUF_Q8_0, shape.rows,
                                      shape.k);
        }
        if (properties.major < 9 && ops::current_device_tier() != ops::DeviceTier::Blackwell) {
            calibrate_q8_vector(profile, timer, options);
            calibrate_q8_vector_fused(profile, timer, options);
        }
        calibrate_gguf_vector(profile, timer, options);
        calibrate_gguf_moe_vector(profile, timer, options);
        calibrate_gguf_moe_up(profile, timer, options);
        for (const MoeColumnsFormat& format : kMoeColumnsFormats) {
            if (format.qtype != QType::GGUF_Q2_K && format.qtype != QType::GGUF_IQ2_XS) {
                calibrate_gguf_moe_columns(profile, timer, options, format, "spread", 2304, 1280);
            }
            calibrate_gguf_moe_columns(profile, timer, options, format, "whole", 2048, 1024);
        }
        calibrate_grouped_q5(profile, timer, options);
        if (projections && !ops::turing_shapes_here()) {
            for (const AsyncMatrixFormat& format : kAsyncMatrixFormats) {
                calibrate_gguf_matrix(profile, timer, options, format);
                calibrate_gguf_moe_matrix(profile, timer, options, format);
            }
            if (!gguf_only) {
                calibrate_dense_rows(profile, timer, options, false);
                calibrate_dense_rows(profile, timer, options, true);
                // Cards before sm_90 have the narrow launches alone.
                if (ninfer::pdl::arch_device()) {
                    for (const bool q8 : {true, false}) {
                        for (const std::int32_t hidden : {2048, 2560, 5120}) {
                            calibrate_hyper_connection(profile, timer, options, q8, hidden);
                        }
                    }
                }
            }
        }
    }
    if (projections && options.nvfp4 && !gguf_only) {
        calibrate_nvfp4_fused(profile, timer, options);
        if (!ops::turing_shapes_here()) { calibrate_nvfp4_general(profile, timer, options); }
    }
    if (projections && !gguf_only) { calibrate_fractional_q4(profile, timer, options); }
    if (options.linear_attention && !gguf_only && !ops::current_device_pascal()) {
        calibrate_linear_attention(profile, timer, options);
    }
    if (attention) {
        calibrate_attention(profile, timer, options, KvCacheStorage::RotatedInt8KeyInt4ValueGroup64,
                            "rk8v4");
        calibrate_attention(profile, timer, options, KvCacheStorage::RotatedLloyd4KeyInt4Value,
                            "rk4v4");
        calibrate_attention(profile, timer, options, KvCacheStorage::RotatedInt4KeyInt4ValueE8,
                            "rk4v4-e8");
        calibrate_attention(profile, timer, options, KvCacheStorage::RotatedE8RootKeyInt4Value,
                            "rk2v4-e8");
        calibrate_attention(profile, timer, options, KvCacheStorage::Int8Group64, "int8");
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::size_t routed = 0;
    for (const auto& [key, bands] : profile.routes) {
        routed += std::any_of(bands.begin(), bands.end(),
                              [](const ops::DeviceRouteBand& band) { return !band.schedule.empty(); });
    }
    char line[160];
    std::snprintf(line, sizeof(line),
                  "calibration: %zu keys measured, %zu routed off the compiled route in %.1f s",
                  profile.routes.size(), routed, seconds);
    report(options, line);
    return profile;
}

} // namespace ninfer::calibration
