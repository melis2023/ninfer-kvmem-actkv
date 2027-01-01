#include "ops/common/bf16_lt.h"
#include "core/arena.h"
#include "device_route.h"
#include "device_tier.h"

#include <cublasLt.h>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>

namespace ninfer::ops::detail::bf16_lt {

namespace {

// The same card and geometry can need different tiles with different cuBLASLt releases.
// A miss must take GemmEx even when the new library offers a tile of the same name.
std::string_view for_library(std::string_view schedules) {
    if (schedules == "lt") { return schedules; }
    if (!schedules.starts_with("lt/")) { return {}; }
    static const std::string prefix = "lt/" + std::to_string(cublasLtGetVersion()) + "/";
    while (!schedules.empty()) {
        const auto end   = schedules.find(',');
        const auto entry = schedules.substr(0, end);
        if (entry.starts_with(prefix)) { return entry; }
        if (end == std::string_view::npos) { break; }
        schedules.remove_prefix(end + 1);
    }
    return {};
}

// Match the algorithm's settings, never its position in the heuristic list.
std::string plan_name(const cublasLtMatmulAlgo_t& algo, bool reconfigure_split) {
    const auto read = [&](cublasLtMatmulAlgoConfigAttributes_t field) {
        int value           = -1;
        std::size_t written = 0;
        return cublasLtMatmulAlgoConfigGetAttribute(&algo, field, &value, sizeof(value),
                                                    &written) == CUBLAS_STATUS_SUCCESS &&
                       written == sizeof(value)
                   ? value
                   : -1;
    };
    const int id      = read(CUBLASLT_ALGO_CONFIG_ID);
    const int tile    = read(CUBLASLT_ALGO_CONFIG_TILE_ID);
    const int stages  = read(CUBLASLT_ALGO_CONFIG_STAGES_ID);
    const int swizzle = read(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING);
    const int custom  = read(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION);
    if (id < 0 || tile < 0 || stages < 0 || swizzle < 0 || custom < 0 ||
        (!reconfigure_split && read(CUBLASLT_ALGO_CONFIG_SPLITK_NUM) != 1)) {
        return {};
    }
    char name[96];
    std::snprintf(name, sizeof(name), "lt/%zu/%d/%d/%d/%d/%d", cublasLtGetVersion(), id, tile,
                  stages, swizzle, custom);
    return name;
}

struct Plan {
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t x{}, w{}, y{};
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
    std::size_t scratch = 0;
    std::string schedule;

    ~Plan() {
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (desc) cublasLtMatmulDescDestroy(desc);
    }

    Plan(cublasLtHandle_t handle, int m, int n, int k, int ld, cudaDataType_t out,
         std::string_view requested, bool scaled,
         std::vector<std::string>* alternatives = nullptr)
        : schedule(requested) {
        const cublasOperation_t trans = CUBLAS_OP_T;
        const auto mode               = CUBLASLT_POINTER_MODE_DEVICE;
        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
                CUBLAS_STATUS_SUCCESS ||
            (scaled &&
             cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &mode,
                                            sizeof(mode)) != CUBLAS_STATUS_SUCCESS) ||
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans,
                                           sizeof(trans)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&w, CUDA_R_16BF, k, n, k) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&x, CUDA_R_16BF, k, m, k) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&y, out, n, m, ld) != CUBLAS_STATUS_SUCCESS) {
            return;
        }

        // Recreate the measured base from the same zero-workspace list. Only a
        // split schedule may change it, and only to a full FP32 partial reduction.
        int splits = 1;
        if (const auto i = requested.find("/s"); i != std::string_view::npos) {
            const auto part = requested.substr(i + 2);
            const auto end = part.data() + part.size();
            const auto parsed = std::from_chars(part.data(), end, splits);
            if (parsed.ec != std::errc{} || parsed.ptr != end || splits < 2 || splits > 16 ||
                scaled || out != CUDA_R_16BF || ld != n) {
                return;
            }
            requested = requested.substr(0, i);
        }
        cublasLtMatmulPreference_t preference{};
        if (cublasLtMatmulPreferenceCreate(&preference) != CUBLAS_STATUS_SUCCESS) { return; }
        const auto configure = [&](auto attribute, auto value) {
            return cublasLtMatmulPreferenceSetAttribute(preference, attribute, &value,
                                                        sizeof(value)) == CUBLAS_STATUS_SUCCESS;
        };
        cublasLtMatmulHeuristicResult_t candidates[48]{};
        const bool measured = requested != "lt";
        int count           = 0;
        const bool found =
            configure(CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, std::uint64_t{0}) &&
            configure(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, std::uint32_t{16}) &&
            configure(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, std::uint32_t{16}) &&
            configure(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, std::uint32_t{16}) &&
            configure(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, std::uint32_t{16}) &&
            configure(CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                      std::uint32_t{CUBLASLT_REDUCTION_SCHEME_NONE}) &&
            cublasLtMatmulAlgoGetHeuristic(handle, desc, w, x, y, y, preference, measured ? 16 : 1,
                                           candidates, &count) == CUBLAS_STATUS_SUCCESS;
        // Some small products only expose the measured tile with scratch enabled.
        // Match a zero-workspace base first, then the FP32 reduction list.
        const int base_count = found ? count : 0;
        count = base_count;
        if (splits > 1 &&
            configure(CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, std::uint64_t{32U << 20}) &&
            configure(CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                      std::uint32_t{CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE})) {
            int extra = 0;
            if (cublasLtMatmulAlgoGetHeuristic(handle, desc, w, x, y, y, preference, 32,
                                               candidates + count, &extra) == CUBLAS_STATUS_SUCCESS) {
                count += extra;
            }
        }
        cublasLtMatmulPreferenceDestroy(preference);
        for (int i = 0; i < count; ++i) {
            const auto& c = candidates[i];
            if (i == base_count && valid) { break; }
            if (c.state != CUBLAS_STATUS_SUCCESS || (i < base_count && c.workspaceSize)) { continue; }
            auto candidate = c.algo;
            if (measured) {
                const auto name = plan_name(c.algo, splits > 1);
                if (name.empty() || (!alternatives && name != requested)) { continue; }
                if (splits > 1) {
                    const std::uint32_t scheme = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                    if (cublasLtMatmulAlgoConfigSetAttribute(
                            &candidate, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splits, sizeof(splits)) ||
                        cublasLtMatmulAlgoConfigSetAttribute(
                            &candidate, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &scheme, sizeof(scheme))) {
                        continue;
                    }
                }
                cublasLtMatmulHeuristicResult_t checked{};
                if (cublasLtMatmulAlgoCheck(handle, desc, w, x, y, y, &candidate, &checked) !=
                        CUBLAS_STATUS_SUCCESS ||
                    checked.state != CUBLAS_STATUS_SUCCESS ||
                    (splits > 1) != (checked.workspaceSize > 0) || checked.workspaceSize > (32U << 20)) {
                    continue;
                }
                if (alternatives) {
                    alternatives->push_back(name);
                    continue;
                }
                if (valid) {
                    // Suggestions that differed only by split count can now describe
                    // the very same operation. Reject any remaining ambiguity.
                    if (splits > 1 && scratch == checked.workspaceSize &&
                        std::memcmp(&candidate, &algo, sizeof(algo)) == 0) {
                        continue;
                    }
                    valid = false;
                    return;
                }
                scratch = checked.workspaceSize;
            }
            algo  = candidate;
            valid = true;
        }
    }

    Plan(const Plan&)            = delete;
    Plan& operator=(const Plan&) = delete;
};

struct Device {
    cublasLtHandle_t handle{};
    using Key = std::tuple<int, int, int, int, int, bool, bool>;
    std::map<Key, std::unique_ptr<Plan>> plans;

    Device() {
        if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) { handle = nullptr; }
    }

    ~Device() {
        plans.clear();
        if (handle) cublasLtDestroy(handle);
    }

    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

struct SelectedPlan {
    cublasLtHandle_t handle{};
    const Plan* plan{};
};

SelectedPlan lookup(int m, int n, int k, int ld, cudaDataType_t out, bool scaled, bool split,
                    std::string_view schedule, cudaStream_t stream) {
    const auto tier = current_device_tier();
    if (tier != DeviceTier::Ampere && tier != DeviceTier::Blackwell) { return {}; }
    cudaStreamCaptureStatus capture{};
    int ordinal{};
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
        cudaGetDevice(&ordinal) != cudaSuccess) {
        return {};
    }
    const bool capturing = capture != cudaStreamCaptureStatusNone;
    static thread_local std::map<int, std::unique_ptr<Device>> devices;
    auto device = devices.find(ordinal);
    if (device == devices.end()) {
        if (capturing) { return {}; }
        device = devices.emplace(ordinal, std::make_unique<Device>()).first;
    }
    const auto& d = device->second;
    if (!d->handle) { return {}; }
    Device::Key key{m, n, k, ld, int(out), scaled, split};
    auto found = d->plans.find(key);
    if (found == d->plans.end() || found->second->schedule != schedule) {
        if (capturing || (found == d->plans.end() && d->plans.size() >= 128)) { return {}; }
        found = d->plans
                    .insert_or_assign(
                        key, std::make_unique<Plan>(d->handle, m, n, k, ld, out, schedule, scaled))
                    .first;
    }
    const auto* plan = found->second.get();
    if (!plan->valid || split != (plan->scratch > 0)) { return {}; }
    return {d->handle, plan};
}

bool submit(cublasLtHandle_t handle, const Plan& p, const void* x, const void* w, void* y,
            const float* scalars, void* scratch, cudaStream_t stream) {
    auto status = cublasLtMatmul(handle, p.desc, scalars, w, p.w, x, p.x, scalars + 1, y, p.y, y,
                                 p.y, &p.algo, scratch, p.scratch, stream);
    if (status == CUBLAS_STATUS_SUCCESS) return true;
    if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_INVALID_VALUE)
        return false;
    throw std::runtime_error("bf16 projection: cuBLASLt launch failed");
}

SelectedPlan split_plan(int m, int n, int k, std::string_view choices, cudaStream_t stream) {
    const auto schedule = for_library(choices);
    if (schedule.find("/s") == std::string_view::npos) { return {}; }
    // Local crossover and exact-width decisions take precedence over a built-in split.
    char key[112];
    if (m <= 64) {
        std::snprintf(key, sizeof(key), "bf16_product/bf16/%dx%d", n, k);
        if (device_route_schedule(key, m) == "gemv") { return {}; }
    }
    std::snprintf(key, sizeof(key), "bf16_projection/bf16/%dx%d/%d/m%d", n, k, n, m);
    if (device_route_measured(key, m)) { return {}; }
    return lookup(m, n, k, n, CUDA_R_16BF, false, true, schedule, stream);
}

} // namespace

std::size_t split_workspace_bytes(int n, int k, int first, int last) {
    if (last <= 16) { return 0; }
    const auto profile = installed_device_route_profile();
    if (!profile) { return 0; }
    const auto item =
        profile->routes.find("bf16_split/" + std::to_string(n) + "x" + std::to_string(k));
    if (item == profile->routes.end()) { return 0; }
    std::size_t bytes = 0;
    // Each width can have a different legal plan and workspace, including widths
    // inside a band whose upper bound is beyond the caller's interval.
    std::int64_t start = std::max(first, 17);
    for (const auto& band : item->second) {
        if (start > last) { break; }
        if (!band.schedule.empty()) {
            const int end = std::min(last, band.last);
            for (; start <= end; ++start) {
                const auto choice = split_plan(static_cast<int>(start), n, k, band.schedule, nullptr);
                if (choice.plan) { bytes = std::max(bytes, choice.plan->scratch); }
            }
        }
        start = std::max(start, std::int64_t(band.last) + 1);
    }
    // A borrowed arena can start at any address. cuBLASLt needs 256-byte alignment.
    return bytes ? bytes + 255 : 0;
}

bool try_split(const void* x, const void* w, void* y, int m, int n, int k,
               WorkspaceArena& workspace, cudaStream_t stream) {
    if (m <= 16 || k % 8 || n % 8 ||
        (reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w) |
         reinterpret_cast<std::uintptr_t>(y)) % 16) { return false; }
    char key[64];
    std::snprintf(key, sizeof(key), "bf16_split/%dx%d", n, k);
    const auto choices = device_route_schedule(key, m);
    if (choices.empty()) { return false; }
    const auto [handle, plan] = split_plan(m, n, k, choices, stream);
    if (!plan) { return false; }
    const auto offset = workspace.used();
    const auto pad = (0 - (reinterpret_cast<std::uintptr_t>(workspace.base()) + offset)) % 256;
    if (plan->scratch + pad > workspace.capacity() - offset) { return false; }
    auto scope = workspace.scope();
    const auto scratch = workspace.alloc_bytes(plan->scratch);
    const float scalars[]{1.f, 0.f};
    return submit(handle, *plan, x, w, y, scalars, scratch.data, stream);
}

std::string_view projection_schedule(int m, int n, int k, int ld, cudaDataType_t out,
                                     bool scaled, bool allow_split) {
    if (allow_split && !scaled && out == CUDA_R_16BF && split_workspace_bytes(n, k, m, m)) {
        char key[64];
        std::snprintf(key, sizeof(key), "bf16_split/%dx%d", n, k);
        return for_library(device_route_schedule(key, m));
    }
    char key_name[96];
    std::snprintf(key_name, sizeof(key_name), "bf16_projection/%s%s/%dx%d/%d",
                  scaled ? "scaled_" : "", out == CUDA_R_16BF ? "bf16" : "fp32", n, k, ld);
    // A local comparison qualified one M only. A negative result at that M also
    // overrides the built-in layer, with no implications for a different width.
    char exact[112];
    std::snprintf(exact, sizeof(exact), "%s/m%d", key_name, m);
    return for_library(device_route_schedule(
        device_route_measured(exact, m) ? exact : key_name, m));
}

std::vector<std::string> projection_candidates(int m, int n, int k, cudaDataType_t out) {
    Device device;
    std::vector<std::string> candidates;
    if (!device.handle) { return candidates; }
    Plan query(device.handle, m, n, k, n, out, {}, false, &candidates);
    std::vector<std::string> unique;
    for (const auto& name : candidates) {
        if (std::count(candidates.begin(), candidates.end(), name) == 1) { unique.push_back(name); }
        if (unique.size() == 3) { break; }
    }
    return unique;
}

// Pick a plan on an eager call. A capture can reuse an existing zero-workspace plan. One host
// cache per thread keeps devices and concurrent callers independent.
bool try_projection(const void* x, const void* w, void* y, int m, int n, int k, int ld,
                    cudaDataType_t out, cudaStream_t stream, const float* device_scalars) {
    if (!x || !w || !y || m <= 0 || n <= 0 || k <= 0 || k % 8 != 0 || ld < n ||
        (out != CUDA_R_16BF && out != CUDA_R_32F) || ld % (out == CUDA_R_16BF ? 8 : 4) != 0 ||
        (reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w) |
         reinterpret_cast<std::uintptr_t>(y)) %
                16 !=
            0) {
        return false;
    }
    const bool scaled = device_scalars != nullptr;
    const auto schedule = projection_schedule(m, n, k, ld, out, scaled, false);
    if (schedule.empty()) { return false; }
    const auto [handle, plan] = lookup(m, n, k, ld, out, scaled, false, schedule, stream);
    if (!plan) { return false; }
    const auto& p = *plan;
    const float host_scalars[] = {1.f, 0.f};
    const float* scalars       = scaled ? device_scalars : host_scalars;
    return submit(handle, p, x, w, y, scalars, nullptr, stream);
}
} // namespace ninfer::ops::detail::bf16_lt
