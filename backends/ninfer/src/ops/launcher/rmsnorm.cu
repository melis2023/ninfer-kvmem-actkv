// ninfer::ops - RMSNorm launcher: finite semantic dispatch over general row geometries.
#include "ops/launcher/rmsnorm.h"

#include "ops/kernel/rmsnorm.cuh"
#include "core/device_launch.h"
#include "core/pdl.cuh"
#include "ops/linear/gguf/ggml_bridge.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// Past this many blocks the gated epilogue gives up its hoisted loads. Below one block per SM the
// prefetch is the only source of overlap and those kernels run at 0.83x to 0.96x; above it a
// second resident block already supplies that overlap and only the register cost is left (35 -> 50
// on the warp kernel), which measures 1.02x to 1.14x. Swept over grid size on both gated shapes of
// a 170-SM part the crossing sits between 176 and 192 blocks: one block per SM, so the cutoff is
// the SM count of the current device, cached per device index because a model split over several
// GPUs launches each stage on its own device. A failed query keeps the swept part's 170.
// On the 3090 (82 SMs) the per-device cutoff measured indistinguishable from 170 at the timer's
// 1 us resolution for gated27 T=8..64.
std::int64_t rms_prefetch_blocks() noexcept {
    constexpr std::int64_t kSweptPartSms = 170;
    constexpr int kCachedDevices         = 64;
    static std::array<std::atomic<std::int32_t>, kCachedDevices> cache{};
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kCachedDevices) {
        return kSweptPartSms;
    }
    const std::int32_t known =
        cache[static_cast<std::size_t>(device)].load(std::memory_order_relaxed);
    if (known > 0) { return known; }
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        sms <= 0) {
        return kSweptPartSms;
    }
    cache[static_cast<std::size_t>(device)].store(static_cast<std::int32_t>(sms),
                                                  std::memory_order_relaxed);
    return sms;
}

// Whether the route launch_rmsnorm takes for these rows can also write their q8 form
// (gguf::Q8Sink): the D = 5120 and 512..3072 CTA routes and the one-warp-a-row routes.
bool q8_route(RmsEpilogue epilogue, std::int32_t d, bool aligned2) {
    if (!aligned2) { return false; }
    if (d == 5120) { return !rms_has_gate(epilogue); }
    if (d == 2048 && epilogue == RmsEpilogue::Plain) { return false; }
    if (d >= 512 && d <= 3072) { return d % 512 == 0; }
    return d >= 64 && d <= 256 && d % 64 == 0 && !(d == 128 && epilogue == RmsEpilogue::Plain);
}

// The consumer launch: the native form where it is compiled, else the arch form
// (core/pdl_arch.cuh), whose kernel releases its dependents before it waits.
template <class... KernelArgs, class... CallArgs>
cudaError_t consumer(const pdl::LaunchConfig& launch, void (*kernel)(KernelArgs...),
                     CallArgs&&... args) {
#if defined(NINFER_PDL_ACTIVE)
    return pdl::launch_consumer(launch, kernel, std::forward<CallArgs>(args)...);
#else
    pdl::launch_arch(launch.grid, launch.block, launch.dynamic_smem_bytes, launch.stream, kernel,
                     std::forward<CallArgs>(args)...);
    return cudaGetLastError();
#endif
}

template <RmsEpilogue Epilogue>
void launch_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor* z, Tensor& out,
                    std::int32_t d, std::int64_t rows, float eps, bool aligned2,
                    cudaStream_t stream, const gguf::Q8Sink& q8 = {}) {
    const bool quantize = q8.qs != nullptr;
    if (quantize && (x.dtype != DType::BF16 || weight.dtype != DType::BF16 ||
                     !q8_route(Epilogue, d, aligned2))) {
        throw std::invalid_argument("rmsnorm: no q8 route for these rows");
    }
    if (x.dtype == DType::FP32) {
        if (weight.dtype == DType::FP32) {
            rmsnorm_generic_kernel<Epilogue, float, float>
                <<<static_cast<unsigned>(rows), 256, 0, stream>>>(
                    static_cast<const float*>(x.data), static_cast<const float*>(weight.data),
                    nullptr, static_cast<float*>(out.data), d, rows, eps);
        } else {
            rmsnorm_generic_kernel<Epilogue, __nv_bfloat16, float>
                <<<static_cast<unsigned>(rows), 256, 0, stream>>>(
                    static_cast<const float*>(x.data),
                    static_cast<const __nv_bfloat16*>(weight.data), nullptr,
                    static_cast<float*>(out.data), d, rows, eps);
        }
        return;
    }
    const auto* x_bf16 = static_cast<const __nv_bfloat16*>(x.data);
    const auto* w_bf16 = static_cast<const __nv_bfloat16*>(weight.data);
    const auto* z_bf16 = z != nullptr ? static_cast<const __nv_bfloat16*>(z->data) : nullptr;
    auto* out_bf16     = static_cast<__nv_bfloat16*>(out.data);

    if (weight.dtype == DType::FP32) {
        rmsnorm_generic_kernel<Epilogue, float><<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            x_bf16, static_cast<const float*>(weight.data), z_bf16, out_bf16, d, rows, eps);
        return;
    }

    // The hoisted weight and gate cost registers. Measured at 512-thread blocks, only the
    // gated epilogue loses a block per SM for them: warp 35 -> 50 and the wide row 38 -> 48, both
    // three blocks to two, while every other instantiation stays at three. So only that epilogue
    // consults the grid, and the un-prefetched instantiation is compiled only where it is reached.
    constexpr bool kGateOnGrid = rms_has_gate(Epilogue);

    if constexpr (!rms_has_gate(Epilogue)) {
        if (aligned2 && d == 5120) {
            // Fixed width removes the dynamic pair-count predicates. Ten pairs per thread
            // with hoisted gains wins the hidden-row sweep through prefill. The q8 form (decode
            // widths only) splits each row's stores over five CTAs: on an RTX 5090 one CTA
            // writing all ten trips' q8 took 3.24 us a call, five take 1.55, against 1.04 without
            // the q8 plus 0.88 for the separate quantization.
            const auto run = [&]<bool Q>() {
                constexpr int kSlices = Q ? 5 : 1;
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(static_cast<unsigned>(rows), kSlices), dim3(256), 0, stream},
                    rmsnorm_cta_bf16x2_kernel<Epilogue, 256, 10, true, 5120, Q, kSlices>,
                    reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                    reinterpret_cast<const __nv_bfloat162*>(w_bf16), nullptr,
                    reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps, q8));
            };
            if (quantize) {
                run.template operator()<true>();
            } else {
                run.template operator()<false>();
            }
            return;
        }
    }
    if constexpr (Epilogue == RmsEpilogue::Offset) {
        if (aligned2 && d == 256) {
            // One warp per row, four rows per CTA across both query and key projections.
            constexpr int block = 128;
            const auto run      = [&]<bool Q>() {
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(static_cast<unsigned>((rows + 3) / 4)), dim3(block), 0, stream},
                    rmsnorm_warp_bf16x2_kernel<Epilogue, block, true, 256, Q>,
                    reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                    reinterpret_cast<const __nv_bfloat162*>(w_bf16), nullptr,
                    reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps, q8));
            };
            if (quantize) {
                run.template operator()<true>();
            } else {
                run.template operator()<false>();
            }
            return;
        }
    }
    if (aligned2 && d == 128 && Epilogue == RmsEpilogue::Plain) {
        // Plain per-head D128 is latency-bound for Q32/KV8 rows. Four rows per CTA follows the
        // measured lower envelope from T=1 through the 1024-token prefill point.
        constexpr int kBlock         = 128;
        constexpr int kWarpsPerBlock = kBlock / kWarpSize;
        const auto blocks = static_cast<unsigned int>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
        rmsnorm_d128_bf16x2_kernel<Epilogue, kBlock>
            <<<blocks, kBlock, 0, stream>>>(reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                                            reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                                            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                                            reinterpret_cast<__nv_bfloat162*>(out_bf16), rows, eps);
    } else if (aligned2 && d >= 64 && d <= 256 && d % 64 == 0) {
        constexpr int kBlock         = 512;
        constexpr int kWarpsPerBlock = kBlock / kWarpSize;
        const auto blocks = static_cast<unsigned int>((rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
        const auto run    = [&]<bool Prefetch, bool Q>() {
            CUDA_CHECK(consumer({dim3(blocks), dim3(kBlock), 0, stream},
                                rmsnorm_warp_bf16x2_kernel<Epilogue, kBlock, Prefetch, 0, Q>,
                                reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                                reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                                reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                                reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps, q8));
        };
        if constexpr (kGateOnGrid) {
            if (blocks > rms_prefetch_blocks()) {
                if (quantize) {
                    run.template operator()<false, true>();
                } else {
                    run.template operator()<false, false>();
                }
                return;
            }
        }
        if (quantize) {
            run.template operator()<true, true>();
        } else {
            run.template operator()<true, false>();
        }
    } else if (aligned2 && d == 2048 && Epilogue == RmsEpilogue::Plain) {
        // The 512-thread CTA is faster than 128/256-thread alternatives at every measured DFlash
        // extent and reaches the same-topology payload floor at the prefill endpoint.
        rmsnorm_d2048_bf16x2_kernel<Epilogue><<<static_cast<unsigned int>(rows), 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat162*>(x_bf16),
            reinterpret_cast<const __nv_bfloat162*>(w_bf16),
            reinterpret_cast<const __nv_bfloat162*>(z_bf16),
            reinterpret_cast<__nv_bfloat162*>(out_bf16), rows, eps);
    } else if (aligned2 && d >= 512 && d <= 3072 && d % 512 == 0) {
        // 30 -> 34 registers at Block=256, which is 6 blocks per SM either way under the
        // 1536-thread cap, so this route pays no occupancy for the prefetch and is not gated.
        const auto run = [&]<bool Q>() {
            CUDA_CHECK(pdl::launch_consumer(
                {dim3(static_cast<unsigned int>(rows)), dim3(256), 0, stream},
                rmsnorm_cta_bf16x2_kernel<Epilogue, 256, 6, true, 0, Q>,
                reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps, q8));
        };
        if (quantize) {
            run.template operator()<true>();
        } else {
            run.template operator()<false>();
        }
    } else if (aligned2 && d > 3072 && d <= 8192 && d % 1024 == 0) {
        if constexpr (kGateOnGrid) {
            if (rows > rms_prefetch_blocks()) {
                CUDA_CHECK(pdl::launch_consumer(
                    {dim3(static_cast<unsigned int>(rows)), dim3(512), 0, stream},
                    rmsnorm_cta_bf16x2_kernel<Epilogue, 512, 8, false>,
                    reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                    reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                    reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                    reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps, gguf::Q8Sink{}));
                return;
            }
        }
        CUDA_CHECK(
            pdl::launch_consumer({dim3(static_cast<unsigned int>(rows)), dim3(512), 0, stream},
                                 rmsnorm_cta_bf16x2_kernel<Epilogue, 512, 8, true>,
                                 reinterpret_cast<const __nv_bfloat162*>(x_bf16),
                                 reinterpret_cast<const __nv_bfloat162*>(w_bf16),
                                 reinterpret_cast<const __nv_bfloat162*>(z_bf16),
                                 reinterpret_cast<__nv_bfloat162*>(out_bf16), d, rows, eps,
                                 gguf::Q8Sink{}));
    } else {
        rmsnorm_generic_kernel<Epilogue><<<static_cast<unsigned int>(rows), 256, 0, stream>>>(
            x_bf16, w_bf16, z_bf16, out_bf16, d, rows, eps);
    }
}

} // namespace

bool rmsnorm_q8_route(std::int32_t d, bool unit_offset, bool gated) {
    const RmsEpilogue epilogue = gated ? RmsEpilogue::Gated
                                       : (unit_offset ? RmsEpilogue::Offset : RmsEpilogue::Plain);
    return q8_route(epilogue, d, true);
}

void rmsnorm_launch(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                    const Tensor* z, bool sigmoid_gate, Tensor& out, cudaStream_t stream,
                    void* vector_input, std::int32_t vector_k, bool transposed) {
    const std::int32_t d = x.ne[0];
    if (d <= 0) { throw std::invalid_argument("rmsnorm: ne[0] must be positive"); }
    const std::int64_t rows = out.numel() / d;
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm: row count exceeds CUDA grid limit");
    }

    const auto x_addr = reinterpret_cast<std::uintptr_t>(x.data);
    const auto w_addr = reinterpret_cast<std::uintptr_t>(weight.data);
    const auto z_addr = z != nullptr ? reinterpret_cast<std::uintptr_t>(z->data) : 0;
    const auto o_addr = reinterpret_cast<std::uintptr_t>(out.data);
    const bool aligned2 =
        ((x_addr | w_addr | z_addr | o_addr) & (alignof(__nv_bfloat162) - 1)) == 0;

    gguf::Q8Sink q8;
    if (vector_input != nullptr) {
        const std::int64_t n = out.numel();
        if (vector_k <= 0 || vector_k % (transposed ? 128 : 32) != 0 || vector_k % d != 0 ||
            n % vector_k != 0 || n > std::numeric_limits<std::int32_t>::max() ||
            (reinterpret_cast<std::uintptr_t>(vector_input) & 15) != 0) {
            throw std::invalid_argument("rmsnorm: the q8 activation needs K a multiple of 32 (128 "
                                        "transposed) and of D, whole columns, fewer than 2^31 "
                                        "values and a 16-byte aligned base");
        }
        const auto columns = static_cast<int>(n / vector_k);
        q8.qs = static_cast<std::int8_t*>(vector_input);
        q8.ds = reinterpret_cast<half2*>(static_cast<std::byte*>(vector_input) +
                                         gguf::vector_activation_scales_offset(vector_k, columns));
        q8.k          = vector_k;
        q8.transposed = transposed;
    }
    if (z != nullptr && sigmoid_gate) {
        launch_rmsnorm<RmsEpilogue::GatedSigmoid>(x, weight, z, out, d, rows, eps, aligned2,
                                                  stream, q8);
    } else if (z != nullptr) {
        launch_rmsnorm<RmsEpilogue::Gated>(x, weight, z, out, d, rows, eps, aligned2, stream, q8);
    } else if (unit_offset) {
        launch_rmsnorm<RmsEpilogue::Offset>(x, weight, nullptr, out, d, rows, eps, aligned2,
                                            stream, q8);
    } else {
        launch_rmsnorm<RmsEpilogue::Plain>(x, weight, nullptr, out, d, rows, eps, aligned2, stream,
                                           q8);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
