#include "core/prompt_span.h"

#include "core/device.h"
#include "core/device_wait.h"
#include "core/expert_delivery.h"
#include "core/mapped_host_copy.h"
#include "core/vmm.h"

#include <algorithm>

namespace ninfer {

namespace {

// What the families' elastic caches leave free at most beside the reserve of a call's loan.
constexpr std::size_t kCacheMargin = std::size_t(256) << 20;

int current_device() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    return device;
}

// The current device's free memory, what the thread's exchange holds included.
std::size_t loan_room() {
    std::size_t free = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free, &total));
    return free + vmm::GranuleExchange::held_bytes(current_device());
}

} // namespace

std::size_t loan_lack(std::size_t bytes, std::size_t reserve) {
    const std::size_t room = loan_room(), need = bytes + reserve;
    const std::size_t lack = need - std::min(room, need);
    // A cache that keeps more than its margin free holds every expert it may.
    if (!serialized_copy_queue() || room >= need + kCacheMargin) { return lack; }
    const std::size_t held = vmm::GranuleExchange::held_bytes(current_device());
    return std::max(lack, bytes - std::min(held, bytes));
}

bool loan_fits(std::size_t bytes, std::size_t reserve) { return loan_room() >= bytes + reserve; }

void make_loan_room(ExpertDelivery& delivery, std::size_t bytes, std::size_t reserve) {
    std::size_t lack = loan_lack(bytes, reserve);
    while (lack != 0 && delivery.make_room(lack) != 0) {
        // A layer bank goes to the device, past the exchange.
        lack = loan_fits(bytes, reserve) ? 0 : loan_lack(bytes, reserve);
    }
}

GrowableRegion loan_region(std::size_t bytes) {
    const int device = current_device();
    GrowableRegion::Options options{.device = device};
    if (!serialized_copy_queue()) {
        // One piece maps in a few milliseconds, a gigabyte of granules in about fifty.
        vmm::GranuleExchange::flush(device, vmm::GranuleExchange::held_bytes(device));
        const std::size_t granule = vmm::granularity(device);
        options.granule           = (bytes + granule - 1) / granule * granule;
    }
    GrowableRegion region(bytes, options);
    if (!region.map(0, bytes)) { return {}; }
    return region;
}

GrowableRegion borrow_span(ExpertDelivery& delivery, std::size_t bytes, std::size_t reserve) {
    const vmm::GranuleExchange exchange(current_device());
    // A cache too small to lend them keeps its experts.
    if (loan_room() + delivery.memory().cache_bytes < bytes + reserve) { return {}; }
    while (const std::size_t lack = loan_lack(bytes, reserve)) {
        if (delivery.shrink_cache(std::max(lack, std::size_t(64) << 20)) == 0) { break; }
    }
    GrowableRegion span;
    if (loan_fits(bytes, reserve)) { span = loan_region(bytes); }
    if (!span) { delivery.grow_cache(); }
    return span;
}

void return_span(ExpertDelivery& delivery, GrowableRegion& borrowed, cudaStream_t stream) {
    if (!borrowed) { return; }
    CUDA_CHECK(wait_for_stream(stream));
    const vmm::GranuleExchange exchange(borrowed.device());
    borrowed = GrowableRegion();
    delivery.grow_cache();
}

SpanGuard::~SpanGuard() {
    try {
        if (delivery != nullptr) { return_span(*delivery, borrowed, stream); }
    } catch (...) {} // a failed wait, under the error that ends the call
}

} // namespace ninfer
