// Lifetime and integrity qualification for the VMM-backed KV arena: stable home addresses across
// leases, granules handed out contiguously at the overlay range, resident bytes untouched by a
// lease, rejection of invalid leases, and full rollback of a lease that fails part-way.

#include "core/arena.h"
#include "core/device.h"
#include "core/evictable_kv_pool.h"
#include "core/kv_expert_loan.h"
#include "core/workspace_expert_loan.h"
#include "core/kv_loan.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "cuda_availability.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using ninfer::test::cuda_unavailable;

int expect(bool condition, const char* label) {
    if (condition) { return 0; }
    std::cerr << "expectation failed: " << label << '\n';
    return 1;
}

std::byte* at(const ninfer::DeviceSpan& arena, std::size_t offset) {
    return static_cast<std::byte*>(arena.data) + offset;
}

void fill(void* destination, std::byte value, std::size_t bytes) {
    CUDA_CHECK(cudaMemset(destination, static_cast<int>(value), bytes));
}

std::byte read_one(const void* source) {
    std::byte value{};
    CUDA_CHECK(cudaMemcpy(&value, source, 1, cudaMemcpyDeviceToHost));
    return value;
}

} // namespace

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || (count_err == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (count_err != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(count_err) << '\n';
        return 1;
    }

    try {
        ninfer::DeviceContext device(0);
        if (!ninfer::EvictableKVPool::supported(device)) {
            std::cout << "SKIP: device does not support CUDA virtual memory management\n";
            return 77;
        }

        int failures = 0;
        // Sized in granules once the pool reports the device granularity: build a throwaway pool
        // with a one-granule window to learn it, then the real fixture.
        std::size_t granule = 0;
        {
            ninfer::EvictableKVPool probe(device, ninfer::EvictableKVPool::Config{
                                                      .arena_bytes           = 8ULL << 20,
                                                      .lendable_prefix_bytes = 8ULL << 20,
                                                      .window_capacity_bytes = 1,
                                                  });
            granule = probe.granularity();
            failures += expect(granule != 0 && (granule & (granule - 1)) == 0,
                               "granularity is a nonzero power of two");
        }

        // Six granules of payload plus a deliberately unaligned resident remainder.
        const std::size_t payload_bytes = 6 * granule;
        const std::size_t arena_bytes   = payload_bytes + granule / 2 + 4096;
        ninfer::EvictableKVPool pool(device, ninfer::EvictableKVPool::Config{
                                                 .arena_bytes           = arena_bytes,
                                                 .lendable_prefix_bytes = payload_bytes,
                                                 .window_capacity_bytes = 3 * granule,
                                             });

        const ninfer::DeviceSpan arena = pool.arena();
        void* const stable_base        = arena.data;
        failures += expect(arena.bytes == arena_bytes, "arena span covers the configured bytes");
        failures += expect(reinterpret_cast<std::uintptr_t>(arena.data) % granule == 0,
                           "arena base is granularity aligned");
        failures += expect(pool.lendable_granules() == 6, "the payload prefix is six granules");
        failures += expect(pool.window_capacity_bytes() == 3 * granule,
                           "window capacity is reported in whole granules");
        failures += expect(pool.granule_of(0) == 0 && pool.granule_of(granule) == 1 &&
                               pool.granule_of(granule * 5 + 17) == 5,
                           "granule_of maps arena offsets to granules");
        failures += expect(pool.granule_bytes(2).data == at(arena, 2 * granule) &&
                               pool.granule_bytes(2).bytes == granule,
                           "granule_bytes describes the home range");

        // Whole arena carries a marker; the lease must leave everything outside it alone.
        constexpr std::byte kResident{0x5a};
        fill(arena.data, kResident, arena_bytes);
        CUDA_CHECK(cudaDeviceSynchronize());

        {
            const std::size_t granules[] = {1, 3, 4};
            ninfer::EvictableKVPool::Transaction lease =
                pool.lease(std::span<const std::size_t>(granules), device.stream);
            failures += expect(lease.open() && pool.lease_open(), "lease opens a transaction");
            failures += expect(lease.leased().bytes == 3 * granule,
                               "the leased span covers the requested granules");
            failures += expect(lease.stats().mapped_bytes == 3 * granule,
                               "lease stats report the mapped bytes");

            // The window is usable memory: writing it must not disturb the resident granules.
            constexpr std::byte kWindow{0x27};
            fill(lease.leased().data, kWindow, lease.leased().bytes);
            CUDA_CHECK(cudaDeviceSynchronize());
            failures += expect(read_one(at(arena, 0)) == kResident,
                               "granule 0 is untouched while granule 1 is lent");
            failures += expect(read_one(at(arena, 2 * granule)) == kResident,
                               "granule 2 is untouched while granules 3 and 4 are lent");
            failures += expect(read_one(at(arena, 5 * granule)) == kResident,
                               "the last payload granule is untouched");
            failures += expect(read_one(at(arena, payload_bytes + 1024)) == kResident,
                               "the resident remainder is untouched");

            bool nested_rejected = false;
            const std::size_t other[] = {0};
            try {
                auto second = pool.lease(std::span<const std::size_t>(other), device.stream);
                (void)second;
            } catch (const std::logic_error&) { nested_rejected = true; }
            failures += expect(nested_rejected, "a nested lease is rejected");

            lease.close();
            failures += expect(!lease.open() && !pool.lease_open(),
                               "close returns the granules home");
            failures += expect(!pool.poisoned(), "a clean close does not poison the pool");
            failures += expect(pool.arena().data == stable_base, "the home base never moves");
        }

        // The pool is usable again and the previously lent granules are mapped, if garbage.
        {
            const std::size_t granules[] = {1};
            ninfer::EvictableKVPool::Transaction lease =
                pool.lease(std::span<const std::size_t>(granules), device.stream);
            failures += expect(lease.leased().bytes == granule, "a one-granule lease");
        }
        failures += expect(!pool.lease_open(), "the destructor closes the lease");
        fill(at(arena, granule), kResident, granule);
        CUDA_CHECK(cudaDeviceSynchronize());
        failures += expect(read_one(at(arena, granule)) == kResident,
                           "a returned granule is writable at its home address");

        const auto rejects = [&](const std::vector<std::size_t>& granules, const char* label) {
            bool rejected = false;
            try {
                auto lease = pool.lease(std::span<const std::size_t>(granules), device.stream);
                (void)lease;
            } catch (const std::exception&) { rejected = true; }
            failures += expect(rejected, label);
            failures += expect(!pool.lease_open(), "a rejected lease leaves the arena resident");
        };
        rejects({}, "an empty lease is rejected");
        rejects({6}, "a resident granule cannot be lent");
        rejects({0, 1, 2, 3}, "a lease beyond the window capacity is rejected");
        rejects({2, 2}, "duplicate granules are rejected");
        rejects({3, 1}, "unordered granules are rejected");

        // A lease that fails part-way through must roll back: the caller never receives a
        // transaction, so nothing else would ever return the granules it already moved. Each
        // stage leaves a different half-applied state -- a piece still home, a piece homeless
        // with no overlay mapping, and a piece mapped at the overlay but not yet counted as lent.
        {
            using Fault = ninfer::EvictableKVPool::LeaseFault;
            constexpr std::byte kBefore{0x3c};
            const std::size_t granules[] = {0, 2, 5};
            const std::pair<Fault, const char*> stages[] = {
                {Fault::Unmap, "before the home unmap"},
                {Fault::Overlay, "before the overlay mapping"},
                {Fault::Access, "after the overlay mapping"},
            };
            for (const auto& [stage, where] : stages) {
                const std::string at_stage = std::string(" (") + where + ")";
                fill(arena.data, kBefore, arena_bytes);
                CUDA_CHECK(cudaDeviceSynchronize());

                pool.inject_lease_fault(1, stage);
                bool threw = false;
                try {
                    auto lease = pool.lease(std::span<const std::size_t>(granules), device.stream);
                    (void)lease;
                } catch (const std::exception&) { threw = true; }
                failures += expect(threw, ("an injected lease fault throws" + at_stage).c_str());
                failures += expect(!pool.lease_open(),
                                   ("a failed lease closes the window" + at_stage).c_str());
                failures += expect(!pool.poisoned(),
                                   ("a rolled back lease does not poison" + at_stage).c_str());

                // Every payload granule is home again, with the physical bytes it held, and
                // writable: a piece left unmapped or without access would fault right here.
                bool intact = true;
                for (std::size_t index = 0; index < 6; ++index) {
                    intact = intact && read_one(at(arena, index * granule)) == kBefore;
                }
                failures += expect(intact, ("the payload is resident and intact" + at_stage).c_str());
                constexpr std::byte kAfter{0x71};
                fill(arena.data, kAfter, payload_bytes);
                CUDA_CHECK(cudaDeviceSynchronize());
                failures += expect(read_one(at(arena, 0)) == kAfter &&
                                       read_one(at(arena, 5 * granule)) == kAfter,
                                   ("restored granules take writes" + at_stage).c_str());

                // And the pool still lends, which a stale `lent` entry would refuse.
                ninfer::EvictableKVPool::Transaction lease =
                    pool.lease(std::span<const std::size_t>(granules), device.stream);
                failures += expect(lease.leased().bytes == 3 * granule,
                                   ("the pool lends again" + at_stage).c_str());
            }
            failures += expect(!pool.lease_open(), "the retry lease closes with its scope");
        }

        bool window_rejected = false;
        try {
            ninfer::EvictableKVPool wide(device, ninfer::EvictableKVPool::Config{
                                                     .arena_bytes           = arena_bytes,
                                                     .lendable_prefix_bytes = 2 * granule,
                                                     .window_capacity_bytes = 3 * granule,
                                                 });
        } catch (const std::invalid_argument&) { window_rejected = true; }
        failures += expect(window_rejected, "a window wider than the payload prefix is rejected");

        // Loan planning over a page pool bound inside the arena: a K-sized plane whose stride
        // divides the granularity is lendable, a scale-sized plane is not.
        {
            const auto page_stride = static_cast<std::int32_t>(granule / 8 / 64 / 2);
            ninfer::KVPageGeometry geometry{
                .planes = {{ninfer::DType::I8, page_stride, 2, 256},
                           {ninfer::DType::FP16, 1, 2, 256}},
            };
            ninfer::LayoutBuilder builder;
            const ninfer::DeviceKVPagePoolLayout layout = ninfer::plan_device_kv_page_pool(
                builder, {.page_group_count = 512, .geometry = geometry});
            const std::size_t needed = builder.finish(256, "loan fixture");
            ninfer::EvictableKVPool fixture(device, ninfer::EvictableKVPool::Config{
                                                        .arena_bytes           = needed,
                                                        .lendable_prefix_bytes = needed,
                                                        .window_capacity_bytes = 4 * granule,
                                                    });
            ninfer::DeviceKVPagePool pages(fixture.arena(), layout);
            const std::uint32_t unit = ninfer::kv_loan_unit_pages(pages, granule);
            failures += expect(unit == granule / static_cast<std::size_t>(pages.plane(0).nb[3]),
                               "the loan unit follows the widest lendable plane");

            const ninfer::KVLoanPlan plan = ninfer::plan_kv_loan(fixture, pages, 2 * granule);
            failures += expect(plan.bytes >= 2 * granule, "the plan covers the request");
            failures += expect(!plan.runs.empty(), "the plan lends pages");
            std::size_t previous = 0;
            bool ordered         = true;
            for (const std::size_t index : plan.granules) {
                if (previous != 0 && index <= previous) { ordered = false; }
                previous = index;
            }
            failures += expect(ordered, "planned granules strictly increase");

            // A live page at the top must push the plan away from the granules it backs.
            std::vector<ninfer::DeviceKVPageLease> live;
            live.reserve(512);
            std::optional<ninfer::DeviceKVPageReservation> reservation = pages.reserve(512);
            pages.materialize(*reservation, 512, live);
            const ninfer::KVLoanPlan starved = ninfer::plan_kv_loan(fixture, pages, granule);
            failures += expect(starved.granules.empty(),
                               "a full pool cannot fund a loan");
            live.clear();
            reservation.reset();

            // Free pages that back an entitlement are not lendable: the reservation materializes
            // them later, and a loan that took them would leave it nothing to materialize.
            std::optional<ninfer::DeviceKVPageReservation> promised =
                pages.reserve(pages.available_pages() - unit + 1);
            failures += expect(ninfer::plan_kv_loan(fixture, pages, granule).granules.empty(),
                               "pages promised to a reservation cannot fund a loan");
            promised.reset();
            failures += expect(!ninfer::plan_kv_loan(fixture, pages, granule).granules.empty(),
                               "the same pages lend once the reservation is released");

            const ninfer::KVLoanPlan huge =
                ninfer::plan_kv_loan(fixture, pages, 64ULL * granule);
            failures += expect(huge.granules.empty(), "a request beyond the pool is refused");
        }

        // An expert cache over free KV pages, in an arena without a lease window: a loan takes the
        // free pages beyond the margin and releases the granules inside them; they stay available,
        // and a reservation the free runs cannot cover recalls the lowest of them, the cache giving
        // their granules' bytes back first; the recalled pages are backed and writable.
        {
            const auto page_stride = static_cast<std::int32_t>(granule / 8 / 64 / 2);
            ninfer::KVPageGeometry geometry{
                .planes = {{ninfer::DType::I8, page_stride, 2, 256},
                           {ninfer::DType::FP16, 1, 2, 256}},
            };
            ninfer::LayoutBuilder builder;
            const ninfer::DeviceKVPagePoolLayout layout = ninfer::plan_device_kv_page_pool(
                builder, {.page_group_count = 512, .geometry = geometry});
            const std::size_t needed = builder.finish(256, "expert loan fixture");
            ninfer::EvictableKVPool arena(device, ninfer::EvictableKVPool::Config{
                                                      .arena_bytes           = needed,
                                                      .lendable_prefix_bytes = needed,
                                                      .window_capacity_bytes = 0,
                                                  });
            ninfer::DeviceKVPagePool pages(arena.arena(), layout);
            const std::uint32_t unit = ninfer::kv_loan_unit_pages(pages, granule);
            std::uint64_t grown = 0, shrunk = 0;
            ninfer::KvExpertLoan loan(
                arena, {&pages}, {unit},
                ninfer::KvExpertLoan::Cache{[&] { return ++grown; },
                                            [&](std::uint64_t bytes) {
                                                shrunk += bytes;
                                                return bytes;
                                            }});
            failures += expect(loan.lend(2 * unit) == 1 && grown == 1, "a loan grows the cache");
            const std::uint32_t loaned = loan.stats().loaned_pages;
            failures += expect(loaned == (512 - unit) / unit * unit && pages.loaned_pages() == loaned,
                               "the loan takes every free page beyond the margin");
            failures += expect(arena.released_granules() != 0 &&
                                   loan.stats().released_bytes == arena.released_granules() * granule,
                               "the granules inside the loaned pages go back to the device");
            failures += expect(pages.available_pages() == 512 &&
                                   pages.unpromised_free_pages() == 512 - loaned,
                               "loaned pages stay available, not free");
            failures += expect(loan.lend(1) == 0, "nothing is left to lend");

            std::optional<ninfer::DeviceKVPageReservation> small = pages.reserve(512 - loaned);
            failures += expect(small.has_value() && shrunk == 0,
                               "a reservation the free runs cover recalls nothing");
            std::optional<ninfer::DeviceKVPageReservation> big = pages.reserve(3 * unit);
            failures += expect(big.has_value() && shrunk != 0 && pages.loaned_pages() < loaned &&
                                   loan.stats().recalls == 1,
                               "a reservation beyond the free runs recalls loaned pages");
            std::vector<ninfer::DeviceKVPageLease> live;
            live.reserve(512);
            pages.materialize(*small, 512 - loaned, live);
            pages.materialize(*big, 512 - loaned + 3 * unit, live);
            std::vector<ninfer::DeviceKVPageHandle> handles;
            for (const auto& page : live) { handles.push_back(page.handle()); }
            pages.zero_pages(handles, ninfer::RankStreams(device.stream));
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            failures += expect(true, "recalled pages are backed and writable");
            live.clear();
            small.reset();
            big.reset();
            loan.recall_all();
            failures += expect(arena.released_granules() == 0 && pages.loaned_pages() == 0 &&
                                   pages.unpromised_free_pages() == 512,
                               "recall_all backs every granule and returns every page");
        }

        // The memory of wide prompt steps between them: the whole granules of its ranges go to the
        // expert cache and come back, and stay lent while the device cannot supply them.
        {
            ninfer::GrowableRegion region(8 * granule, {.device = device.rank(0).device});
            failures += expect(region.map(0, 8 * granule), "the workspace is backed whole");
            std::vector<std::uint64_t> asked;
            std::uint64_t grown = 0;
            ninfer::WorkspaceExpertLoan loan(region,
                                             {{.begin = granule + 1, .end = 4 * granule},
                                              {.begin = 5 * granule, .end = 7 * granule + 9}},
                                             ninfer::KvExpertLoan::Cache{[&] { return ++grown; },
                                                                         [&](std::uint64_t bytes) {
                                                                             asked.push_back(bytes);
                                                                             return 0;
                                                                         }});
            failures +=
                expect(ninfer::WorkspaceExpertLoan::lendable_bytes(
                           {.begin = granule + 1, .end = 4 * granule}, granule) == 2 * granule &&
                           ninfer::WorkspaceExpertLoan::lendable_bytes(
                               {.begin = 1, .end = 2 * granule - 1}, granule) == 0,
                       "only whole granules of a range can be lent");
            failures += expect(loan.take() && asked.empty(), "nothing is lent at first");
            loan.lend();
            loan.lend();
            failures +=
                expect(loan.lent() && grown == 1 && region.mapped_bytes() == 4 * granule &&
                           region.mapped(0, 2 * granule) && region.mapped(4 * granule, granule) &&
                           region.mapped(7 * granule, granule),
                       "a loan frees the whole granules of its ranges and nothing beside them");
            failures += expect(loan.take() && !loan.lent() &&
                                   asked == std::vector<std::uint64_t>{4 * granule} &&
                                   region.mapped(0, 8 * granule),
                               "the cache gives back what the ranges lack");
            CUDA_CHECK(cudaMemsetAsync(region.data(), 0, region.bytes(), device.stream));
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            failures += expect(true, "the returned memory is writable");

            // Another user of the device holds what a loan freed: the ranges stay lent whole, one
            // that was mapped already included.
            loan.lend();
            std::vector<void*> held;
            for (std::size_t bytes = std::size_t{1} << 30U; bytes >= granule;) {
                void* block = nullptr;
                if (cudaMalloc(&block, bytes) == cudaSuccess) {
                    held.push_back(block);
                } else {
                    (void)cudaGetLastError();
                    bytes /= 2;
                }
            }
            for (int spare = 0; spare < 2; ++spare) {
                failures += expect(!loan.take() && loan.lent() && loan.lent_bytes() == 4 * granule,
                                   "a loan the device cannot return stays lent whole");
                if (!held.empty()) {
                    CUDA_CHECK(cudaFree(held.back()));
                    held.pop_back();
                }
            }
            for (void* block : held) { CUDA_CHECK(cudaFree(block)); }
            failures +=
                expect(loan.take() && loan.lent_bytes() == 0 && region.mapped(0, 8 * granule),
                       "and returns once there is room");
        }

        // A KV host tier: granules 2 and 3 of the prefix are pinned host memory that the device
        // writes and reads at their home addresses. They are never lent or released, stay host
        // memory across a suspend, and add nothing to the device's use.
        const bool host_tier = ninfer::vmm::host_granularity(device.device) != 0;
        if (!host_tier) { std::cout << "SKIP: the driver maps no host memory for a KV tier\n"; }
        if (host_tier) {
            std::size_t free_before = 0;
            std::size_t total       = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
            ninfer::EvictableKVPool tiered(device, ninfer::EvictableKVPool::Config{
                                                       .arena_bytes           = 6 * granule,
                                                       .lendable_prefix_bytes = 6 * granule,
                                                       .window_capacity_bytes = 2 * granule,
                                                       .host_granules         = {2, 3},
                                                   });
            std::size_t free_after = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
            failures += expect(tiered.host_granule(2) && tiered.host_granule(3) &&
                                   !tiered.host_granule(1) && !tiered.host_granule(4) &&
                                   tiered.host_bytes() == 2 * granule,
                               "the host tier backs exactly its granules");
            failures += expect(free_before - free_after < 5 * granule,
                               "host granules take device memory");
            const ninfer::DeviceSpan home = tiered.arena();
            fill(home.data, std::byte{0x5a}, home.bytes);
            CUDA_CHECK(cudaDeviceSynchronize());
            failures += expect(read_one(at(home, 2 * granule + 17)) == std::byte{0x5a} &&
                                   read_one(at(home, 4 * granule - 1)) == std::byte{0x5a} &&
                                   read_one(at(home, 5 * granule)) == std::byte{0x5a},
                               "the device writes host granules in place");
            bool lease_refused = false;
            try {
                const std::size_t host_one[] = {2};
                auto refused = tiered.lease(host_one, device.stream);
            } catch (const std::invalid_argument&) { lease_refused = true; }
            failures += expect(lease_refused, "a host granule was lent");
            bool release_refused = false;
            try {
                const std::size_t host_one[] = {3};
                tiered.release_granules(host_one);
            } catch (const std::invalid_argument&) { release_refused = true; }
            failures += expect(release_refused && tiered.released_granules() == 0,
                               "a host granule was released");
            {
                const std::size_t device_ones[] = {0, 1};
                auto window = tiered.lease(device_ones, device.stream);
                failures += expect(window.open(), "device granules beside the tier are lent");
            }
            tiered.release_backing();
            tiered.restore_backing();
            fill(home.data, std::byte{0x3c}, home.bytes);
            CUDA_CHECK(cudaDeviceSynchronize());
            failures += expect(tiered.host_granule(2) && tiered.host_bytes() == 2 * granule &&
                                   read_one(at(home, 3 * granule + 5)) == std::byte{0x3c},
                               "the host tier survives a suspend");
            bool unordered_refused = false;
            try {
                ninfer::EvictableKVPool unordered(device, ninfer::EvictableKVPool::Config{
                                                              .arena_bytes           = 4 * granule,
                                                              .lendable_prefix_bytes = 4 * granule,
                                                              .host_granules         = {2, 1},
                                                          });
            } catch (const std::invalid_argument&) { unordered_refused = true; }
            failures += expect(unordered_refused, "unordered host granules were accepted");
        }

        if (failures != 0) {
            std::cerr << failures << " expectation(s) failed\n";
            return 1;
        }
        std::cout << "evictable KV pool test passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "evictable KV pool test failed: " << error.what() << '\n';
        return 1;
    }
}
