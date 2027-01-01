// The own families' context cache (runtime/engine/context_image_store.h): the host budget and its
// retention order, the disk tier's spill, read-back and startup scan, session slot
// records, the prefix cache file and its build identity, and where a prompt's message checkpoint
// lies. Images here are byte patterns of a fake executor; the families' probes check real state.

#include "core/host_copy.h"
#include "core/host_page_feeder.h"
#include "core/mapped_host_copy.h"
#include "core/vmm.h"
#include "cuda_availability.h"
#include "ninfer/request.h"
#include "runtime/engine/context_image_store.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <future>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ninfer::HostCopyRefused;
using ninfer::PrefixCacheSaveControl;
using ninfer::PrefixReusePath;
using ninfer::TokenId;
using ninfer::runtime::prefix_cache::TapHint;
using ninfer::runtime::prefix_cache::TapHintKind;
using ninfer::runtime::ContextImageIdentity;
using ninfer::runtime::ContextImageStore;
using ninfer::runtime::ContextImageStoreOptions;
using ninfer::runtime::ContextMediaMark;
using ninfer::runtime::ImageAdmission;
using ninfer::runtime::MessageCheckpoint;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

struct Header {
    std::uint32_t position = 0;
};
using Store = ContextImageStore<Header>;
constexpr std::uint64_t kPage = Store::kPageBytes;

// Three and a half pages plus a position's worth: an image spans four pages, the last one partly.
std::uint64_t image_bytes(std::uint32_t position) { return 3 * kPage + kPage / 2 + position; }

std::vector<TokenId> prompt(std::uint32_t count, TokenId first = 1) {
    std::vector<TokenId> out(count);
    for (std::uint32_t i = 0; i < count; ++i) { out[i] = first + TokenId(i); }
    return out;
}

std::byte pattern(std::uint32_t seed, std::uint64_t at) {
    return static_cast<std::byte>((at * 2654435761ULL + seed) >> 7);
}

// The lineage of a sequence that has saved and loaded nothing before.
Store::Lineage& own() {
    static Store::Lineage lineage;
    lineage = {};
    return lineage;
}

// The fake executor's save of a sequence at `position`: its bytes follow `seed`.
auto save(std::uint32_t position, std::uint32_t seed) {
    return [=](std::span<std::byte* const> pages, std::size_t page_bytes, std::size_t first) {
        const std::uint64_t bytes = image_bytes(position);
        for (std::uint64_t at = first * page_bytes; at < bytes; ++at) {
            pages[at / page_bytes][at % page_bytes] = pattern(seed, at);
        }
        return Header{.position = position};
    };
}

// Whether the store loads the image of `tokens` back with `seed`'s bytes at `position`.
bool loads(Store& store, const std::vector<TokenId>& tokens, std::uint32_t position,
           std::uint32_t seed) {
    bool same        = true;
    const auto bytes = store.load(
        tokens, {}, own(),
        [&](const Header& header, std::span<std::byte* const> pages, std::size_t pb) {
            same = header.position == position;
            for (std::uint64_t at = 0; same && at < image_bytes(position); ++at) {
                same = pages[at / pb][at % pb] == pattern(seed, at);
            }
        });
    return bytes && *bytes == image_bytes(position) && same;
}

std::filesystem::path scratch() {
    const auto root = std::filesystem::temp_directory_path() /
                      ("ninfer_context_image_store_" + std::to_string(std::random_device{}()));
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    return root;
}

void configure(Store& store, std::uint64_t pages, const std::filesystem::path& disk,
               bool restore, const std::string& profile = "test-image3-profile") {
    ContextImageStoreOptions options;
    options.host_budget  = pages * kPage;
    options.host_reserve = 4 * kPage;
    options.disk_dir     = disk;
    options.disk_budget  = disk.empty() ? 0 : 64 * kPage;
    options.disk_restore = restore;
    store.configure(options, profile, image_bytes, {});
    store.pin_reserve();
}

std::size_t on_disk(const std::filesystem::path& dir) {
    std::size_t n = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        n += entry.path().extension() == ".img";
    }
    return n;
}

void check_host_budget() {
    // Two images fit in eight pages; a third drops the least recently used without a disk tier.
    Store store;
    configure(store, 8, {}, false);
    const auto a = prompt(100), b = prompt(200), c = prompt(300);
    const std::uint32_t cuts[] = {100, 200};
    check(store.next_frontier(cuts, 0, 0) == 100 && store.next_frontier(cuts, 100, 100) == 200 &&
              store.next_frontier(cuts, 101, 100) == 0 && store.next_frontier(cuts, 200, 200) == 0,
          "only a waiting prompt can advance to an unprocessed boundary");
    check(store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1)).has_value(),
          "first image stored");
    const auto admission = store.publication();
    check(store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2)).has_value(),
          "second image stored");
    const auto published = store.publication();
    check(published != admission, "a new prefix can improve the admission match");
    check(!store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 9)).has_value(),
          "an image of a held prefix is not stored twice");
    check(loads(store, a, 100, 1), "first image reads back");
    check(store.publication() == published, "a duplicate or read needs no new prefix search");
    check(store.put(c, {}, PrefixReusePath::PrivateEndpoint, 300, own(), save(300, 3)).has_value(),
          "third image stored");
    check(store.host_used() == 8 * kPage, "the images fill the budget");
    check(!store.index(b, {}).has_value(), "the least recently used image is dropped");
    check(loads(store, a, 100, 1) && loads(store, c, 300, 3), "the kept images read back");
}

// A forced read has to admit an image even when every resident has hits.
void check_retention(const std::filesystem::path& root) {
    const auto a = prompt(100), b = prompt(200, 3), c = prompt(300, 7);
    const auto put = [](Store& store, const auto& tokens) {
        const auto n = static_cast<std::uint32_t>(tokens.size());
        Store::Lineage writer;
        return store.put(tokens, {}, PrefixReusePath::PrivateEndpoint, n, writer, save(n, n));
    };
    const auto read = [](Store& store, const auto& tokens, Store::Lineage& lineage) {
        check(store.load(tokens, {}, lineage, [](auto&, auto, auto) {}).has_value(),
              "a requested image restores");
    };
    for (bool branch : {false, true}) {
        Store store;
        configure(store, 8, root / (branch ? "branches" : "hits"), true);
        put(store, c);
        put(store, a);
        put(store, b);
        Store::Lineage first, second, other;
        read(store, a, first);
        read(store, a, branch ? second : first);
        read(store, b, other);
        if (branch) {
            read(store, b, other);
            read(store, b, other);
        }
        read(store, c, other);
        const auto kept = store.index(a, {}), spilled = store.index(b, {});
        check(kept && spilled && !store.images()[*kept].pages.empty() &&
                  store.images()[*spilled].pages.empty(),
              branch ? "two active branches beat more hits on one branch"
                     : "more restores beat a newer single restore");
    }
    {
        Store store;
        configure(store, 4, {}, false);
        put(store, a);
        Store::Lineage first, second;
        read(store, a, first);
        read(store, a, second);
        check(!put(store, b) && store.index(a, {}), "a new tail cannot displace a hot fork");
        for (int i = 0; i < 32 && !store.index(b, {}); ++i) { put(store, b); }
        check(!store.index(a, {}) && loads(store, b, 200, 200),
              "even live votes and repeated hits expire under new demand");
    }
    {
        // The image a request chose is the oldest and nobody restored it yet: the state its slot
        // leaves is saved in another one's place.
        Store store;
        configure(store, 8, {}, false);
        put(store, a);
        put(store, b);
        const auto chosen = store.index(a, {});
        if (!chosen) { throw std::runtime_error("missing prefix"); }
        const auto guard = store.protect(*chosen);
        put(store, c);
        check(loads(store, a, 100, 100) && !store.index(b, {}) && store.index(c, {}),
              "a chosen image outlives the saves before its restore");
    }
    {
        Store store;
        configure(store, 8, {}, false);
        put(store, a);
        const auto index = store.index(a, {});
        if (!index) { throw std::runtime_error("missing prefix"); }
        const auto held = store.images()[*index].anchor;
        Store::Lineage path;
        read(store, a, path);
        (void)store.put(prompt(120), {}, PrefixReusePath::PrivateLongAnchor, 120, path, save(120, 1));
        (void)store.put(prompt(140), {}, PrefixReusePath::PrivateEndpoint, 140, path, save(140, 2));
        path = {};
        check(held && std::ranges::count_if(held->branches, [](const auto& w) {
                  return !w.expired();
              }) == 1, "successive checkpoints on one branch hold one vote");
        store.drop_if([](const Store::Image& image) { return image.header.position > 100; });
        check(std::ranges::all_of(held->branches, [](const auto& w) { return w.expired(); }),
              "removing the last tail releases its vote");
    }
}

void check_pinned_block() {
    // The CPU and every device read and write one pinned block, across the parts of its memory.
    int devices = 0;
    check(cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0, "a device answers");
    constexpr std::size_t kBytes = 3 * kPage / 2;
    std::vector<void*> memory(static_cast<std::size_t>(devices));
    for (int device = 0; device < devices; ++device) {
        check(cudaSetDevice(device) == cudaSuccess &&
                  cudaMalloc(&memory[static_cast<std::size_t>(device)], kBytes) == cudaSuccess,
              "device memory for the pinned block's copies");
    }
    // Drivers of CUDA 13 make the memory that holds no launch up; the caches grow in it.
    int driver = 0;
    check(cudaDriverGetVersion(&driver) == cudaSuccess, "the driver has a version");
    const bool beside = ninfer::HostPages::pins_beside_work();
    std::cout << "pinned blocks: " << (beside ? "the driver's" : "registered") << '\n';
    check(beside == (ninfer::vmm::HostBlock::create(kBytes) != nullptr) &&
              (beside || driver < 13000 || ninfer::serialized_copy_queue() ||
               !ninfer::vmm::supported(0)),
          "a current driver makes the pinned blocks");
    const auto block = ninfer::HostPages::allocate_pinned(2 * kBytes);
    const std::span<std::byte> bytes(block->data(), block->size());
    check(bytes.size() == 2 * kBytes &&
              std::ranges::all_of(bytes, [](std::byte value) { return value == std::byte{0}; }),
          "a new pinned block is zeroed");
    for (int device = 0; device < devices; ++device) {
        for (std::size_t i = 0; i < kBytes; ++i) {
            bytes[i] = static_cast<std::byte>(i * 31 + i / 4096 + static_cast<std::size_t>(device));
        }
        std::ranges::fill(bytes.subspan(kBytes), std::byte{0});
        void* const there = memory[static_cast<std::size_t>(device)];
        cudaStream_t stream{};
        check(cudaSetDevice(device) == cudaSuccess && cudaStreamCreate(&stream) == cudaSuccess &&
                  cudaMemcpyAsync(there, bytes.data(), kBytes, cudaMemcpyHostToDevice, stream) ==
                      cudaSuccess &&
                  cudaMemcpyAsync(bytes.data() + kBytes, there, kBytes, cudaMemcpyDeviceToHost,
                                  stream) == cudaSuccess &&
                  cudaStreamSynchronize(stream) == cudaSuccess,
              "a device copies the pinned block both ways");
        check(std::ranges::equal(bytes.first(kBytes), bytes.subspan(kBytes)),
              "the copies return the bytes");
        (void)cudaStreamDestroy(stream);
        (void)cudaFree(there);
    }
    check(cudaSetDevice(0) == cudaSuccess, "cudaSetDevice");
}

void check_feeder() {
    // Blocks arrive in the order asked, zeroed and pinned; a refusal forgets those asked after it.
    const auto bind = [] {
        if (cudaSetDevice(0) != cudaSuccess) { throw std::runtime_error("cudaSetDevice"); }
    };
    ninfer::HostPageFeeder feeder(bind);
    for (const std::size_t pages : {1, 3, 2}) { feeder.ask(pages * kPage); }
    auto blocks = feeder.take(4 * kPage);
    check(blocks.size() >= 2 && blocks[0]->size() == kPage && blocks[1]->size() == 3 * kPage,
          "the feeder waits for the bytes the owner needs");
    for (auto& block : feeder.take(feeder.outstanding())) { blocks.push_back(std::move(block)); }
    check(blocks.size() == 3 && blocks[2]->size() == 2 * kPage && feeder.outstanding() == 0,
          "every block arrives once, in order");
    unsigned flags = 0;
    check(cudaHostGetFlags(&flags, blocks[2]->data()) == cudaSuccess &&
              blocks[2]->data()[2 * kPage - 1] == std::byte{0},
          "a block is pinned and zeroed");
    {
        std::promise<void> asked;
        ninfer::HostPageFeeder short_of_memory([&, ready = asked.get_future().share()] {
            bind();
            ready.wait();
        });
        short_of_memory.ask(std::size_t{1} << 60);
        short_of_memory.ask(kPage);
        asked.set_value();
        check(short_of_memory.take(kPage).empty() && short_of_memory.refused() &&
                  !short_of_memory.refused() && short_of_memory.outstanding() == 0,
              "a refused block ends the wait and forgets the blocks after it");
    }
    feeder.ask(kPage);
    feeder.cancel();
    (void)feeder.take();
    check(feeder.outstanding() == 0, "a cancelled block leaves nothing outstanding");
}

void check_pin_behind() {
    // An image takes the reserve (4 pages); pin_behind()'s thread pins it back within a 10-page
    // budget, and the next image takes those pages.
    const auto a = prompt(100), b = prompt(200), c = prompt(300);
    const auto bind = [] {
        if (cudaSetDevice(0) != cudaSuccess) { throw std::runtime_error("cudaSetDevice"); }
    };
    {
        Store store;
        configure(store, 10, {}, false);
        store.pin_behind(bind);
        check(!store.wants_restock(), "a store without images has its reserve");
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        check(store.host_held() == 8 * kPage && store.wants_restock(), "the reserve is asked for");
        store.settle_pins();
        check(store.host_used() == 4 * kPage && store.host_pinned() == 8 * kPage,
              "the store's thread pins the reserve back");
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
        store.settle_pins();
        check(store.host_used() == 8 * kPage && store.host_pinned() == 10 * kPage,
              "the store's thread pins no further than the budget");
        (void)store.put(c, {}, PrefixReusePath::PrivateEndpoint, 300, own(), save(300, 3));
        store.settle_pins();
        check(store.host_pinned() == 10 * kPage && !store.index(a, {}).has_value() &&
                  loads(store, b, 200, 2) && loads(store, c, 300, 3),
              "a full budget reuses the pages of the images it drops");
    }
    {
        Store store;
        configure(store, 10, {}, false);
        store.prepare_pages(8 * kPage);
        check(store.host_pinned() == 4 * kPage, "no page is pinned ahead without a pin thread");
        store.pin_behind(bind);
        store.prepare_pages(7 * kPage);
        store.settle_pins();
        check(store.host_pinned() == 7 * kPage, "the pages asked for come beside the free ones");
        store.prepare_pages(12 * kPage);
        store.settle_pins();
        check(store.host_pinned() == 10 * kPage, "the pages asked for stay within the host budget");
    }
    {
        // The images take the pages asked for them; the reserve comes back once less than half
        // of it is left.
        Store store;
        configure(store, 21, {}, false);
        store.pin_behind(bind);
        store.prepare_pages(8 * kPage);
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        check(store.host_held() == 8 * kPage, "pages asked for two images are not asked for again");
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
        store.settle_pins();
        check(store.host_used() == 8 * kPage && store.host_pinned() == 12 * kPage,
              "the store holds its images' pages and the reserve");
    }
    {
        // A host without memory for more: the store keeps its pages and evicts within them.
        Store store;
        configure(store, 10, {}, false);
        store.pin_behind([] { throw std::runtime_error("no memory"); });
        for (const auto& [tokens, value] : {std::pair{&a, 1}, {&b, 2}, {&c, 3}}) {
            (void)store.put(*tokens, {}, PrefixReusePath::PrivateEndpoint,
                            static_cast<std::uint32_t>(tokens->size()), own(),
                            save(static_cast<std::uint32_t>(tokens->size()), value));
            store.restock();
            store.settle_pins();
        }
        check(store.enabled() && store.host_used() == 4 * kPage &&
                  store.host_pinned() == 4 * kPage && store.host_budget() == 4 * kPage &&
                  loads(store, c, 300, 3),
              "a refused store works within the pages it holds");
    }
    {
        // The pinned pages follow the images' largest total: the budget's other pages stay the
        // host's, and images that take given back pages pin nothing.
        Store store;
        configure(store, 21, {}, false);
        store.pin_behind(bind);
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
        store.restock();
        store.settle_pins();
        check(store.host_used() == 8 * kPage && store.host_pinned() == 13 * kPage,
              "a pause adds pages for images like the last ones, a quarter of the budget at most");
        store.drop_if([](const auto&) { return true; });
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
        store.restock();
        store.settle_pins();
        check(store.host_pinned() == 13 * kPage && loads(store, b, 200, 2),
              "later images take the pages of those the store let go");
    }
    {
        // Gone while its thread pins: the store stops and joins it.
        Store store;
        configure(store, 10, {}, false);
        store.pin_behind(bind);
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        store.restock();
    }
    {
        // Shared GPU memory loses its room after startup: the thread is asked for nothing, and
        // the budget shrinks to the pinned pages.
        constexpr std::uint64_t kKept = std::uint64_t(1) << 30;
        std::uint64_t segment         = kKept + 64 * kPage;
        Store store;
        ContextImageStoreOptions options;
        options.host_budget  = 21 * kPage;
        options.host_reserve = 4 * kPage;
        options.pinnable     = [&segment, held = &store] {
            return std::optional<std::uint64_t>(segment - held->host_pinned());
        };
        store.configure(options, "test-image3-profile", image_bytes, {});
        check(store.pin_reserve() == 0, "a budget with room keeps all of it");
        store.pin_behind(bind);
        segment = kKept + 4 * kPage;
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        store.restock();
        store.settle_pins();
        check(store.host_pinned() == 4 * kPage && store.host_budget() == 4 * kPage &&
                  loads(store, a, 100, 1),
              "without room the store's thread pins nothing and the budget shrinks");
    }
}

// A copy the driver refuses for want of memory runs again once its stream is empty; the second
// refusal is the caller's, and leaves no error behind that a kernel launch would report.
void check_refused_queue() {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) { throw std::runtime_error("cudaStreamCreate"); }
    const auto refused = [] {
        void* none = nullptr;
        return cudaMalloc(&none, std::size_t(1) << 60U);
    };
    check(refused() == cudaErrorMemoryAllocation, "an exabyte is refused for want of memory");
    int calls = 0;
    ninfer::queue_host_copy(stream, [&] { return ++calls == 1 ? refused() : cudaSuccess; });
    check(calls == 2 && cudaPeekAtLastError() == cudaSuccess, "a refused copy is queued again");
    calls       = 0;
    bool thrown = false;
    try {
        ninfer::queue_host_copy(stream, [&] {
            ++calls;
            return refused();
        });
    } catch (const std::bad_alloc&) { thrown = true; } // what recovers from those recovers from it
    check(thrown && calls == 2 && cudaPeekAtLastError() == cudaSuccess,
          "a copy refused twice is reported, and the thread's last error is clear");
    (void)cudaStreamDestroy(stream);
}

// A refused copy costs the store that image alone where it had room for it: its pages are
// unpinned, the budget keeps what stays pinned, and later images are stored and read as before.
void check_refused_copies(const std::filesystem::path& root) {
    const auto a = prompt(100), b = prompt(200), c = prompt(300);
    const auto refuse_save = [](std::span<std::byte* const> pages, std::size_t page_bytes,
                                std::size_t) -> Header {
        std::memset(pages[0], 0, page_bytes);
        throw HostCopyRefused();
    };
    const auto refused_load = [](Store& store, const std::vector<TokenId>& tokens) {
        try {
            (void)store.load(tokens, {}, own(),
                             [](const Header&, std::span<std::byte* const>, std::size_t) {
                                 throw HostCopyRefused();
                             });
        } catch (const ninfer::RequestError& error) {
            return error.kind() == ninfer::RequestErrorKind::Unavailable;
        }
        return false;
    };
    std::vector<std::uint64_t> notices;
    const auto open = [&](Store& store, std::uint64_t pages, const std::filesystem::path& disk) {
        notices.clear();
        ContextImageStoreOptions options;
        options.host_budget  = pages * kPage;
        options.host_reserve = 4 * kPage;
        options.disk_dir     = disk;
        options.disk_budget  = disk.empty() ? 0 : 64 * kPage;
        options.disk_restore = !disk.empty();
        options.copy_refused = [&](std::uint64_t budget) { notices.push_back(budget); };
        store.configure(options, "test-image3-profile", image_bytes, {});
        store.pin_reserve();
    };
    {
        Store store;
        open(store, 12, {});
        check(store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1)) &&
                  !store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), refuse_save),
              "a refused save stores nothing");
        check(!store.index(b, {}) && store.host_used() == 4 * kPage &&
                  store.host_pinned() == 4 * kPage && store.host_budget() == 4 * kPage &&
                  notices == std::vector<std::uint64_t>{4 * kPage},
              "its pages are unpinned, and the budget keeps what the other images hold");
        check(store.index(a, {}).has_value(), "the other images stay");
        check(store.put(c, {}, PrefixReusePath::PrivateEndpoint, 300, own(), save(300, 3)) &&
                  loads(store, c, 300, 3) && !store.index(a, {}),
              "the next save runs within the smaller budget");
    }
    {
        Store store;
        open(store, 8, {});
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
        check(refused_load(store, a), "a refused load ends as an error of the request");
        check(!store.index(a, {}) && store.host_pinned() == 4 * kPage &&
                  store.host_budget() == 4 * kPage && notices.size() == 1 &&
                  loads(store, b, 200, 2),
              "the image leaves the host pages, the others stay");
        check(refused_load(store, b) && store.host_pinned() == 0 && store.host_budget() == 0 &&
                  !store.put(c, {}, PrefixReusePath::PrivateEndpoint, 300, own(), save(300, 3)),
              "a store without pages stores nothing");
    }
    {
        Store store;
        open(store, 8, root / "refused");
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
        check(refused_load(store, a) && store.index(a, {}) && loads(store, a, 100, 1),
              "with a disk tier the image of a refused load reads back from its file");
        const auto best = [&] { return store.best([](const auto&) { return 1U; }).second; };
        check(best() == 1 && refused_load(store, a) && store.index(a, {}) &&
                  store.host_budget() == 0 && best() == 0 && store.copies_refused() == 2,
              "an image on disk that the smaller budget has no room for serves no prompt");
    }
}

// Where the platform reports what shared GPU memory can still lock (Windows and WSL2), the store
// pins only what leaves 1 GiB of it for the process's later pins, and its budget keeps only what
// it could pin.
void check_pinnable_room() {
    constexpr std::uint64_t kKept = std::uint64_t(1) << 30;
    const auto a = prompt(100), b = prompt(200);
    std::uint64_t segment = 0; // what shared GPU memory can lock beside the store's pins
    const auto configure_with_room = [&](Store& store, std::uint64_t budget_pages) {
        ContextImageStoreOptions options;
        options.host_budget  = budget_pages * kPage;
        options.host_reserve = 4 * kPage;
        options.pinnable     = [&segment, held = &store] {
            return std::optional<std::uint64_t>(segment - held->host_pinned());
        };
        store.configure(options, "test-image3-profile", image_bytes, {});
        return store.pin_reserve();
    };
    {
        // Room for six pages: the reserve pins four, the budget keeps two past it, and an image of
        // four pages goes when the next one needs its place.
        Store store;
        segment                 = kKept + 6 * kPage;
        const std::uint64_t cut = configure_with_room(store, 21);
        check(cut == 15 * kPage && store.host_budget() == 6 * kPage,
              "the budget keeps what shared GPU memory has room for");
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        check(store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(),
                        save(200, 2)).has_value() &&
                  !store.index(a, {}).has_value() && loads(store, b, 200, 2) &&
                  store.host_pinned() == 4 * kPage,
              "the second image takes the pages of the first");
    }
    {
        // Room for three pages: the reserve pins three, and a four-page image does not fit.
        Store store;
        segment = kKept + 3 * kPage;
        check(configure_with_room(store, 21) == 18 * kPage && store.host_budget() == 3 * kPage &&
                  store.host_pinned() == 3 * kPage,
              "the reserve pins what has room");
        check(!store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(),
                         save(100, 1)).has_value(),
              "an image larger than the pinned pages is not stored");
    }
}

void check_disk_tier(const std::filesystem::path& root) {
    const auto dir = root / "disk";
    const auto a = prompt(100), b = prompt(200), c = prompt(300);
    {
        Store store;
        configure(store, 8, dir, false);
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
        (void)store.put(c, {}, PrefixReusePath::PrivateEndpoint, 300, own(), save(300, 3));
        check(on_disk(dir) == 1 && store.disk_used() > image_bytes(100),
              "the least recently used image spills to the disk tier");
        check(store.images().size() == 3, "a spilled image stays in the store");
        const auto [served, length] = store.best([&](const Store::Image& image) {
            return image.tokens == a ? 100U : 0U;
        });
        check(length == 0, "without restore a prompt does not resume from the disk tier");
        check(loads(store, a, 100, 1), "a spilled image reads back from its file");
        check(store.host_used() <= 8 * kPage, "reading it back stays within the budget");
        // A clean stop writes what only host pages hold: the third image.
        const auto [written, bytes] = store.spill_to_disk();
        check(written == 1 && bytes > image_bytes(300) && on_disk(dir) == 3,
              "a clean stop writes the images only in host pages");
    }
    {
        // A restart with --disk-kv-restore finds what the previous run spilled.
        Store store;
        configure(store, 8, dir, true);
        check(store.images().size() == on_disk(dir), "the scan indexes every file");
        const auto [served, length] = store.best([&](const Store::Image& image) {
            return image.tokens == a ? 100U : 0U;
        });
        check(length == 100, "with restore a prompt resumes from the disk tier");
        check(loads(store, a, 100, 1), "the scanned image reads back");
    }
    {
        // Another profile's store reads none of those files.
        Store store;
        configure(store, 8, dir, true, "test-image3-other");
        check(store.images().empty(), "another profile's files are not indexed");
    }
}

std::vector<std::uint8_t> flat(const ninfer::SnapshotBytes& bytes) {
    std::vector<std::uint8_t> out;
    for (const auto& piece : bytes.pieces()) {
        out.insert(out.end(), piece.data.get(), piece.data.get() + piece.bytes);
    }
    return out;
}

void check_records(const std::filesystem::path& root) {
    const auto a = prompt(150, 7);
    const std::vector<ContextMediaMark> media{{.begin = 10, .count = 20, .key = 0x1234}};
    std::vector<std::uint8_t> record;
    {
        Store store;
        configure(store, 8, {}, false);
        (void)store.put(a, media, PrefixReusePath::PrivateEndpoint, 150, own(), save(150, 5));
        record     = flat(store.record(a, media));
        bool threw = false;
        try {
            (void)store.record(prompt(10), {});
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "a record of an image the store lacks is refused");
    }
    {
        Store store;
        configure(store, 8, {}, false);
        const std::size_t at = store.adopt(record);
        check(store.images()[at].tokens == a && store.images()[at].media == media,
              "an adopted record keeps its tokens and media");
        bool same        = false;
        const auto bytes = store.load(a, media, own(),
                                      [&](const Header& h, auto pages, std::size_t pb) {
            same = h.position == 150;
            for (std::uint64_t i = 0; same && i < image_bytes(150); ++i) {
                same = pages[i / pb][i % pb] == pattern(5, i);
            }
        });
        check(bytes && same, "an adopted record reads back");
    }
    {
        // A slot file holds the session's checkpoint, then its end: both are adopted, the last
        // one's index returned.
        const auto shorter = std::vector<TokenId>(a.begin(), a.begin() + 100);
        std::vector<std::uint8_t> both;
        {
            Store store;
            configure(store, 8, {}, false);
            (void)store.put(shorter, {}, PrefixReusePath::PrivateEndpoint, 100, own(),
                            save(100, 6));
            both = flat(store.record(shorter, {}));
        }
        both.insert(both.end(), record.begin(), record.end());
        Store store;
        configure(store, 8, {}, false);
        const std::size_t at = store.adopt(both);
        check(store.images().size() == 2 && store.images()[at].tokens == a,
              "a two-record slot file adopts both, the last returned");
        check(loads(store, shorter, 100, 6), "the checkpoint's record reads back");
    }
    {
        // A record's bytes stay in the pages of its image, which nobody else gets while it lives,
        // also once the image is gone.
        Store store;
        configure(store, 8, {}, false); // two images of four pages
        (void)store.put(a, media, PrefixReusePath::PrivateEndpoint, 150, own(), save(150, 5));
        const auto b = prompt(160, 900), c = prompt(170, 2000);
        {
            const ninfer::SnapshotBytes held = store.record(a, media);
            for (const auto* other : {&b, &c, &b}) {
                (void)store.put(*other, {}, PrefixReusePath::PrivateEndpoint,
                                static_cast<std::uint32_t>(other->size()), own(),
                                save(static_cast<std::uint32_t>(other->size()), 8));
            }
            check(flat(held) == record, "a record keeps its bytes while other images come");
        }
        (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 160, own(), save(160, 8));
        (void)store.put(c, {}, PrefixReusePath::PrivateEndpoint, 170, own(), save(170, 9));
        check(loads(store, b, 160, 8) && loads(store, c, 170, 9),
              "the pages of a record that is gone hold images again");
    }
    for (const auto& [name, refused] :
         {std::pair<std::string, std::vector<std::uint8_t>>{
              "another profile", std::vector<std::uint8_t>(record)},
          {"a truncated record", std::vector<std::uint8_t>(record.begin(), record.end() - 1)},
          {"not a record", std::vector<std::uint8_t>(64, 0x5a)}}) {
        Store store;
        configure(store, 8, {}, false,
                  name == "another profile" ? "test-image3-other" : "test-image3-profile");
        bool threw = false;
        try {
            (void)store.adopt(refused);
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw && store.images().empty() && store.host_used() == 0,
              name + " is refused and leaves nothing");
    }
    (void)root;
}

void check_cache_file(const std::filesystem::path& root) {
    const auto file = root / "prefix.cache";
    const auto a = prompt(100), b = prompt(200);
    {
        Store store;
        configure(store, 8, {}, false);
        (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
        (void)store.put(b, {}, PrefixReusePath::PrivateLongAnchor, 200, own(), save(200, 2));
        (void)loads(store, a, 100, 1); // a is now the most recently used
        PrefixCacheSaveControl control;
        check(store.save_file(file, "build-1", control) == 2U, "both images saved");
    }
    {
        Store store;
        configure(store, 8, {}, false);
        check(store.load_file(file, "build-2") == 0, "another build's file is not read");
        check(store.load_file(file, "build-1") == 2, "the build's file is read");
        check(loads(store, a, 100, 1) && loads(store, b, 200, 2), "the file's images read back");
        const auto at = store.index(b, {});
        check(at && store.images()[*at].path == PrefixReusePath::PrivateLongAnchor,
              "an image keeps its reuse path");
    }
    {
        // A budget for one image keeps the most recently used one.
        Store store;
        configure(store, 4, {}, false);
        check(store.load_file(file, "build-1") == 1 && store.index(a, {}).has_value(),
              "a small budget keeps the most recently used image");
    }
    {
        PrefixCacheSaveControl control;
        (void)control.abandon(std::chrono::milliseconds(0));
        Store store;
        configure(store, 8, {}, false);
        (void)store.put(prompt(300), {}, PrefixReusePath::PrivateEndpoint, 300, own(),
                        save(300, 3));
        check(!store.save_file(file, "build-1", control).has_value(),
              "an abandoned save writes nothing");
        Store again;
        configure(again, 8, {}, false);
        check(again.load_file(file, "build-1") == 2, "an abandoned save keeps the previous file");
    }
    {
        // With a restoring disk tier the scan finds the images first, on disk only; the file
        // brings them into host pages, and they keep their files.
        const auto dir = root / "disk-and-file";
        {
            Store store;
            configure(store, 8, dir, false);
            (void)store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, own(), save(100, 1));
            (void)store.put(b, {}, PrefixReusePath::PrivateEndpoint, 200, own(), save(200, 2));
            PrefixCacheSaveControl control;
            (void)store.save_file(file, "build-1", control);
            (void)store.spill_to_disk();
        }
        Store store;
        configure(store, 8, dir, true);
        check(store.images().size() == 2 && store.host_used() == 0, "the scan finds both files");
        check(store.load_file(file, "build-1") == 2 && store.images().size() == 2 &&
                  store.host_used() == 8 * kPage,
              "the file brings the scanned images into host pages");
        check(!store.images()[0].file.empty() && !store.images()[1].file.empty(),
              "the scanned images keep their files");
        check(loads(store, a, 100, 1) && loads(store, b, 200, 2), "both images read back");
    }
}

// Sequences whose images start with a stable page per 100 positions, then half a page of their
// own. `pages` seeds each stable page's bytes: the state the sequence holds there.
struct Chat {
    std::vector<std::uint32_t> pages;
    Store::Lineage lineage;

    static std::uint64_t stable(std::uint32_t position) { return position / 100 * kPage; }
    static std::uint64_t bytes(std::uint32_t position) { return stable(position) + kPage / 2; }

    [[nodiscard]] std::byte at(std::uint32_t position, std::uint64_t byte) const {
        return pattern(byte < stable(position) ? pages[byte / kPage] : 1000 + position, byte);
    }

    // The bytes the store copied for an image at `position`.
    std::uint64_t save(Store& store, const std::vector<TokenId>& tokens, std::uint32_t position) {
        return store
            .put(tokens, {}, PrefixReusePath::PrivateEndpoint, position, lineage,
                 [&](std::span<std::byte* const> host, std::size_t page, std::size_t first) {
                     for (std::uint64_t i = first * page; i < bytes(position); ++i) {
                         host[i / page][i % page] = at(position, i);
                     }
                     return Header{.position = position};
                 })
            .value_or(0);
    }

    // Loads the image of `tokens` into the sequence and compares it with the state of `saved`.
    bool load(Store& store, const std::vector<TokenId>& tokens, std::uint32_t position,
              const Chat& saved) {
        bool same        = true;
        const auto found = store.load(
            tokens, {}, lineage,
            [&](const Header& header, std::span<std::byte* const> host, std::size_t page) {
                same = header.position == position;
                for (std::uint64_t i = 0; same && i < bytes(position); ++i) {
                    same = host[i / page][i % page] == saved.at(position, i);
                }
            });
        return found && same;
    }
};

void check_sharing(const std::filesystem::path& root) {
    const auto configure_sharing = [](Store& store, std::uint64_t pages,
                                      const std::filesystem::path& disk = {}) {
        ContextImageStoreOptions options;
        options.host_budget  = pages * kPage;
        options.disk_dir     = disk;
        options.disk_budget  = disk.empty() ? 0 : 64 * kPage;
        options.stable_bytes = Chat::stable;
        store.configure(options, "test-image3-shared", Chat::bytes, {});
    };
    const auto a = prompt(200), b = prompt(400), c = prompt(410, 9), d = prompt(300, 5);
    const auto file = root / "shared.cache";
    Chat chat{.pages = {1, 2, 3, 4}, .lineage = {}};
    Chat fork = chat;
    fork.pages = {1, 2, 13, 14};
    {
        Store store;
        configure_sharing(store, 16);
        check(chat.save(store, a, 200) == 2 * kPage + kPage / 2 && store.host_used() == 3 * kPage,
              "a first image copies all of itself");
        check(chat.save(store, b, 400) == 2 * kPage + kPage / 2 && store.host_used() == 6 * kPage,
              "a later image of the state copies only what the earlier one lacks");
        check(Chat{}.load(store, a, 200, chat) && Chat{}.load(store, b, 400, chat),
              "images that share pages read back");

        // The sequence moves back to 250 and writes other tokens from there.
        fork.lineage = chat.lineage;
        store.trim(fork.lineage, 250);
        check(fork.save(store, c, 410) == 2 * kPage + kPage / 2 && store.host_used() == 9 * kPage,
              "a branch shares only the pages before it");
        check(Chat{}.load(store, b, 400, chat) && Chat{}.load(store, c, 410, fork),
              "the branches read back apart");

        // An image of an earlier position keeps the pages past it for the next one.
        Chat other = chat;
        check(other.save(store, d, 300) == kPage / 2, "an earlier state copies only its own bytes");
        check(other.lineage.pages.size() == 4, "and leaves the sequence its later pages");

        // A sequence that loads an image shares its pages from then on.
        Chat loaded = fork;
        loaded.lineage = {};
        check(loaded.load(store, c, 410, fork) &&
                  loaded.save(store, prompt(450, 9), 450) == kPage / 2,
              "a loaded image's pages serve the sequence's next image");

        PrefixCacheSaveControl control;
        check(store.save_file(file, "build-1", control) == 5U, "the images saved");
        check(std::filesystem::file_size(file) < 10 * kPage,
              "the prefix cache file holds a shared page once");
    }
    check(std::ranges::all_of(chat.lineage.pages, [](const auto& page) { return page.expired(); }),
          "a lineage keeps no page alive");
    {
        Store store;
        configure_sharing(store, 16);
        check(store.load_file(file, "build-1") == 5 && store.host_used() == 11 * kPage,
              "the file's images share their pages again");
        check(Chat{}.load(store, a, 200, chat) && Chat{}.load(store, b, 400, chat) &&
                  Chat{}.load(store, c, 410, fork) && Chat{}.load(store, d, 300, chat),
              "and read back");
    }
    {
        // Room for five pages: the image that shares pages with the new one goes, and leaves
        // them to it.
        Store store;
        configure_sharing(store, 5);
        Chat tight{.pages = {1, 2, 3, 4}, .lineage = {}};
        (void)tight.save(store, a, 200);
        check(tight.save(store, b, 400) == 2 * kPage + kPage / 2 &&
                  !store.index(a, {}).has_value() && store.host_used() == 5 * kPage &&
                  Chat{}.load(store, b, 400, tight),
              "making room leaves the pages the new image shares");
        // With every image gone the sequence starts over.
        store.drop_if([](const Store::Image&) { return true; });
        check(store.host_used() == 0 && tight.save(store, b, 400) == Chat::bytes(400),
              "a sequence whose pages went copies a whole image");
    }
    {
        // The disk tier's files hold whole images, at a clean stop as many as the budget would
        // hold apart: of these two, eight pages together, the later one.
        const auto dir = root / "disk-shared";
        Store store;
        configure_sharing(store, 7, dir);
        Chat spilled{.pages = {1, 2, 3, 4}, .lineage = {}};
        (void)spilled.save(store, a, 200);
        (void)spilled.save(store, b, 400);
        const auto [written, bytes] = store.spill_to_disk();
        check(written == 1 && bytes > Chat::bytes(400) && on_disk(dir) == 1,
              "a clean stop writes the most recent of the images that share pages, whole");
    }
}

std::vector<TapHint> boundaries(std::initializer_list<std::uint32_t> at) {
    std::vector<TapHint> out;
    for (const std::uint32_t p : at) {
        out.push_back(TapHint{.position = p, .kind = TapHintKind::MessageBoundary});
    }
    out.push_back(TapHint{.position = 50, .kind = TapHintKind::Structural}); // not a boundary
    return out;
}

void check_steps() {
    // Steps of 2,048 tokens from 0: a checkpoint at 4,608 moves down to 4,096.
    const std::vector<std::uint32_t> none;
    check(MessageCheckpoint::on_steps(4608, none, {}, 2048) == 4096,
          "a checkpoint between step ends moves to the one below");
    check(MessageCheckpoint::on_steps(4096, none, {}, 2048) == 4096, "a step end stays");
    // A shared prefix at 300 ends a step: the ends are 300, 2348, 4396.
    const std::vector<std::uint32_t> shared{300};
    check(MessageCheckpoint::on_steps(4608, shared, {}, 2048) == 4396,
          "steps restart at a shared frontier");
    // One span of 16,384 tokens: no end below a 4,608-token checkpoint.
    check(MessageCheckpoint::on_steps(4608, none, {}, 16384) == 0,
          "no step end below the checkpoint: none");
    // The step end is a kept state already, or near one.
    const std::vector<std::uint32_t> at_end{4096};
    check(MessageCheckpoint::on_steps(4608, at_end, {}, 2048) == 0,
          "a step end that is a frontier gets no second image");
    const std::vector<std::uint32_t> near_end{2048, 4130};
    check(MessageCheckpoint::on_steps(4608, near_end, {}, 2048) == 0,
          "a step end near a frontier is dropped");
    // Inside a media unit: none.
    const std::vector<ContextMediaMark> media{{.begin = 4000, .count = 200, .key = 1}};
    check(MessageCheckpoint::on_steps(4608, none, media, 2048) == 0,
          "a step end inside a media unit is dropped");
    // A prompt resumed at 6,000 runs its steps from there: 8,048, 10,096. Counted from 0 the
    // checkpoint would land at 8,192 and add a step (6,000-8,048-8,192-10,096).
    check(MessageCheckpoint::on_steps(9600, none, {}, 2048, 6000) == 8048,
          "steps run from the resume point");
    check(MessageCheckpoint::on_steps(7000, none, {}, 2048, 6000) == 0,
          "no step end between the resume point and the checkpoint: none");
    check(MessageCheckpoint::on_steps(6000, none, {}, 2048, 6000) == 0,
          "a checkpoint at the resume point: none");
    // A shared prefix above the resume point ends a step: 7,000, then 9,048.
    const std::vector<std::uint32_t> above{300, 7000};
    check(MessageCheckpoint::on_steps(9600, above, {}, 2048, 6000) == 9048,
          "steps from the resume point restart at a frontier above it");
}

void check_message_checkpoint() {
    const std::vector<std::uint32_t> none;
    // A document question in one long last message: the checkpoint lies kSlack before its end,
    // on the grain, clear of the request's frontier one token before the end.
    const std::vector<std::uint32_t> endpoint{5128};
    check(MessageCheckpoint::at(boundaries({100, 5129}), 5129, endpoint, {}) == 4608,
          "a long last message gets a checkpoint inside it");
    // Without boundaries the whole prompt is the message.
    check(MessageCheckpoint::at({}, 2000, none, {}) == 1280, "a prompt without boundaries");
    // A short question after a long document message: the boundary between them.
    check(MessageCheckpoint::at(boundaries({100, 4100, 4300}), 4300, none, {}) == 4100,
          "a short last message after a long one checkpoints at their boundary");
    // A chat of short turns gets none.
    check(MessageCheckpoint::at(boundaries({100, 400, 700, 1000}), 1000, none, {}) == 0,
          "short messages get no checkpoint");
    // Boundaries past the anchor do not count.
    check(MessageCheckpoint::at(boundaries({100, 5129, 6000}), 5129, none, {}) == 4608,
          "boundaries past the anchor are ignored");
    // Never inside a media unit.
    const std::vector<ContextMediaMark> media{{.begin = 4500, .count = 300, .key = 1}};
    check(MessageCheckpoint::at(boundaries({100, 5129}), 5129, none, media) == 4500,
          "a checkpoint inside a media unit moves to its start");
    // Within kSeparation of another frontier, above or below: none.
    for (const std::uint32_t other : {4560U, 4650U}) {
        const std::vector<std::uint32_t> near{other};
        check(MessageCheckpoint::at(boundaries({100, 5129}), 5129, near, {}) == 0,
              "a checkpoint near frontier " + std::to_string(other) + " is dropped");
    }
    const std::vector<std::uint32_t> far{4500, 4700};
    check(MessageCheckpoint::at(boundaries({100, 5129}), 5129, far, {}) == 4608,
          "frontiers kSeparation away keep the checkpoint");
}

} // namespace

// Images with an identity (ContextImageIdentity, from the header codec): one prompt's images of
// other identities are other images, each found, loaded and kept on disk by its own.
struct KeyedHeader {
    std::uint32_t position = 0;
    std::uint64_t key      = 0;
};

struct KeyedCodec {
    static void write(const KeyedHeader& header, std::vector<std::byte>& extra) {
        extra.resize(sizeof(header.key));
        std::memcpy(extra.data(), &header.key, sizeof(header.key));
    }

    static bool read(std::span<const std::byte> extra, KeyedHeader& header) {
        if (extra.size() != sizeof(header.key)) { return false; }
        std::memcpy(&header.key, extra.data(), sizeof(header.key));
        return true;
    }

    static ContextImageIdentity identity(const KeyedHeader& header) { return {header.key, 0}; }
};

using KeyedStore = ContextImageStore<KeyedHeader, KeyedCodec>;

void check_identity(const std::filesystem::path& root) {
    const auto dir = root / "keyed";
    const auto a   = prompt(100);
    const auto keyed_save = [](std::uint32_t position, std::uint32_t seed, std::uint64_t key) {
        return [=](std::span<std::byte* const> pages, std::size_t page_bytes, std::size_t first) {
            for (std::uint64_t at = first * page_bytes; at < image_bytes(position); ++at) {
                pages[at / page_bytes][at % page_bytes] = pattern(seed, at);
            }
            return KeyedHeader{.position = position, .key = key};
        };
    };
    const auto keyed_loads = [](KeyedStore& store, const std::vector<TokenId>& tokens,
                                std::uint32_t seed, std::uint64_t key) {
        KeyedStore::Lineage lineage;
        bool same        = true;
        const auto bytes = store.load(
            tokens, {}, lineage,
            [&](const KeyedHeader& header, std::span<std::byte* const> pages, std::size_t pb) {
                same = header.key == key;
                for (std::uint64_t at = 0; same && at < image_bytes(100); ++at) {
                    same = pages[at / pb][at % pb] == pattern(seed, at);
                }
            },
            {key, 0});
        return bytes.has_value() && same;
    };
    const auto configure_keyed = [&](KeyedStore& store, bool restore) {
        ContextImageStoreOptions options;
        options.host_budget  = 16 * kPage;
        options.host_reserve = 4 * kPage;
        options.disk_dir     = dir;
        options.disk_budget  = 64 * kPage;
        options.disk_restore = restore;
        store.configure(options, "test-keyed-profile", image_bytes, {});
        store.pin_reserve();
    };
    {
        KeyedStore store;
        configure_keyed(store, false);
        KeyedStore::Lineage lineage;
        check(store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, lineage,
                        keyed_save(100, 1, 0))
                  .has_value(),
              "an image without an identity is stored");
        check(store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, lineage,
                        keyed_save(100, 2, 5), ImageAdmission::BestEffort, {5, 0})
                  .has_value(),
              "the same prompt's image of another identity is another image");
        check(!store.put(a, {}, PrefixReusePath::PrivateEndpoint, 100, lineage,
                         keyed_save(100, 3, 5), ImageAdmission::BestEffort, {5, 0})
                   .has_value(),
              "an image of a held prefix and identity is not stored twice");
        check(store.images().size() == 2, "both identities' images are held");
        check(keyed_loads(store, a, 1, 0) && keyed_loads(store, a, 2, 5),
              "each identity loads its own image");
        check(!store.index(a, {}, {7, 0}).has_value(), "an identity without an image finds none");
        const auto [written, bytes] = store.spill_to_disk();
        check(written == 2 && on_disk(dir) == 2, "both images go to the disk tier at a stop");
    }
    {
        KeyedStore store;
        configure_keyed(store, true);
        check(store.images().size() == 2 && store.index(a, {}, {5, 0}).has_value() &&
                  store.index(a, {}).has_value(),
              "a restart indexes both images by their identities");
        check(keyed_loads(store, a, 2, 5), "the scanned image of an identity reads back");
    }
}

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (ninfer::test::cuda_unavailable(count_err) || (count_err == cudaSuccess && count == 0)) {
        std::cout << "SKIP: no usable CUDA device to pin host pages with\n";
        return 77;
    }
    const auto root = scratch();
    try {
        check_message_checkpoint();
        check_steps();
        check_host_budget();
        check_retention(root);
        check_pinned_block();
        check_feeder();
        check_pin_behind();
        check_pinnable_room();
        check_refused_queue();
        check_refused_copies(root);
        check_disk_tier(root);
        check_records(root);
        check_cache_file(root);
        check_sharing(root);
        check_identity(root);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        ++failures;
    }
    std::filesystem::remove_all(root);
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "context image store: all checks passed\n";
    return 0;
}
